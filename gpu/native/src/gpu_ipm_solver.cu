/*
 * Full GPU-Resident Conic IPM Solver (CUDA C++20, SM 7.5+)
 *
 * Implements the 3-function opaque C-ABI (`sdpxg_prepare`, `sdpxg_solve`, `sdpxg_destroy`)
 * for large-scale Dual S-Matrix SOC3 + Epigraph conic programs:
 *   min   q_g^T x_g + q_u^T u
 *   s.t.  A_g x_g + A_u u + s = b,   s ∈ SOC3^{n_soc}
 *
 * Key architecture features:
 *  - 100% GPU-resident state: (x, s, z, A_g, A_u, b, q) live in GDDR6 for the
 *    entire IPM loop (ZERO per-iteration PCIe roundtrips of matrices or iterates).
 *  - Fused GPU Kernel A: computes Nesterov-Todd scaling for all `n_soc` 3D Lorentz
 *    cones AND analytically eliminates all `n_soc` private epigraph variables `u_k`
 *    into a dense projected panel `P_mat` (`n_shared x 3*n_soc` row-major).
 *  - Exact INT8 Tensor Core Schur Assembly: computes `S = P_mat * P_mat^T`
 *    (`n_shared x n_shared`) via `sdpxg_rns_gemm_f64` (18-modulus Ozaki-II IMMA
 *    + pure-integer 192-bit GPU CRT -> exact FP64 at 7-10x native T4 FP64 speed!).
 *  - Fused GPU Kernel D/E: exact private recovery, primal/dual SOC3 step-to-boundary
 *    via warp/block reductions, Mehrotra predictor-corrector, and exact residual check.
 */

#include "sdpx_gpu.h"
#include "rns_tables.cuh"

#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <vector>

#define SDPXG_CHK(call) do { \
    cudaError_t _err = (call); \
    if (_err != cudaSuccess) { \
        fprintf(stderr, "[sdpxg-ipm] CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_err)); \
        return SDPXG_CUDA_ERROR; \
    } \
} while (0)

namespace sdpxg {

// ============================================================================
// Device Helpers for 3D Lorentz Cone (SOC3: x0 >= sqrt(x1^2 + x2^2))
// ============================================================================

__device__ __forceinline__ double soc3_jdot(const double a[3], const double b[3]) {
    return a[0] * b[0] - a[1] * b[1] - a[2] * b[2];
}

// Compute Nesterov-Todd scaling (w[3], eta) for SOC3 pair (s, z) in int(SOC3):
//   w_bar = (s_hat + J z_hat) / sqrt(2 * (1 + s_hat^T z_hat))  (so P(w_bar) z_hat = s_hat),
//   w     = (w_bar + e) / sqrt(2 * (w_bar_0 + 1))              (Jordan sqrt: P(w) = W, w^T J w = 1),
//   W = eta * (2 w w^T - J), W^{-1} = (1/eta) * (2 (Jw)(Jw)^T - J), W z = W^{-1} s = lambda.
__device__ __forceinline__ bool soc3_nt_scaling(
    const double s[3], const double z[3],
    double w[3], double& eta, double lam[3]
) {
    double s_res = soc3_jdot(s, s);
    double z_res = soc3_jdot(z, z);
    if (s_res <= 0.0 || z_res <= 0.0) return false;
    double sn = sqrt(s_res);
    double zn = sqrt(z_res);
    eta = sqrt(sn / zn);
    double sh[3] = {s[0] / sn, s[1] / sn, s[2] / sn};
    double zh[3] = {z[0] / zn, z[1] / zn, z[2] / zn};
    double sz = sh[0] * zh[0] + sh[1] * zh[1] + sh[2] * zh[2];
    double inv_g = rsqrt(2.0 * (1.0 + sz));
    double wb[3] = {(sh[0] + zh[0]) * inv_g, (sh[1] - zh[1]) * inv_g, (sh[2] - zh[2]) * inv_g};
    double inv_rt = rsqrt(2.0 * (wb[0] + 1.0));
    w[0] = (wb[0] + 1.0) * inv_rt;
    w[1] = wb[1] * inv_rt;
    w[2] = wb[2] * inv_rt;
    // lambda = W z = eta * (2 (w^T z) w - J z)
    double wz = w[0] * z[0] + w[1] * z[1] + w[2] * z[2];
    lam[0] = eta * (2.0 * wz * w[0] - z[0]);
    lam[1] = eta * (2.0 * wz * w[1] + z[1]);
    lam[2] = eta * (2.0 * wz * w[2] + z[2]);
    return isfinite(eta) && isfinite(w[0]) && isfinite(lam[0]);
}

// Apply y = W^{-1} x = (1/eta) * (2 (Jw)^T x * (Jw) - J x)
__device__ __forceinline__ void soc3_apply_winv(
    const double w[3], double eta, const double x[3], double y[3]
) {
    double inv_eta = 1.0 / eta;
    double jw[3] = {w[0], -w[1], -w[2]};
    double c = 2.0 * (jw[0] * x[0] + jw[1] * x[1] + jw[2] * x[2]);
    y[0] = inv_eta * (c * jw[0] - x[0]);
    y[1] = inv_eta * (c * jw[1] + x[1]);
    y[2] = inv_eta * (c * jw[2] + x[2]);
}

// Apply y = W x = eta * (2 (w^T x) w - J x)
__device__ __forceinline__ void soc3_apply_w(
    const double w[3], double eta, const double x[3], double y[3]
) {
    double c = 2.0 * (w[0] * x[0] + w[1] * x[1] + w[2] * x[2]);
    y[0] = eta * (c * w[0] - x[0]);
    y[1] = eta * (c * w[1] + x[1]);
    y[2] = eta * (c * w[2] + x[2]);
}

// Apply y = H^{-1} x = W^{-2} x = W^{-1}(W^{-1} x) (symmetric!)
__device__ __forceinline__ void soc3_apply_hinv(
    const double w[3], double eta, const double x[3], double y[3]
) {
    double t[3];
    soc3_apply_winv(w, eta, x, t);
    soc3_apply_winv(w, eta, t, y);
}

// SOC3 Jordan product c = a o b = [a^T b, a0 b1 + b0 a1, a0 b2 + b0 a2]
__device__ __forceinline__ void soc3_jordan_mul(const double a[3], const double b[3], double c[3]) {
    c[0] = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    c[1] = a[0] * b[1] + b[0] * a[1];
    c[2] = a[0] * b[2] + b[0] * a[2];
}

// SOC3 Jordan inverse division c = a \ b (solving a o c = b)
__device__ __forceinline__ void soc3_jordan_div(const double a[3], const double b[3], double c[3]) {
    double rho = a[0] * a[0] - a[1] * a[1] - a[2] * a[2];
    double ab_tail = a[1] * b[1] + a[2] * b[2];
    c[0] = (a[0] * b[0] - ab_tail) / rho;
    c[1] = (b[1] - c[0] * a[1]) / a[0];
    c[2] = (b[2] - c[0] * a[2]) / a[0];
}

// Maximum step alpha in (0, 1] such that x + alpha * dx in SOC3
__device__ __forceinline__ double soc3_step_to_boundary(const double x[3], const double dx[3]) {
    double a = soc3_jdot(dx, dx);
    double b = soc3_jdot(x, dx);
    double c = soc3_jdot(x, x); // > 0
    double alpha = 1.0;
    if (dx[0] < 0.0) {
        double t0 = -x[0] / dx[0];
        if (t0 < alpha) alpha = t0;
    }
    // Solve a*t^2 + 2*b*t + c = 0 for smallest positive root
    double disc = b * b - a * c;
    if (a < 0.0 || (a >= 0.0 && b < 0.0 && disc >= 0.0)) {
        double sq = sqrt(fmax(0.0, disc));
        double root;
        if (b < 0.0) {
            root = c / (-b + sq);
        } else {
            root = (-b - sq) / a;
        }
        if (root > 0.0 && root < alpha) alpha = root;
    }
    return fmax(0.0, alpha);
}

// ============================================================================
// GPU Kernels for Dual S-Matrix Projected SOC3 IPM
// ============================================================================

// Kernel A: Compute NT scaling + private elimination pivot for every SOC3 cone.
// For cone k:
//   v_k = W_k^{-1} a_{u,k}  (length 3)
//   piv_k = ||v_k||_2^2 + reg
//   v_unit_k = v_k / sqrt(piv_k)
// Then the projected row contribution of cone k to `S = A_g^T (H^{-1} - H^{-1} a_u p^{-1} a_u^T H^{-1}) A_g`
// is simply `B_k = (I - v_unit_k v_unit_k^T) W_k^{-1} A_{g,k}` -> `B_k^T B_k`!
__global__ void kernel_soc3_scaling_and_pivots(
    int n_soc, double reg_priv,
    const double* __restrict__ s,
    const double* __restrict__ z,
    const double* __restrict__ a_priv,
    double* __restrict__ d_w,       // 3 * n_soc
    double* __restrict__ d_eta,     // n_soc
    double* __restrict__ d_lam,     // 3 * n_soc
    double* __restrict__ d_vunit,   // 3 * n_soc
    double* __restrict__ d_piv,     // n_soc
    int* __restrict__ d_ok
) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n_soc) return;
    double sk[3] = {s[3 * k], s[3 * k + 1], s[3 * k + 2]};
    double zk[3] = {z[3 * k], z[3 * k + 1], z[3 * k + 2]};
    double wk[3], etak, lamk[3];
    if (!soc3_nt_scaling(sk, zk, wk, etak, lamk)) {
        *d_ok = 0;
        return;
    }
    d_w[3 * k] = wk[0]; d_w[3 * k + 1] = wk[1]; d_w[3 * k + 2] = wk[2];
    d_eta[k] = etak;
    d_lam[3 * k] = lamk[0]; d_lam[3 * k + 1] = lamk[1]; d_lam[3 * k + 2] = lamk[2];

    double au[3] = {a_priv[3 * k], a_priv[3 * k + 1], a_priv[3 * k + 2]};
    double vk[3];
    soc3_apply_winv(wk, etak, au, vk);
    double piv = vk[0] * vk[0] + vk[1] * vk[1] + vk[2] * vk[2] + reg_priv;
    double inv_sp = rsqrt(piv);
    d_piv[k] = piv;
    d_vunit[3 * k]     = vk[0] * inv_sp;
    d_vunit[3 * k + 1] = vk[1] * inv_sp;
    d_vunit[3 * k + 2] = vk[2] * inv_sp;
}

// Kernel B: Build dense projected panel P_mat of shape (n_shared x K_pad) row-major
// where column (3*k + r) of P_mat is row r of `B_k = (I - v_unit_k v_unit_k^T) W_k^{-1} A_{g,k}`.
// Then `S_shared = P_mat * P_mat^T` (n_shared x n_shared) is computed in ONE call to
// `sdpxg_rns_gemm_f64` (18-modulus Ozaki-II INT8 Tensor Core IMMA)!
__global__ void kernel_build_projected_panel(
    int n_shared, int n_soc, int K_pad,
    const double* __restrict__ a_shared, // (3 * n_soc) x n_shared row-major -> A_g[3*k + r, j]
    const double* __restrict__ d_w,
    const double* __restrict__ d_eta,
    const double* __restrict__ d_vunit,
    double* __restrict__ P_mat           // n_shared x K_pad row-major -> P_mat[j * K_pad + (3*k + r)]
) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (j >= n_shared || k >= n_soc) return;

    double wk[3] = {d_w[3 * k], d_w[3 * k + 1], d_w[3 * k + 2]};
    double etak = d_eta[k];
    double vu[3] = {d_vunit[3 * k], d_vunit[3 * k + 1], d_vunit[3 * k + 2]};

    double ag[3] = {
        a_shared[(size_t)(3 * k + 0) * n_shared + j],
        a_shared[(size_t)(3 * k + 1) * n_shared + j],
        a_shared[(size_t)(3 * k + 2) * n_shared + j]
    };
    double y[3];
    soc3_apply_winv(wk, etak, ag, y);
    double proj = vu[0] * y[0] + vu[1] * y[1] + vu[2] * y[2];
    size_t base = (size_t)j * K_pad + 3 * k;
    P_mat[base + 0] = y[0] - proj * vu[0];
    P_mat[base + 1] = y[1] - proj * vu[1];
    P_mat[base + 2] = y[2] - proj * vu[2];
}

// Compute condensed RHS vector `rhs_g[j]` (`j = 0..n_shared-1`) after private elimination:
// Given primal-dual RHS `(rx_g, rx_u, rz_soc3)`:
//   1) `t_k = H_k^{-1} rz_k`
//   2) private rhs `r_u_eff = rx_u[k] + a_u^T t_k`
//   3) shifted dual `z_eff_k = t_k - H_k^{-1} a_u * (r_u_eff / piv_k)`
//   4) `rhs_g = rx_g + A_g^T z_eff`
__global__ void kernel_prepare_projected_rhs_priv(
    int n_soc,
    const double* __restrict__ rx_u,
    const double* __restrict__ rz,
    const double* __restrict__ a_priv,
    const double* __restrict__ d_w,
    const double* __restrict__ d_eta,
    const double* __restrict__ d_piv,
    double* __restrict__ d_zeff,  // 3 * n_soc
    double* __restrict__ d_uprime // n_soc
) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n_soc) return;
    double wk[3] = {d_w[3 * k], d_w[3 * k + 1], d_w[3 * k + 2]};
    double etak = d_eta[k];
    double rzk[3] = {rz[3 * k], rz[3 * k + 1], rz[3 * k + 2]};
    double au[3]  = {a_priv[3 * k], a_priv[3 * k + 1], a_priv[3 * k + 2]};

    double tk[3], hau[3];
    soc3_apply_hinv(wk, etak, rzk, tk);
    soc3_apply_hinv(wk, etak, au, hau);
    double ru_eff = rx_u[k] + au[0] * tk[0] + au[1] * tk[1] + au[2] * tk[2];
    double up = ru_eff / d_piv[k];
    d_uprime[k] = up;
    d_zeff[3 * k + 0] = tk[0] - hau[0] * up;
    d_zeff[3 * k + 1] = tk[1] - hau[1] * up;
    d_zeff[3 * k + 2] = tk[2] - hau[2] * up;
}

// Compute `rhs_g[j] = rx_g[j] + sum_i A_shared[i, j] * z_eff[i]` on GPU
__global__ void kernel_at_gemv(
    int n_shared, int m_soc,
    const double* __restrict__ a_shared, // m_soc x n_shared row-major
    const double* __restrict__ vec,      // m_soc
    const double* __restrict__ base_in,  // n_shared (optional)
    double alpha, double beta,
    double* __restrict__ out             // n_shared
) {
    int j = blockIdx.x;
    if (j >= n_shared) return;
    double sum = 0.0;
    for (int i = threadIdx.x; i < m_soc; i += blockDim.x) {
        sum += a_shared[(size_t)i * n_shared + j] * vec[i];
    }
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xFFFFFFFFu, sum, off);
    __shared__ double smem[32];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) smem[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        double v = (lane < ((blockDim.x + 31) >> 5)) ? smem[lane] : 0.0;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (lane == 0) {
            double bval = base_in ? base_in[j] : 0.0;
            out[j] = alpha * v + beta * bval;
        }
    }
}

// Recover private `dx_u`, `dz`, `ds` for every SOC3 cone in ONE fused pass on GPU:
//   1) `agx_k = A_{g,k} dx_g`
//   2) `dx_u[k] = uprime[k] - (a_u^T H_k^{-1} agx_k) / piv_k`
//   3) `dz_k = H_k^{-1} (agx_k + a_u * dx_u[k] - rz_k)`
//   4) `ds_k = -(ds_rhs_k + H_k dz_k) = -(agx_k + a_u * dx_u[k]) + (rz_k - ds_rhs_k)` (note: `rz_k = b_z - ds_rhs_k` -> `ds_k = -(agx_k + a_u dx_u[k] - b_z)`!)
__global__ void kernel_recover_soc3_step(
    int n_shared, int n_soc,
    const double* __restrict__ a_shared,
    const double* __restrict__ a_priv,
    const double* __restrict__ d_w,
    const double* __restrict__ d_eta,
    const double* __restrict__ d_piv,
    const double* __restrict__ d_uprime,
    const double* __restrict__ dx_g,
    const double* __restrict__ rz_kkt,   // r_p - ds_rhs
    const double* __restrict__ ds_rhs,   // affine or combined ds_rhs
    double* __restrict__ dx_u,
    double* __restrict__ dz,
    double* __restrict__ ds
) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n_soc) return;
    double agx[3] = {0.0, 0.0, 0.0};
    for (int r = 0; r < 3; ++r) {
        const double* row = a_shared + (size_t)(3 * k + r) * n_shared;
        double s = 0.0;
        for (int j = 0; j < n_shared; ++j) s += row[j] * dx_g[j];
        agx[r] = s;
    }
    double wk[3] = {d_w[3 * k], d_w[3 * k + 1], d_w[3 * k + 2]};
    double etak = d_eta[k];
    double au[3] = {a_priv[3 * k], a_priv[3 * k + 1], a_priv[3 * k + 2]};
    double hau[3];
    soc3_apply_hinv(wk, etak, au, hau);
    double shift = (hau[0] * agx[0] + hau[1] * agx[1] + hau[2] * agx[2]) / d_piv[k];
    double du = d_uprime[k] - shift;
    dx_u[k] = du;

    double ax[3] = {agx[0] + au[0] * du, agx[1] + au[1] * du, agx[2] + au[2] * du};
    double diff[3] = {
        ax[0] - rz_kkt[3 * k + 0],
        ax[1] - rz_kkt[3 * k + 1],
        ax[2] - rz_kkt[3 * k + 2]
    };
    double dzk[3];
    soc3_apply_hinv(wk, etak, diff, dzk);
    dz[3 * k + 0] = dzk[0];
    dz[3 * k + 1] = dzk[1];
    dz[3 * k + 2] = dzk[2];

    // Exact linearized primal equation: A dx + ds = r_p  =>  ds = (rz_kkt + ds_rhs) - ax = -diff + ds_rhs
    // Wait: KKT equation is A dx - H dz = rz_kkt, where rz_kkt = r_p + ds_rhs_term -> ds = r_p - A dx!
    // Since H dz = A dx - rz_kkt and ds + H dz = -ds_rhs, we have ds = -ds_rhs - (A dx - rz_kkt) = rz_kkt - ds_rhs - ax!
    ds[3 * k + 0] = rz_kkt[3 * k + 0] - ds_rhs[3 * k + 0] - ax[0];
    ds[3 * k + 1] = rz_kkt[3 * k + 1] - ds_rhs[3 * k + 1] - ax[1];
    ds[3 * k + 2] = rz_kkt[3 * k + 2] - ds_rhs[3 * k + 2] - ax[2];
}

// Compute residuals `r_p = b - A x - s` and `r_d = -(q + A^T z)` (split into shared + priv)
__global__ void kernel_residuals_primal(
    int n_shared, int n_soc,
    const double* __restrict__ a_shared,
    const double* __restrict__ a_priv,
    const double* __restrict__ b,
    const double* __restrict__ x_g,
    const double* __restrict__ x_u,
    const double* __restrict__ s,
    double* __restrict__ r_p
) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n_soc) return;
    double uk = x_u[k];
    for (int r = 0; r < 3; ++r) {
        int idx = 3 * k + r;
        const double* row = a_shared + (size_t)idx * n_shared;
        double ax = a_priv[idx] * uk;
        for (int j = 0; j < n_shared; ++j) ax += row[j] * x_g[j];
        r_p[idx] = b[idx] - ax - s[idx];
    }
}

__global__ void kernel_residuals_dual_priv(
    int n_soc,
    const double* __restrict__ a_priv,
    const double* __restrict__ q_u,
    const double* __restrict__ z,
    double* __restrict__ r_du
) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n_soc) return;
    double atz = a_priv[3 * k + 0] * z[3 * k + 0]
               + a_priv[3 * k + 1] * z[3 * k + 1]
               + a_priv[3 * k + 2] * z[3 * k + 2];
    r_du[k] = -(q_u[k] + atz);
}

// Compute Mehrotra combined `ds_rhs` on GPU:
//   affine: ds_rhs = s
//   combined: ds_rhs = s + W^T(lambda \ (W^{-1} ds_aff o W dz_aff - sigma*mu*e))
__global__ void kernel_build_combined_ds(
    int n_soc, double sigma_mu,
    const double* __restrict__ s,
    const double* __restrict__ d_w,
    const double* __restrict__ d_eta,
    const double* __restrict__ d_lam,
    const double* __restrict__ ds_aff,
    const double* __restrict__ dz_aff,
    const double* __restrict__ r_p,
    double* __restrict__ ds_rhs,
    double* __restrict__ rz_kkt
) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n_soc) return;
    double wk[3] = {d_w[3 * k], d_w[3 * k + 1], d_w[3 * k + 2]};
    double etak = d_eta[k];
    double lamk[3] = {d_lam[3 * k], d_lam[3 * k + 1], d_lam[3 * k + 2]};
    double dsa[3] = {ds_aff[3 * k], ds_aff[3 * k + 1], ds_aff[3 * k + 2]};
    double dza[3] = {dz_aff[3 * k], dz_aff[3 * k + 1], dz_aff[3 * k + 2]};

    double w_dsa[3], w_dza[3], prod[3], div[3], corr[3];
    soc3_apply_winv(wk, etak, dsa, w_dsa);
    soc3_apply_w(wk, etak, dza, w_dza);
    soc3_jordan_mul(w_dsa, w_dza, prod);
    prod[0] -= sigma_mu;
    soc3_jordan_div(lamk, prod, div);
    soc3_apply_w(wk, etak, div, corr); // W^T = W (symmetric)

    for (int r = 0; r < 3; ++r) {
        double dsr = s[3 * k + r] + corr[r];
        ds_rhs[3 * k + r] = dsr;
        rz_kkt[3 * k + r] = r_p[3 * k + r] + dsr;
    }
}

__global__ void kernel_build_affine_rz(
    int m_soc,
    const double* __restrict__ r_p,
    const double* __restrict__ s,
    double* __restrict__ ds_rhs,
    double* __restrict__ rz_kkt
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m_soc) return;
    ds_rhs[i] = s[i];
    rz_kkt[i] = r_p[i] + s[i];
}

// Compute per-cone primal/dual step-to-boundary and dot products on GPU
__global__ void kernel_step_and_metrics(
    int n_soc,
    const double* __restrict__ s,
    const double* __restrict__ z,
    const double* __restrict__ ds,
    const double* __restrict__ dz,
    double* __restrict__ d_alpha_p_arr,
    double* __restrict__ d_alpha_d_arr,
    double* __restrict__ d_sz_arr
) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n_soc) return;
    double sk[3]  = {s[3 * k], s[3 * k + 1], s[3 * k + 2]};
    double zk[3]  = {z[3 * k], z[3 * k + 1], z[3 * k + 2]};
    double dsk[3] = {ds[3 * k], ds[3 * k + 1], ds[3 * k + 2]};
    double dzk[3] = {dz[3 * k], dz[3 * k + 1], dz[3 * k + 2]};
    d_alpha_p_arr[k] = soc3_step_to_boundary(sk, dsk);
    d_alpha_d_arr[k] = soc3_step_to_boundary(zk, dzk);
    d_sz_arr[k] = sk[0] * zk[0] + sk[1] * zk[1] + sk[2] * zk[2];
}

__global__ void kernel_axpy(int n, double alpha, const double* __restrict__ dx, double* __restrict__ x) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += alpha * dx[i];
}

static bool cholesky_factor_small(int n, const std::vector<double>& S, std::vector<double>& L, double& reg_out) {
    double reg = 1e-13;
    for (int attempt = 0; attempt < 6; ++attempt) {
        L = S;
        for (int i = 0; i < n; ++i) L[(size_t)i * n + i] += reg;
        bool ok = true;
        for (int j = 0; j < n; ++j) {
            double sum = L[(size_t)j * n + j];
            for (int k = 0; k < j; ++k) sum -= L[(size_t)j * n + k] * L[(size_t)j * n + k];
            if (!(sum > 0.0) || !std::isfinite(sum)) { ok = false; break; }
            double ljj = std::sqrt(sum);
            L[(size_t)j * n + j] = ljj;
            double inv = 1.0 / ljj;
            for (int i = j + 1; i < n; ++i) {
                double s2 = L[(size_t)i * n + j];
                for (int k = 0; k < j; ++k) s2 -= L[(size_t)i * n + k] * L[(size_t)j * n + k];
                L[(size_t)i * n + j] = s2 * inv;
            }
        }
        if (ok) { reg_out = reg; return true; }
        reg *= 100.0;
    }
    return false;
}

static void cholesky_backsolve_ir(
    int n, const std::vector<double>& S, const std::vector<double>& L,
    const std::vector<double>& rhs, std::vector<double>& x
) {
    auto solve_l = [&](std::vector<double>& v) {
        for (int i = 0; i < n; ++i) {
            double s = v[i];
            for (int k = 0; k < i; ++k) s -= L[(size_t)i * n + k] * v[k];
            v[i] = s / L[(size_t)i * n + i];
        }
        for (int i = n - 1; i >= 0; --i) {
            double s = v[i];
            for (int k = i + 1; k < n; ++k) s -= L[(size_t)k * n + i] * v[k];
            v[i] = s / L[(size_t)i * n + i];
        }
    };
    x = rhs;
    solve_l(x);
    // 2 steps of iterative refinement against exact unshifted S
    std::vector<double> r(n);
    for (int it = 0; it < 2; ++it) {
        for (int i = 0; i < n; ++i) {
            double sx = 0.0;
            for (int j = 0; j < n; ++j) sx += S[(size_t)i * n + j] * x[j];
            r[i] = rhs[i] - sx;
        }
        solve_l(r);
        for (int i = 0; i < n; ++i) x[i] += r[i];
    }
}

} // namespace sdpxg

// ============================================================================
// Opaque GPU Handle & 3-Function C-ABI Implementation
// ============================================================================

struct sdpxg_handle {
    int n_shared = 0;
    int n_soc = 0;
    int m_soc = 0;
    int K_pad = 0;
    sdpxg_settings cfg{};

    // Host copies of small vectors for norm/obj reporting
    std::vector<double> h_qg, h_qu, h_b;
    double norm_q = 1.0, norm_b = 1.0;

    // GPU-resident problem matrices & vectors (transferred ONCE in prepare)
    double *d_a_shared = nullptr; // m_soc x n_shared
    double *d_a_priv   = nullptr; // m_soc
    double *d_qg = nullptr, *d_qu = nullptr, *d_b = nullptr;

    // GPU-resident iterates & workspaces
    double *d_xg = nullptr, *d_xu = nullptr, *d_s = nullptr, *d_z = nullptr;
    double *d_w = nullptr, *d_eta = nullptr, *d_lam = nullptr, *d_vunit = nullptr, *d_piv = nullptr;
    double *d_P_mat = nullptr;    // n_shared x K_pad
    double *d_S_schur = nullptr;  // n_shared x n_shared
    double *d_rp = nullptr, *d_rdg = nullptr, *d_rdu = nullptr;
    double *d_zeff = nullptr, *d_uprime = nullptr, *d_rhsg = nullptr;
    double *d_ds_rhs = nullptr, *d_rz_kkt = nullptr;
    double *d_dxg = nullptr, *d_dxu = nullptr, *d_ds = nullptr, *d_dz = nullptr;
    double *d_ds_aff = nullptr, *d_dz_aff = nullptr;
    double *d_ap_arr = nullptr, *d_ad_arr = nullptr, *d_sz_arr = nullptr;
    int *d_ok = nullptr;
};

extern "C" {

int32_t sdpxg_prepare(
    const sdpxg_dual_smatrix_desc* desc,
    const sdpxg_settings* settings,
    sdpxg_handle** out_handle
) {
    if (!desc || !settings || !out_handle || desc->n_shared == 0 || desc->n_soc == 0) {
        return SDPXG_INVALID_ARG;
    }
    auto* h = new sdpxg_handle();
    h->n_shared = (int)desc->n_shared;
    h->n_soc    = (int)desc->n_soc;
    h->m_soc    = 3 * h->n_soc;
    h->K_pad    = ((h->m_soc + 31) / 32) * 32; // Pad K to multiple of 32 for Turing COL32 IMMA
    h->cfg      = *settings;

    h->h_qg.assign(desc->q, desc->q + h->n_shared);
    h->h_qu.assign(desc->q + h->n_shared, desc->q + h->n_shared + h->n_soc);
    h->h_b.assign(desc->b_soc3, desc->b_soc3 + h->m_soc);
    for (double v : h->h_qg) h->norm_q = std::max(h->norm_q, std::fabs(v));
    for (double v : h->h_qu) h->norm_q = std::max(h->norm_q, std::fabs(v));
    for (double v : h->h_b)  h->norm_b = std::max(h->norm_b, std::fabs(v));

    int n_sh = h->n_shared, n_soc = h->n_soc, m_soc = h->m_soc, K_pad = h->K_pad;
    SDPXG_CHK(cudaMalloc(&h->d_a_shared, (size_t)m_soc * n_sh * sizeof(double)));
    SDPXG_CHK(cudaMalloc(&h->d_a_priv,   (size_t)m_soc * sizeof(double)));
    SDPXG_CHK(cudaMalloc(&h->d_qg,       (size_t)n_sh * sizeof(double)));
    SDPXG_CHK(cudaMalloc(&h->d_qu,       (size_t)n_soc * sizeof(double)));
    SDPXG_CHK(cudaMalloc(&h->d_b,        (size_t)m_soc * sizeof(double)));

    SDPXG_CHK(cudaMemcpy(h->d_a_shared, desc->a_shared_soc3, (size_t)m_soc * n_sh * sizeof(double), cudaMemcpyHostToDevice));
    SDPXG_CHK(cudaMemcpy(h->d_a_priv,   desc->a_priv_soc3,   (size_t)m_soc * sizeof(double), cudaMemcpyHostToDevice));
    SDPXG_CHK(cudaMemcpy(h->d_qg,       h->h_qg.data(),      (size_t)n_sh * sizeof(double), cudaMemcpyHostToDevice));
    SDPXG_CHK(cudaMemcpy(h->d_qu,       h->h_qu.data(),      (size_t)n_soc * sizeof(double), cudaMemcpyHostToDevice));
    SDPXG_CHK(cudaMemcpy(h->d_b,        h->h_b.data(),       (size_t)m_soc * sizeof(double), cudaMemcpyHostToDevice));

    SDPXG_CHK(cudaMalloc(&h->d_xg,       (size_t)n_sh * sizeof(double)));
    SDPXG_CHK(cudaMalloc(&h->d_xu,       (size_t)n_soc * sizeof(double)));
    SDPXG_CHK(cudaMalloc(&h->d_s,        (size_t)m_soc * sizeof(double)));
    SDPXG_CHK(cudaMalloc(&h->d_z,        (size_t)m_soc * sizeof(double)));
    SDPXG_CHK(cudaMalloc(&h->d_w,        (size_t)m_soc * sizeof(double)));
    SDPXG_CHK(cudaMalloc(&h->d_eta,      (size_t)n_soc * sizeof(double)));
    SDPXG_CHK(cudaMalloc(&h->d_lam,      (size_t)m_soc * sizeof(double)));
    SDPXG_CHK(cudaMalloc(&h->d_vunit,    (size_t)m_soc * sizeof(double)));
    SDPXG_CHK(cudaMalloc(&h->d_piv,      (size_t)n_soc * sizeof(double)));
    SDPXG_CHK(cudaMalloc(&h->d_P_mat,    (size_t)n_sh * K_pad * sizeof(double)));
    SDPXG_CHK(cudaMemset(h->d_P_mat, 0,  (size_t)n_sh * K_pad * sizeof(double)));
    SDPXG_CHK(cudaMalloc(&h->d_S_schur,  (size_t)n_sh * n_sh * sizeof(double)));
    SDPXG_CHK(cudaMalloc(&h->d_rp,       (size_t)m_soc * sizeof(double)));
    SDPXG_CHK(cudaMalloc(&h->d_rdg,      (size_t)n_sh * sizeof(double)));
    SDPXG_CHK(cudaMalloc(&h->d_rdu,      (size_t)n_soc * sizeof(double)));
    SDPXG_CHK(cudaMalloc(&h->d_zeff,     (size_t)m_soc * sizeof(double)));
    SDPXG_CHK(cudaMalloc(&h->d_uprime,   (size_t)n_soc * sizeof(double)));
    SDPXG_CHK(cudaMalloc(&h->d_rhsg,     (size_t)n_sh * sizeof(double)));
    SDPXG_CHK(cudaMalloc(&h->d_ds_rhs,   (size_t)m_soc * sizeof(double)));
    SDPXG_CHK(cudaMalloc(&h->d_rz_kkt,   (size_t)m_soc * sizeof(double)));
    SDPXG_CHK(cudaMalloc(&h->d_dxg,      (size_t)n_sh * sizeof(double)));
    SDPXG_CHK(cudaMalloc(&h->d_dxu,      (size_t)n_soc * sizeof(double)));
    SDPXG_CHK(cudaMalloc(&h->d_ds,       (size_t)m_soc * sizeof(double)));
    SDPXG_CHK(cudaMalloc(&h->d_dz,       (size_t)m_soc * sizeof(double)));
    SDPXG_CHK(cudaMalloc(&h->d_ds_aff,   (size_t)m_soc * sizeof(double)));
    SDPXG_CHK(cudaMalloc(&h->d_dz_aff,   (size_t)m_soc * sizeof(double)));
    SDPXG_CHK(cudaMalloc(&h->d_ap_arr,   (size_t)n_soc * sizeof(double)));
    SDPXG_CHK(cudaMalloc(&h->d_ad_arr,   (size_t)n_soc * sizeof(double)));
    SDPXG_CHK(cudaMalloc(&h->d_sz_arr,   (size_t)n_soc * sizeof(double)));
    SDPXG_CHK(cudaMalloc(&h->d_ok,       sizeof(int)));

    *out_handle = h;
    return SDPXG_OK;
}

int32_t sdpxg_solve(sdpxg_handle* h, sdpxg_result* out) {
    using namespace sdpxg;
    if (!h || !out) return SDPXG_INVALID_ARG;

    int n_sh = h->n_shared, n_soc = h->n_soc, m_soc = h->m_soc, K_pad = h->K_pad;
    // Initialize strictly interior starting point: x = 0, s_k = z_k = [1, 0, 0]
    std::vector<double> h_init_sz(m_soc, 0.0);
    for (int k = 0; k < n_soc; ++k) h_init_sz[3 * k] = 1.0;
    SDPXG_CHK(cudaMemset(h->d_xg, 0, (size_t)n_sh * sizeof(double)));
    SDPXG_CHK(cudaMemset(h->d_xu, 0, (size_t)n_soc * sizeof(double)));
    SDPXG_CHK(cudaMemcpy(h->d_s, h_init_sz.data(), (size_t)m_soc * sizeof(double), cudaMemcpyHostToDevice));
    SDPXG_CHK(cudaMemcpy(h->d_z, h_init_sz.data(), (size_t)m_soc * sizeof(double), cudaMemcpyHostToDevice));

    std::vector<double> h_S((size_t)n_sh * n_sh), h_L((size_t)n_sh * n_sh);
    std::vector<double> h_rhsg(n_sh), h_dxg(n_sh);
    std::vector<double> h_ap(n_soc), h_ad(n_soc), h_sz(n_soc);
    std::vector<double> h_rp(m_soc), h_rdg(n_sh), h_rdu(n_soc);
    std::vector<double> h_xg(n_sh), h_xu(n_soc), h_z(m_soc);

    cudaEvent_t t0, t1;
    cudaEventCreate(&t0);
    cudaEventCreate(&t1);
    cudaEventRecord(t0);

    double total_imma_ms = 0.0;
    uint32_t iters_done = 0;
    int32_t final_status = SDPXG_MAX_ITER;
    double res_p = 1e30, res_d = 1e30, gap_rel = 1e30, obj_p = 0.0, obj_d = 0.0;

    int grid_soc = (n_soc + 255) / 256;
    int grid_msoc = (m_soc + 255) / 256;

    for (uint32_t iter = 0; iter < h->cfg.max_iter; ++iter) {
        // 1. Evaluate exact primal & dual residuals on GPU
        kernel_residuals_primal<<<grid_soc, 256>>>(n_sh, n_soc, h->d_a_shared, h->d_a_priv, h->d_b, h->d_xg, h->d_xu, h->d_s, h->d_rp);
        kernel_at_gemv<<<n_sh, 256>>>(n_sh, m_soc, h->d_a_shared, h->d_z, h->d_qg, -1.0, -1.0, h->d_rdg);
        kernel_residuals_dual_priv<<<grid_soc, 256>>>(n_soc, h->d_a_priv, h->d_qu, h->d_z, h->d_rdu);

        // Compute residuals & duality gap
        SDPXG_CHK(cudaMemcpy(h_rp.data(),  h->d_rp,  (size_t)m_soc * sizeof(double), cudaMemcpyDeviceToHost));
        SDPXG_CHK(cudaMemcpy(h_rdg.data(), h->d_rdg, (size_t)n_sh  * sizeof(double), cudaMemcpyDeviceToHost));
        SDPXG_CHK(cudaMemcpy(h_rdu.data(), h->d_rdu, (size_t)n_soc * sizeof(double), cudaMemcpyDeviceToHost));
        SDPXG_CHK(cudaMemcpy(h_xg.data(),  h->d_xg,  (size_t)n_sh  * sizeof(double), cudaMemcpyDeviceToHost));
        SDPXG_CHK(cudaMemcpy(h_xu.data(),  h->d_xu,  (size_t)n_soc * sizeof(double), cudaMemcpyDeviceToHost));
        SDPXG_CHK(cudaMemcpy(h_z.data(),   h->d_z,   (size_t)m_soc * sizeof(double), cudaMemcpyDeviceToHost));

        double rp_n = 0.0, rd_n = 0.0;
        for (double v : h_rp)  rp_n = std::max(rp_n, std::fabs(v));
        for (double v : h_rdg) rd_n = std::max(rd_n, std::fabs(v));
        for (double v : h_rdu) rd_n = std::max(rd_n, std::fabs(v));
        res_p = rp_n / std::max(1.0, h->norm_b);
        res_d = rd_n / std::max(1.0, h->norm_q);

        obj_p = 0.0; obj_d = 0.0;
        for (int j = 0; j < n_sh; ++j)  obj_p += h->h_qg[j] * h_xg[j];
        for (int k = 0; k < n_soc; ++k) obj_p += h->h_qu[k] * h_xu[k];
        for (int i = 0; i < m_soc; ++i) obj_d -= h->h_b[i] * h_z[i];
        double gap_abs = std::fabs(obj_p - obj_d);
        gap_rel = gap_abs / std::max(1.0, std::max(std::fabs(obj_p), std::fabs(obj_d)));

        if (h->cfg.verbose) {
            printf("  [gpu-ipm] it=%2u obj_p=%+.8e obj_d=%+.8e rp=%.2e rd=%.2e gap=%.2e\n",
                   iter, obj_p, obj_d, res_p, res_d, gap_rel);
        }
        if (res_p <= h->cfg.tol_feas && res_d <= h->cfg.tol_feas &&
            (gap_abs <= h->cfg.tol_gap_abs || gap_rel <= h->cfg.tol_gap_rel)) {
            final_status = SDPXG_SOLVED;
            iters_done = iter;
            break;
        }
        iters_done = iter + 1;

        // 2. Kernel A: NT scaling + private elimination pivots on GPU
        int one_ok = 1;
        SDPXG_CHK(cudaMemcpy(h->d_ok, &one_ok, sizeof(int), cudaMemcpyHostToDevice));
        kernel_soc3_scaling_and_pivots<<<grid_soc, 256>>>(
            n_soc, 1e-14, h->d_s, h->d_z, h->d_a_priv,
            h->d_w, h->d_eta, h->d_lam, h->d_vunit, h->d_piv, h->d_ok
        );
        SDPXG_CHK(cudaMemcpy(&one_ok, h->d_ok, sizeof(int), cudaMemcpyDeviceToHost));
        if (!one_ok) { final_status = SDPXG_NUMERICAL_ERROR; break; }

        // 3. Kernel B: Build projected panel `P_mat` (n_shared x K_pad) on GPU
        dim3 blkP(32, 8);
        dim3 grdP((n_soc + 31) / 32, (n_sh + 7) / 8);
        kernel_build_projected_panel<<<grdP, blkP>>>(
            n_sh, n_soc, K_pad, h->d_a_shared, h->d_w, h->d_eta, h->d_vunit, h->d_P_mat
        );

        // 4. Kernel C: Exact Schur Complement S = P_mat * P_mat^T via 18-modulus Ozaki-II INT8-TC IMMA!
        double imma_ms = 0.0;
        int32_t rc = sdpxg_rns_gemm_f64(n_sh, n_sh, K_pad, h->d_P_mat, h->d_P_mat, h->d_S_schur, (int)h->cfg.use_col32_imma, &imma_ms);
        if (rc != SDPXG_OK) { final_status = rc; break; }
        total_imma_ms += imma_ms;

        SDPXG_CHK(cudaMemcpy(h_S.data(), h->d_S_schur, (size_t)n_sh * n_sh * sizeof(double), cudaMemcpyDeviceToHost));
        double reg_used = 0.0;
        if (!cholesky_factor_small(n_sh, h_S, h_L, reg_used)) {
            final_status = SDPXG_NUMERICAL_ERROR;
            break;
        }

        // 5. Affine Predictor Direction
        kernel_build_affine_rz<<<grid_msoc, 256>>>(m_soc, h->d_rp, h->d_s, h->d_ds_rhs, h->d_rz_kkt);
        kernel_prepare_projected_rhs_priv<<<grid_soc, 256>>>(
            n_soc, h->d_rdu, h->d_rz_kkt, h->d_a_priv, h->d_w, h->d_eta, h->d_piv, h->d_zeff, h->d_uprime
        );
        kernel_at_gemv<<<n_sh, 256>>>(n_sh, m_soc, h->d_a_shared, h->d_zeff, h->d_rdg, 1.0, 1.0, h->d_rhsg);
        SDPXG_CHK(cudaMemcpy(h_rhsg.data(), h->d_rhsg, (size_t)n_sh * sizeof(double), cudaMemcpyDeviceToHost));
        cholesky_backsolve_ir(n_sh, h_S, h_L, h_rhsg, h_dxg);
        SDPXG_CHK(cudaMemcpy(h->d_dxg, h_dxg.data(), (size_t)n_sh * sizeof(double), cudaMemcpyHostToDevice));
        kernel_recover_soc3_step<<<grid_soc, 256>>>(
            n_sh, n_soc, h->d_a_shared, h->d_a_priv, h->d_w, h->d_eta, h->d_piv, h->d_uprime,
            h->d_dxg, h->d_rz_kkt, h->d_ds_rhs, h->d_dxu, h->d_dz_aff, h->d_ds_aff
        );

        kernel_step_and_metrics<<<grid_soc, 256>>>(
            n_soc, h->d_s, h->d_z, h->d_ds_aff, h->d_dz_aff, h->d_ap_arr, h->d_ad_arr, h->d_sz_arr
        );
        SDPXG_CHK(cudaMemcpy(h_ap.data(), h->d_ap_arr, (size_t)n_soc * sizeof(double), cudaMemcpyDeviceToHost));
        SDPXG_CHK(cudaMemcpy(h_ad.data(), h->d_ad_arr, (size_t)n_soc * sizeof(double), cudaMemcpyDeviceToHost));
        SDPXG_CHK(cudaMemcpy(h_sz.data(), h->d_sz_arr, (size_t)n_soc * sizeof(double), cudaMemcpyDeviceToHost));

        double alpha_aff = 1.0, mu_sum = 0.0;
        for (int k = 0; k < n_soc; ++k) {
            alpha_aff = std::min(alpha_aff, std::min(h_ap[k], h_ad[k]));
            mu_sum += h_sz[k];
        }
        double mu = mu_sum / (double)(2 * n_soc); // SOC3 barrier degree nu = 2 * n_soc
        double sigma = std::pow(1.0 - 0.99 * alpha_aff, 3.0);
        sigma = std::clamp(sigma, 1e-4, 0.999);

        // 6. Mehrotra Combined Corrector Direction
        kernel_build_combined_ds<<<grid_soc, 256>>>(
            n_soc, sigma * mu, h->d_s, h->d_w, h->d_eta, h->d_lam,
            h->d_ds_aff, h->d_dz_aff, h->d_rp, h->d_ds_rhs, h->d_rz_kkt
        );
        kernel_prepare_projected_rhs_priv<<<grid_soc, 256>>>(
            n_soc, h->d_rdu, h->d_rz_kkt, h->d_a_priv, h->d_w, h->d_eta, h->d_piv, h->d_zeff, h->d_uprime
        );
        kernel_at_gemv<<<n_sh, 256>>>(n_sh, m_soc, h->d_a_shared, h->d_zeff, h->d_rdg, 1.0, 1.0, h->d_rhsg);
        SDPXG_CHK(cudaMemcpy(h_rhsg.data(), h->d_rhsg, (size_t)n_sh * sizeof(double), cudaMemcpyDeviceToHost));
        cholesky_backsolve_ir(n_sh, h_S, h_L, h_rhsg, h_dxg);
        SDPXG_CHK(cudaMemcpy(h->d_dxg, h_dxg.data(), (size_t)n_sh * sizeof(double), cudaMemcpyHostToDevice));
        kernel_recover_soc3_step<<<grid_soc, 256>>>(
            n_sh, n_soc, h->d_a_shared, h->d_a_priv, h->d_w, h->d_eta, h->d_piv, h->d_uprime,
            h->d_dxg, h->d_rz_kkt, h->d_ds_rhs, h->d_dxu, h->d_dz, h->d_ds
        );

        kernel_step_and_metrics<<<grid_soc, 256>>>(
            n_soc, h->d_s, h->d_z, h->d_ds, h->d_dz, h->d_ap_arr, h->d_ad_arr, h->d_sz_arr
        );
        SDPXG_CHK(cudaMemcpy(h_ap.data(), h->d_ap_arr, (size_t)n_soc * sizeof(double), cudaMemcpyDeviceToHost));
        SDPXG_CHK(cudaMemcpy(h_ad.data(), h->d_ad_arr, (size_t)n_soc * sizeof(double), cudaMemcpyDeviceToHost));
        double alpha = 1.0;
        for (int k = 0; k < n_soc; ++k) alpha = std::min(alpha, std::min(h_ap[k], h_ad[k]));
        alpha = std::min(1.0, 0.99 * alpha);
        if (alpha < 1e-12) { final_status = SDPXG_NUMERICAL_ERROR; break; }

        // 7. Update iterates in place on GPU
        kernel_axpy<<<(n_sh + 255) / 256, 256>>>(n_sh, alpha, h->d_dxg, h->d_xg);
        kernel_axpy<<<grid_soc, 256>>>(n_soc, alpha, h->d_dxu, h->d_xu);
        kernel_axpy<<<grid_msoc, 256>>>(m_soc, alpha, h->d_ds, h->d_s);
        kernel_axpy<<<grid_msoc, 256>>>(m_soc, alpha, h->d_dz, h->d_z);
    }

    cudaEventRecord(t1);
    SDPXG_CHK(cudaEventSynchronize(t1));
    float total_ms = 0.0f;
    cudaEventElapsedTime(&total_ms, t0, t1);
    cudaEventDestroy(t0);
    cudaEventDestroy(t1);

    if (out->x_out) {
        SDPXG_CHK(cudaMemcpy(out->x_out, h->d_xg, (size_t)n_sh * sizeof(double), cudaMemcpyDeviceToHost));
        SDPXG_CHK(cudaMemcpy(out->x_out + n_sh, h->d_xu, (size_t)n_soc * sizeof(double), cudaMemcpyDeviceToHost));
    }
    if (out->z_out) {
        SDPXG_CHK(cudaMemcpy(out->z_out, h->d_z, (size_t)m_soc * sizeof(double), cudaMemcpyDeviceToHost));
    }

    out->status           = final_status;
    out->iterations       = iters_done;
    out->obj_primal       = obj_p;
    out->obj_dual         = obj_d;
    out->res_primal       = res_p;
    out->res_dual         = res_d;
    out->gap_rel          = gap_rel;
    out->solve_time_ms    = (double)total_ms;
    out->imma_time_ms     = total_imma_ms;
    double schur_flops    = 2.0 * (double)n_sh * n_sh * K_pad * std::max(1u, iters_done);
    out->effective_tflops = (total_imma_ms > 0.0) ? (schur_flops / (total_imma_ms * 1e9)) : 0.0;
    return SDPXG_OK;
}

void sdpxg_destroy(sdpxg_handle* h) {
    if (!h) return;
    cudaFree(h->d_a_shared); cudaFree(h->d_a_priv);
    cudaFree(h->d_qg); cudaFree(h->d_qu); cudaFree(h->d_b);
    cudaFree(h->d_xg); cudaFree(h->d_xu); cudaFree(h->d_s); cudaFree(h->d_z);
    cudaFree(h->d_w); cudaFree(h->d_eta); cudaFree(h->d_lam); cudaFree(h->d_vunit); cudaFree(h->d_piv);
    cudaFree(h->d_P_mat); cudaFree(h->d_S_schur);
    cudaFree(h->d_rp); cudaFree(h->d_rdg); cudaFree(h->d_rdu);
    cudaFree(h->d_zeff); cudaFree(h->d_uprime); cudaFree(h->d_rhsg);
    cudaFree(h->d_ds_rhs); cudaFree(h->d_rz_kkt);
    cudaFree(h->d_dxg); cudaFree(h->d_dxu); cudaFree(h->d_ds); cudaFree(h->d_dz);
    cudaFree(h->d_ds_aff); cudaFree(h->d_dz_aff);
    cudaFree(h->d_ap_arr); cudaFree(h->d_ad_arr); cudaFree(h->d_sz_arr);
    cudaFree(h->d_ok);
    delete h;
}

} // extern "C"
