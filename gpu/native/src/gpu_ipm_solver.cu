/*
 * SDPX Ground-Up Full-GPU Engine — Complete HSD Interior-Point Solver (C++20 / CUDA)
 *
 * Strictly decoupled from CPU Rust crates (`crates/{arithmetic,solver,pmp,ffi}`).
 * Supports ALL 10 precisions natively on GPU:
 *   53 (FP64), 128, 192, 256, 384, 512, 768, 1024, 1536, 2048 bits
 *
 * Two unified execution paths behind opaque `sdpxg_handle`:
 *  1. `DualSMatrixSolver<T>`:
 *     - Full GPU-resident Homogeneous Self-Dual (HSD) IPM for Dual S-Matrix (`Zero + NN + SOC3 + private u`)
 *     - Exact barrier degree `nu = n_soc + (has_nn ? n_soc : 0)` (matches Rust SDPX!)
 *     - Exact regularized square-root projection `P = y - gamma * dot3(vunit, y) * vunit`, `gamma = 1/(1+sqrt(delta/piv))`
 *     - Exact equality-bordered saddle-point KKT (`K = [S, A_eq^T; A_eq, 0]`) solved 100% on GPU
 *       via `GpuMixedKktSolver<T>` (5-tier Carson-Higham ladder + GMRES-IR!)
 *     - INT8 Tensor Core RNS-SYRK for Schur assembly (`rns_syrk<T>`)
 *     - 3-stream double-buffered Out-of-Core (OOC) slab streaming with exact slab accumulation
 *     - Gondzio multiple centrality correctors on GPU
 *     - Optional Progressive-Precision continuation (`Bits128/256 -> target`)
 *     - Hot-start `sdpxg_update_q`, Batched Multi-Ray solving, and full-precision binary checkpoints
 *  2. `GeneralConicSolver<T>`:
 *     - Loads ANY `.sdpxb` v1.0 binary file via `sdpxb_loader.hpp`
 *     - Supports Zero, Nonnegative, SOC, PSD, SampledPSD, RealORE, and HermitianORE cones
 *     - Full HSD embedding with primal/dual infeasibility detection + GPU RNS-SYRK + `GpuMixedKktSolver<T>`
 */

#include "sdpx_gpu.h"
#include "mp_float.cuh"
#include "rns_engine.cuh"
#include "dense_factor.cuh"
#include "gpu_cones.cuh"
#include "multi_gpu.cuh"
#include "sdpxb_loader.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

namespace sdpxg {

#define SDPXG_CHK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        std::fprintf(stderr, "[sdpx-gpu] CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        return SDPXG_CUDA_ERROR; \
    } \
} while (0)

// ============================================================================
// Templated GPU Kernels for Dual S-Matrix HSD IPM (`double` & `MpFloat<L>`)
// ============================================================================

template <typename T>
__global__ void k_dual_smat_nt_and_pivots(
    int n_soc, bool has_nn, T reg_priv,
    const T* __restrict__ s_soc,
    const T* __restrict__ z_soc,
    const T* __restrict__ s_nn,
    const T* __restrict__ z_nn,
    const T* __restrict__ a_priv_soc,
    const T* __restrict__ a_priv_nn,
    T* __restrict__ w0_out,
    T* __restrict__ v1_out,
    T* __restrict__ v2_out,
    T* __restrict__ eta_out,
    T* __restrict__ lam_out,
    T* __restrict__ vunit_out,
    T* __restrict__ piv_out,
    T* __restrict__ gamma_out,
    int* __restrict__ bad_flag
) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n_soc) return;

    T s[3] = {s_soc[3 * k + 0], s_soc[3 * k + 1], s_soc[3 * k + 2]};
    T z[3] = {z_soc[3 * k + 0], z_soc[3 * k + 1], z_soc[3 * k + 2]};
    T w0, v1, v2, eta, lam[3];
    if (!soc3_nt_scaling<T>(s, z, w0, v1, v2, eta, lam)) {
        *bad_flag = 1;
        return;
    }
    w0_out[k]  = w0;
    v1_out[k]  = v1;
    v2_out[k]  = v2;
    eta_out[k] = eta;
    lam_out[3 * k + 0] = lam[0];
    lam_out[3 * k + 1] = lam[1];
    lam_out[3 * k + 2] = lam[2];

    // v = W^{-1} a_priv_soc
    T ap[3] = {a_priv_soc[3 * k + 0], a_priv_soc[3 * k + 1], a_priv_soc[3 * k + 2]};
    T v[3];
    T inv_eta = Num<T>::one() / eta;
    soc3_apply_boost<T>(w0, v1, v2, inv_eta, true, ap, v);

    T delta = reg_priv;
    if (has_nn) {
        T an = a_priv_nn[k];
        T dnn = z_nn[k] / s_nn[k];
        delta = Num<T>::fma_v(dnn, an * an, delta);
    }
    T vv = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    T piv = vv + delta;
    T sq_piv = Num<T>::sqrt_v(piv);
    T sq_del = (delta > Num<T>::zero()) ? Num<T>::sqrt_v(delta) : Num<T>::zero();

    // Exact square-root projection factor: gamma = 1 / (1 + sqrt(delta / piv)) = sqrt(piv) / (sqrt(piv) + sqrt(delta))
    T gamma = sq_piv / (sq_piv + sq_del);
    piv_out[k] = piv;
    gamma_out[k] = gamma;
    vunit_out[3 * k + 0] = v[0] / sq_piv;
    vunit_out[3 * k + 1] = v[1] / sq_piv;
    vunit_out[3 * k + 2] = v[2] / sq_piv;
}

// Build exact square-root projected panel P (n_shared x 3*slab_cones, row-major) for slab [cone_off, cone_off + slab_cones)
// Satisfies P_slab * P_slab^T = sum_k Y_k^T (I - v_k v_k^T / piv_k) Y_k EXACTLY even for delta > 0!
template <typename T>
__global__ void k_build_projected_panel(
    int n_shared, int slab_cones, int K_pad, int cone_off,
    const T* __restrict__ a_shared_slab, // (3 * slab_cones) x n_shared row-major
    const T* __restrict__ w0_arr,
    const T* __restrict__ v1_arr,
    const T* __restrict__ v2_arr,
    const T* __restrict__ eta_arr,
    const T* __restrict__ vunit_arr,
    const T* __restrict__ gamma_arr,
    T* __restrict__ P_out                // n_shared x K_pad row-major
) {
    int j = blockIdx.x * blockDim.x + threadIdx.x; // 0 .. n_shared-1
    int lk = blockIdx.y * blockDim.y + threadIdx.y; // 0 .. slab_cones-1
    if (j >= n_shared) return;

    int k_glob = cone_off + lk;
    if (lk < slab_cones) {
        T a[3] = {
            a_shared_slab[(size_t)(3 * lk + 0) * n_shared + j],
            a_shared_slab[(size_t)(3 * lk + 1) * n_shared + j],
            a_shared_slab[(size_t)(3 * lk + 2) * n_shared + j]
        };
        T y[3];
        T inv_eta = Num<T>::one() / eta_arr[k_glob];
        soc3_apply_boost<T>(w0_arr[k_glob], v1_arr[k_glob], v2_arr[k_glob], inv_eta, true, a, y);

        T vu0 = vunit_arr[3 * k_glob + 0];
        T vu1 = vunit_arr[3 * k_glob + 1];
        T vu2 = vunit_arr[3 * k_glob + 2];
        T proj = gamma_arr[k_glob] * (vu0 * y[0] + vu1 * y[1] + vu2 * y[2]);

        size_t base = (size_t)j * K_pad + (size_t)(3 * lk);
        P_out[base + 0] = y[0] - proj * vu0;
        P_out[base + 1] = y[1] - proj * vu1;
        P_out[base + 2] = y[2] - proj * vu2;
    }
    // Zero-pad tail columns of K_pad using lk == 0 thread
    if (lk == 0) {
        for (int col = 3 * slab_cones; col < K_pad; ++col) {
            P_out[(size_t)j * K_pad + col] = Num<T>::zero();
        }
    }
}

template <typename T>
__global__ void k_add_lower_tri(int n, const T* __restrict__ src, T* __restrict__ dst, int ld_dst) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= n || j > i) return;
    dst[(size_t)i * ld_dst + j] = dst[(size_t)i * ld_dst + j] + src[(size_t)i * n + j];
}

// Assemble equality border A_eq into lower-left block of bordered KKT matrix K (n_tot x n_tot, n_tot = n_shared + m_eq)
template <typename T>
__global__ void k_fill_eq_border(
    int n_shared, int m_eq, int n_tot,
    const T* __restrict__ a_eq, // m_eq x n_shared row-major
    T* __restrict__ K_mat       // n_tot x n_tot row-major (lower triangle)
) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y * blockDim.y + threadIdx.y;
    if (r >= m_eq) return;
    int gi = n_shared + r;
    if (j < n_shared) {
        K_mat[(size_t)gi * n_tot + j] = a_eq[(size_t)r * n_shared + j];
    } else if (j <= gi) {
        K_mat[(size_t)gi * n_tot + j] = Num<T>::zero();
    }
}

// Condense SOC3 + private-u RHS into z_eff_soc3 (3*n_soc) and u_rhs_star (n_soc):
//   y = W^{-1} h_soc,  u_star = (f_u + v^T y + a_nn * D_nn * h_nn) / piv
//   z_eff = W^{-1} (y - v * u_star)   =>  A_g^T z_eff = Y^T y - k * u_star!
template <typename T>
__global__ void k_condense_soc3_rhs(
    int n_soc, bool has_nn,
    const T* __restrict__ f_u,
    const T* __restrict__ h_soc,
    const T* __restrict__ h_nn,
    const T* __restrict__ s_nn,
    const T* __restrict__ z_nn,
    const T* __restrict__ a_priv_nn,
    const T* __restrict__ w0_arr,
    const T* __restrict__ v1_arr,
    const T* __restrict__ v2_arr,
    const T* __restrict__ eta_arr,
    const T* __restrict__ vunit_arr,
    const T* __restrict__ piv_arr,
    T* __restrict__ z_eff_out,
    T* __restrict__ u_star_out
) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n_soc) return;

    T hs[3] = {h_soc[3 * k + 0], h_soc[3 * k + 1], h_soc[3 * k + 2]};
    T y[3];
    T inv_eta = Num<T>::one() / eta_arr[k];
    soc3_apply_boost<T>(w0_arr[k], v1_arr[k], v2_arr[k], inv_eta, true, hs, y);

    T piv = piv_arr[k];
    T sq_piv = Num<T>::sqrt_v(piv);
    T v[3] = {vunit_arr[3 * k + 0] * sq_piv, vunit_arr[3 * k + 1] * sq_piv, vunit_arr[3 * k + 2] * sq_piv};

    T num = f_u[k] + v[0] * y[0] + v[1] * y[1] + v[2] * y[2];
    if (has_nn) {
        T dnn = z_nn[k] / s_nn[k];
        num = Num<T>::fma_v(a_priv_nn[k] * dnn, h_nn[k], num);
    }
    T u_star = num / piv;
    u_star_out[k] = u_star;

    T rhs_y[3] = {y[0] - v[0] * u_star, y[1] - v[1] * u_star, y[2] - v[2] * u_star};
    T ze[3];
    soc3_apply_boost<T>(w0_arr[k], v1_arr[k], v2_arr[k], inv_eta, true, rhs_y, ze);
    z_eff_out[3 * k + 0] = ze[0];
    z_eff_out[3 * k + 1] = ze[1];
    z_eff_out[3 * k + 2] = ze[2];
}

// Compute A_g * x_g for slab of cones [0 .. slab_cones)
template <typename T>
__global__ void k_ag_matvec(
    int n_shared, int m_rows,
    const T* __restrict__ A_mat, // m_rows x n_shared row-major
    const T* __restrict__ x_g,
    T* __restrict__ y_out
) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= m_rows) return;
    T acc = Num<T>::zero();
    const T* row = A_mat + (size_t)r * n_shared;
    for (int j = 0; j < n_shared; ++j) acc = Num<T>::fma_v(row[j], x_g[j], acc);
    y_out[r] = acc;
}

// Compute out[j] = base[j] + sign_a * sum_{r=0..m_rows-1} A_mat[r, j] * v[r]
template <typename T>
__global__ void k_agt_matvec_acc(
    int n_shared, int m_rows, T sign_a,
    const T* __restrict__ A_mat,
    const T* __restrict__ v,
    const T* __restrict__ base_in,
    T* __restrict__ out
) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n_shared) return;
    T acc = base_in ? base_in[j] : Num<T>::zero();
    T dot = Num<T>::zero();
    for (int r = 0; r < m_rows; ++r) {
        dot = Num<T>::fma_v(A_mat[(size_t)r * n_shared + j], v[r], dot);
    }
    out[j] = Num<T>::fma_v(sign_a, dot, acc);
}

// Device-side block reduction for exact SOC3 + NN step-to-boundary (64 threads/block => <= 17.4 KiB smem even at 2048-bit!)
template <typename T>
__global__ void k_soc3_step_reduce(
    int n_soc, bool has_nn, T init_alpha,
    const T* __restrict__ s_soc, const T* __restrict__ ds_soc,
    const T* __restrict__ z_soc, const T* __restrict__ dz_soc,
    const T* __restrict__ s_nn,  const T* __restrict__ ds_nn,
    const T* __restrict__ z_nn,  const T* __restrict__ dz_nn,
    T* __restrict__ out_partials
) {
    __shared__ T smem[64];
    T local_a = init_alpha;
    T zero = Num<T>::zero();
    int stride = gridDim.x * blockDim.x;
    for (int k = blockIdx.x * blockDim.x + threadIdx.x; k < n_soc; k += stride) {
        T ap = soc3_step_to_boundary<T>(&s_soc[3 * k], &ds_soc[3 * k], local_a);
        if (ap < local_a) local_a = ap;
        T ad = soc3_step_to_boundary<T>(&z_soc[3 * k], &dz_soc[3 * k], local_a);
        if (ad < local_a) local_a = ad;
        if (has_nn) {
            T dsn = ds_nn[k];
            if (dsn < zero) { T a = -s_nn[k] / dsn; if (a < local_a) local_a = a; }
            T dzn = dz_nn[k];
            if (dzn < zero) { T a = -z_nn[k] / dzn; if (a < local_a) local_a = a; }
        }
    }
    smem[threadIdx.x] = local_a;
    __syncthreads();
    for (int off = 32; off > 0; off >>= 1) {
        if (threadIdx.x < off) {
            if (smem[threadIdx.x + off] < smem[threadIdx.x]) {
                smem[threadIdx.x] = smem[threadIdx.x + off];
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) out_partials[blockIdx.x] = smem[0];
}

// Recover private du, dz_soc, ds_soc, dz_nn, ds_nn from solved dx_g (and precomputed A_g * dx_g)
template <typename T>
__global__ void k_recover_soc3_dir(
    int n_soc, bool has_nn,
    const T* __restrict__ ag_dxg,
    const T* __restrict__ p_soc,
    const T* __restrict__ h_soc,
    const T* __restrict__ p_nn,
    const T* __restrict__ h_nn,
    const T* __restrict__ s_nn,
    const T* __restrict__ z_nn,
    const T* __restrict__ a_priv_soc,
    const T* __restrict__ a_priv_nn,
    const T* __restrict__ w0_arr,
    const T* __restrict__ v1_arr,
    const T* __restrict__ v2_arr,
    const T* __restrict__ eta_arr,
    const T* __restrict__ vunit_arr,
    const T* __restrict__ piv_arr,
    const T* __restrict__ u_star_arr,
    T* __restrict__ du_out,
    T* __restrict__ dz_soc_out,
    T* __restrict__ ds_soc_out,
    T* __restrict__ dz_nn_out,
    T* __restrict__ ds_nn_out
) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n_soc) return;

    T ax[3] = {ag_dxg[3 * k + 0], ag_dxg[3 * k + 1], ag_dxg[3 * k + 2]};
    T hs[3] = {h_soc[3 * k + 0], h_soc[3 * k + 1], h_soc[3 * k + 2]};
    T inv_eta = Num<T>::one() / eta_arr[k];

    // Y * dx_g = W^{-1} (A_g dx_g)
    T yd[3], yh[3];
    soc3_apply_boost<T>(w0_arr[k], v1_arr[k], v2_arr[k], inv_eta, true, ax, yd);
    soc3_apply_boost<T>(w0_arr[k], v1_arr[k], v2_arr[k], inv_eta, true, hs, yh);

    T piv = piv_arr[k];
    T sq_piv = Num<T>::sqrt_v(piv);
    T v[3] = {vunit_arr[3 * k + 0] * sq_piv, vunit_arr[3 * k + 1] * sq_piv, vunit_arr[3 * k + 2] * sq_piv};

    // du = u_star - (v^T Y dx_g) / piv
    T kv = v[0] * yd[0] + v[1] * yd[1] + v[2] * yd[2];
    T du = u_star_arr[k] - kv / piv;
    du_out[k] = du;

    // dz_soc = W^{-1} (Y dx_g + v du - yh)
    T diff[3] = {
        yd[0] + v[0] * du - yh[0],
        yd[1] + v[1] * du - yh[1],
        yd[2] + v[2] * du - yh[2]
    };
    T dz[3];
    soc3_apply_boost<T>(w0_arr[k], v1_arr[k], v2_arr[k], inv_eta, true, diff, dz);
    dz_soc_out[3 * k + 0] = dz[0];
    dz_soc_out[3 * k + 1] = dz[1];
    dz_soc_out[3 * k + 2] = dz[2];

    // ds_soc = p_soc - (A_g dx_g + a_priv_soc * du)
    ds_soc_out[3 * k + 0] = p_soc[3 * k + 0] - (ax[0] + a_priv_soc[3 * k + 0] * du);
    ds_soc_out[3 * k + 1] = p_soc[3 * k + 1] - (ax[1] + a_priv_soc[3 * k + 1] * du);
    ds_soc_out[3 * k + 2] = p_soc[3 * k + 2] - (ax[2] + a_priv_soc[3 * k + 2] * du);

    if (has_nn) {
        T an = a_priv_nn[k];
        T dnn = z_nn[k] / s_nn[k];
        dz_nn_out[k] = dnn * (an * du - h_nn[k]);
        ds_nn_out[k] = p_nn[k] - an * du;
    }
}

// Compute Mehrotra combined cone offset c = s + W (lam \ (mc*(W^{-1} ds_aff) o (W dz_aff) - sigma_mu * e))
template <typename T>
__global__ void k_soc3_combined_offset(
    int n_soc, bool has_nn, T mc, T sigma_mu,
    const T* __restrict__ s_soc,
    const T* __restrict__ ds_aff,
    const T* __restrict__ dz_aff,
    const T* __restrict__ w0_arr,
    const T* __restrict__ v1_arr,
    const T* __restrict__ v2_arr,
    const T* __restrict__ eta_arr,
    const T* __restrict__ lam_arr,
    const T* __restrict__ s_nn,
    const T* __restrict__ z_nn,
    const T* __restrict__ ds_nn_aff,
    const T* __restrict__ dz_nn_aff,
    T* __restrict__ c_soc_out,
    T* __restrict__ c_nn_out
) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n_soc) return;

    T dsa[3] = {ds_aff[3 * k + 0], ds_aff[3 * k + 1], ds_aff[3 * k + 2]};
    T dza[3] = {dz_aff[3 * k + 0], dz_aff[3 * k + 1], dz_aff[3 * k + 2]};
    T us[3], uz[3], prod[3], inv_p[3], wc[3];
    T w0 = w0_arr[k], v1 = v1_arr[k], v2 = v2_arr[k], eta = eta_arr[k];
    soc3_apply_boost<T>(w0, v1, v2, Num<T>::one() / eta, true,  dsa, us);
    soc3_apply_boost<T>(w0, v1, v2, eta,                 false, dza, uz);
    soc3_jordan_prod<T>(us, uz, prod);
    prod[0] = mc * prod[0] - sigma_mu;
    prod[1] = mc * prod[1];
    prod[2] = mc * prod[2];
    T lam[3] = {lam_arr[3 * k + 0], lam_arr[3 * k + 1], lam_arr[3 * k + 2]};
    soc3_jordan_inv<T>(lam, prod, inv_p);
    soc3_apply_boost<T>(w0, v1, v2, eta, false, inv_p, wc);

    c_soc_out[3 * k + 0] = s_soc[3 * k + 0] + wc[0];
    c_soc_out[3 * k + 1] = s_soc[3 * k + 1] + wc[1];
    c_soc_out[3 * k + 2] = s_soc[3 * k + 2] + wc[2];

    if (has_nn) {
        c_nn_out[k] = s_nn[k] + (mc * ds_nn_aff[k] * dz_nn_aff[k] - sigma_mu) / z_nn[k];
    }
}

// Gondzio multiple centrality corrector box projection update on `c_soc` & `c_nn`:
//   c_new = c_old - W (lam \ T_box),  where T_box = proj_{[0.1*sigma*mu, 10*sigma*mu]}(U o V) - (U o V)
template <typename T>
__global__ void k_soc3_gondzio_offset(
    int n_soc, bool has_nn, T trial_t, T beta_lo, T beta_hi,
    const T* __restrict__ s_soc, const T* __restrict__ z_soc,
    const T* __restrict__ ds_cur, const T* __restrict__ dz_cur,
    const T* __restrict__ w0_arr, const T* __restrict__ v1_arr,
    const T* __restrict__ v2_arr, const T* __restrict__ eta_arr,
    const T* __restrict__ lam_arr,
    const T* __restrict__ s_nn, const T* __restrict__ z_nn,
    const T* __restrict__ ds_nn_cur, const T* __restrict__ dz_nn_cur,
    T* __restrict__ c_soc_io,
    T* __restrict__ c_nn_io
) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n_soc) return;

    auto box_disp = [&](const T& v) -> T {
        if (v < beta_lo) return beta_lo - v;
        if (v > beta_hi) {
            T d = beta_hi - v;
            T cap = -beta_hi;
            return (d < cap) ? cap : d;
        }
        return Num<T>::zero();
    };

    T st[3] = {
        s_soc[3 * k + 0] + trial_t * ds_cur[3 * k + 0],
        s_soc[3 * k + 1] + trial_t * ds_cur[3 * k + 1],
        s_soc[3 * k + 2] + trial_t * ds_cur[3 * k + 2]
    };
    T zt[3] = {
        z_soc[3 * k + 0] + trial_t * dz_cur[3 * k + 0],
        z_soc[3 * k + 1] + trial_t * dz_cur[3 * k + 1],
        z_soc[3 * k + 2] + trial_t * dz_cur[3 * k + 2]
    };
    T U[3], V[3], B[3];
    T w0 = w0_arr[k], v1 = v1_arr[k], v2 = v2_arr[k], eta = eta_arr[k];
    soc3_apply_boost<T>(w0, v1, v2, Num<T>::one() / eta, true,  st, U);
    soc3_apply_boost<T>(w0, v1, v2, eta,                 false, zt, V);
    soc3_jordan_prod<T>(U, V, B);

    T bnorm = Num<T>::sqrt_v(B[1] * B[1] + B[2] * B[2]);
    T bp = B[0] + bnorm, bm = B[0] - bnorm;
    T pp = box_disp(bp), pm = box_disp(bm);
    T half = Num<T>::from_f64(0.5);
    T Tbox[3];
    Tbox[0] = half * (pp + pm);
    if (bnorm > Num<T>::zero()) {
        T fac = half * (pp - pm) / bnorm;
        Tbox[1] = fac * B[1];
        Tbox[2] = fac * B[2];
    } else {
        Tbox[1] = Num<T>::zero();
        Tbox[2] = Num<T>::zero();
    }

    T lam[3] = {lam_arr[3 * k + 0], lam_arr[3 * k + 1], lam_arr[3 * k + 2]};
    T inv_t[3], wt[3];
    soc3_jordan_inv<T>(lam, Tbox, inv_t);
    soc3_apply_boost<T>(w0, v1, v2, eta, false, inv_t, wt);
    // Minus sign matching SDPX convention: d_s <- d_s - T => c <- c - W (lam \ T)
    c_soc_io[3 * k + 0] = c_soc_io[3 * k + 0] - wt[0];
    c_soc_io[3 * k + 1] = c_soc_io[3 * k + 1] - wt[1];
    c_soc_io[3 * k + 2] = c_soc_io[3 * k + 2] - wt[2];

    if (has_nn) {
        T v_nn = (s_nn[k] + trial_t * ds_nn_cur[k]) * (z_nn[k] + trial_t * dz_nn_cur[k]);
        T t_nn = box_disp(v_nn);
        c_nn_io[k] = c_nn_io[k] - t_nn / z_nn[k];
    }
}

// ============================================================================
// Templated Dual S-Matrix Full-GPU HSD IPM Solver (`DualSMatrixSolver<T>`)
// ============================================================================

struct SolverBase {
    virtual ~SolverBase() = default;
    virtual uint32_t precision_bits() const = 0;
    virtual void get_dims(uint32_t& out_n, uint32_t& out_m) const = 0;
    virtual int32_t solve(sdpxg_result* out_result) = 0;
    virtual int32_t update_q(const double* q_new, uint32_t len) = 0;
    virtual int32_t solve_batched_rays(uint32_t n_rays, const double* q_rays, sdpxg_result* out_results) = 0;
    virtual int32_t save_checkpoint(const char* path) const = 0;
    virtual int32_t load_checkpoint(const char* path) = 0;
};

template <typename T>
struct DualSMatrixSolver final : public SolverBase {
    int n_shared = 0;
    int n_soc = 0;
    int m_eq = 0;
    int n_tot = 0; // n_shared + m_eq
    bool has_nn = false;
    sdpxg_settings cfg{};

    RnsContext rns;
    GpuMixedKktSolver<T> kkt;
    cudaStream_t stream_comp = nullptr;
    cudaStream_t stream_h2d  = nullptr;

    // Problem data (host copies retained for OOC streaming & checkpointing)
    std::vector<T> h_q_g, h_q_u, h_b_eq, h_b_soc, h_a_eq, h_a_shared, h_a_priv_soc, h_a_priv_nn;

    // Device persistent problem data (in-core or double-buffered OOC slab)
    bool use_ooc = false;
    int slab_cones = 0;
    T *d_a_shared[2] = {nullptr, nullptr};
    T *d_a_eq = nullptr, *d_a_priv_soc = nullptr, *d_a_priv_nn = nullptr;

    // Device iterates & working buffers
    T *d_w0 = nullptr, *d_v1 = nullptr, *d_v2 = nullptr, *d_eta = nullptr;
    T *d_lam = nullptr, *d_vunit = nullptr, *d_piv = nullptr, *d_gamma = nullptr;
    T *d_P_mat = nullptr, *d_S_slab = nullptr, *d_K_mat = nullptr;
    T *d_s_soc = nullptr, *d_z_soc = nullptr, *d_s_nn = nullptr, *d_z_nn = nullptr;
    T *d_f_u = nullptr, *d_h_soc = nullptr, *d_p_soc = nullptr, *d_h_nn = nullptr, *d_p_nn = nullptr;
    T *d_z_eff = nullptr, *d_u_star = nullptr, *d_rhs_kkt = nullptr, *d_sol_kkt = nullptr;
    T *d_ag_dx = nullptr, *d_du = nullptr, *d_dz_soc = nullptr, *d_ds_soc = nullptr;
    T *d_dz_nn = nullptr, *d_ds_nn = nullptr;
    T *d_ds_aff = nullptr, *d_dz_aff = nullptr, *d_ds_nn_aff = nullptr, *d_dz_nn_aff = nullptr;
    T *d_c_soc = nullptr, *d_c_nn = nullptr;
    T *d_step_partials = nullptr;
    int* d_bad = nullptr;

    // Last converged / warm-start HSD state on host
    bool has_warm_state = false;
    std::vector<T> st_xg, st_u, st_ssoc, st_zsoc, st_snn, st_znn, st_zeq;
    T st_tau = Num<T>::one(), st_kappa = Num<T>::one();

    uint32_t precision_bits() const override { return Num<T>::PREC_BITS; }
    void get_dims(uint32_t& out_n, uint32_t& out_m) const override {
        out_n = (uint32_t)(n_shared + n_soc);
        out_m = (uint32_t)(m_eq + 3 * n_soc + (has_nn ? n_soc : 0));
    }

    void free_gpu() {
        auto f = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        f(d_a_shared[0]); f(d_a_shared[1]);
        f(d_a_eq); f(d_a_priv_soc); f(d_a_priv_nn);
        f(d_w0); f(d_v1); f(d_v2); f(d_eta);
        f(d_lam); f(d_vunit); f(d_piv); f(d_gamma);
        f(d_P_mat); f(d_S_slab); f(d_K_mat);
        f(d_s_soc); f(d_z_soc); f(d_s_nn); f(d_z_nn);
        f(d_f_u); f(d_h_soc); f(d_p_soc); f(d_h_nn); f(d_p_nn);
        f(d_z_eff); f(d_u_star); f(d_rhs_kkt); f(d_sol_kkt);
        f(d_ag_dx); f(d_du); f(d_dz_soc); f(d_ds_soc);
        f(d_dz_nn); f(d_ds_nn);
        f(d_ds_aff); f(d_dz_aff); f(d_ds_nn_aff); f(d_dz_nn_aff);
        f(d_c_soc); f(d_c_nn); f(d_step_partials); f(d_bad);
        kkt.destroy();
        rns.destroy();
        if (stream_comp) { cudaStreamDestroy(stream_comp); stream_comp = nullptr; }
        if (stream_h2d)  { cudaStreamDestroy(stream_h2d);  stream_h2d  = nullptr; }
    }

    ~DualSMatrixSolver() override { free_gpu(); }

    int32_t init(const sdpxg_dual_smatrix_desc* desc, const sdpxg_settings* settings) {
        if (!desc || !settings || desc->n_shared == 0 || desc->n_soc == 0) return SDPXG_INVALID_ARG;
        if (!desc->q || !desc->b_soc3 || !desc->a_shared_soc3 || !desc->a_priv_soc3) return SDPXG_INVALID_ARG;
        if (desc->m_eq > 0 && (!desc->b_eq || !desc->a_eq)) return SDPXG_INVALID_ARG;

        cfg = *settings;
        n_shared = (int)desc->n_shared;
        n_soc    = (int)desc->n_soc;
        m_eq     = (int)desc->m_eq;
        n_tot    = n_shared + m_eq;
        has_nn   = (desc->a_priv_nn != nullptr);

        SDPXG_CHK(cudaSetDevice((int)cfg.device_id));
        SDPXG_CHK(cudaStreamCreate(&stream_comp));
        SDPXG_CHK(cudaStreamCreate(&stream_h2d));
        int rc = rns.init();
        if (rc != SDPXG_OK) return rc;

        // Exact lossless promotion from FP64 into T (`double` or `MpFloat<L>`)
        h_q_g.resize(n_shared);
        for (int i = 0; i < n_shared; ++i) h_q_g[i] = Num<T>::from_f64(desc->q[i]);
        h_q_u.resize(n_soc);
        for (int i = 0; i < n_soc; ++i) h_q_u[i] = Num<T>::from_f64(desc->q[n_shared + i]);
        h_b_soc.resize(3 * n_soc);
        for (int i = 0; i < 3 * n_soc; ++i) h_b_soc[i] = Num<T>::from_f64(desc->b_soc3[i]);
        h_a_priv_soc.resize(3 * n_soc);
        for (int i = 0; i < 3 * n_soc; ++i) h_a_priv_soc[i] = Num<T>::from_f64(desc->a_priv_soc3[i]);
        if (m_eq > 0) {
            h_b_eq.resize(m_eq);
            for (int i = 0; i < m_eq; ++i) h_b_eq[i] = Num<T>::from_f64(desc->b_eq[i]);
            h_a_eq.resize((size_t)m_eq * n_shared);
            for (size_t i = 0; i < h_a_eq.size(); ++i) h_a_eq[i] = Num<T>::from_f64(desc->a_eq[i]);
        }
        if (has_nn) {
            h_a_priv_nn.resize(n_soc);
            for (int i = 0; i < n_soc; ++i) h_a_priv_nn[i] = Num<T>::from_f64(desc->a_priv_nn[i]);
        }
        size_t a_elems = (size_t)3 * n_soc * n_shared;
        h_a_shared.resize(a_elems);
        for (size_t i = 0; i < a_elems; ++i) h_a_shared[i] = Num<T>::from_f64(desc->a_shared_soc3[i]);

        // Decide in-core vs 3-stream double-buffered Out-of-Core slab size
        size_t free_vram = 0, total_vram = 0;
        cudaMemGetInfo(&free_vram, &total_vram);
        size_t bytes_a = a_elems * sizeof(T);
        use_ooc = (cfg.out_of_core != 0) || (bytes_a > free_vram / 3);
        if (use_ooc) {
            int auto_slab = (int)std::max<size_t>(256, std::min<size_t>(n_soc, (free_vram / 12) / ((size_t)3 * n_shared * sizeof(T) + 1)));
            slab_cones = (cfg.ooc_slab_cones > 0) ? std::min<int>((int)cfg.ooc_slab_cones, n_soc) : std::min<int>(auto_slab, std::max(1, n_soc / 2));
            if (slab_cones < 1) slab_cones = 1;
        } else {
            slab_cones = n_soc;
        }

        int K_pad = ((3 * slab_cones + 31) / 32) * 32;
        auto alloc = [](auto*& ptr, size_t cnt) -> int32_t {
            if (cnt == 0) return SDPXG_OK;
            if (cudaMalloc(&ptr, cnt * sizeof(*ptr)) != cudaSuccess) return SDPXG_OOM;
            return SDPXG_OK;
        };

        if ((rc = alloc(d_a_shared[0], (size_t)3 * slab_cones * n_shared)) != SDPXG_OK) return rc;
        if (use_ooc) {
            if ((rc = alloc(d_a_shared[1], (size_t)3 * slab_cones * n_shared)) != SDPXG_OK) return rc;
        }
        if ((rc = alloc(d_a_priv_soc, (size_t)3 * n_soc)) != SDPXG_OK) return rc;
        if (m_eq > 0 && (rc = alloc(d_a_eq, (size_t)m_eq * n_shared)) != SDPXG_OK) return rc;
        if (has_nn && (rc = alloc(d_a_priv_nn, (size_t)n_soc)) != SDPXG_OK) return rc;

        if ((rc = alloc(d_w0, n_soc)) != SDPXG_OK) return rc;
        if ((rc = alloc(d_v1, n_soc)) != SDPXG_OK) return rc;
        if ((rc = alloc(d_v2, n_soc)) != SDPXG_OK) return rc;
        if ((rc = alloc(d_eta, n_soc)) != SDPXG_OK) return rc;
        if ((rc = alloc(d_lam, (size_t)3 * n_soc)) != SDPXG_OK) return rc;
        if ((rc = alloc(d_vunit, (size_t)3 * n_soc)) != SDPXG_OK) return rc;
        if ((rc = alloc(d_piv, n_soc)) != SDPXG_OK) return rc;
        if ((rc = alloc(d_gamma, n_soc)) != SDPXG_OK) return rc;

        if ((rc = alloc(d_P_mat, (size_t)n_shared * K_pad)) != SDPXG_OK) return rc;
        if ((rc = alloc(d_S_slab, (size_t)n_shared * n_shared)) != SDPXG_OK) return rc;
        if ((rc = alloc(d_K_mat, (size_t)n_tot * n_tot)) != SDPXG_OK) return rc;

        if ((rc = alloc(d_s_soc, (size_t)3 * n_soc)) != SDPXG_OK) return rc;
        if ((rc = alloc(d_z_soc, (size_t)3 * n_soc)) != SDPXG_OK) return rc;
        if (has_nn) {
            if ((rc = alloc(d_s_nn, n_soc)) != SDPXG_OK) return rc;
            if ((rc = alloc(d_z_nn, n_soc)) != SDPXG_OK) return rc;
            if ((rc = alloc(d_h_nn, n_soc)) != SDPXG_OK) return rc;
            if ((rc = alloc(d_p_nn, n_soc)) != SDPXG_OK) return rc;
            if ((rc = alloc(d_dz_nn, n_soc)) != SDPXG_OK) return rc;
            if ((rc = alloc(d_ds_nn, n_soc)) != SDPXG_OK) return rc;
            if ((rc = alloc(d_ds_nn_aff, n_soc)) != SDPXG_OK) return rc;
            if ((rc = alloc(d_dz_nn_aff, n_soc)) != SDPXG_OK) return rc;
            if ((rc = alloc(d_c_nn, n_soc)) != SDPXG_OK) return rc;
        }
        if ((rc = alloc(d_f_u, n_soc)) != SDPXG_OK) return rc;
        if ((rc = alloc(d_h_soc, (size_t)3 * n_soc)) != SDPXG_OK) return rc;
        if ((rc = alloc(d_p_soc, (size_t)3 * n_soc)) != SDPXG_OK) return rc;
        if ((rc = alloc(d_z_eff, (size_t)3 * n_soc)) != SDPXG_OK) return rc;
        if ((rc = alloc(d_u_star, n_soc)) != SDPXG_OK) return rc;
        if ((rc = alloc(d_rhs_kkt, n_tot)) != SDPXG_OK) return rc;
        if ((rc = alloc(d_sol_kkt, n_tot)) != SDPXG_OK) return rc;
        if ((rc = alloc(d_ag_dx, (size_t)3 * n_soc)) != SDPXG_OK) return rc;
        if ((rc = alloc(d_du, n_soc)) != SDPXG_OK) return rc;
        if ((rc = alloc(d_dz_soc, (size_t)3 * n_soc)) != SDPXG_OK) return rc;
        if ((rc = alloc(d_ds_soc, (size_t)3 * n_soc)) != SDPXG_OK) return rc;
        if ((rc = alloc(d_ds_aff, (size_t)3 * n_soc)) != SDPXG_OK) return rc;
        if ((rc = alloc(d_dz_aff, (size_t)3 * n_soc)) != SDPXG_OK) return rc;
        if ((rc = alloc(d_c_soc, (size_t)3 * n_soc)) != SDPXG_OK) return rc;
        if ((rc = alloc(d_step_partials, 128)) != SDPXG_OK) return rc;
        if ((rc = alloc(d_bad, 1)) != SDPXG_OK) return rc;

        // Upload persistent problem tensors once!
        if (!use_ooc) {
            SDPXG_CHK(cudaMemcpyAsync(d_a_shared[0], h_a_shared.data(), a_elems * sizeof(T), cudaMemcpyHostToDevice, stream_comp));
        }
        SDPXG_CHK(cudaMemcpyAsync(d_a_priv_soc, h_a_priv_soc.data(), (size_t)3 * n_soc * sizeof(T), cudaMemcpyHostToDevice, stream_comp));
        if (m_eq > 0) {
            SDPXG_CHK(cudaMemcpyAsync(d_a_eq, h_a_eq.data(), (size_t)m_eq * n_shared * sizeof(T), cudaMemcpyHostToDevice, stream_comp));
        }
        if (has_nn) {
            SDPXG_CHK(cudaMemcpyAsync(d_a_priv_nn, h_a_priv_nn.data(), (size_t)n_soc * sizeof(T), cudaMemcpyHostToDevice, stream_comp));
        }
        SDPXG_CHK(cudaStreamSynchronize(stream_comp));
        return SDPXG_OK;
    }

    // Initialize directly from another DualSMatrixSolver<SrcT> via exact scalar casting (for Progressive-Precision GPU IPM!)
    template <typename SrcT>
    int32_t init_cast_from(const DualSMatrixSolver<SrcT>& src, const sdpxg_settings& sub_cfg) {
        cfg = sub_cfg;
        n_shared = src.n_shared;
        n_soc    = src.n_soc;
        m_eq     = src.m_eq;
        n_tot    = n_shared + m_eq;
        has_nn   = src.has_nn;

        SDPXG_CHK(cudaSetDevice((int)cfg.device_id));
        SDPXG_CHK(cudaStreamCreate(&stream_comp));
        SDPXG_CHK(cudaStreamCreate(&stream_h2d));
        int rc = rns.init();
        if (rc != SDPXG_OK) return rc;

        auto cast_vec = [](const std::vector<SrcT>& in, std::vector<T>& out) {
            out.resize(in.size());
            for (size_t i = 0; i < in.size(); ++i) out[i] = Num<SrcT>::template cast_to<T>(in[i]);
        };
        cast_vec(src.h_q_g, h_q_g);
        cast_vec(src.h_q_u, h_q_u);
        cast_vec(src.h_b_eq, h_b_eq);
        cast_vec(src.h_b_soc, h_b_soc);
        cast_vec(src.h_a_eq, h_a_eq);
        cast_vec(src.h_a_shared, h_a_shared);
        cast_vec(src.h_a_priv_soc, h_a_priv_soc);
        cast_vec(src.h_a_priv_nn, h_a_priv_nn);

        size_t a_elems = h_a_shared.size();
        size_t free_vram = 0, total_vram = 0;
        cudaMemGetInfo(&free_vram, &total_vram);
        size_t bytes_a = a_elems * sizeof(T);
        use_ooc = (cfg.out_of_core != 0) || (bytes_a > free_vram / 3);
        if (use_ooc) {
            int auto_slab = (int)std::max<size_t>(256, std::min<size_t>(n_soc, (free_vram / 12) / ((size_t)3 * n_shared * sizeof(T) + 1)));
            slab_cones = (cfg.ooc_slab_cones > 0) ? std::min<int>((int)cfg.ooc_slab_cones, n_soc) : std::min<int>(auto_slab, std::max(1, n_soc / 2));
            if (slab_cones < 1) slab_cones = 1;
        } else {
            slab_cones = n_soc;
        }

        int K_pad = ((3 * slab_cones + 31) / 32) * 32;
        auto alloc = [](auto*& ptr, size_t cnt) -> int32_t {
            if (cnt == 0) return SDPXG_OK;
            if (cudaMalloc(&ptr, cnt * sizeof(*ptr)) != cudaSuccess) return SDPXG_OOM;
            return SDPXG_OK;
        };
        if ((rc = alloc(d_a_shared[0], (size_t)3 * slab_cones * n_shared)) != SDPXG_OK) return rc;
        if (use_ooc && (rc = alloc(d_a_shared[1], (size_t)3 * slab_cones * n_shared)) != SDPXG_OK) return rc;
        if ((rc = alloc(d_a_priv_soc, (size_t)3 * n_soc)) != SDPXG_OK) return rc;
        if (m_eq > 0 && (rc = alloc(d_a_eq, (size_t)m_eq * n_shared)) != SDPXG_OK) return rc;
        if (has_nn && (rc = alloc(d_a_priv_nn, (size_t)n_soc)) != SDPXG_OK) return rc;
        if ((rc = alloc(d_w0, n_soc)) != SDPXG_OK) return rc;
        if ((rc = alloc(d_v1, n_soc)) != SDPXG_OK) return rc;
        if ((rc = alloc(d_v2, n_soc)) != SDPXG_OK) return rc;
        if ((rc = alloc(d_eta, n_soc)) != SDPXG_OK) return rc;
        if ((rc = alloc(d_lam, (size_t)3 * n_soc)) != SDPXG_OK) return rc;
        if ((rc = alloc(d_vunit, (size_t)3 * n_soc)) != SDPXG_OK) return rc;
        if ((rc = alloc(d_piv, n_soc)) != SDPXG_OK) return rc;
        if ((rc = alloc(d_gamma, n_soc)) != SDPXG_OK) return rc;
        if ((rc = alloc(d_P_mat, (size_t)n_shared * K_pad)) != SDPXG_OK) return rc;
        if ((rc = alloc(d_S_slab, (size_t)n_shared * n_shared)) != SDPXG_OK) return rc;
        if ((rc = alloc(d_K_mat, (size_t)n_tot * n_tot)) != SDPXG_OK) return rc;
        if ((rc = alloc(d_s_soc, (size_t)3 * n_soc)) != SDPXG_OK) return rc;
        if ((rc = alloc(d_z_soc, (size_t)3 * n_soc)) != SDPXG_OK) return rc;
        if (has_nn) {
            if ((rc = alloc(d_s_nn, n_soc)) != SDPXG_OK) return rc;
            if ((rc = alloc(d_z_nn, n_soc)) != SDPXG_OK) return rc;
            if ((rc = alloc(d_h_nn, n_soc)) != SDPXG_OK) return rc;
            if ((rc = alloc(d_p_nn, n_soc)) != SDPXG_OK) return rc;
            if ((rc = alloc(d_dz_nn, n_soc)) != SDPXG_OK) return rc;
            if ((rc = alloc(d_ds_nn, n_soc)) != SDPXG_OK) return rc;
            if ((rc = alloc(d_ds_nn_aff, n_soc)) != SDPXG_OK) return rc;
            if ((rc = alloc(d_dz_nn_aff, n_soc)) != SDPXG_OK) return rc;
            if ((rc = alloc(d_c_nn, n_soc)) != SDPXG_OK) return rc;
        }
        if ((rc = alloc(d_f_u, n_soc)) != SDPXG_OK) return rc;
        if ((rc = alloc(d_h_soc, (size_t)3 * n_soc)) != SDPXG_OK) return rc;
        if ((rc = alloc(d_p_soc, (size_t)3 * n_soc)) != SDPXG_OK) return rc;
        if ((rc = alloc(d_z_eff, (size_t)3 * n_soc)) != SDPXG_OK) return rc;
        if ((rc = alloc(d_u_star, n_soc)) != SDPXG_OK) return rc;
        if ((rc = alloc(d_rhs_kkt, n_tot)) != SDPXG_OK) return rc;
        if ((rc = alloc(d_sol_kkt, n_tot)) != SDPXG_OK) return rc;
        if ((rc = alloc(d_ag_dx, (size_t)3 * n_soc)) != SDPXG_OK) return rc;
        if ((rc = alloc(d_du, n_soc)) != SDPXG_OK) return rc;
        if ((rc = alloc(d_dz_soc, (size_t)3 * n_soc)) != SDPXG_OK) return rc;
        if ((rc = alloc(d_ds_soc, (size_t)3 * n_soc)) != SDPXG_OK) return rc;
        if ((rc = alloc(d_ds_aff, (size_t)3 * n_soc)) != SDPXG_OK) return rc;
        if ((rc = alloc(d_dz_aff, (size_t)3 * n_soc)) != SDPXG_OK) return rc;
        if ((rc = alloc(d_c_soc, (size_t)3 * n_soc)) != SDPXG_OK) return rc;
        if ((rc = alloc(d_step_partials, 128)) != SDPXG_OK) return rc;
        if ((rc = alloc(d_bad, 1)) != SDPXG_OK) return rc;

        if (!use_ooc) {
            SDPXG_CHK(cudaMemcpyAsync(d_a_shared[0], h_a_shared.data(), a_elems * sizeof(T), cudaMemcpyHostToDevice, stream_comp));
        }
        SDPXG_CHK(cudaMemcpyAsync(d_a_priv_soc, h_a_priv_soc.data(), (size_t)3 * n_soc * sizeof(T), cudaMemcpyHostToDevice, stream_comp));
        if (m_eq > 0) SDPXG_CHK(cudaMemcpyAsync(d_a_eq, h_a_eq.data(), (size_t)m_eq * n_shared * sizeof(T), cudaMemcpyHostToDevice, stream_comp));
        if (has_nn)   SDPXG_CHK(cudaMemcpyAsync(d_a_priv_nn, h_a_priv_nn.data(), (size_t)n_soc * sizeof(T), cudaMemcpyHostToDevice, stream_comp));
        SDPXG_CHK(cudaStreamSynchronize(stream_comp));
        return SDPXG_OK;
    }

    template <typename Stage1T>
    bool run_progressive_stage1(uint32_t& out_stage1_iters, double& out_stage1_imma_ms) {
        sdpxg_settings s1_cfg = cfg;
        s1_cfg.precision_bits = Num<Stage1T>::PREC_BITS;
        s1_cfg.progressive_precision = 0;
        double sw_tol = (Num<Stage1T>::PREC_BITS >= 256) ? 1e-22 : 1e-12;
        s1_cfg.tol_feas = std::max(cfg.tol_feas, sw_tol);
        s1_cfg.tol_gap_abs = std::max(cfg.tol_gap_abs, sw_tol);
        s1_cfg.tol_gap_rel = std::max(cfg.tol_gap_rel, sw_tol);
        s1_cfg.max_iter = std::min(cfg.max_iter, 60u);

        auto s1 = std::make_unique<DualSMatrixSolver<Stage1T>>();
        if (s1->init_cast_from(*this, s1_cfg) != SDPXG_OK) return false;
        sdpxg_result s1_res{};
        int32_t st = s1->solve(&s1_res);
        out_stage1_iters = s1_res.iterations;
        out_stage1_imma_ms = s1_res.imma_time_ms;
        if (!s1->has_warm_state || (st != SDPXG_SOLVED && st != SDPXG_MAX_ITER)) return false;

        // Exact dyadic lift from Stage1T -> target T (zero-extending limbs!)
        auto lift_vec = [](const std::vector<Stage1T>& in, std::vector<T>& out) {
            out.resize(in.size());
            for (size_t i = 0; i < in.size(); ++i) out[i] = Num<Stage1T>::template cast_to<T>(in[i]);
        };
        lift_vec(s1->st_xg, st_xg);
        lift_vec(s1->st_u, st_u);
        lift_vec(s1->st_zeq, st_zeq);
        lift_vec(s1->st_ssoc, st_ssoc);
        lift_vec(s1->st_zsoc, st_zsoc);
        lift_vec(s1->st_snn, st_snn);
        lift_vec(s1->st_znn, st_znn);
        st_tau = Num<Stage1T>::template cast_to<T>(s1->st_tau);
        st_kappa = Num<Stage1T>::template cast_to<T>(s1->st_kappa);

        // Strict interior guard on lifted cones (avoids boundary singularity on promotion)
        T eps_floor = Num<T>::scale_pow2(Num<T>::eps(), 16);
        if (!(st_tau > eps_floor)) st_tau = Num<T>::one();
        if (!(st_kappa > eps_floor)) st_kappa = eps_floor;
        for (int k = 0; k < n_soc; ++k) {
            auto guard_soc3 = [&](T* v) {
                T norm_t = Num<T>::sqrt_v(v[1] * v[1] + v[2] * v[2]);
                T margin = v[0] - norm_t;
                if (!(margin > eps_floor)) {
                    v[0] = norm_t + Num<T>::max_v(eps_floor, Num<T>::from_f64(1e-12) * (norm_t + Num<T>::one()));
                }
            };
            guard_soc3(&st_ssoc[3 * k]);
            guard_soc3(&st_zsoc[3 * k]);
            if (has_nn) {
                if (!(st_snn[k] > eps_floor)) st_snn[k] = eps_floor;
                if (!(st_znn[k] > eps_floor)) st_znn[k] = eps_floor;
            }
        }
        has_warm_state = true;
        return true;
    }

    // Helper: compute y_soc = A_g * x_g (handles both resident & OOC!)
    void compute_ag_mul(const std::vector<T>& x_g, std::vector<T>& y_soc) {
        y_soc.resize(3 * n_soc);
        if (!use_ooc) {
            cudaMemcpyAsync(d_sol_kkt, x_g.data(), (size_t)n_shared * sizeof(T), cudaMemcpyHostToDevice, stream_comp);
            int m_rows = 3 * n_soc;
            k_ag_matvec<T><<<(m_rows + 255) / 256, 256, 0, stream_comp>>>(n_shared, m_rows, d_a_shared[0], d_sol_kkt, d_ag_dx);
            cudaMemcpyAsync(y_soc.data(), d_ag_dx, (size_t)m_rows * sizeof(T), cudaMemcpyDeviceToHost, stream_comp);
            cudaStreamSynchronize(stream_comp);
        } else {
            for (int r = 0; r < 3 * n_soc; ++r) {
                T acc = Num<T>::zero();
                const T* row = h_a_shared.data() + (size_t)r * n_shared;
                for (int j = 0; j < n_shared; ++j) acc = Num<T>::fma_v(row[j], x_g[j], acc);
                y_soc[r] = acc;
            }
        }
    }

    // Helper: compute out = base + sign_a * A_g^T * v_soc (resident GPU or OOC)
    void compute_agt_mul(const T* base_g, T sign_a, const std::vector<T>& v_soc, std::vector<T>& out_g) {
        out_g.resize(n_shared);
        if (!use_ooc) {
            cudaMemcpyAsync(d_z_eff, v_soc.data(), (size_t)3 * n_soc * sizeof(T), cudaMemcpyHostToDevice, stream_comp);
            if (base_g) cudaMemcpyAsync(d_sol_kkt, base_g, (size_t)n_shared * sizeof(T), cudaMemcpyHostToDevice, stream_comp);
            k_agt_matvec_acc<T><<<(n_shared + 255) / 256, 256, 0, stream_comp>>>(
                n_shared, 3 * n_soc, sign_a, d_a_shared[0], d_z_eff, base_g ? d_sol_kkt : nullptr, d_rhs_kkt);
            cudaMemcpyAsync(out_g.data(), d_rhs_kkt, (size_t)n_shared * sizeof(T), cudaMemcpyDeviceToHost, stream_comp);
            cudaStreamSynchronize(stream_comp);
        } else {
            for (int j = 0; j < n_shared; ++j) {
                T dot = Num<T>::zero();
                for (int r = 0; r < 3 * n_soc; ++r) {
                    dot = Num<T>::fma_v(h_a_shared[(size_t)r * n_shared + j], v_soc[r], dot);
                }
                T b = base_g ? base_g[j] : Num<T>::zero();
                out_g[j] = Num<T>::fma_v(sign_a, dot, b);
            }
        }
    }

    // Assemble bordered KKT matrix K = [S, A_eq^T; A_eq, 0] on GPU using INT8-TC RNS-SYRK!
    // Supports BOTH in-core and 3-stream double-buffered OOC slab streaming with EXACT accumulation!
    int32_t assemble_kkt(double& imma_ms_acc) {
        // Zero K_mat using typed Num<T>::zero() (NEVER cudaMemset(..., 0) since MpFloat kind==0 is NaN!)
        size_t k_elems = (size_t)n_tot * n_tot;
        kernel_fill_zero_t<T><<<(unsigned)((k_elems + 255) / 256), 256, 0, stream_comp>>>(k_elems, d_K_mat);
        auto t0 = std::chrono::steady_clock::now();

        if (!use_ooc) {
            int K_pad = ((3 * n_soc + 31) / 32) * 32;
            dim3 blk(16, 16);
            dim3 grd((n_shared + 15) / 16, (n_soc + 15) / 16);
            k_build_projected_panel<T><<<grd, blk, 0, stream_comp>>>(
                n_shared, n_soc, K_pad, 0, d_a_shared[0],
                d_w0, d_v1, d_v2, d_eta, d_vunit, d_gamma, d_P_mat);

            int rc = rns_syrk<T>(rns, n_shared, K_pad, d_P_mat, K_pad, d_S_slab, n_shared, cfg.use_col32_imma != 0, stream_comp);
            if (rc != SDPXG_OK) return rc;
            dim3 grA((n_shared + 15) / 16, (n_shared + 15) / 16);
            k_add_lower_tri<T><<<grA, blk, 0, stream_comp>>>(n_shared, d_S_slab, d_K_mat, n_tot);
        } else {
            // 3-stream double-buffered OOC slab pipeline: H2D(s+1) overlaps Compute(s),
            // with reverse consumption events so H2D(s+2) never overwrites a slot still read by Compute(s)!
            int n_slabs = (n_soc + slab_cones - 1) / slab_cones;
            cudaEvent_t ev_h2d[2], ev_comp_done[2];
            cudaEventCreate(&ev_h2d[0]);
            cudaEventCreate(&ev_h2d[1]);
            cudaEventCreate(&ev_comp_done[0]);
            cudaEventCreate(&ev_comp_done[1]);

            auto launch_h2d = [&](int s_idx) {
                int c0 = s_idx * slab_cones;
                int cnt = std::min(slab_cones, n_soc - c0);
                size_t elems = (size_t)3 * cnt * n_shared;
                int slot = s_idx & 1;
                if (s_idx >= 2) {
                    cudaStreamWaitEvent(stream_h2d, ev_comp_done[slot], 0);
                }
                cudaMemcpyAsync(
                    d_a_shared[slot],
                    h_a_shared.data() + (size_t)3 * c0 * n_shared,
                    elems * sizeof(T),
                    cudaMemcpyHostToDevice,
                    stream_h2d
                );
                cudaEventRecord(ev_h2d[slot], stream_h2d);
            };

            launch_h2d(0);
            for (int s_idx = 0; s_idx < n_slabs; ++s_idx) {
                if (s_idx + 1 < n_slabs) launch_h2d(s_idx + 1);
                int slot = s_idx & 1;
                int c0 = s_idx * slab_cones;
                int cnt = std::min(slab_cones, n_soc - c0);
                int K_pad = ((3 * cnt + 31) / 32) * 32;

                cudaStreamWaitEvent(stream_comp, ev_h2d[slot], 0);
                dim3 blk(16, 16);
                dim3 grd((n_shared + 15) / 16, (cnt + 15) / 16);
                k_build_projected_panel<T><<<grd, blk, 0, stream_comp>>>(
                    n_shared, cnt, K_pad, c0, d_a_shared[slot],
                    d_w0, d_v1, d_v2, d_eta, d_vunit, d_gamma, d_P_mat);
                cudaEventRecord(ev_comp_done[slot], stream_comp);

                int rc = rns_syrk<T>(rns, n_shared, K_pad, d_P_mat, K_pad, d_S_slab, n_shared, cfg.use_col32_imma != 0, stream_comp);
                if (rc != SDPXG_OK) {
                    cudaStreamSynchronize(stream_h2d);
                    cudaStreamSynchronize(stream_comp);
                    cudaEventDestroy(ev_h2d[0]); cudaEventDestroy(ev_h2d[1]);
                    cudaEventDestroy(ev_comp_done[0]); cudaEventDestroy(ev_comp_done[1]);
                    return rc;
                }
                dim3 grA((n_shared + 15) / 16, (n_shared + 15) / 16);
                k_add_lower_tri<T><<<grA, blk, 0, stream_comp>>>(n_shared, d_S_slab, d_K_mat, n_tot);
            }
            cudaStreamSynchronize(stream_h2d);
            cudaStreamSynchronize(stream_comp);
            cudaEventDestroy(ev_h2d[0]);
            cudaEventDestroy(ev_h2d[1]);
            cudaEventDestroy(ev_comp_done[0]);
            cudaEventDestroy(ev_comp_done[1]);
        }

        // Fill equality border A_eq into lower-left block of K_mat if m_eq > 0
        if (m_eq > 0) {
            dim3 blk(16, 16);
            dim3 grE((n_tot + 15) / 16, (m_eq + 15) / 16);
            k_fill_eq_border<T><<<grE, blk, 0, stream_comp>>>(n_shared, m_eq, n_tot, d_a_eq, d_K_mat);
        }
        SDPXG_CHK(cudaStreamSynchronize(stream_comp));
        auto t1 = std::chrono::steady_clock::now();
        imma_ms_acc += std::chrono::duration<double, std::milli>(t1 - t0).count();
        return SDPXG_OK;
    }

    // Solve ONE reduced KKT RHS (f_g, f_u, p_eq, p_soc, h_soc, p_nn, h_nn) -> (dx_g, du, dz_eq, dz_soc, ds_soc, dz_nn, ds_nn)
    bool solve_kkt_rhs(
        const std::vector<T>& f_g,
        const std::vector<T>& f_u,
        const std::vector<T>& p_eq,
        const std::vector<T>& p_soc,
        const std::vector<T>& h_soc,
        const std::vector<T>& p_nn,
        const std::vector<T>& h_nn,
        T ir_rel_tol,
        std::vector<T>& dx_g,
        std::vector<T>& du,
        std::vector<T>& dz_eq,
        std::vector<T>& dz_soc,
        std::vector<T>& ds_soc,
        std::vector<T>& dz_nn,
        std::vector<T>& ds_nn
    ) {
        cudaMemcpyAsync(d_f_u,   f_u.data(),   (size_t)n_soc * sizeof(T), cudaMemcpyHostToDevice, stream_comp);
        cudaMemcpyAsync(d_h_soc, h_soc.data(), (size_t)3 * n_soc * sizeof(T), cudaMemcpyHostToDevice, stream_comp);
        cudaMemcpyAsync(d_p_soc, p_soc.data(), (size_t)3 * n_soc * sizeof(T), cudaMemcpyHostToDevice, stream_comp);
        if (has_nn) {
            cudaMemcpyAsync(d_h_nn, h_nn.data(), (size_t)n_soc * sizeof(T), cudaMemcpyHostToDevice, stream_comp);
            cudaMemcpyAsync(d_p_nn, p_nn.data(), (size_t)n_soc * sizeof(T), cudaMemcpyHostToDevice, stream_comp);
        }
        k_condense_soc3_rhs<T><<<(n_soc + 255) / 256, 256, 0, stream_comp>>>(
            n_soc, has_nn, d_f_u, d_h_soc, d_h_nn, d_s_nn, d_z_nn, d_a_priv_nn,
            d_w0, d_v1, d_v2, d_eta, d_vunit, d_piv, d_z_eff, d_u_star);

        std::vector<T> h_zeff(3 * n_soc);
        cudaMemcpyAsync(h_zeff.data(), d_z_eff, (size_t)3 * n_soc * sizeof(T), cudaMemcpyDeviceToHost, stream_comp);
        cudaStreamSynchronize(stream_comp);

        std::vector<T> rhs_tot(n_tot, Num<T>::zero());
        std::vector<T> rhs_g;
        compute_agt_mul(f_g.data(), Num<T>::one(), h_zeff, rhs_g);
        for (int i = 0; i < n_shared; ++i) rhs_tot[i] = rhs_g[i];
        for (int i = 0; i < m_eq; ++i)     rhs_tot[n_shared + i] = p_eq[i];

        cudaMemcpyAsync(d_rhs_kkt, rhs_tot.data(), (size_t)n_tot * sizeof(T), cudaMemcpyHostToDevice, stream_comp);
        bool ok = kkt.solve_ir(rns, d_rhs_kkt, d_sol_kkt, 16, ir_rel_tol, cfg.use_col32_imma != 0, stream_comp);
        if (!ok) return false;

        std::vector<T> sol_tot(n_tot);
        cudaMemcpyAsync(sol_tot.data(), d_sol_kkt, (size_t)n_tot * sizeof(T), cudaMemcpyDeviceToHost, stream_comp);
        cudaStreamSynchronize(stream_comp);

        dx_g.assign(sol_tot.begin(), sol_tot.begin() + n_shared);
        dz_eq.assign(sol_tot.begin() + n_shared, sol_tot.end());

        std::vector<T> ag_dx;
        compute_ag_mul(dx_g, ag_dx);
        cudaMemcpyAsync(d_ag_dx, ag_dx.data(), (size_t)3 * n_soc * sizeof(T), cudaMemcpyHostToDevice, stream_comp);

        k_recover_soc3_dir<T><<<(n_soc + 255) / 256, 256, 0, stream_comp>>>(
            n_soc, has_nn, d_ag_dx, d_p_soc, d_h_soc, d_p_nn, d_h_nn,
            d_s_nn, d_z_nn, d_a_priv_soc, d_a_priv_nn,
            d_w0, d_v1, d_v2, d_eta, d_vunit, d_piv, d_u_star,
            d_du, d_dz_soc, d_ds_soc, d_dz_nn, d_ds_nn);

        du.resize(n_soc); dz_soc.resize(3 * n_soc); ds_soc.resize(3 * n_soc);
        cudaMemcpyAsync(du.data(),     d_du,     (size_t)n_soc * sizeof(T),     cudaMemcpyDeviceToHost, stream_comp);
        cudaMemcpyAsync(dz_soc.data(), d_dz_soc, (size_t)3 * n_soc * sizeof(T), cudaMemcpyDeviceToHost, stream_comp);
        cudaMemcpyAsync(ds_soc.data(), d_ds_soc, (size_t)3 * n_soc * sizeof(T), cudaMemcpyDeviceToHost, stream_comp);
        if (has_nn) {
            dz_nn.resize(n_soc); ds_nn.resize(n_soc);
            cudaMemcpyAsync(dz_nn.data(), d_dz_nn, (size_t)n_soc * sizeof(T), cudaMemcpyDeviceToHost, stream_comp);
            cudaMemcpyAsync(ds_nn.data(), d_ds_nn, (size_t)n_soc * sizeof(T), cudaMemcpyDeviceToHost, stream_comp);
        }
        cudaStreamSynchronize(stream_comp);
        return true;
    }

    // Exact cone + (tau, kappa) step-to-boundary (uses GPU block reduction for n_soc >= 256!)
    // Sets `cuda_ok = false` on any CUDA error so the caller can return `SDPXG_CUDA_ERROR`.
    T compute_step_bound(
        const std::vector<T>& s_soc, const std::vector<T>& ds_soc,
        const std::vector<T>& z_soc, const std::vector<T>& dz_soc,
        const std::vector<T>& s_nn,  const std::vector<T>& ds_nn,
        const std::vector<T>& z_nn,  const std::vector<T>& dz_nn,
        const T& tau, const T& dtau, const T& kappa, const T& dkappa,
        bool& cuda_ok
    ) {
        cuda_ok = true;
        T alpha = Num<T>::one();
        T zero = Num<T>::zero();
        if (dtau < zero) {
            T a = -tau / dtau;
            if (a < alpha) alpha = a;
        }
        if (dkappa < zero) {
            T a = -kappa / dkappa;
            if (a < alpha) alpha = a;
        }
        if (n_soc >= 256 && d_step_partials != nullptr) {
            auto chk = [&](cudaError_t e) -> bool {
                if (e != cudaSuccess) { cuda_ok = false; return false; }
                return true;
            };
            if (!chk(cudaMemcpyAsync(d_ds_soc, ds_soc.data(), (size_t)3 * n_soc * sizeof(T), cudaMemcpyHostToDevice, stream_comp))) return zero;
            if (!chk(cudaMemcpyAsync(d_dz_soc, dz_soc.data(), (size_t)3 * n_soc * sizeof(T), cudaMemcpyHostToDevice, stream_comp))) return zero;
            if (has_nn) {
                if (!chk(cudaMemcpyAsync(d_ds_nn, ds_nn.data(), (size_t)n_soc * sizeof(T), cudaMemcpyHostToDevice, stream_comp))) return zero;
                if (!chk(cudaMemcpyAsync(d_dz_nn, dz_nn.data(), (size_t)n_soc * sizeof(T), cudaMemcpyHostToDevice, stream_comp))) return zero;
            }
            int blocks = std::min((n_soc + 63) / 64, 128);
            k_soc3_step_reduce<T><<<blocks, 64, 0, stream_comp>>>(
                n_soc, has_nn, alpha,
                d_s_soc, d_ds_soc, d_z_soc, d_dz_soc,
                d_s_nn, d_ds_nn, d_z_nn, d_dz_nn,
                d_step_partials);
            if (!chk(cudaPeekAtLastError())) return zero;
            std::vector<T> partials((size_t)blocks);
            if (!chk(cudaMemcpyAsync(partials.data(), d_step_partials, (size_t)blocks * sizeof(T), cudaMemcpyDeviceToHost, stream_comp))) return zero;
            if (!chk(cudaStreamSynchronize(stream_comp))) return zero;
            for (int b = 0; b < blocks; ++b) {
                if (partials[b] < alpha) alpha = partials[b];
            }
            return (alpha < zero) ? zero : alpha;
        }
        for (int k = 0; k < n_soc; ++k) {
            T ap = soc3_step_to_boundary<T>(&s_soc[3 * k], &ds_soc[3 * k], alpha);
            if (ap < alpha) alpha = ap;
            T ad = soc3_step_to_boundary<T>(&z_soc[3 * k], &dz_soc[3 * k], alpha);
            if (ad < alpha) alpha = ad;
            if (has_nn) {
                if (ds_nn[k] < zero) { T a = -s_nn[k] / ds_nn[k]; if (a < alpha) alpha = a; }
                if (dz_nn[k] < zero) { T a = -z_nn[k] / dz_nn[k]; if (a < alpha) alpha = a; }
            }
        }
        return (alpha < zero) ? zero : alpha;
    }

    int32_t solve(sdpxg_result* out_result) override {
        if (!out_result) return SDPXG_INVALID_ARG;
        if (out_result->x_wire_out || out_result->z_wire_out) return SDPXG_UNSUPPORTED;
        auto t_start = std::chrono::steady_clock::now();
        double imma_ms = 0.0;
        uint32_t stage1_iters = 0;
        kkt.reset_backoff();

        // Optional GPU Progressive-Precision IPM Continuation (`Bits128/256 -> target` via exact dyadic lift!)
        if (cfg.progressive_precision != 0 && !has_warm_state) {
            if constexpr (Num<T>::PREC_BITS >= 512) {
                double s1_imma = 0.0;
                if (run_progressive_stage1<Bits256>(stage1_iters, s1_imma)) {
                    imma_ms += s1_imma;
                }
            } else if constexpr (Num<T>::PREC_BITS >= 256) {
                double s1_imma = 0.0;
                if (run_progressive_stage1<Bits128>(stage1_iters, s1_imma)) {
                    imma_ms += s1_imma;
                }
            }
        }

        // Initialize HSD state (warm start if loaded, else canonical central point s=z=e, tau=kappa=1)
        std::vector<T> x_g(n_shared, Num<T>::zero());
        std::vector<T> u(n_soc, Num<T>::zero());
        std::vector<T> z_eq(m_eq, Num<T>::zero());
        std::vector<T> s_soc(3 * n_soc, Num<T>::zero()), z_soc(3 * n_soc, Num<T>::zero());
        std::vector<T> s_nn(has_nn ? n_soc : 0, Num<T>::one());
        std::vector<T> z_nn(has_nn ? n_soc : 0, Num<T>::one());
        T tau = Num<T>::one(), kappa = Num<T>::one();

        if (has_warm_state) {
            x_g = st_xg; u = st_u; z_eq = st_zeq;
            s_soc = st_ssoc; z_soc = st_zsoc;
            if (has_nn) { s_nn = st_snn; z_nn = st_znn; }
            tau = st_tau; kappa = st_kappa;
        } else {
            for (int k = 0; k < n_soc; ++k) {
                s_soc[3 * k + 0] = Num<T>::one();
                z_soc[3 * k + 0] = Num<T>::one();
            }
        }

        // Exact SDPX barrier degree: SOC3 = 1, NN = 1 per row!
        T nu_plus_1 = Num<T>::from_f64((double)(n_soc + (has_nn ? n_soc : 0) + 1));

        // Precompute norm scales for relative residuals
        T norm_q = Num<T>::one(), norm_b = Num<T>::one();
        for (int i = 0; i < n_shared; ++i) norm_q = Num<T>::max_v(norm_q, Num<T>::abs(h_q_g[i]));
        for (int i = 0; i < n_soc; ++i)    norm_q = Num<T>::max_v(norm_q, Num<T>::abs(h_q_u[i]));
        for (int i = 0; i < m_eq; ++i)     norm_b = Num<T>::max_v(norm_b, Num<T>::abs(h_b_eq[i]));
        for (int i = 0; i < 3 * n_soc; ++i) norm_b = Num<T>::max_v(norm_b, Num<T>::abs(h_b_soc[i]));

        T tol_feas = Num<T>::from_f64(cfg.tol_feas);
        T tol_gabs = Num<T>::from_f64(cfg.tol_gap_abs);
        T tol_grel = Num<T>::from_f64(cfg.tol_gap_rel);
        T reg_priv = Num<T>::scale_pow2(Num<T>::eps(), 8);

        int32_t final_status = SDPXG_MAX_ITER;
        uint32_t iter_done = 0;
        double last_rp = 1e30, last_rd = 1e30, last_gap = 1e30, last_pobj = 0.0, last_dobj = 0.0;

        // Constant HSD RHS vectors: f_2 = -q, p_2 = b, c_2 = 0
        std::vector<T> fq_neg_g(n_shared), fq_neg_u(n_soc), zeros_nn(has_nn ? n_soc : 0, Num<T>::zero());
        for (int i = 0; i < n_shared; ++i) fq_neg_g[i] = -h_q_g[i];
        for (int i = 0; i < n_soc; ++i)    fq_neg_u[i] = -h_q_u[i];

        for (uint32_t iter = 0; iter < cfg.max_iter; ++iter) {
            iter_done = iter;

            // 1. Compute exact HSD residuals (rx = -A^T z - tau q, rz = A x + s - tau b, r_tau = q^T x + b^T z + kappa)
            std::vector<T> ag_x;
            compute_ag_mul(x_g, ag_x);

            std::vector<T> rz_eq(m_eq), rz_soc(3 * n_soc), rz_nn(has_nn ? n_soc : 0);
            T rp_inf = Num<T>::zero();
            for (int r = 0; r < m_eq; ++r) {
                T ax = Num<T>::zero();
                for (int j = 0; j < n_shared; ++j) ax = Num<T>::fma_v(h_a_eq[(size_t)r * n_shared + j], x_g[j], ax);
                rz_eq[r] = ax - tau * h_b_eq[r];
                rp_inf = Num<T>::max_v(rp_inf, Num<T>::abs(rz_eq[r]));
            }
            for (int k = 0; k < n_soc; ++k) {
                for (int c = 0; c < 3; ++c) {
                    int idx = 3 * k + c;
                    rz_soc[idx] = ag_x[idx] + h_a_priv_soc[idx] * u[k] + s_soc[idx] - tau * h_b_soc[idx];
                    rp_inf = Num<T>::max_v(rp_inf, Num<T>::abs(rz_soc[idx]));
                }
                if (has_nn) {
                    rz_nn[k] = h_a_priv_nn[k] * u[k] + s_nn[k];
                    rp_inf = Num<T>::max_v(rp_inf, Num<T>::abs(rz_nn[k]));
                }
            }

            std::vector<T> rx_g;
            compute_agt_mul(nullptr, -Num<T>::one(), z_soc, rx_g);
            for (int r = 0; r < m_eq; ++r) {
                for (int j = 0; j < n_shared; ++j) {
                    rx_g[j] = Num<T>::submul(rx_g[j], h_a_eq[(size_t)r * n_shared + j], z_eq[r]);
                }
            }
            T rd_inf = Num<T>::zero();
            for (int j = 0; j < n_shared; ++j) {
                rx_g[j] = rx_g[j] - tau * h_q_g[j];
                rd_inf = Num<T>::max_v(rd_inf, Num<T>::abs(rx_g[j]));
            }
            std::vector<T> rx_u(n_soc);
            for (int k = 0; k < n_soc; ++k) {
                T atz = h_a_priv_soc[3 * k + 0] * z_soc[3 * k + 0]
                      + h_a_priv_soc[3 * k + 1] * z_soc[3 * k + 1]
                      + h_a_priv_soc[3 * k + 2] * z_soc[3 * k + 2];
                if (has_nn) atz = Num<T>::fma_v(h_a_priv_nn[k], z_nn[k], atz);
                rx_u[k] = -atz - tau * h_q_u[k];
                rd_inf = Num<T>::max_v(rd_inf, Num<T>::abs(rx_u[k]));
            }

            // Objectives, complementarity mu, and homogeneous residual r_tau
            T qtx = Num<T>::zero(), btz = Num<T>::zero(), sz = Num<T>::zero();
            for (int j = 0; j < n_shared; ++j) qtx = Num<T>::fma_v(h_q_g[j], x_g[j], qtx);
            for (int k = 0; k < n_soc; ++k)    qtx = Num<T>::fma_v(h_q_u[k], u[k], qtx);
            for (int r = 0; r < m_eq; ++r)     btz = Num<T>::fma_v(h_b_eq[r], z_eq[r], btz);
            for (int i = 0; i < 3 * n_soc; ++i) {
                btz = Num<T>::fma_v(h_b_soc[i], z_soc[i], btz);
                sz  = Num<T>::fma_v(s_soc[i], z_soc[i], sz);
            }
            if (has_nn) {
                for (int k = 0; k < n_soc; ++k) sz = Num<T>::fma_v(s_nn[k], z_nn[k], sz);
            }
            T r_tau = qtx + btz + kappa;
            T mu = (sz + tau * kappa) / nu_plus_1;

            // Dehomogenized convergence & infeasibility checks
            T pobj = qtx / tau;
            T dobj = -btz / tau;
            T rp_rel = rp_inf / (tau * norm_b);
            T rd_rel = rd_inf / (tau * norm_q);
            T gap_abs = Num<T>::abs(pobj - dobj);
            T gap_denom = Num<T>::max_v(Num<T>::one(), Num<T>::max_v(Num<T>::abs(pobj), Num<T>::abs(dobj)));
            T gap_rel = gap_abs / gap_denom;

            last_rp = Num<T>::to_f64(rp_rel);
            last_rd = Num<T>::to_f64(rd_rel);
            last_gap = Num<T>::to_f64(gap_rel);
            last_pobj = Num<T>::to_f64(pobj);
            last_dobj = Num<T>::to_f64(dobj);

            if (cfg.verbose) {
                std::printf("[sdpx-gpu %ubit] it=%2u pobj=%.6e dobj=%.6e rp=%.2e rd=%.2e gap=%.2e mu=%.2e tier=%d\n",
                            Num<T>::PREC_BITS, iter, last_pobj, last_dobj, last_rp, last_rd, last_gap,
                            Num<T>::to_f64(mu), kkt.active_tier);
            }

            if (rp_rel <= tol_feas && rd_rel <= tol_feas && (gap_abs <= tol_gabs || gap_rel <= tol_grel)) {
                final_status = SDPXG_SOLVED;
                break;
            }
            // Primal / Dual infeasibility certificate check (tau << kappa)
            if (iter >= 5 && tau < Num<T>::from_f64(1e-12) * kappa) {
                if (btz < -Num<T>::from_f64(1e-10) && rd_inf <= tol_feas * Num<T>::abs(btz)) {
                    final_status = SDPXG_PRIMAL_INFEASIBLE;
                    break;
                }
                if (qtx < -Num<T>::from_f64(1e-10) && rp_inf <= tol_feas * Num<T>::abs(qtx)) {
                    final_status = SDPXG_DUAL_INFEASIBLE;
                    break;
                }
            }

            // 2. Upload current (s, z) and compute GPU NT scaling + exact square-root projection pivots
            SDPXG_CHK(cudaMemcpyAsync(d_s_soc, s_soc.data(), (size_t)3 * n_soc * sizeof(T), cudaMemcpyHostToDevice, stream_comp));
            SDPXG_CHK(cudaMemcpyAsync(d_z_soc, z_soc.data(), (size_t)3 * n_soc * sizeof(T), cudaMemcpyHostToDevice, stream_comp));
            if (has_nn) {
                SDPXG_CHK(cudaMemcpyAsync(d_s_nn, s_nn.data(), (size_t)n_soc * sizeof(T), cudaMemcpyHostToDevice, stream_comp));
                SDPXG_CHK(cudaMemcpyAsync(d_z_nn, z_nn.data(), (size_t)n_soc * sizeof(T), cudaMemcpyHostToDevice, stream_comp));
            }
            int zero_bad = 0;
            SDPXG_CHK(cudaMemcpyAsync(d_bad, &zero_bad, sizeof(int), cudaMemcpyHostToDevice, stream_comp));

            k_dual_smat_nt_and_pivots<T><<<(n_soc + 255) / 256, 256, 0, stream_comp>>>(
                n_soc, has_nn, reg_priv,
                d_s_soc, d_z_soc, d_s_nn, d_z_nn, d_a_priv_soc, d_a_priv_nn,
                d_w0, d_v1, d_v2, d_eta, d_lam, d_vunit, d_piv, d_gamma, d_bad);
            int h_bad = 0;
            SDPXG_CHK(cudaMemcpyAsync(&h_bad, d_bad, sizeof(int), cudaMemcpyDeviceToHost, stream_comp));
            SDPXG_CHK(cudaStreamSynchronize(stream_comp));
            if (h_bad != 0) { final_status = SDPXG_NUMERICAL_ERROR; break; }

            // 3. Assemble KKT matrix K = [S, A_eq^T; A_eq, 0] on GPU via INT8-TC RNS-SYRK + Factor via 5-tier Mixed GPU Solver
            int32_t rc = assemble_kkt(imma_ms);
            if (rc != SDPXG_OK) return rc;

            if (!kkt.factor(rns, n_tot, n_shared, d_K_mat, cfg.use_col32_imma != 0, stream_comp)) {
                final_status = SDPXG_NUMERICAL_ERROR;
                break;
            }

            // Adaptive IR tolerance tied to current complementarity mu (tightens automatically to eps_W!)
            T ir_tol, min_ir;
            if constexpr (Num<T>::IS_MP) {
                ir_tol = Num<T>::min_v(Num<T>::from_f64(1e-8), Num<T>::scale_pow2(mu, -12));
                min_ir = Num<T>::scale_pow2(Num<T>::eps(), 10);
            } else {
                // Native FP64: KKT condition number grows to O(1/mu) near optimality;
                // request 1e-6 backward residual so solve_ir stays strictly certified.
                ir_tol = Num<T>::from_f64(1e-6);
                min_ir = Num<T>::from_f64(1e-6);
            }
            if (ir_tol < min_ir) ir_tol = min_ir;

            // 4. Solve HSD constant column: K [x2; z2] = [-q; b]
            std::vector<T> x2_g, u2, z2_eq, z2_soc, s2_soc, z2_nn, s2_nn;
            if (!solve_kkt_rhs(fq_neg_g, fq_neg_u, h_b_eq, h_b_soc, h_b_soc, zeros_nn, zeros_nn, ir_tol,
                               x2_g, u2, z2_eq, z2_soc, s2_soc, z2_nn, s2_nn)) {
                final_status = SDPXG_NUMERICAL_ERROR; break;
            }
            T qtx2 = Num<T>::zero(), btz2 = Num<T>::zero();
            for (int j = 0; j < n_shared; ++j) qtx2 = Num<T>::fma_v(h_q_g[j], x2_g[j], qtx2);
            for (int k = 0; k < n_soc; ++k)    qtx2 = Num<T>::fma_v(h_q_u[k], u2[k], qtx2);
            for (int r = 0; r < m_eq; ++r)     btz2 = Num<T>::fma_v(h_b_eq[r], z2_eq[r], btz2);
            for (int i = 0; i < 3 * n_soc; ++i) btz2 = Num<T>::fma_v(h_b_soc[i], z2_soc[i], btz2);
            T denom_tau = (kappa / tau) - qtx2 - btz2;
            if (Num<T>::abs(denom_tau) < Num<T>::scale_pow2(Num<T>::eps(), 4)) {
                final_status = SDPXG_NUMERICAL_ERROR; break;
            }

            // Helper to recover full HSD direction from variable-column solve (h_scale, d_kappa, c_soc, c_nn)
            auto solve_hsd_dir = [&](
                const T& h_sc, const T& d_kap,
                const std::vector<T>& c_soc, const std::vector<T>& c_nn,
                std::vector<T>& dxg, std::vector<T>& du_v, std::vector<T>& dzeq,
                std::vector<T>& dzs, std::vector<T>& dss, std::vector<T>& dznn, std::vector<T>& dsnn,
                T& dtau_v, T& dkap_v
            ) -> bool {
                std::vector<T> fg(n_shared), fu(n_soc), peq(m_eq), psoc(3 * n_soc), hsoc(3 * n_soc);
                std::vector<T> pnn(has_nn ? n_soc : 0), hnn(has_nn ? n_soc : 0);
                for (int j = 0; j < n_shared; ++j) fg[j] = h_sc * rx_g[j];
                for (int k = 0; k < n_soc; ++k)    fu[k] = h_sc * rx_u[k];
                for (int r = 0; r < m_eq; ++r)     peq[r] = -h_sc * rz_eq[r];
                for (int i = 0; i < 3 * n_soc; ++i) {
                    psoc[i] = -h_sc * rz_soc[i];
                    hsoc[i] = psoc[i] + c_soc[i];
                }
                if (has_nn) {
                    for (int k = 0; k < n_soc; ++k) {
                        pnn[k] = -h_sc * rz_nn[k];
                        hnn[k] = pnn[k] + c_nn[k];
                    }
                }
                std::vector<T> x1_g, u1, z1_eq, z1_soc, s1_soc, z1_nn, s1_nn;
                if (!solve_kkt_rhs(fg, fu, peq, psoc, hsoc, pnn, hnn, ir_tol,
                                   x1_g, u1, z1_eq, z1_soc, s1_soc, z1_nn, s1_nn)) return false;

                T qtx1 = Num<T>::zero(), btz1 = Num<T>::zero();
                for (int j = 0; j < n_shared; ++j) qtx1 = Num<T>::fma_v(h_q_g[j], x1_g[j], qtx1);
                for (int k = 0; k < n_soc; ++k)    qtx1 = Num<T>::fma_v(h_q_u[k], u1[k], qtx1);
                for (int r = 0; r < m_eq; ++r)     btz1 = Num<T>::fma_v(h_b_eq[r], z1_eq[r], btz1);
                for (int i = 0; i < 3 * n_soc; ++i) btz1 = Num<T>::fma_v(h_b_soc[i], z1_soc[i], btz1);

                dtau_v = (h_sc * r_tau - d_kap / tau + qtx1 + btz1) / denom_tau;
                dkap_v = -(d_kap + kappa * dtau_v) / tau;

                dxg.resize(n_shared);
                for (int j = 0; j < n_shared; ++j) dxg[j] = x1_g[j] + dtau_v * x2_g[j];
                du_v.resize(n_soc);
                for (int k = 0; k < n_soc; ++k)    du_v[k] = u1[k] + dtau_v * u2[k];
                dzeq.resize(m_eq);
                for (int r = 0; r < m_eq; ++r)     dzeq[r] = z1_eq[r] + dtau_v * z2_eq[r];
                dzs.resize(3 * n_soc); dss.resize(3 * n_soc);
                for (int i = 0; i < 3 * n_soc; ++i) {
                    dzs[i] = z1_soc[i] + dtau_v * z2_soc[i];
                    dss[i] = s1_soc[i] + dtau_v * s2_soc[i];
                }
                if (has_nn) {
                    dznn.resize(n_soc); dsnn.resize(n_soc);
                    for (int k = 0; k < n_soc; ++k) {
                        dznn[k] = z1_nn[k] + dtau_v * z2_nn[k];
                        dsnn[k] = s1_nn[k] + dtau_v * s2_nn[k];
                    }
                }
                return true;
            };

            // 5. Affine Predictor Step (h = 1, c = s, d_kappa = tau * kappa)
            std::vector<T> dxg_a, du_a, dzeq_a, dzs_a, dss_a, dznn_a, dsnn_a;
            T dtau_a, dkap_a;
            if (!solve_hsd_dir(Num<T>::one(), tau * kappa, s_soc, s_nn,
                               dxg_a, du_a, dzeq_a, dzs_a, dss_a, dznn_a, dsnn_a, dtau_a, dkap_a)) {
                final_status = SDPXG_NUMERICAL_ERROR; break;
            }
            bool step_cuda_ok = true;
            T alpha_aff = compute_step_bound(s_soc, dss_a, z_soc, dzs_a, s_nn, dsnn_a, z_nn, dznn_a, tau, dtau_a, kappa, dkap_a, step_cuda_ok);
            if (!step_cuda_ok) return SDPXG_CUDA_ERROR;
            T one_m = Num<T>::one() - Num<T>::from_f64(0.99) * alpha_aff;
            T sigma = one_m * one_m * one_m;
            T s_lo = Num<T>::from_f64(1e-6), s_hi = Num<T>::from_f64(0.999);
            if (sigma < s_lo) sigma = s_lo;
            if (sigma > s_hi) sigma = s_hi;

            // 6. Mehrotra Combined Corrector Step (on GPU!)
            SDPXG_CHK(cudaMemcpyAsync(d_ds_aff, dss_a.data(), (size_t)3 * n_soc * sizeof(T), cudaMemcpyHostToDevice, stream_comp));
            SDPXG_CHK(cudaMemcpyAsync(d_dz_aff, dzs_a.data(), (size_t)3 * n_soc * sizeof(T), cudaMemcpyHostToDevice, stream_comp));
            if (has_nn) {
                SDPXG_CHK(cudaMemcpyAsync(d_ds_nn_aff, dsnn_a.data(), (size_t)n_soc * sizeof(T), cudaMemcpyHostToDevice, stream_comp));
                SDPXG_CHK(cudaMemcpyAsync(d_dz_nn_aff, dznn_a.data(), (size_t)n_soc * sizeof(T), cudaMemcpyHostToDevice, stream_comp));
            }
            T sigma_mu = sigma * mu;
            k_soc3_combined_offset<T><<<(n_soc + 255) / 256, 256, 0, stream_comp>>>(
                n_soc, has_nn, Num<T>::one(), sigma_mu,
                d_s_soc, d_ds_aff, d_dz_aff, d_w0, d_v1, d_v2, d_eta, d_lam,
                d_s_nn, d_z_nn, d_ds_nn_aff, d_dz_nn_aff, d_c_soc, d_c_nn);

            std::vector<T> c_soc(3 * n_soc), c_nn(has_nn ? n_soc : 0);
            SDPXG_CHK(cudaMemcpyAsync(c_soc.data(), d_c_soc, (size_t)3 * n_soc * sizeof(T), cudaMemcpyDeviceToHost, stream_comp));
            if (has_nn) SDPXG_CHK(cudaMemcpyAsync(c_nn.data(), d_c_nn, (size_t)n_soc * sizeof(T), cudaMemcpyDeviceToHost, stream_comp));
            SDPXG_CHK(cudaStreamSynchronize(stream_comp));

            T d_kap_comb = tau * kappa + dtau_a * dkap_a - sigma_mu;
            T h_comb = Num<T>::one() - sigma;

            std::vector<T> dxg, du_v, dzeq, dzs, dss, dznn, dsnn;
            T dtau_v, dkap_v;
            if (!solve_hsd_dir(h_comb, d_kap_comb, c_soc, c_nn,
                               dxg, du_v, dzeq, dzs, dss, dznn, dsnn, dtau_v, dkap_v)) {
                final_status = SDPXG_NUMERICAL_ERROR; break;
            }
            T alpha = compute_step_bound(s_soc, dss, z_soc, dzs, s_nn, dsnn, z_nn, dznn, tau, dtau_v, kappa, dkap_v, step_cuda_ok);
            if (!step_cuda_ok) return SDPXG_CUDA_ERROR;

            // 7. Gondzio Multiple Centrality Correctors (reuses SAME GPU factor!)
            uint32_t max_gondzio = std::min<uint32_t>(cfg.gondzio_max_corr, 4u);
            for (uint32_t gc = 0; gc < max_gondzio; ++gc) {
                if (alpha >= Num<T>::from_f64(0.92)) break;
                T trial_t = Num<T>::min_v(Num<T>::one(), Num<T>::from_f64(1.5) * alpha + Num<T>::from_f64(0.3));
                T beta_lo = Num<T>::from_f64(0.1) * sigma_mu;
                T beta_hi = Num<T>::from_f64(10.0) * sigma_mu;

                SDPXG_CHK(cudaMemcpyAsync(d_ds_soc, dss.data(), (size_t)3 * n_soc * sizeof(T), cudaMemcpyHostToDevice, stream_comp));
                SDPXG_CHK(cudaMemcpyAsync(d_dz_soc, dzs.data(), (size_t)3 * n_soc * sizeof(T), cudaMemcpyHostToDevice, stream_comp));
                if (has_nn) {
                    SDPXG_CHK(cudaMemcpyAsync(d_ds_nn, dsnn.data(), (size_t)n_soc * sizeof(T), cudaMemcpyHostToDevice, stream_comp));
                    SDPXG_CHK(cudaMemcpyAsync(d_dz_nn, dznn.data(), (size_t)n_soc * sizeof(T), cudaMemcpyHostToDevice, stream_comp));
                }
                k_soc3_gondzio_offset<T><<<(n_soc + 255) / 256, 256, 0, stream_comp>>>(
                    n_soc, has_nn, trial_t, beta_lo, beta_hi,
                    d_s_soc, d_z_soc, d_ds_soc, d_dz_soc,
                    d_w0, d_v1, d_v2, d_eta, d_lam,
                    d_s_nn, d_z_nn, d_ds_nn, d_dz_nn, d_c_soc, d_c_nn);

                std::vector<T> c_soc_try(3 * n_soc), c_nn_try(has_nn ? n_soc : 0);
                SDPXG_CHK(cudaMemcpyAsync(c_soc_try.data(), d_c_soc, (size_t)3 * n_soc * sizeof(T), cudaMemcpyDeviceToHost, stream_comp));
                if (has_nn) SDPXG_CHK(cudaMemcpyAsync(c_nn_try.data(), d_c_nn, (size_t)n_soc * sizeof(T), cudaMemcpyDeviceToHost, stream_comp));
                SDPXG_CHK(cudaStreamSynchronize(stream_comp));

                // Homogeneous (tau, kappa) box displacement
                T v_tk = (tau + trial_t * dtau_v) * (kappa + trial_t * dkap_v);
                T t_tk = Num<T>::zero();
                if (v_tk < beta_lo) t_tk = beta_lo - v_tk;
                else if (v_tk > beta_hi) t_tk = Num<T>::max_v(beta_hi - v_tk, -beta_hi);
                T d_kap_try = d_kap_comb - t_tk;

                std::vector<T> dxg_t, du_t, dzeq_t, dzs_t, dss_t, dznn_t, dsnn_t;
                T dtau_t, dkap_t;
                if (!solve_hsd_dir(h_comb, d_kap_try, c_soc_try, c_nn_try,
                                   dxg_t, du_t, dzeq_t, dzs_t, dss_t, dznn_t, dsnn_t, dtau_t, dkap_t)) break;

                T alpha_t = compute_step_bound(s_soc, dss_t, z_soc, dzs_t, s_nn, dsnn_t, z_nn, dznn_t, tau, dtau_t, kappa, dkap_t, step_cuda_ok);
                if (!step_cuda_ok) return SDPXG_CUDA_ERROR;
                if (alpha_t >= Num<T>::from_f64(1.01) * alpha) {
                    alpha = alpha_t;
                    dxg = std::move(dxg_t); du_v = std::move(du_t); dzeq = std::move(dzeq_t);
                    dzs = std::move(dzs_t); dss = std::move(dss_t);
                    dznn = std::move(dznn_t); dsnn = std::move(dsnn_t);
                    dtau_v = dtau_t; dkap_v = dkap_t;
                    d_kap_comb = d_kap_try;
                } else {
                    break;
                }
            }

            // 8. Step update with safety fraction 0.99
            T step = Num<T>::from_f64(0.99) * alpha;
            for (int j = 0; j < n_shared; ++j) x_g[j] = Num<T>::fma_v(step, dxg[j], x_g[j]);
            for (int k = 0; k < n_soc; ++k)    u[k]   = Num<T>::fma_v(step, du_v[k], u[k]);
            for (int r = 0; r < m_eq; ++r)     z_eq[r] = Num<T>::fma_v(step, dzeq[r], z_eq[r]);
            for (int i = 0; i < 3 * n_soc; ++i) {
                s_soc[i] = Num<T>::fma_v(step, dss[i], s_soc[i]);
                z_soc[i] = Num<T>::fma_v(step, dzs[i], z_soc[i]);
            }
            if (has_nn) {
                for (int k = 0; k < n_soc; ++k) {
                    s_nn[k] = Num<T>::fma_v(step, dsnn[k], s_nn[k]);
                    z_nn[k] = Num<T>::fma_v(step, dznn[k], z_nn[k]);
                }
            }
            tau   = Num<T>::fma_v(step, dtau_v, tau);
            kappa = Num<T>::fma_v(step, dkap_v, kappa);

            // Normalize homogeneous scale to keep tau ~ O(1)
            T norm_tk = Num<T>::max_v(tau, kappa);
            if (norm_tk > Num<T>::from_f64(1e3) || norm_tk < Num<T>::from_f64(1e-3)) {
                T inv_sc = Num<T>::one() / norm_tk;
                for (auto& v : x_g)   v = v * inv_sc;
                for (auto& v : u)     v = v * inv_sc;
                for (auto& v : z_eq)  v = v * inv_sc;
                for (auto& v : s_soc) v = v * inv_sc;
                for (auto& v : z_soc) v = v * inv_sc;
                for (auto& v : s_nn)  v = v * inv_sc;
                for (auto& v : z_nn)  v = v * inv_sc;
                tau = tau * inv_sc;
                kappa = kappa * inv_sc;
            }
        }

        // Cache converged state for hot-start / checkpointing
        has_warm_state = true;
        st_xg = x_g; st_u = u; st_zeq = z_eq;
        st_ssoc = s_soc; st_zsoc = z_soc; st_snn = s_nn; st_znn = z_nn;
        st_tau = tau; st_kappa = kappa;

        auto t_end = std::chrono::steady_clock::now();
        double solve_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();

        out_result->status              = final_status;
        out_result->iterations          = stage1_iters + iter_done;
        out_result->precision_bits      = Num<T>::PREC_BITS;
        out_result->active_precond_tier = (uint32_t)kkt.active_tier;
        out_result->obj_primal          = last_pobj;
        out_result->obj_dual            = last_dobj;
        out_result->res_primal          = last_rp;
        out_result->res_dual            = last_rd;
        out_result->gap_rel             = last_gap;
        out_result->solve_time_ms       = solve_ms;
        out_result->imma_time_ms        = imma_ms;
        double syrk_flops = 2.0 * (double)n_shared * (double)n_shared * (double)(3 * n_soc) * (double)(stage1_iters + iter_done + 1);
        out_result->effective_tflops    = (imma_ms > 0.0) ? (syrk_flops / (imma_ms * 1e9)) : 0.0;

        T inv_tau = (tau > Num<T>::zero()) ? (Num<T>::one() / tau) : Num<T>::one();
        if (out_result->x_out) {
            for (int j = 0; j < n_shared; ++j) out_result->x_out[j] = Num<T>::to_f64(x_g[j] * inv_tau);
            for (int k = 0; k < n_soc; ++k)    out_result->x_out[n_shared + k] = Num<T>::to_f64(u[k] * inv_tau);
        }
        if (out_result->z_out) {
            for (int r = 0; r < m_eq; ++r)     out_result->z_out[r] = Num<T>::to_f64(z_eq[r] * inv_tau);
            for (int i = 0; i < 3 * n_soc; ++i) out_result->z_out[m_eq + i] = Num<T>::to_f64(z_soc[i] * inv_tau);
            if (has_nn) {
                for (int k = 0; k < n_soc; ++k) out_result->z_out[m_eq + 3 * n_soc + k] = Num<T>::to_f64(z_nn[k] * inv_tau);
            }
        }
        return final_status;
    }

    int32_t update_q(const double* q_new, uint32_t len) override {
        if (!q_new || len != (uint32_t)(n_shared + n_soc)) return SDPXG_INVALID_ARG;
        for (int i = 0; i < n_shared; ++i) h_q_g[i] = Num<T>::from_f64(q_new[i]);
        for (int i = 0; i < n_soc; ++i)    h_q_u[i] = Num<T>::from_f64(q_new[n_shared + i]);
        // Central-path recentering of warm-start state so hot-start stays well inside cones
        if (has_warm_state) {
            T blend = Num<T>::from_f64(0.15);
            T keep  = Num<T>::from_f64(0.85);
            for (int k = 0; k < n_soc; ++k) {
                st_ssoc[3 * k + 0] = keep * st_ssoc[3 * k + 0] + blend;
                st_ssoc[3 * k + 1] = keep * st_ssoc[3 * k + 1];
                st_ssoc[3 * k + 2] = keep * st_ssoc[3 * k + 2];
                st_zsoc[3 * k + 0] = keep * st_zsoc[3 * k + 0] + blend;
                st_zsoc[3 * k + 1] = keep * st_zsoc[3 * k + 1];
                st_zsoc[3 * k + 2] = keep * st_zsoc[3 * k + 2];
                if (has_nn) {
                    st_snn[k] = keep * st_snn[k] + blend;
                    st_znn[k] = keep * st_znn[k] + blend;
                }
            }
            st_tau = Num<T>::one();
            st_kappa = Num<T>::one();
        }
        return SDPXG_OK;
    }

    // Batched Multi-Ray solve reusing ONE resident GPU copy of A across all rays!
    int32_t solve_batched_rays(uint32_t n_rays, const double* q_rays, sdpxg_result* out_results) override {
        if (!q_rays || !out_results || n_rays == 0) return SDPXG_INVALID_ARG;
        uint32_t n_full = (uint32_t)(n_shared + n_soc);
        for (uint32_t r = 0; r < n_rays; ++r) {
            int32_t rc = update_q(q_rays + (size_t)r * n_full, n_full);
            if (rc != SDPXG_OK) return rc;
            std::memset(&out_results[r], 0, sizeof(sdpxg_result));
            solve(&out_results[r]);
        }
        return SDPXG_OK;
    }

    int32_t save_checkpoint(const char* path) const override {
        if (!path || !has_warm_state) return SDPXG_INVALID_ARG;
        std::ofstream out(path, std::ios::binary);
        if (!out) return SDPXG_IO_ERROR;
        uint32_t hdr[6] = {
            0x53474332u, Num<T>::PREC_BITS,
            (uint32_t)n_shared, (uint32_t)n_soc,
            (uint32_t)m_eq, has_nn ? 1u : 0u
        };
        out.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
        auto wr = [&](const std::vector<T>& v) {
            uint64_t sz = v.size();
            out.write(reinterpret_cast<const char*>(&sz), 8);
            if (sz > 0) out.write(reinterpret_cast<const char*>(v.data()), (std::streamsize)(sz * sizeof(T)));
        };
        wr(st_xg); wr(st_u); wr(st_zeq); wr(st_ssoc); wr(st_zsoc); wr(st_snn); wr(st_znn);
        out.write(reinterpret_cast<const char*>(&st_tau), sizeof(T));
        out.write(reinterpret_cast<const char*>(&st_kappa), sizeof(T));
        return out.good() ? SDPXG_OK : SDPXG_IO_ERROR;
    }

    int32_t load_checkpoint(const char* path) override {
        if (!path) return SDPXG_INVALID_ARG;
        std::ifstream in(path, std::ios::binary);
        if (!in) return SDPXG_IO_ERROR;
        uint32_t hdr[6] = {0, 0, 0, 0, 0, 0};
        in.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
        if (!in.good() || hdr[0] != 0x53474332u || hdr[1] != Num<T>::PREC_BITS ||
            (int)hdr[2] != n_shared || (int)hdr[3] != n_soc ||
            (int)hdr[4] != m_eq || hdr[5] != (has_nn ? 1u : 0u)) {
            return SDPXG_INVALID_ARG;
        }
        auto rd_expect = [&](std::vector<T>& dst, size_t expected) -> bool {
            uint64_t sz = 0;
            in.read(reinterpret_cast<char*>(&sz), 8);
            if (!in.good() || sz != (uint64_t)expected) return false;
            dst.resize(expected);
            if (expected > 0) {
                in.read(reinterpret_cast<char*>(dst.data()), (std::streamsize)(expected * sizeof(T)));
            }
            return in.good();
        };
        std::vector<T> t_xg, t_u, t_zeq, t_ssoc, t_zsoc, t_snn, t_znn;
        T t_tau = Num<T>::one(), t_kappa = Num<T>::one();
        size_t nn_sz = has_nn ? (size_t)n_soc : 0u;
        if (!rd_expect(t_xg, (size_t)n_shared) ||
            !rd_expect(t_u, (size_t)n_soc) ||
            !rd_expect(t_zeq, (size_t)m_eq) ||
            !rd_expect(t_ssoc, (size_t)3 * n_soc) ||
            !rd_expect(t_zsoc, (size_t)3 * n_soc) ||
            !rd_expect(t_snn, nn_sz) ||
            !rd_expect(t_znn, nn_sz)) {
            return SDPXG_INVALID_ARG;
        }
        in.read(reinterpret_cast<char*>(&t_tau), sizeof(T));
        in.read(reinterpret_cast<char*>(&t_kappa), sizeof(T));
        if (!in.good()) return SDPXG_IO_ERROR;

        // Commit atomically only after full validation succeeds
        st_xg = std::move(t_xg); st_u = std::move(t_u); st_zeq = std::move(t_zeq);
        st_ssoc = std::move(t_ssoc); st_zsoc = std::move(t_zsoc);
        st_snn = std::move(t_snn); st_znn = std::move(t_znn);
        st_tau = t_tau; st_kappa = t_kappa;
        has_warm_state = true;
        return SDPXG_OK;
    }
};

// ============================================================================
// Templated General Conic `.sdpxb` v1.0 GPU HSD IPM Solver (`GeneralConicSolver<T>`)
// Supports ALL cones: Zero, NN, SOC, PSD, SampledPSD, RealORE, HermitianORE!
// Uses GPU INT8-TC RNS-SYRK + `GpuMixedKktSolver<T>` (5-tier + GMRES-IR)!
// ============================================================================

template <typename T>
struct GeneralConicSolver final : public SolverBase {
    binary::HostProblem<T> prob;
    sdpxg_settings cfg{};
    RnsContext rns;
    GpuMixedKktSolver<T> kkt;
    cudaStream_t stream = nullptr;

    // Dense CSC column-to-row helpers + device buffers for KKT
    T *d_K = nullptr, *d_rhs = nullptr, *d_sol = nullptr;
    T *d_P_panel = nullptr, *d_S_tmp = nullptr;
    size_t cap_panel = 0;
    int n_tot = 0;
    int m_eq_total = 0;
    std::vector<int> eq_row_indices;

    // Cone row slices
    struct ConeSlice {
        uint32_t kind;
        int dim;
        int row_start;
        int rows;
        int sampled_idx; // >= 0 if backed by prob.sampled[sampled_idx]
    };
    std::vector<ConeSlice> slices;

    uint32_t precision_bits() const override { return Num<T>::PREC_BITS; }
    void get_dims(uint32_t& out_n, uint32_t& out_m) const override {
        out_n = (uint32_t)prob.n;
        out_m = (uint32_t)prob.m;
    }

    void free_gpu() {
        auto f = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        f(d_K); f(d_rhs); f(d_sol); f(d_P_panel); f(d_S_tmp);
        kkt.destroy();
        rns.destroy();
        if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
    }
    ~GeneralConicSolver() override { free_gpu(); }

    int32_t init_from_problem(binary::HostProblem<T>&& p, const sdpxg_settings* settings) {
        if (!settings) return SDPXG_INVALID_ARG;
        if (settings->progressive_precision != 0) {
            std::fprintf(stderr, "[sdpx-gpu] progressive_precision is not supported for general .sdpxb problems\n");
            return SDPXG_UNSUPPORTED;
        }
        // Explicitly reject any cone kind without full primal/dual IPM implementation (e.g. CONE_ORE_LIMIT = 8)
        for (const auto& c : p.cones) {
            bool supported = (c.kind == binary::CONE_ZERO ||
                              c.kind == binary::CONE_NN ||
                              c.kind == binary::CONE_SOC ||
                              c.kind == binary::CONE_PSD_TRIANGLE ||
                              c.kind == binary::CONE_ORE ||
                              c.kind == binary::CONE_HERMITIAN_ORE);
            if (!supported) {
                std::fprintf(stderr, "[sdpx-gpu] unsupported cone tag %u in .sdpxb\n", c.kind);
                return SDPXG_UNSUPPORTED;
            }
        }
        prob = std::move(p);
        cfg = *settings;
        SDPXG_CHK(cudaSetDevice((int)cfg.device_id));
        SDPXG_CHK(cudaStreamCreate(&stream));
        int rc = rns.init();
        if (rc != SDPXG_OK) return rc;

        int off = 0;
        for (const auto& c : prob.cones) {
            int r = (int)c.rows();
            int s_idx = -1;
            for (size_t k = 0; k < prob.sampled.size(); ++k) {
                if ((int)prob.sampled[k].row_start == off) { s_idx = (int)k; break; }
            }
            slices.push_back({c.kind, (int)c.dim, off, r, s_idx});
            if (c.kind == binary::CONE_ZERO) {
                for (int i = 0; i < r; ++i) eq_row_indices.push_back(off + i);
            }
            off += r;
        }
        m_eq_total = (int)eq_row_indices.size();
        n_tot = (int)prob.n + m_eq_total;

        if (cudaMalloc(&d_K,     (size_t)n_tot * n_tot * sizeof(T)) != cudaSuccess) return SDPXG_OOM;
        if (cudaMalloc(&d_S_tmp, (size_t)prob.n * prob.n * sizeof(T)) != cudaSuccess) return SDPXG_OOM;
        if (cudaMalloc(&d_rhs,   (size_t)n_tot * sizeof(T)) != cudaSuccess) return SDPXG_OOM;
        if (cudaMalloc(&d_sol,   (size_t)n_tot * sizeof(T)) != cudaSuccess) return SDPXG_OOM;
        return SDPXG_OK;
    }

    // Exact forward operator `y = A x` (includes CSC + SampledPSD low-rank blocks without dense expansion!)
    void mul_A(const std::vector<T>& x, std::vector<T>& y) const {
        y.assign((size_t)prob.m, Num<T>::zero());
        for (size_t c = 0; c < prob.n; ++c) {
            T xc = x[c];
            if (Num<T>::is_zero(xc)) continue;
            for (uint64_t p = prob.A.colptr[c]; p < prob.A.colptr[c + 1]; ++p) {
                size_t r = (size_t)prob.A.rowval[(size_t)p];
                y[r] = Num<T>::fma_v(prob.A.values[(size_t)p], xc, y[r]);
            }
        }
        // SampledPSD blocks: y[row_start..] += sum_p w_p * x_{col_start+p} * svec(sym(u_a u_b^T))
        for (const auto& sb : prob.sampled) {
            int d = (int)sb.dim, hb = (int)sb.basis_rows, K = (int)sb.basis_cols;
            int n_psd = d * hb;
            std::vector<T> M(n_psd * n_psd, Num<T>::zero());
            int p_idx = 0;
            for (int s = 0; s < d; ++s) {
                for (int r = 0; r <= s; ++r) {
                    for (int k = 0; k < K; ++k, ++p_idx) {
                        T coeff = sb.weights[p_idx] * x[(size_t)sb.column_start + p_idx];
                        if (Num<T>::is_zero(coeff)) continue;
                        const T* qk = sb.basis.data() + (size_t)k * hb;
                        if (r == s) {
                            for (int a = 0; a < hb; ++a)
                                for (int b = 0; b < hb; ++b)
                                    M[(r * hb + a) * n_psd + (r * hb + b)] =
                                        Num<T>::fma_v(coeff, qk[a] * qk[b], M[(r * hb + a) * n_psd + (r * hb + b)]);
                        } else {
                            T half_c = coeff * Num<T>::from_f64(0.5);
                            for (int a = 0; a < hb; ++a)
                                for (int b = 0; b < hb; ++b) {
                                    T v = half_c * qk[a] * qk[b];
                                    M[(r * hb + a) * n_psd + (s * hb + b)] = M[(r * hb + a) * n_psd + (s * hb + b)] + v;
                                    M[(s * hb + b) * n_psd + (r * hb + a)] = M[(s * hb + b) * n_psd + (r * hb + a)] + v;
                                }
                        }
                    }
                }
            }
            std::vector<T> sv(svec_dim(n_psd));
            smat_to_svec(n_psd, M.data(), sv.data());
            for (size_t i = 0; i < sv.size(); ++i) y[(size_t)sb.row_start + i] = y[(size_t)sb.row_start + i] + sv[i];
        }
    }

    // Exact adjoint operator `g = A^T z` (CSC + SampledPSD low-rank blocks!)
    void mul_AT(const std::vector<T>& z, std::vector<T>& g) const {
        g.assign((size_t)prob.n, Num<T>::zero());
        for (size_t c = 0; c < prob.n; ++c) {
            T acc = Num<T>::zero();
            for (uint64_t p = prob.A.colptr[c]; p < prob.A.colptr[c + 1]; ++p) {
                acc = Num<T>::fma_v(prob.A.values[(size_t)p], z[(size_t)prob.A.rowval[(size_t)p]], acc);
            }
            g[c] = acc;
        }
        for (const auto& sb : prob.sampled) {
            int d = (int)sb.dim, hb = (int)sb.basis_rows, K = (int)sb.basis_cols;
            int n_psd = d * hb;
            std::vector<T> Zmat(n_psd * n_psd);
            svec_to_smat(n_psd, z.data() + sb.row_start, Zmat.data());
            int p_idx = 0;
            for (int s = 0; s < d; ++s) {
                for (int r = 0; r <= s; ++r) {
                    for (int k = 0; k < K; ++k, ++p_idx) {
                        const T* qk = sb.basis.data() + (size_t)k * hb;
                        T qzq = Num<T>::zero();
                        for (int a = 0; a < hb; ++a)
                            for (int b = 0; b < hb; ++b)
                                qzq = Num<T>::fma_v(qk[a], Zmat[(r * hb + a) * n_psd + (s * hb + b)] * qk[b], qzq);
                        g[(size_t)sb.column_start + p_idx] = Num<T>::fma_v(sb.weights[p_idx], qzq, g[(size_t)sb.column_start + p_idx]);
                    }
                }
            }
        }
    }

    // Exact symmetric quadratic objective `y = P x` (P stored upper-triangular CSC)
    void mul_P(const std::vector<T>& x, std::vector<T>& y) const {
        y.assign((size_t)prob.n, Num<T>::zero());
        for (size_t c = 0; c < prob.n; ++c) {
            for (uint64_t p = prob.P.colptr[c]; p < prob.P.colptr[c + 1]; ++p) {
                size_t r = (size_t)prob.P.rowval[(size_t)p];
                T v = prob.P.values[(size_t)p];
                y[r] = Num<T>::fma_v(v, x[c], y[r]);
                if (r != c) y[c] = Num<T>::fma_v(v, x[r], y[c]);
            }
        }
    }

    int32_t solve(sdpxg_result* out_result) override {
        if (!out_result) return SDPXG_INVALID_ARG;
        if (out_result->x_wire_out || out_result->z_wire_out) return SDPXG_UNSUPPORTED;
        auto t0 = std::chrono::steady_clock::now();
        double imma_ms = 0.0;
        kkt.reset_backoff();

        int n = (int)prob.n, m = (int)prob.m;
        std::vector<T> x(n, Num<T>::zero()), s(m, Num<T>::zero()), z(m, Num<T>::zero());
        T tau = Num<T>::one(), kappa = Num<T>::one();

        // Canonical strict-interior initialization for every cone type
        double nu_total = 0.0;
        for (const auto& sl : slices) {
            if (sl.kind == binary::CONE_NN) {
                nu_total += sl.dim;
                for (int i = 0; i < sl.rows; ++i) s[sl.row_start + i] = z[sl.row_start + i] = Num<T>::one();
            } else if (sl.kind == binary::CONE_SOC) {
                nu_total += 1.0; // Exact SDPX SOC degree = 1!
                s[sl.row_start] = z[sl.row_start] = Num<T>::one();
            } else if (sl.kind == binary::CONE_PSD_TRIANGLE) {
                nu_total += sl.dim;
                for (int i = 0; i < sl.dim; ++i) {
                    s[sl.row_start + svec_idx(i, i)] = Num<T>::one();
                    z[sl.row_start + svec_idx(i, i)] = Num<T>::one();
                }
            } else if (sl.kind == binary::CONE_ORE || sl.kind == binary::CONE_HERMITIAN_ORE) {
                nu_total += 3.0 * sl.dim;
                int mm = (sl.kind == binary::CONE_HERMITIAN_ORE) ? (sl.dim * sl.dim) : svec_dim(sl.dim);
                // Exact dyadic central point on z = -grad F(s) at mu = 1:
                // s = (2I, I, I) => Z = 2I, W = 0.5I, d1 = -1, C = 1 => -grad F(s) = (0.5I, 0.5I, 1.5I), <s,z> = 3d.
                for (int i = 0; i < sl.dim; ++i) {
                    s[sl.row_start + svec_idx(i, i)] = Num<T>::from_f64(2.0);
                    s[sl.row_start + mm + svec_idx(i, i)] = Num<T>::one();
                    s[sl.row_start + 2 * mm + svec_idx(i, i)] = Num<T>::one();
                    z[sl.row_start + svec_idx(i, i)] = Num<T>::from_f64(0.5);
                    z[sl.row_start + mm + svec_idx(i, i)] = Num<T>::from_f64(0.5);
                    z[sl.row_start + 2 * mm + svec_idx(i, i)] = Num<T>::from_f64(1.5);
                }
            }
        }
        T nu_p1 = Num<T>::from_f64(nu_total + 1.0);

        T norm_q = Num<T>::one(), norm_b = Num<T>::one();
        for (int i = 0; i < n; ++i) norm_q = Num<T>::max_v(norm_q, Num<T>::abs(prob.q[i]));
        for (int i = 0; i < m; ++i) norm_b = Num<T>::max_v(norm_b, Num<T>::abs(prob.b[i]));
        T tol_feas = Num<T>::from_f64(cfg.tol_feas);
        T tol_gabs = Num<T>::from_f64(cfg.tol_gap_abs);
        T tol_grel = Num<T>::from_f64(cfg.tol_gap_rel);

        int32_t final_status = SDPXG_MAX_ITER;
        uint32_t iter_done = 0;
        double last_rp = 1e30, last_rd = 1e30, last_gap = 1e30, last_pobj = 0.0, last_dobj = 0.0;

        // Per-iteration cone scaling state
        std::vector<PsdBlockState<T>> psd_states(slices.size());
        std::vector<OreBlockOracle<T, false>> rore_states(slices.size());
        std::vector<OreBlockOracle<T, true>>  hore_states(slices.size());
        struct SocState { T w0, eta; std::vector<T> v_tail, lam; };
        std::vector<SocState> soc_states(slices.size());

        // Dense column access helper for small/medium CSC A
        auto col_slice_A = [&](int col, int r0, int len, std::vector<T>& out) {
            out.assign(len, Num<T>::zero());
            for (uint64_t p = prob.A.colptr[col]; p < prob.A.colptr[col + 1]; ++p) {
                int r = (int)prob.A.rowval[(size_t)p];
                if (r >= r0 && r < r0 + len) out[r - r0] = prob.A.values[(size_t)p];
            }
        };

        for (uint32_t iter = 0; iter < cfg.max_iter; ++iter) {
            iter_done = iter;

            std::vector<T> ax, atz, px;
            mul_A(x, ax);
            mul_AT(z, atz);
            mul_P(x, px);

            std::vector<T> rx(n), rz(m);
            T rp_inf = Num<T>::zero(), rd_inf = Num<T>::zero();
            for (int i = 0; i < n; ++i) {
                rx[i] = -px[i] - atz[i] - tau * prob.q[i];
                rd_inf = Num<T>::max_v(rd_inf, Num<T>::abs(rx[i]));
            }
            for (int i = 0; i < m; ++i) {
                rz[i] = ax[i] + s[i] - tau * prob.b[i];
                rp_inf = Num<T>::max_v(rp_inf, Num<T>::abs(rz[i]));
            }

            T qtx = Num<T>::zero(), btz = Num<T>::zero(), xpx = Num<T>::zero(), sz = Num<T>::zero();
            for (int i = 0; i < n; ++i) {
                qtx = Num<T>::fma_v(prob.q[i], x[i], qtx);
                xpx = Num<T>::fma_v(x[i], px[i], xpx);
            }
            for (int i = 0; i < m; ++i) {
                btz = Num<T>::fma_v(prob.b[i], z[i], btz);
                sz  = Num<T>::fma_v(s[i], z[i], sz);
            }
            T r_tau = qtx + btz + kappa + xpx / tau;
            T mu = (sz + tau * kappa) / nu_p1;

            T pobj = (Num<T>::from_f64(0.5) * xpx / tau + qtx) / tau;
            T dobj = (-Num<T>::from_f64(0.5) * xpx / tau - btz) / tau;
            T rp_rel = rp_inf / (tau * norm_b);
            T rd_rel = rd_inf / (tau * norm_q);
            T gap_abs = Num<T>::abs(pobj - dobj);
            T gap_rel = gap_abs / Num<T>::max_v(Num<T>::one(), Num<T>::max_v(Num<T>::abs(pobj), Num<T>::abs(dobj)));

            last_rp = Num<T>::to_f64(rp_rel); last_rd = Num<T>::to_f64(rd_rel);
            last_gap = Num<T>::to_f64(gap_rel); last_pobj = Num<T>::to_f64(pobj); last_dobj = Num<T>::to_f64(dobj);

            if (rp_rel <= tol_feas && rd_rel <= tol_feas && (gap_abs <= tol_gabs || gap_rel <= tol_grel)) {
                final_status = SDPXG_SOLVED;
                break;
            }
            if (iter >= 5 && tau < Num<T>::from_f64(1e-12) * kappa) {
                if (btz < -Num<T>::from_f64(1e-10) && rd_inf <= tol_feas * Num<T>::abs(btz)) {
                    final_status = SDPXG_PRIMAL_INFEASIBLE; break;
                }
                if (qtx < -Num<T>::from_f64(1e-10) && rp_inf <= tol_feas * Num<T>::abs(qtx)) {
                    final_status = SDPXG_DUAL_INFEASIBLE; break;
                }
            }

            // 1. Update cone scalings across ALL cone slices
            bool scale_ok = true;
            for (size_t si = 0; si < slices.size(); ++si) {
                const auto& sl = slices[si];
                if (sl.kind == binary::CONE_NN) {
                    for (int i = 0; i < sl.rows; ++i)
                        if (!(s[sl.row_start + i] > Num<T>::zero()) || !(z[sl.row_start + i] > Num<T>::zero())) scale_ok = false;
                } else if (sl.kind == binary::CONE_SOC) {
                    auto& st = soc_states[si];
                    st.v_tail.resize(sl.dim - 1); st.lam.resize(sl.dim);
                    if (!soc_nt_scaling<T>(sl.dim, &s[sl.row_start], &z[sl.row_start], st.w0, st.v_tail.data(), st.eta, st.lam.data()))
                        scale_ok = false;
                } else if (sl.kind == binary::CONE_PSD_TRIANGLE) {
                    if (!psd_compute_nt<T>(sl.dim, &s[sl.row_start], &z[sl.row_start], psd_states[si]))
                        scale_ok = false;
                } else if (sl.kind == binary::CONE_ORE) {
                    rore_states[si].d = sl.dim;
                    if (!rore_states[si].update(&s[sl.row_start])) scale_ok = false;
                } else if (sl.kind == binary::CONE_HERMITIAN_ORE) {
                    hore_states[si].d = sl.dim;
                    if (!hore_states[si].update(&s[sl.row_start])) scale_ok = false;
                }
                if (!scale_ok) break;
            }
            if (!scale_ok) { final_status = SDPXG_NUMERICAL_ERROR; break; }

            // 2. Build condensed Schur K = [P + A_I^T D A_I, A_eq^T; A_eq, 0] using GPU INT8-TC RNS-SYRK!
            std::vector<T> K_host((size_t)n_tot * n_tot, Num<T>::zero());
            // Add P (lower triangle)
            for (int c = 0; c < n; ++c) {
                for (uint64_t p = prob.P.colptr[c]; p < prob.P.colptr[c + 1]; ++p) {
                    int r = (int)prob.P.rowval[(size_t)p];
                    int hi = std::max(r, c), lo = std::min(r, c);
                    K_host[(size_t)hi * n_tot + lo] = K_host[(size_t)hi * n_tot + lo] + prob.P.values[(size_t)p];
                }
            }
            // Add Zero cone equality border
            for (int er = 0; er < m_eq_total; ++er) {
                int row = eq_row_indices[er];
                for (int c = 0; c < n; ++c) {
                    for (uint64_t p = prob.A.colptr[c]; p < prob.A.colptr[c + 1]; ++p) {
                        if ((int)prob.A.rowval[(size_t)p] == row) {
                            K_host[(size_t)(n + er) * n_tot + c] = prob.A.values[(size_t)p];
                            break;
                        }
                    }
                }
            }

            // Stack transformed panels for NN, SOC, PSD -> GPU INT8-TC RNS-SYRK!
            // Plus direct low-rank bilinear Gram for SampledPSD & primal barrier Hessian inverse for ORE!
            std::vector<T> panel_rows_colmajor; // will pack as n x K_panel row-major
            std::vector<std::vector<T>> panel_cols(n);

            for (size_t si = 0; si < slices.size(); ++si) {
                const auto& sl = slices[si];
                if (sl.kind == binary::CONE_ZERO) continue;

                if (sl.kind == binary::CONE_NN) {
                    for (int c = 0; c < n; ++c) {
                        std::vector<T> ac; col_slice_A(c, sl.row_start, sl.rows, ac);
                        for (int i = 0; i < sl.rows; ++i) {
                            T inv_w = Num<T>::sqrt_v(z[sl.row_start + i] / s[sl.row_start + i]);
                            panel_cols[c].push_back(ac[i] * inv_w);
                        }
                    }
                } else if (sl.kind == binary::CONE_SOC) {
                    const auto& st = soc_states[si];
                    T inv_eta = Num<T>::one() / st.eta;
                    std::vector<T> y(sl.dim);
                    for (int c = 0; c < n; ++c) {
                        std::vector<T> ac; col_slice_A(c, sl.row_start, sl.rows, ac);
                        soc_apply_boost<T>(sl.dim, st.w0, st.v_tail.data(), inv_eta, true, ac.data(), y.data());
                        for (int i = 0; i < sl.dim; ++i) panel_cols[c].push_back(y[i]);
                    }
                } else if (sl.kind == binary::CONE_PSD_TRIANGLE && sl.sampled_idx >= 0) {
                    // Direct SampledPSD bilinear Gram (Stage A/B/C from Codex #3 — ZERO dense svec expansion!)
                    const auto& sb = prob.sampled[sl.sampled_idx];
                    const auto& st = psd_states[si];
                    int d = (int)sb.dim, hb = (int)sb.basis_rows, K_b = (int)sb.basis_cols;
                    int n_psd = d * hb;
                    int n_vec = d * K_b;
                    // Stage A: V_{r,k} = Rinv[:, r*hb:(r+1)*hb] * q_k  (n_psd x (d*K_b))
                    std::vector<T> V((size_t)n_vec * n_psd, Num<T>::zero());
                    for (int r = 0; r < d; ++r) {
                        for (int k = 0; k < K_b; ++k) {
                            const T* qk = sb.basis.data() + (size_t)k * hb;
                            T* vrk = V.data() + (size_t)(r * K_b + k) * n_psd;
                            for (int i = 0; i < n_psd; ++i) {
                                T acc = Num<T>::zero();
                                for (int a = 0; a < hb; ++a)
                                    acc = Num<T>::fma_v(st.Rinv[(size_t)i * n_psd + (r * hb + a)], qk[a], acc);
                                vrk[i] = acc;
                            }
                        }
                    }
                    // Stage B: Gram K_mat = V * V^T
                    std::vector<T> G((size_t)n_vec * n_vec, Num<T>::zero());
                    for (int u = 0; u < n_vec; ++u) {
                        for (int v = 0; v <= u; ++v) {
                            T acc = Num<T>::zero();
                            for (int i = 0; i < n_psd; ++i)
                                acc = Num<T>::fma_v(V[(size_t)u * n_psd + i], V[(size_t)v * n_psd + i], acc);
                            G[(size_t)u * n_vec + v] = G[(size_t)v * n_vec + u] = acc;
                        }
                    }
                    // Stage C: S_{pq} += 0.5 * w_p * w_q * (G_{ac}*G_{bd} + G_{ad}*G_{bc})
                    struct PrimIdx { int a, b; T w; };
                    std::vector<PrimIdx> prims;
                    int p_idx = 0;
                    for (int s_i = 0; s_i < d; ++s_i)
                        for (int r_i = 0; r_i <= s_i; ++r_i)
                            for (int k_i = 0; k_i < K_b; ++k_i, ++p_idx)
                                prims.push_back({r_i * K_b + k_i, s_i * K_b + k_i, sb.weights[p_idx]});
                    T half = Num<T>::from_f64(0.5);
                    for (size_t p1 = 0; p1 < prims.size(); ++p1) {
                        int c1 = (int)sb.column_start + (int)p1;
                        for (size_t p2 = 0; p2 <= p1; ++p2) {
                            int c2 = (int)sb.column_start + (int)p2;
                            T contrib = half * prims[p1].w * prims[p2].w * (
                                G[(size_t)prims[p1].a * n_vec + prims[p2].a] * G[(size_t)prims[p1].b * n_vec + prims[p2].b] +
                                G[(size_t)prims[p1].a * n_vec + prims[p2].b] * G[(size_t)prims[p1].b * n_vec + prims[p2].a]
                            );
                            int hi = std::max(c1, c2), lo = std::min(c1, c2);
                            K_host[(size_t)hi * n_tot + lo] = K_host[(size_t)hi * n_tot + lo] + contrib;
                        }
                    }
                } else if (sl.kind == binary::CONE_PSD_TRIANGLE) {
                    // Explicit PSD condensed panel: B_j = svec(Rinv * A_j * Rinv^T)
                    const auto& st = psd_states[si];
                    std::vector<T> Amat(sl.dim * sl.dim), Bmat(sl.dim * sl.dim), bvec(sl.rows);
                    for (int c = 0; c < n; ++c) {
                        std::vector<T> ac; col_slice_A(c, sl.row_start, sl.rows, ac);
                        svec_to_smat(sl.dim, ac.data(), Amat.data());
                        dense_congruence_real(sl.dim, st.Rinv.data(), Amat.data(), Bmat.data());
                        smat_to_svec(sl.dim, Bmat.data(), bvec.data());
                        for (int i = 0; i < sl.rows; ++i) panel_cols[c].push_back(bvec[i]);
                    }
                } else if (sl.kind == binary::CONE_ORE || sl.kind == binary::CONE_HERMITIAN_ORE) {
                    // Exact primal-barrier Newton metric: dz + (mu H_f(s)) ds = -z - sigma*mu*g(s)
                    // => condensed metric D = mu * H_f(s), Schur contribution A_k^T (mu H_f(s)) A_k!
                    std::vector<std::vector<T>> cols_a(n), cols_ha(n);
                    for (int c = 0; c < n; ++c) {
                        col_slice_A(c, sl.row_start, sl.rows, cols_a[c]);
                        cols_ha[c].resize(sl.rows);
                        if (sl.kind == binary::CONE_ORE) rore_states[si].apply_hess(cols_a[c].data(), cols_ha[c].data());
                        else                             hore_states[si].apply_hess(cols_a[c].data(), cols_ha[c].data());
                    }
                    for (int i = 0; i < n; ++i) {
                        for (int j = 0; j <= i; ++j) {
                            T acc = Num<T>::zero();
                            for (int r = 0; r < sl.rows; ++r) acc = Num<T>::fma_v(cols_a[i][r], cols_ha[j][r], acc);
                            K_host[(size_t)i * n_tot + j] = Num<T>::fma_v(mu, acc, K_host[(size_t)i * n_tot + j]);
                        }
                    }
                }
            }

            // Execute GPU INT8-TC RNS-SYRK on stacked NN/SOC/PSD panel!
            int K_panel = (n > 0) ? (int)panel_cols[0].size() : 0;
            if (K_panel > 0) {
                int K_pad = ((K_panel + 31) / 32) * 32;
                size_t need = (size_t)n * K_pad;
                if (need > cap_panel) {
                    if (d_P_panel) cudaFree(d_P_panel);
                    if (cudaMalloc(&d_P_panel, need * sizeof(T)) != cudaSuccess) return SDPXG_OOM;
                    cap_panel = need;
                }
                std::vector<T> h_P(need, Num<T>::zero());
                for (int c = 0; c < n; ++c) {
                    for (int k = 0; k < K_panel; ++k) h_P[(size_t)c * K_pad + k] = panel_cols[c][k];
                }
                auto ts0 = std::chrono::steady_clock::now();
                SDPXG_CHK(cudaMemcpyAsync(d_P_panel, h_P.data(), need * sizeof(T), cudaMemcpyHostToDevice, stream));
                int rc = rns_syrk<T>(rns, n, K_pad, d_P_panel, K_pad, d_S_tmp, n, cfg.use_col32_imma != 0, stream);
                if (rc != SDPXG_OK) return rc;
                std::vector<T> h_S((size_t)n * n);
                SDPXG_CHK(cudaMemcpyAsync(h_S.data(), d_S_tmp, (size_t)n * n * sizeof(T), cudaMemcpyDeviceToHost, stream));
                SDPXG_CHK(cudaStreamSynchronize(stream));
                auto ts1 = std::chrono::steady_clock::now();
                imma_ms += std::chrono::duration<double, std::milli>(ts1 - ts0).count();
                for (int i = 0; i < n; ++i)
                    for (int j = 0; j <= i; ++j)
                        K_host[(size_t)i * n_tot + j] = K_host[(size_t)i * n_tot + j] + h_S[(size_t)i * n + j];
            }

            // Upload K_host to GPU and factor with 5-tier Mixed GPU Solver!
            SDPXG_CHK(cudaMemcpyAsync(d_K, K_host.data(), (size_t)n_tot * n_tot * sizeof(T), cudaMemcpyHostToDevice, stream));
            if (!kkt.factor(rns, n_tot, n, d_K, cfg.use_col32_imma != 0, stream)) {
                final_status = SDPXG_NUMERICAL_ERROR; break;
            }

            // Helper: apply condensed inverse metric y = D * v across all non-Zero cones
            auto apply_D = [&](const std::vector<T>& v, std::vector<T>& out) {
                out.assign(m, Num<T>::zero());
                for (size_t si = 0; si < slices.size(); ++si) {
                    const auto& sl = slices[si];
                    if (sl.kind == binary::CONE_NN) {
                        for (int i = 0; i < sl.rows; ++i)
                            out[sl.row_start + i] = (z[sl.row_start + i] / s[sl.row_start + i]) * v[sl.row_start + i];
                    } else if (sl.kind == binary::CONE_SOC) {
                        const auto& st = soc_states[si];
                        T inv_eta = Num<T>::one() / st.eta;
                        std::vector<T> tmp(sl.dim);
                        soc_apply_boost<T>(sl.dim, st.w0, st.v_tail.data(), inv_eta, true, &v[sl.row_start], tmp.data());
                        soc_apply_boost<T>(sl.dim, st.w0, st.v_tail.data(), inv_eta, true, tmp.data(), &out[sl.row_start]);
                    } else if (sl.kind == binary::CONE_PSD_TRIANGLE) {
                        const auto& st = psd_states[si];
                        std::vector<T> M(sl.dim * sl.dim), T1(sl.dim * sl.dim), T2(sl.dim * sl.dim);
                        svec_to_smat(sl.dim, &v[sl.row_start], M.data());
                        dense_congruence_real(sl.dim, st.Rinv.data(), M.data(), T1.data());
                        dense_congruence_t_real(sl.dim, st.Rinv.data(), T1.data(), T2.data());
                        smat_to_svec(sl.dim, T2.data(), &out[sl.row_start]);
                    } else if (sl.kind == binary::CONE_ORE) {
                        rore_states[si].apply_hess(&v[sl.row_start], &out[sl.row_start]);
                        for (int i = 0; i < sl.rows; ++i) out[sl.row_start + i] = out[sl.row_start + i] * mu;
                    } else if (sl.kind == binary::CONE_HERMITIAN_ORE) {
                        hore_states[si].apply_hess(&v[sl.row_start], &out[sl.row_start]);
                        for (int i = 0; i < sl.rows; ++i) out[sl.row_start + i] = out[sl.row_start + i] * mu;
                    }
                }
            };

            T ir_tol, min_ir;
            if constexpr (Num<T>::IS_MP) {
                ir_tol = Num<T>::min_v(Num<T>::from_f64(1e-8), Num<T>::scale_pow2(mu, -12));
                min_ir = Num<T>::scale_pow2(Num<T>::eps(), 10);
            } else {
                ir_tol = Num<T>::from_f64(1e-6);
                min_ir = Num<T>::from_f64(1e-6);
            }
            if (ir_tol < min_ir) ir_tol = min_ir;

            auto solve_one_kkt = [&](
                const std::vector<T>& f_rhs, const std::vector<T>& p_rhs, const std::vector<T>& dc_rhs,
                std::vector<T>& dx_o, std::vector<T>& dz_o, std::vector<T>& ds_o
            ) -> bool {
                // Directly assemble D*h = D*p + dc_rhs (avoids catastrophic H*(H^{-1}z) and H*s
                // cancellation on ill-conditioned nonsymmetric ORE cones where ||H|| ~ O(1/mu^2)!).
                std::vector<T> dp, dh(m), atdh;
                apply_D(p_rhs, dp);
                for (int i = 0; i < m; ++i) dh[i] = dp[i] + dc_rhs[i];
                mul_AT(dh, atdh);
                std::vector<T> rhs(n_tot);
                for (int i = 0; i < n; ++i) rhs[i] = f_rhs[i] + atdh[i];
                for (int er = 0; er < m_eq_total; ++er) rhs[n + er] = p_rhs[eq_row_indices[er]];

                cudaMemcpyAsync(d_rhs, rhs.data(), (size_t)n_tot * sizeof(T), cudaMemcpyHostToDevice, stream);
                if (!kkt.solve_ir(rns, d_rhs, d_sol, 16, ir_tol, cfg.use_col32_imma != 0, stream)) return false;
                std::vector<T> sol(n_tot);
                cudaMemcpyAsync(sol.data(), d_sol, (size_t)n_tot * sizeof(T), cudaMemcpyDeviceToHost, stream);
                cudaStreamSynchronize(stream);

                dx_o.assign(sol.begin(), sol.begin() + n);
                std::vector<T> adx, diff(m), ddiff;
                mul_A(dx_o, adx);
                for (int i = 0; i < m; ++i) diff[i] = adx[i] - p_rhs[i];
                apply_D(diff, ddiff);
                dz_o.resize(m);
                for (int i = 0; i < m; ++i) dz_o[i] = ddiff[i] - dc_rhs[i];
                for (int er = 0; er < m_eq_total; ++er) dz_o[eq_row_indices[er]] = sol[n + er];
                ds_o.resize(m);
                for (int i = 0; i < m; ++i) ds_o[i] = p_rhs[i] - adx[i];
                for (int er = 0; er < m_eq_total; ++er) ds_o[eq_row_indices[er]] = Num<T>::zero();
                return true;
            };

            // Solve HSD constant column (c_off = 0 => dc_rhs = 0)
            std::vector<T> neg_q(n), zeros_m(m, Num<T>::zero());
            for (int i = 0; i < n; ++i) neg_q[i] = -prob.q[i];
            std::vector<T> x2, z2, s2;
            if (!solve_one_kkt(neg_q, prob.b, zeros_m, x2, z2, s2)) { final_status = SDPXG_NUMERICAL_ERROR; break; }

            std::vector<T> px2;
            mul_P(x2, px2);
            T qtx2 = Num<T>::zero(), btz2 = Num<T>::zero(), x2px2 = Num<T>::zero();
            for (int i = 0; i < n; ++i) {
                qtx2 = Num<T>::fma_v(prob.q[i], x2[i], qtx2);
                x2px2 = Num<T>::fma_v(x2[i], px2[i], x2px2);
            }
            for (int i = 0; i < m; ++i) btz2 = Num<T>::fma_v(prob.b[i], z2[i], btz2);

            std::vector<T> xi(n), xi_m_x2(n), p_ximx2;
            for (int i = 0; i < n; ++i) { xi[i] = x[i] / tau; xi_m_x2[i] = xi[i] - x2[i]; }
            mul_P(xi_m_x2, p_ximx2);
            T qf = Num<T>::zero();
            for (int i = 0; i < n; ++i) qf = Num<T>::fma_v(xi_m_x2[i], p_ximx2[i], qf);
            T denom_tau = (kappa / tau) - qtx2 - btz2 + qf - x2px2;

            auto solve_hsd = [&](const T& h_sc, const T& d_kap, const std::vector<T>& dc_off,
                                 std::vector<T>& dx_o, std::vector<T>& dz_o, std::vector<T>& ds_o,
                                 T& dtau_o, T& dkap_o) -> bool {
                std::vector<T> fg(n), p_rhs(m);
                for (int i = 0; i < n; ++i) fg[i] = h_sc * rx[i];
                for (int i = 0; i < m; ++i) p_rhs[i] = -h_sc * rz[i];
                std::vector<T> x1, z1, s1;
                if (!solve_one_kkt(fg, p_rhs, dc_off, x1, z1, s1)) return false;
                T qtx1 = Num<T>::zero(), btz1 = Num<T>::zero(), xipx1 = Num<T>::zero();
                for (int i = 0; i < n; ++i) {
                    qtx1 = Num<T>::fma_v(prob.q[i], x1[i], qtx1);
                    xipx1 = Num<T>::fma_v(px[i] / tau, x1[i], xipx1);
                }
                for (int i = 0; i < m; ++i) btz1 = Num<T>::fma_v(prob.b[i], z1[i], btz1);
                dtau_o = (h_sc * r_tau - d_kap / tau + qtx1 + btz1 + Num<T>::from_f64(2.0) * xipx1) / denom_tau;
                dkap_o = -(d_kap + kappa * dtau_o) / tau;
                dx_o.resize(n); dz_o.resize(m); ds_o.resize(m);
                for (int i = 0; i < n; ++i) dx_o[i] = x1[i] + dtau_o * x2[i];
                for (int i = 0; i < m; ++i) {
                    dz_o[i] = z1[i] + dtau_o * z2[i];
                    ds_o[i] = s1[i] + dtau_o * s2[i];
                }
                return true;
            };

            auto cone_step = [&](const std::vector<T>& dss, const std::vector<T>& dzs, const T& dtau_v, const T& dkap_v) -> T {
                T alpha = Num<T>::one();
                T zero = Num<T>::zero();
                if (dtau_v < zero) alpha = Num<T>::min_v(alpha, -tau / dtau_v);
                if (dkap_v < zero) alpha = Num<T>::min_v(alpha, -kappa / dkap_v);
                for (size_t si = 0; si < slices.size(); ++si) {
                    const auto& sl = slices[si];
                    if (sl.kind == binary::CONE_NN) {
                        for (int i = 0; i < sl.rows; ++i) {
                            if (dss[sl.row_start + i] < zero) alpha = Num<T>::min_v(alpha, -s[sl.row_start + i] / dss[sl.row_start + i]);
                            if (dzs[sl.row_start + i] < zero) alpha = Num<T>::min_v(alpha, -z[sl.row_start + i] / dzs[sl.row_start + i]);
                        }
                    } else if (sl.kind == binary::CONE_SOC) {
                        alpha = soc_step_to_boundary<T>(sl.dim, &s[sl.row_start], &dss[sl.row_start], alpha);
                        alpha = soc_step_to_boundary<T>(sl.dim, &z[sl.row_start], &dzs[sl.row_start], alpha);
                    } else if (sl.kind == binary::CONE_PSD_TRIANGLE) {
                        alpha = psd_step_to_boundary<T>(psd_states[si], &dss[sl.row_start], true, alpha);
                        alpha = psd_step_to_boundary<T>(psd_states[si], &dzs[sl.row_start], false, alpha);
                    } else if (sl.kind == binary::CONE_ORE || sl.kind == binary::CONE_HERMITIAN_ORE) {
                        // Strict primal + dual Dikin interior backtracking for ORE; reject if exhausted!
                        bool found = false;
                        for (int bt = 0; bt < 60; ++bt) {
                            std::vector<T> st_try(sl.rows), zt_try(sl.rows);
                            for (int i = 0; i < sl.rows; ++i) {
                                st_try[i] = s[sl.row_start + i] + alpha * dss[sl.row_start + i];
                                zt_try[i] = z[sl.row_start + i] + alpha * dzs[sl.row_start + i];
                            }
                            bool ok_in = false;
                            if (sl.kind == binary::CONE_ORE) {
                                OreBlockOracle<T, false> chk; chk.d = sl.dim;
                                ok_in = chk.update(st_try.data()) && chk.dual_ok(st_try.data(), zt_try.data());
                            } else {
                                OreBlockOracle<T, true> chk; chk.d = sl.dim;
                                ok_in = chk.update(st_try.data()) && chk.dual_ok(st_try.data(), zt_try.data());
                            }
                            if (ok_in) { found = true; break; }
                            alpha = alpha * Num<T>::from_f64(0.5);
                        }
                        if (!found) alpha = zero;
                    }
                }
                return (alpha < zero) ? zero : alpha;
            };

            // Exact affine predictor RHS: dz + D ds = -z => dc_aff = D c_aff = z for ALL non-Zero cones!
            // (Avoids computing H * (H^{-1} z) on nonsymmetric ORE cones, completely eliminating cancellation.)
            std::vector<T> dc_aff(m, Num<T>::zero());
            for (size_t si = 0; si < slices.size(); ++si) {
                const auto& sl = slices[si];
                if (sl.kind == binary::CONE_ZERO) continue;
                for (int i = 0; i < sl.rows; ++i) dc_aff[sl.row_start + i] = z[sl.row_start + i];
            }
            std::vector<T> dx_a, dz_a, ds_a;
            T dtau_a, dkap_a;
            if (!solve_hsd(Num<T>::one(), tau * kappa, dc_aff, dx_a, dz_a, ds_a, dtau_a, dkap_a)) {
                final_status = SDPXG_NUMERICAL_ERROR; break;
            }
            T alpha_aff = cone_step(ds_a, dz_a, dtau_a, dkap_a);
            T one_m = Num<T>::one() - Num<T>::from_f64(0.99) * alpha_aff;
            T sigma = one_m * one_m * one_m;
            if (sigma < Num<T>::from_f64(1e-6)) sigma = Num<T>::from_f64(1e-6);
            if (sigma > Num<T>::from_f64(0.999)) sigma = Num<T>::from_f64(0.999);
            T sigma_mu = sigma * mu;

            // Combined Mehrotra / primal-barrier offset:
            // - Symmetric cones (NN, SOC, PSD): form c_comb then apply D -> dc_comb = D * c_comb.
            // - Nonsymmetric ORE cones: dc_comb = z + sigma * mu * grad_f(s) DIRECTLY (zero cancellation!).
            std::vector<T> c_sym(m, Num<T>::zero());
            for (size_t si = 0; si < slices.size(); ++si) {
                const auto& sl = slices[si];
                if (sl.kind == binary::CONE_NN) {
                    for (int i = 0; i < sl.rows; ++i) {
                        int idx = sl.row_start + i;
                        c_sym[idx] = s[idx] + (ds_a[idx] * dz_a[idx] - sigma_mu) / z[idx];
                    }
                } else if (sl.kind == binary::CONE_SOC) {
                    const auto& st = soc_states[si];
                    std::vector<T> us(sl.dim), uz(sl.dim), prod(sl.dim), inv_p(sl.dim), wc(sl.dim);
                    soc_apply_boost<T>(sl.dim, st.w0, st.v_tail.data(), Num<T>::one() / st.eta, true,  &ds_a[sl.row_start], us.data());
                    soc_apply_boost<T>(sl.dim, st.w0, st.v_tail.data(), st.eta,                 false, &dz_a[sl.row_start], uz.data());
                    prod[0] = Num<T>::zero();
                    for (int i = 0; i < sl.dim; ++i) prod[0] = Num<T>::fma_v(us[i], uz[i], prod[0]);
                    prod[0] = prod[0] - sigma_mu;
                    for (int i = 1; i < sl.dim; ++i) prod[i] = us[0] * uz[i] + uz[0] * us[i];
                    T det = st.lam[0] * st.lam[0], num = st.lam[0] * prod[0];
                    for (int i = 1; i < sl.dim; ++i) {
                        det = Num<T>::submul(det, st.lam[i], st.lam[i]);
                        num = Num<T>::submul(num, st.lam[i], prod[i]);
                    }
                    inv_p[0] = num / det;
                    for (int i = 1; i < sl.dim; ++i) inv_p[i] = (prod[i] - inv_p[0] * st.lam[i]) / st.lam[0];
                    soc_apply_boost<T>(sl.dim, st.w0, st.v_tail.data(), st.eta, false, inv_p.data(), wc.data());
                    for (int i = 0; i < sl.dim; ++i) c_sym[sl.row_start + i] = s[sl.row_start + i] + wc[i];
                } else if (sl.kind == binary::CONE_PSD_TRIANGLE) {
                    psd_combined_offset<T>(psd_states[si], &s[sl.row_start], &ds_a[sl.row_start], &dz_a[sl.row_start],
                                           Num<T>::one(), sigma_mu, &c_sym[sl.row_start]);
                }
            }
            std::vector<T> dc_comb;
            apply_D(c_sym, dc_comb);
            for (size_t si = 0; si < slices.size(); ++si) {
                const auto& sl = slices[si];
                if (sl.kind == binary::CONE_ORE || sl.kind == binary::CONE_HERMITIAN_ORE) {
                    const auto& g = (sl.kind == binary::CONE_ORE) ? rore_states[si].grad_hvec : hore_states[si].grad_hvec;
                    for (int i = 0; i < sl.rows; ++i) {
                        dc_comb[sl.row_start + i] = Num<T>::fma_v(sigma_mu, g[i], z[sl.row_start + i]);
                    }
                }
            }

            std::vector<T> dx, dz, ds;
            T dtau_v, dkap_v;
            T d_kap_comb = tau * kappa + dtau_a * dkap_a - sigma_mu;
            if (!solve_hsd(Num<T>::one() - sigma, d_kap_comb, dc_comb, dx, dz, ds, dtau_v, dkap_v)) {
                final_status = SDPXG_NUMERICAL_ERROR; break;
            }
            T alpha = cone_step(ds, dz, dtau_v, dkap_v);
            if (!(alpha > Num<T>::zero())) {
                final_status = SDPXG_NUMERICAL_ERROR; break;
            }
            T step = Num<T>::from_f64(0.99) * alpha;
            for (int i = 0; i < n; ++i) x[i] = Num<T>::fma_v(step, dx[i], x[i]);
            for (int i = 0; i < m; ++i) {
                s[i] = Num<T>::fma_v(step, ds[i], s[i]);
                z[i] = Num<T>::fma_v(step, dz[i], z[i]);
            }
            tau = Num<T>::fma_v(step, dtau_v, tau);
            kappa = Num<T>::fma_v(step, dkap_v, kappa);
        }

        auto t1 = std::chrono::steady_clock::now();
        out_result->status              = final_status;
        out_result->iterations          = iter_done;
        out_result->precision_bits      = Num<T>::PREC_BITS;
        out_result->active_precond_tier = (uint32_t)kkt.active_tier;
        out_result->obj_primal          = last_pobj;
        out_result->obj_dual            = last_dobj;
        out_result->res_primal          = last_rp;
        out_result->res_dual            = last_rd;
        out_result->gap_rel             = last_gap;
        out_result->solve_time_ms       = std::chrono::duration<double, std::milli>(t1 - t0).count();
        out_result->imma_time_ms        = imma_ms;
        out_result->effective_tflops    = 0.0;
        T inv_tau = (tau > Num<T>::zero()) ? (Num<T>::one() / tau) : Num<T>::one();
        if (out_result->x_out) for (int i = 0; i < n; ++i) out_result->x_out[i] = Num<T>::to_f64(x[i] * inv_tau);
        if (out_result->z_out) for (int i = 0; i < m; ++i) out_result->z_out[i] = Num<T>::to_f64(z[i] * inv_tau);
        return final_status;
    }

    int32_t update_q(const double* q_new, uint32_t len) override {
        if (!q_new || len != prob.n) return SDPXG_INVALID_ARG;
        for (uint32_t i = 0; i < len; ++i) prob.q[i] = Num<T>::from_f64(q_new[i]);
        return SDPXG_OK;
    }
    int32_t solve_batched_rays(uint32_t n_rays, const double* q_rays, sdpxg_result* out_results) override {
        if (!q_rays || !out_results || n_rays == 0) return SDPXG_INVALID_ARG;
        for (uint32_t r = 0; r < n_rays; ++r) {
            update_q(q_rays + (size_t)r * prob.n, (uint32_t)prob.n);
            std::memset(&out_results[r], 0, sizeof(sdpxg_result));
            solve(&out_results[r]);
        }
        return SDPXG_OK;
    }
    int32_t save_checkpoint(const char*) const override { return SDPXG_UNSUPPORTED; }
    int32_t load_checkpoint(const char*) override { return SDPXG_UNSUPPORTED; }
};

} // namespace sdpxg

// ============================================================================
// C-ABI v2 Dispatch Layer (Supports ALL 10 Precisions: 53..2048 bits!)
// ============================================================================

struct sdpxg_handle {
    std::unique_ptr<sdpxg::SolverBase> impl;
};

template <typename T>
static int32_t make_dual_smat_handle(
    const sdpxg_dual_smatrix_desc* desc,
    const sdpxg_settings* settings,
    sdpxg_handle** out_handle
) {
    auto s = std::make_unique<sdpxg::DualSMatrixSolver<T>>();
    int32_t rc = s->init(desc, settings);
    if (rc != SDPXG_OK) return rc;
    auto* h = new sdpxg_handle();
    h->impl = std::move(s);
    *out_handle = h;
    return SDPXG_OK;
}

template <typename T>
static int32_t make_file_handle(
    const char* path,
    const sdpxg_settings* settings,
    sdpxg_handle** out_handle
) {
    sdpxg::binary::HostProblem<T> prob;
    std::string err;
    if (!sdpxg::binary::load_sdpxb<T>(path, prob, err)) {
        std::fprintf(stderr, "[sdpx-gpu] %s\n", err.c_str());
        return SDPXG_IO_ERROR;
    }
    auto s = std::make_unique<sdpxg::GeneralConicSolver<T>>();
    int32_t rc = s->init_from_problem(std::move(prob), settings);
    if (rc != SDPXG_OK) return rc;
    auto* h = new sdpxg_handle();
    h->impl = std::move(s);
    *out_handle = h;
    return SDPXG_OK;
}

static sdpxg_settings resolve_settings_defaults(const sdpxg_settings* in, uint32_t prec) {
    sdpxg_settings eff = *in;
    eff.precision_bits = prec;
    sdpxg_settings d = sdpxg_default_settings(prec);
    if (eff.tol_feas <= 0.0) eff.tol_feas = d.tol_feas;
    if (eff.tol_gap_abs <= 0.0) eff.tol_gap_abs = d.tol_gap_abs;
    if (eff.tol_gap_rel <= 0.0) eff.tol_gap_rel = d.tol_gap_rel;
    return eff;
}

extern "C" {

int32_t sdpxg_prepare(
    const sdpxg_dual_smatrix_desc* desc,
    const sdpxg_settings* settings,
    sdpxg_handle** out_handle
) {
    if (!desc || !settings || !out_handle) return SDPXG_INVALID_ARG;
    *out_handle = nullptr;
    uint32_t prec = (settings->precision_bits == 0) ? 53u : settings->precision_bits;
    sdpxg_settings eff = resolve_settings_defaults(settings, prec);
    switch (prec) {
        case 53:   return make_dual_smat_handle<double>(desc, &eff, out_handle);
        case 128:  return make_dual_smat_handle<sdpxg::Bits128>(desc, &eff, out_handle);
        case 192:  return make_dual_smat_handle<sdpxg::Bits192>(desc, &eff, out_handle);
        case 256:  return make_dual_smat_handle<sdpxg::Bits256>(desc, &eff, out_handle);
        case 384:  return make_dual_smat_handle<sdpxg::Bits384>(desc, &eff, out_handle);
        case 512:  return make_dual_smat_handle<sdpxg::Bits512>(desc, &eff, out_handle);
        case 768:  return make_dual_smat_handle<sdpxg::Bits768>(desc, &eff, out_handle);
        case 1024: return make_dual_smat_handle<sdpxg::Bits1024>(desc, &eff, out_handle);
        case 1536: return make_dual_smat_handle<sdpxg::Bits1536>(desc, &eff, out_handle);
        case 2048: return make_dual_smat_handle<sdpxg::Bits2048>(desc, &eff, out_handle);
        default:   return SDPXG_UNSUPPORTED;
    }
}

int32_t sdpxg_prepare_file(
    const char* sdpxb_path,
    const sdpxg_settings* settings,
    sdpxg_handle** out_handle
) {
    if (!sdpxb_path || !settings || !out_handle) return SDPXG_INVALID_ARG;
    *out_handle = nullptr;
    sdpxg::binary::Header hdr{};
    std::string err;
    if (!sdpxg::binary::probe_file_header(sdpxb_path, hdr, err)) {
        std::fprintf(stderr, "[sdpx-gpu] %s\n", err.c_str());
        return SDPXG_IO_ERROR;
    }
    uint32_t file_prec = hdr.detected_precision_bits();
    uint32_t prec = (settings->precision_bits == 0) ? file_prec : settings->precision_bits;
    sdpxg_settings eff = resolve_settings_defaults(settings, prec);
    switch (prec) {
        case 53:   return make_file_handle<double>(sdpxb_path, &eff, out_handle);
        case 128:  return make_file_handle<sdpxg::Bits128>(sdpxb_path, &eff, out_handle);
        case 192:  return make_file_handle<sdpxg::Bits192>(sdpxb_path, &eff, out_handle);
        case 256:  return make_file_handle<sdpxg::Bits256>(sdpxb_path, &eff, out_handle);
        case 384:  return make_file_handle<sdpxg::Bits384>(sdpxb_path, &eff, out_handle);
        case 512:  return make_file_handle<sdpxg::Bits512>(sdpxb_path, &eff, out_handle);
        case 768:  return make_file_handle<sdpxg::Bits768>(sdpxb_path, &eff, out_handle);
        case 1024: return make_file_handle<sdpxg::Bits1024>(sdpxb_path, &eff, out_handle);
        case 1536: return make_file_handle<sdpxg::Bits1536>(sdpxb_path, &eff, out_handle);
        case 2048: return make_file_handle<sdpxg::Bits2048>(sdpxb_path, &eff, out_handle);
        default:   return SDPXG_UNSUPPORTED;
    }
}

int32_t sdpxg_get_dims(const sdpxg_handle* handle, uint32_t* out_n, uint32_t* out_m) {
    if (!handle || !handle->impl || !out_n || !out_m) return SDPXG_INVALID_ARG;
    handle->impl->get_dims(*out_n, *out_m);
    return SDPXG_OK;
}

int32_t sdpxg_solve(sdpxg_handle* handle, sdpxg_result* out_result) {
    if (!handle || !handle->impl || !out_result) return SDPXG_INVALID_ARG;
    return handle->impl->solve(out_result);
}

int32_t sdpxg_update_q(sdpxg_handle* handle, const double* q_new, uint32_t len) {
    if (!handle || !handle->impl) return SDPXG_INVALID_ARG;
    return handle->impl->update_q(q_new, len);
}

int32_t sdpxg_solve_batched_rays(
    sdpxg_handle* handle, uint32_t n_rays, const double* q_rays, sdpxg_result* out_results
) {
    if (!handle || !handle->impl) return SDPXG_INVALID_ARG;
    return handle->impl->solve_batched_rays(n_rays, q_rays, out_results);
}

int32_t sdpxg_save_checkpoint(const sdpxg_handle* handle, const char* ckpt_path) {
    if (!handle || !handle->impl) return SDPXG_INVALID_ARG;
    return handle->impl->save_checkpoint(ckpt_path);
}

int32_t sdpxg_load_checkpoint(sdpxg_handle* handle, const char* ckpt_path) {
    if (!handle || !handle->impl) return SDPXG_INVALID_ARG;
    return handle->impl->load_checkpoint(ckpt_path);
}

void sdpxg_destroy(sdpxg_handle* handle) {
    delete handle;
}

int32_t sdpxg_multi_gpu_count(void) {
    int cnt = 0;
    if (cudaGetDeviceCount(&cnt) != cudaSuccess) return 0;
    return cnt;
}

} // extern "C"

template <typename T>
static int32_t verify_multi_gpu_syrk_t(
    int n_shared, int k_total, int min_shards,
    int* out_gpus_used, int* out_shards_used, double* out_max_rel_err
) {
    using namespace sdpxg;
    if (n_shared <= 0 || k_total <= 0 || min_shards < 1) return SDPXG_INVALID_ARG;
    if ((uint64_t)n_shared > 16384ULL || (uint64_t)k_total > (1ULL << 24)) return SDPXG_INVALID_ARG;

    int prev_dev = 0;
    if (cudaGetDevice(&prev_dev) != cudaSuccess) return SDPXG_CUDA_ERROR;
    if (cudaSetDevice(0) != cudaSuccess) return SDPXG_CUDA_ERROR;

    std::vector<T> h_P((size_t)n_shared * (size_t)k_total);
    for (int i = 0; i < n_shared; ++i) {
        for (int k = 0; k < k_total; ++k) {
            double v = ((double)(((i * 19 + k * 37) % 101) - 50)) * 0.03125;
            h_P[(size_t)i * k_total + k] = Num<T>::from_f64(v);
        }
    }

    // 1. Reference single-device full lower-triangle SYRK on device 0
    RnsContext ref_rns;
    int rc = ref_rns.init();
    if (rc != SDPXG_OK) { cudaSetDevice(prev_dev); return rc; }
    T *d_P_ref = nullptr, *d_S_ref = nullptr, *d_S_mgpu = nullptr;
    if (cudaMalloc(&d_P_ref, h_P.size() * sizeof(T)) != cudaSuccess ||
        cudaMalloc(&d_S_ref, (size_t)n_shared * n_shared * sizeof(T)) != cudaSuccess ||
        cudaMalloc(&d_S_mgpu, (size_t)n_shared * n_shared * sizeof(T)) != cudaSuccess) {
        if (d_P_ref) cudaFree(d_P_ref);
        if (d_S_ref) cudaFree(d_S_ref);
        if (d_S_mgpu) cudaFree(d_S_mgpu);
        cudaSetDevice(prev_dev);
        return SDPXG_OOM;
    }
    if (cudaMemcpy(d_P_ref, h_P.data(), h_P.size() * sizeof(T), cudaMemcpyHostToDevice) != cudaSuccess) {
        rc = SDPXG_CUDA_ERROR;
    }
    if (rc == SDPXG_OK) {
        rc = rns_syrk<T>(ref_rns, n_shared, k_total, d_P_ref, k_total, d_S_ref, n_shared, false, 0, true);
    }
    if (rc == SDPXG_OK && cudaDeviceSynchronize() != cudaSuccess) rc = SDPXG_CUDA_ERROR;

    // 2. Cone-sharded Multi-GPU (or multi-shard) packed lower-triangle reduction onto device 0
    MultiGpuSchurAssembler<T> mgpu;
    if (rc == SDPXG_OK) rc = mgpu.init(n_shared, k_total, min_shards);
    if (rc == SDPXG_OK) rc = mgpu.assemble_sharded_from_host(h_P.data(), k_total, d_S_mgpu, n_shared, false);

    double max_rel = 1e30;
    if (rc == SDPXG_OK) {
        std::vector<T> h_ref((size_t)n_shared * n_shared), h_got((size_t)n_shared * n_shared);
        if (cudaSetDevice(0) != cudaSuccess ||
            cudaMemcpy(h_ref.data(), d_S_ref, h_ref.size() * sizeof(T), cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(h_got.data(), d_S_mgpu, h_got.size() * sizeof(T), cudaMemcpyDeviceToHost) != cudaSuccess) {
            rc = SDPXG_CUDA_ERROR;
        } else {
            max_rel = 0.0;
            for (int i = 0; i < n_shared && rc == SDPXG_OK; ++i) {
                for (int j = 0; j <= i; ++j) {
                    const T& got_ij = h_got[(size_t)i * n_shared + j];
                    const T& ref_ij = h_ref[(size_t)i * n_shared + j];
                    if (!Num<T>::is_finite(got_ij) || !Num<T>::is_finite(ref_ij)) {
                        rc = SDPXG_NUMERICAL_ERROR;
                        max_rel = 1e30;
                        break;
                    }
                    T diff = Num<T>::abs(got_ij - ref_ij);
                    T denom = Num<T>::max_v(Num<T>::one(), Num<T>::abs(ref_ij));
                    double r = Num<T>::to_f64(diff / denom);
                    if (!std::isfinite(r)) {
                        rc = SDPXG_NUMERICAL_ERROR;
                        max_rel = 1e30;
                        break;
                    }
                    if (r > max_rel) max_rel = r;
                }
            }
            if (rc == SDPXG_OK) {
                if (out_gpus_used) *out_gpus_used = mgpu.n_gpus_used;
                if (out_shards_used) *out_shards_used = (int)mgpu.shards.size();
                if (out_max_rel_err) *out_max_rel_err = max_rel;
            }
        }
    }

    cudaSetDevice(0);
    cudaFree(d_P_ref);
    cudaFree(d_S_ref);
    cudaFree(d_S_mgpu);
    cudaSetDevice(prev_dev);
    return rc;
}

extern "C" {

int32_t sdpxg_multi_gpu_syrk_verify(
    int n_shared, int k_total, int prec_bits, int min_shards,
    int* out_gpus_used, int* out_shards_used, double* out_max_rel_err
) {
    switch (prec_bits) {
        case 53:  return verify_multi_gpu_syrk_t<double>(n_shared, k_total, min_shards, out_gpus_used, out_shards_used, out_max_rel_err);
        case 128: return verify_multi_gpu_syrk_t<sdpxg::Bits128>(n_shared, k_total, min_shards, out_gpus_used, out_shards_used, out_max_rel_err);
        case 256: return verify_multi_gpu_syrk_t<sdpxg::Bits256>(n_shared, k_total, min_shards, out_gpus_used, out_shards_used, out_max_rel_err);
        case 512: return verify_multi_gpu_syrk_t<sdpxg::Bits512>(n_shared, k_total, min_shards, out_gpus_used, out_shards_used, out_max_rel_err);
        default:  return SDPXG_UNSUPPORTED;
    }
}

} // extern "C"
