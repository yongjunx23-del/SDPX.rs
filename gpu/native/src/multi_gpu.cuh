#pragma once
/*
 * Cone-Sharded Multi-GPU Schur Assembly & Packed Lower-Triangle Reduction (`multi_gpu.cuh`)
 *
 * Architecture:
 *  - Partitions K columns (cones/blocks) into disjoint shards across G CUDA GPUs
 *    (or `min_shards` concurrent streams on 1 GPU when testing single-GPU sharding).
 *  - Each GPU owns its own `RnsContext`, `cudaStream_t`, shard panel `d_P_shard`, and local
 *    lower-triangular Schur matrix `d_S_shard`, executing `rns_syrk<T>(..., lower_only=true)`
 *    in parallel across all GPUs.
 *  - Packs ONLY the lower triangle (`n*(n+1)/2` entries, 2x less NVLink/PCIe traffic!) and
 *    reduces onto device 0 via P2P (`cudaMemcpyPeerAsync` when `cudaDeviceCanAccessPeer`)
 *    or pinned host staging fallback.
 */

#include "sdpx_gpu.h"
#include "mp_float.cuh"
#include "rns_engine.cuh"
#include "dense_factor.cuh"

#include <cuda_runtime.h>
#include <algorithm>
#include <vector>

namespace sdpxg {

template <typename T>
__global__ void k_pack_lower_tri(int n, const T* __restrict__ src, int ld, T* __restrict__ packed) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= n || j > i) return;
    size_t idx = ((size_t)i * (size_t)(i + 1)) / 2 + (size_t)j;
    packed[idx] = src[(size_t)i * ld + j];
}

template <typename T>
__global__ void k_unpack_add_lower_tri(int n, const T* __restrict__ packed, T* __restrict__ dst, int ld) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= n || j > i) return;
    size_t idx = ((size_t)i * (size_t)(i + 1)) / 2 + (size_t)j;
    dst[(size_t)i * ld + j] = dst[(size_t)i * ld + j] + packed[idx];
}

template <typename T>
struct MultiGpuSchurAssembler {
    struct Shard {
        int dev_id = 0;
        int k_start = 0;
        int k_len = 0;
        bool can_p2p = false;
        cudaStream_t stream = nullptr;
        RnsContext rns;
        T* d_P = nullptr;
        T* d_S = nullptr;
        T* d_packed = nullptr;
    };

    int n_shared = 0;
    int n_gpus_used = 0;
    std::vector<Shard> shards;
    T* d_recv_packed_dev0 = nullptr;

    void destroy() {
        int prev_dev = 0;
        cudaGetDevice(&prev_dev);
        for (auto& s : shards) {
            cudaSetDevice(s.dev_id);
            if (s.d_P)      { cudaFree(s.d_P);      s.d_P = nullptr; }
            if (s.d_S)      { cudaFree(s.d_S);      s.d_S = nullptr; }
            if (s.d_packed) { cudaFree(s.d_packed); s.d_packed = nullptr; }
            s.rns.destroy();
            if (s.stream)   { cudaStreamDestroy(s.stream); s.stream = nullptr; }
        }
        shards.clear();
        if (d_recv_packed_dev0) {
            cudaSetDevice(0);
            cudaFree(d_recv_packed_dev0);
            d_recv_packed_dev0 = nullptr;
        }
        cudaSetDevice(prev_dev);
    }

    ~MultiGpuSchurAssembler() { destroy(); }

    int32_t init(int n_sh, int k_total, int min_shards = 1, int max_gpus = 8) {
        destroy();
        if (n_sh <= 0 || k_total <= 0) return SDPXG_INVALID_ARG;
        n_shared = n_sh;

        int dev_count = 0;
        if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
            return SDPXG_CUDA_ERROR;
        }
        n_gpus_used = std::min(dev_count, std::max(1, max_gpus));
        int n_shards = std::max(n_gpus_used, std::max(1, min_shards));
        if (n_shards > k_total) n_shards = k_total;

        size_t packed_len = ((size_t)n_shared * (size_t)(n_shared + 1)) / 2;
        shards.resize((size_t)n_shards);

        int prev_dev = 0;
        cudaGetDevice(&prev_dev);

        cudaSetDevice(0);
        if (cudaMalloc(&d_recv_packed_dev0, packed_len * sizeof(T)) != cudaSuccess) {
            cudaSetDevice(prev_dev);
            return SDPXG_OOM;
        }

        int base = k_total / n_shards;
        int rem  = k_total % n_shards;
        int cursor = 0;
        for (int s = 0; s < n_shards; ++s) {
            Shard& sh = shards[(size_t)s];
            sh.dev_id = s % n_gpus_used;
            sh.k_start = cursor;
            sh.k_len = base + (s < rem ? 1 : 0);
            cursor += sh.k_len;

            cudaSetDevice(sh.dev_id);
            if (cudaStreamCreate(&sh.stream) != cudaSuccess) {
                cudaSetDevice(prev_dev);
                return SDPXG_CUDA_ERROR;
            }
            int rc = sh.rns.init();
            if (rc != SDPXG_OK) {
                cudaSetDevice(prev_dev);
                return rc;
            }
            if (sh.dev_id != 0) {
                int access = 0;
                if (cudaDeviceCanAccessPeer(&access, 0, sh.dev_id) == cudaSuccess && access) {
                    sh.can_p2p = true;
                }
            }
            int k_pad = ((sh.k_len + 31) / 32) * 32;
            if (cudaMalloc(&sh.d_P, (size_t)n_shared * k_pad * sizeof(T)) != cudaSuccess ||
                cudaMalloc(&sh.d_S, (size_t)n_shared * n_shared * sizeof(T)) != cudaSuccess ||
                cudaMalloc(&sh.d_packed, packed_len * sizeof(T)) != cudaSuccess) {
                cudaSetDevice(prev_dev);
                return SDPXG_OOM;
            }
        }
        cudaSetDevice(prev_dev);
        return SDPXG_OK;
    }

    // Assemble S_lower = sum_s (P_shard_s * P_shard_s^T) across all shards and reduce onto device 0 (`d_S_out_dev0`).
    // `h_P_full` is row-major `n_shared x ldP` on host.
    int32_t assemble_sharded_from_host(
        const T* h_P_full, int ldP,
        T* d_S_out_dev0, int ldS,
        bool use_col32
    ) {
        int prev_dev = 0;
        cudaGetDevice(&prev_dev);

        size_t packed_len = ((size_t)n_shared * (size_t)(n_shared + 1)) / 2;
        dim3 blk(16, 16);
        dim3 grd((n_shared + 15) / 16, (n_shared + 15) / 16);

        auto check_cu = [&](cudaError_t err) -> bool {
            if (err != cudaSuccess) {
                cudaSetDevice(prev_dev);
                return false;
            }
            return true;
        };

        // 1. Launch concurrent H2D + lower-triangle INT8-TC RNS-SYRK + lower-triangle pack on EVERY shard
        std::vector<std::vector<T>> h_shard_bufs(shards.size());
        for (size_t s = 0; s < shards.size(); ++s) {
            Shard& sh = shards[s];
            int k_pad = ((sh.k_len + 31) / 32) * 32;
            h_shard_bufs[s].assign((size_t)n_shared * k_pad, Num<T>::zero());
            for (int r = 0; r < n_shared; ++r) {
                std::memcpy(
                    h_shard_bufs[s].data() + (size_t)r * k_pad,
                    h_P_full + (size_t)r * ldP + sh.k_start,
                    (size_t)sh.k_len * sizeof(T)
                );
            }
            if (!check_cu(cudaSetDevice(sh.dev_id))) return SDPXG_CUDA_ERROR;
            if (!check_cu(cudaMemcpyAsync(sh.d_P, h_shard_bufs[s].data(),
                                          (size_t)n_shared * k_pad * sizeof(T),
                                          cudaMemcpyHostToDevice, sh.stream))) return SDPXG_CUDA_ERROR;
            int rc = rns_syrk<T>(sh.rns, n_shared, k_pad, sh.d_P, k_pad,
                                 sh.d_S, n_shared, use_col32, sh.stream, true);
            if (rc != SDPXG_OK) { cudaSetDevice(prev_dev); return rc; }
            k_pack_lower_tri<T><<<grd, blk, 0, sh.stream>>>(n_shared, sh.d_S, n_shared, sh.d_packed);
            if (!check_cu(cudaPeekAtLastError())) return SDPXG_CUDA_ERROR;
        }

        // 2. Zero destination lower triangle on device 0 and reduce packed lower triangles from all shards
        if (!check_cu(cudaSetDevice(0))) return SDPXG_CUDA_ERROR;
        size_t out_elems = (size_t)n_shared * (size_t)ldS;
        kernel_fill_zero_t<T><<<(unsigned)((out_elems + 255) / 256), 256, 0, shards[0].stream>>>(out_elems, d_S_out_dev0);
        if (!check_cu(cudaPeekAtLastError())) return SDPXG_CUDA_ERROR;

        std::vector<T> h_stage;
        for (size_t s = 0; s < shards.size(); ++s) {
            Shard& sh = shards[s];
            if (!check_cu(cudaSetDevice(sh.dev_id))) return SDPXG_CUDA_ERROR;
            if (!check_cu(cudaStreamSynchronize(sh.stream))) return SDPXG_CUDA_ERROR;

            if (!check_cu(cudaSetDevice(0))) return SDPXG_CUDA_ERROR;
            if (sh.dev_id == 0) {
                k_unpack_add_lower_tri<T><<<grd, blk, 0, shards[0].stream>>>(n_shared, sh.d_packed, d_S_out_dev0, ldS);
            } else if (sh.can_p2p) {
                if (!check_cu(cudaMemcpyPeerAsync(d_recv_packed_dev0, 0, sh.d_packed, sh.dev_id,
                                                  packed_len * sizeof(T), shards[0].stream))) return SDPXG_CUDA_ERROR;
                k_unpack_add_lower_tri<T><<<grd, blk, 0, shards[0].stream>>>(n_shared, d_recv_packed_dev0, d_S_out_dev0, ldS);
            } else {
                h_stage.resize(packed_len);
                if (!check_cu(cudaSetDevice(sh.dev_id))) return SDPXG_CUDA_ERROR;
                if (!check_cu(cudaMemcpy(h_stage.data(), sh.d_packed, packed_len * sizeof(T), cudaMemcpyDeviceToHost))) return SDPXG_CUDA_ERROR;
                if (!check_cu(cudaSetDevice(0))) return SDPXG_CUDA_ERROR;
                if (!check_cu(cudaMemcpyAsync(d_recv_packed_dev0, h_stage.data(), packed_len * sizeof(T),
                                              cudaMemcpyHostToDevice, shards[0].stream))) return SDPXG_CUDA_ERROR;
                k_unpack_add_lower_tri<T><<<grd, blk, 0, shards[0].stream>>>(n_shared, d_recv_packed_dev0, d_S_out_dev0, ldS);
            }
            if (!check_cu(cudaPeekAtLastError())) return SDPXG_CUDA_ERROR;
        }
        if (!check_cu(cudaSetDevice(0))) return SDPXG_CUDA_ERROR;
        if (!check_cu(cudaStreamSynchronize(shards[0].stream))) return SDPXG_CUDA_ERROR;
        cudaSetDevice(prev_dev);
        return SDPXG_OK;
    }
};

} // namespace sdpxg
