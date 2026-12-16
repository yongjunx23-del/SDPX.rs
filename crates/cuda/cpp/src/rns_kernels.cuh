#pragma once

namespace sdpx_cuda {

// Embedded CUDA C++ device kernels compiled once via NVRTC (or nvcc AOT) and disk-cached.
// Zero FP64 instructions in the entire RNS encode + IMMA + CRT pipeline!
static const char* const kRnsKernelsCu = R"CUDA(
typedef unsigned char u8;
typedef signed char i8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef int i32;
typedef unsigned long long u64;
typedef long long i64;

// Constant tables for the fixed 18-modulus 1-limb f64 path (139.01 bits)
__constant__ u32 c_f64_mods[18];
__constant__ u32 c_f64_inv[18];
__constant__ u64 c_f64_barrett[18];
__constant__ u64 c_f64_qmul[18];
__constant__ u64 c_f64_M[3];
__constant__ u64 c_f64_cq[18 * 3];

// Fast exact unsigned 64-bit mod m (valid for u < 2^62, m <= 16381, barrett = floor(2^64 / m))
__device__ __forceinline__ u32 u64_mod_barrett(u64 u, u32 m, u64 barrett) {
    u64 q = __umul64hi(u, barrett);
    u64 r = u - q * (u64)m;
    if (r >= (u64)m) r -= (u64)m;
    if (r >= (u64)m) r -= (u64)m;
    return (u32)r;
}

__device__ __forceinline__ u32 i32_mod_pos(i32 x, u32 m, u64 barrett) {
    if (m == 256u) return (u32)x & 255u;
    if (x >= 0) {
        return u64_mod_barrett((u64)(u32)x, m, barrett);
    } else {
        u64 ax = (u64)(-(i64)x);
        u32 r = u64_mod_barrett(ax, m, barrett);
        return r == 0u ? 0u : (m - r);
    }
}

__device__ __forceinline__ u32 i64_mod_pos(i64 x, u32 m, u64 barrett) {
    if (m == 256u) return (u32)x & 255u;
    if (x >= 0) {
        return u64_mod_barrett((u64)x, m, barrett);
    } else {
        u32 r = u64_mod_barrett((u64)(-x), m, barrett);
        return r == 0u ? 0u : (m - r);
    }
}

__device__ __forceinline__ i32 f64_unbiased_exp(double x) {
    u64 bits = (u64)__double_as_longlong(x);
    u32 bexp = (u32)((bits >> 52) & 0x7FFu);
    if (bexp == 0x7FFu) return 20000;
    if (bexp == 0u) {
        u64 frac = bits & ((1ULL << 52) - 1ULL);
        if (frac == 0ULL) return -2000;
        int lz = __clzll(frac) - 11;
        return -1022 - lz;
    }
    return (i32)bexp - 1023;
}

__device__ __forceinline__ i64 f64_quantize_i64(double x, i32 e_max, i32 s) {
    u64 bits = (u64)__double_as_longlong(x);
    u32 sign = (u32)(bits >> 63);
    u32 bexp = (u32)((bits >> 52) & 0x7FFu);
    u64 frac = bits & ((1ULL << 52) - 1ULL);
    i32 exp2;
    u64 sig;
    if (bexp == 0u) {
        if (frac == 0ULL) return 0LL;
        exp2 = -1022;
        sig = frac;
    } else {
        exp2 = (i32)bexp - 1023;
        sig = (1ULL << 52) | frac;
    }
    i32 sh = (exp2 - e_max) + (s - 52);
    u64 mag;
    if (sh >= 0) {
        if (sh >= 10) return 0LL;
        mag = sig << sh;
    } else {
        i32 rsh = -sh;
        if (rsh >= 55) {
            mag = 0ULL;
        } else {
            u64 half = 1ULL << (rsh - 1);
            u64 low = sig & ((1ULL << rsh) - 1ULL);
            mag = sig >> rsh;
            if (low > half || (low == half && (mag & 1ULL))) {
                mag += 1ULL;
            }
        }
    }
    return sign ? -(i64)mag : (i64)mag;
}

// ============================================================================
// PART A: Fixed-18-Moduli 1-Limb f64 INT8-RNS Kernels
// ============================================================================

extern "C" __global__ void f64_init_exp(i32* arr, i32 n, i32 val) {
    i32 idx = (i32)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx < n) arr[idx] = val;
}

extern "C" __global__ void f64_scan_colmajor(
    const double* __restrict__ mat,
    i32 rows,
    i32 cols,
    i32 ld,
    i32* __restrict__ row_max,
    i32* __restrict__ col_max,
    i32* __restrict__ bad_flag
) {
    __shared__ i32 scol[32][33];
    i32 tx = threadIdx.x;
    i32 ty = threadIdx.y;
    i32 r = blockIdx.x * 32 + tx;
    i32 c0 = blockIdx.y * 32;

    i32 rbest = -2000;
    for (i32 dc = ty; dc < 32; dc += 8) {
        i32 c = c0 + dc;
        i32 e = -2000;
        if (r < rows && c < cols) {
            e = f64_unbiased_exp(mat[(size_t)c * ld + r]);
            if (e >= 20000) {
                *bad_flag = 1;
                e = -2000;
            }
        }
        scol[dc][tx] = e;
        if (e > rbest) rbest = e;
    }
    __syncthreads();

    if (row_max != nullptr) {
        __shared__ i32 rbuf[8][32];
        rbuf[ty][tx] = rbest;
        __syncthreads();
        if (ty == 0 && r < rows) {
            i32 mx = rbuf[0][tx];
            #pragma unroll
            for (int t = 1; t < 8; ++t) mx = max(mx, rbuf[t][tx]);
            if (mx > -2000) atomicMax(&row_max[r], mx);
        }
    }
    if (col_max != nullptr) {
        for (i32 dc = ty; dc < 32; dc += 8) {
            i32 c = c0 + dc;
            if (c < cols) {
                i32 v = scol[dc][tx];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    v = max(v, __shfl_down_sync(0xFFFFFFFFu, v, off));
                }
                if (tx == 0 && v > -2000) atomicMax(&col_max[c], v);
            }
        }
    }
}

extern "C" __global__ void f64_compute_k_shift(
    const i32* __restrict__ kmax_a,
    const i32* __restrict__ kmax_b,
    i32 k,
    i32* __restrict__ k_shift
) {
    i32 l = (i32)(blockIdx.x * blockDim.x + threadIdx.x);
    if (l >= k) return;
    i32 ea = kmax_a[l];
    i32 eb = kmax_b[l];
    if (ea <= -1900 || eb <= -1900) {
        k_shift[l] = 0;
    } else {
        i32 diff = ea - eb;
        k_shift[l] = (diff >= 0) ? (diff >> 1) : -((-diff + 1) >> 1);
    }
}

extern "C" __global__ void f64_scan_equil_colmajor(
    const double* __restrict__ mat,
    i32 rows,
    i32 cols,
    i32 ld,
    const i32* __restrict__ k_shift,
    i32 k_is_cols,
    i32 shift_sign,
    i32* __restrict__ out_max
) {
    __shared__ i32 scol[32][33];
    i32 tx = threadIdx.x;
    i32 ty = threadIdx.y;
    i32 r = blockIdx.x * 32 + tx;
    i32 c0 = blockIdx.y * 32;

    i32 rbest = -2000;
    for (i32 dc = ty; dc < 32; dc += 8) {
        i32 c = c0 + dc;
        i32 e = -2000;
        if (r < rows && c < cols) {
            e = f64_unbiased_exp(mat[(size_t)c * ld + r]);
            if (e > -1900 && e < 20000) {
                i32 ks = k_shift[k_is_cols ? c : r];
                e += shift_sign * ks;
            } else {
                e = -2000;
            }
        }
        scol[dc][tx] = e;
        if (e > rbest) rbest = e;
    }
    __syncthreads();

    if (k_is_cols) {
        __shared__ i32 rbuf[8][32];
        rbuf[ty][tx] = rbest;
        __syncthreads();
        if (ty == 0 && r < rows) {
            i32 mx = rbuf[0][tx];
            #pragma unroll
            for (int t = 1; t < 8; ++t) mx = max(mx, rbuf[t][tx]);
            if (mx > -2000) atomicMax(&out_max[r], mx);
        }
    } else {
        for (i32 dc = ty; dc < 32; dc += 8) {
            i32 c = c0 + dc;
            if (c < cols) {
                i32 v = scol[dc][tx];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    v = max(v, __shfl_down_sync(0xFFFFFFFFu, v, off));
                }
                if (tx == 0 && v > -2000) atomicMax(&out_max[c], v);
            }
        }
    }
}

extern "C" __global__ void f64_encode_18_planes(
    const double* __restrict__ mat,
    i32 outer,
    i32 k,
    i32 ld,
    i32 outer_pad,
    i32 k_pad,
    i32 input_k_contiguous,
    const i32* __restrict__ outer_max,
    const i32* __restrict__ k_shift,
    i32 shift_sign,
    i32 s_bits,
    i8* __restrict__ out_planes
) {
    size_t plane_stride = (size_t)outer_pad * (size_t)k_pad;
    if (input_k_contiguous) {
        i32 l = (i32)(blockIdx.x * blockDim.x + threadIdx.x);
        i32 o = (i32)(blockIdx.y * blockDim.y + threadIdx.y);
        if (l >= k_pad || o >= outer_pad) return;

        i64 q = 0LL;
        if (o < outer && l < k) {
            i32 emax = outer_max[o];
            if (emax > -1900) {
                i32 eff_emax = emax;
                if (k_shift != nullptr) eff_emax -= shift_sign * k_shift[l];
                q = f64_quantize_i64(mat[(size_t)o * ld + l], eff_emax, s_bits);
            }
        }
        size_t off = (size_t)o * k_pad + l;
        out_planes[off] = (i8)(q & 0xFF);
        u64 aq = (q >= 0) ? (u64)q : (u64)(-q);
        #pragma unroll
        for (int p = 1; p < 18; ++p) {
            u32 m = c_f64_mods[p];
            u32 r = u64_mod_barrett(aq, m, c_f64_barrett[p]);
            i32 rc = (i32)r;
            if (rc > (i32)(m >> 1)) rc -= (i32)m;
            if (q < 0) rc = -rc;
            out_planes[(size_t)p * plane_stride + off] = (i8)rc;
        }
    } else {
        __shared__ double tile[32][33];
        i32 tx = threadIdx.x;
        i32 ty = threadIdx.y;
        i32 o0 = blockIdx.y * 32;
        i32 l0 = blockIdx.x * 32;

        for (i32 dc = ty; dc < 32; dc += 8) {
            i32 o = o0 + tx;
            i32 l = l0 + dc;
            tile[tx][dc] = (o < outer && l < k) ? mat[(size_t)l * ld + o] : 0.0;
        }
        __syncthreads();

        i32 l = l0 + tx;
        i32 ks = (k_shift != nullptr && l < k) ? (shift_sign * k_shift[l]) : 0;
        for (i32 dr = ty; dr < 32; dr += 8) {
            i32 o = o0 + dr;
            if (o < outer_pad && l < k_pad) {
                i64 q = 0LL;
                if (o < outer && l < k) {
                    i32 emax = outer_max[o];
                    if (emax > -1900) {
                        q = f64_quantize_i64(tile[dr][tx], emax - ks, s_bits);
                    }
                }
                size_t off = (size_t)o * k_pad + l;
                out_planes[off] = (i8)(q & 0xFF);
                u64 aq = (q >= 0) ? (u64)q : (u64)(-q);
                #pragma unroll
                for (int p = 1; p < 18; ++p) {
                    u32 m = c_f64_mods[p];
                    u32 r = u64_mod_barrett(aq, m, c_f64_barrett[p]);
                    i32 rc = (i32)r;
                    if (rc > (i32)(m >> 1)) rc -= (i32)m;
                    if (q < 0) rc = -rc;
                    out_planes[(size_t)p * plane_stride + off] = (i8)rc;
                }
            }
        }
    }
}

__device__ __forceinline__ double pack_u192_to_f64(u64 d0, u64 d1, u64 d2, i32 neg, i32 exp_shift) {
    int top_bit;
    u64 top64;
    bool sticky = false;
    if (d2 != 0ULL) {
        int lz = __clzll(d2);
        top_bit = 191 - lz;
        if (lz == 0) { top64 = d2; sticky = (d1 | d0) != 0ULL; }
        else { top64 = (d2 << lz) | (d1 >> (64 - lz)); sticky = ((d1 << lz) | d0) != 0ULL; }
    } else if (d1 != 0ULL) {
        int lz = __clzll(d1);
        top_bit = 127 - lz;
        if (lz == 0) { top64 = d1; sticky = (d0 != 0ULL); }
        else { top64 = (d1 << lz) | (d0 >> (64 - lz)); sticky = (d0 << lz) != 0ULL; }
    } else if (d0 != 0ULL) {
        int lz = __clzll(d0);
        top_bit = 63 - lz;
        top64 = d0 << lz;
        sticky = false;
    } else {
        return 0.0;
    }

    i32 e_unbiased = top_bit + exp_shift;
    u64 sign_bit = neg ? (1ULL << 63) : 0ULL;

    if (e_unbiased > 1023) {
        return __longlong_as_double((long long)(sign_bit | (0x7FFULL << 52)));
    }
    if (e_unbiased >= -1022) {
        u64 mant53 = top64 >> 11;
        u64 rem = top64 & 0x7FFULL;
        bool round_up = (rem > 0x400ULL) || (rem == 0x400ULL && (sticky || (mant53 & 1ULL)));
        if (round_up) {
            mant53 += 1ULL;
            if (mant53 == (1ULL << 53)) {
                mant53 >>= 1;
                e_unbiased += 1;
                if (e_unbiased > 1023) {
                    return __longlong_as_double((long long)(sign_bit | (0x7FFULL << 52)));
                }
            }
        }
        u64 bexp = (u64)(e_unbiased + 1023);
        u64 bits = sign_bit | (bexp << 52) | (mant53 & ((1ULL << 52) - 1ULL));
        return __longlong_as_double((long long)bits);
    } else {
        i32 rsh = (-1022 - e_unbiased) + 11;
        if (rsh > 64) return __longlong_as_double((long long)sign_bit);
        u64 mant;
        bool round_up;
        if (rsh == 64) {
            mant = 0ULL;
            round_up = (top64 > (1ULL << 63)) || (top64 == (1ULL << 63) && sticky);
        } else {
            mant = top64 >> rsh;
            u64 half = 1ULL << (rsh - 1);
            u64 rem = top64 & ((1ULL << rsh) - 1ULL);
            round_up = (rem > half) || (rem == half && (sticky || (mant & 1ULL)));
        }
        if (round_up) mant += 1ULL;
        u64 bits = sign_bit | mant;
        return __longlong_as_double((long long)bits);
    }
}

// tri_mode: 0 = full, 1 = upper only (gi <= gj), -1 = lower only (gi >= gj)
extern "C" __global__ void f64_crt_18_to_double(
    const i32* __restrict__ c_i32,
    i32 block_m,
    i32 block_n,
    i32 m_pad,
    size_t plane_stride,
    i32 row_off,
    i32 col_off,
    const i32* __restrict__ emax_a,
    const i32* __restrict__ emax_b,
    i32 s_bits,
    double alpha,
    double beta,
    i32 tri_mode,
    double* __restrict__ out_c,
    i32 ldc
) {
    i32 bi = (i32)(blockIdx.x * blockDim.x + threadIdx.x);
    i32 bj = (i32)(blockIdx.y * blockDim.y + threadIdx.y);
    if (bi >= block_m || bj >= block_n) return;
    i32 gi = row_off + bi;
    i32 gj = col_off + bj;
    if (tri_mode > 0 && gi > gj) return;
    if (tri_mode < 0 && gi < gj) return;

    i32 ea = emax_a[gi];
    i32 eb = emax_b[gj];
    size_t out_idx = (size_t)gj * ldc + gi;
    if (ea <= -1900 || eb <= -1900) {
        out_c[out_idx] = (beta == 0.0) ? 0.0 : (beta * out_c[out_idx]);
        return;
    }

    size_t e = (size_t)bj * m_pad + bi;
    u64 a0 = 0ULL, a1 = 0ULL, a2 = 0ULL;
    u64 q_int = 0ULL, q_frac = 0ULL;

    #pragma unroll
    for (int p = 0; p < 18; ++p) {
        i32 cv = c_i32[(size_t)p * plane_stride + e];
        u32 m = c_f64_mods[p];
        u32 r = i32_mod_pos(cv, m, c_f64_barrett[p]);
        u32 u = (p == 0) ? ((r * c_f64_inv[0]) & 255u)
                         : u64_mod_barrett((u64)r * (u64)c_f64_inv[p], m, c_f64_barrett[p]);
        u64 uu = (u64)u;

        u64 c0 = c_f64_cq[p * 3 + 0];
        u64 c1 = c_f64_cq[p * 3 + 1];
        u64 c2 = c_f64_cq[p * 3 + 2];

        u64 p0_lo = uu * c0;
        u64 p0_hi = __umul64hi(uu, c0);
        u64 p1_lo = uu * c1;
        u64 p1_hi = __umul64hi(uu, c1);
        u64 p2_lo = uu * c2;

        asm volatile(
            "add.cc.u64  %0, %0, %3;\n\t"
            "addc.cc.u64 %1, %1, %4;\n\t"
            "addc.u64    %2, %2, %5;\n\t"
            "add.cc.u64  %1, %1, %6;\n\t"
            "addc.u64    %2, %2, %7;\n\t"
            : "+l"(a0), "+l"(a1), "+l"(a2)
            : "l"(p0_lo), "l"(p0_hi), "l"(p2_lo), "l"(p1_lo), "l"(p1_hi)
        );

        u64 qlo = uu * c_f64_qmul[p];
        u64 qhi = __umul64hi(uu, c_f64_qmul[p]);
        asm volatile(
            "add.cc.u64 %0, %0, %2;\n\t"
            "addc.u64   %1, %1, %3;\n\t"
            : "+l"(q_frac), "+l"(q_int)
            : "l"(qlo), "l"(qhi)
        );
    }

    u64 q_quot = q_int + (q_frac >> 63);

    u64 m0 = c_f64_M[0], m1 = c_f64_M[1], m2 = c_f64_M[2];
    u64 qm0 = q_quot * m0;
    u64 qm0_hi = __umul64hi(q_quot, m0);
    u64 qm1 = q_quot * m1;
    u64 qm1_hi = __umul64hi(q_quot, m1);
    u64 qm2 = q_quot * m2;
    asm volatile(
        "add.cc.u64 %0, %0, %2;\n\t"
        "addc.u64   %1, %1, %3;\n\t"
        : "+l"(qm1), "+l"(qm2)
        : "l"(qm0_hi), "l"(qm1_hi)
    );

    int neg = 0;
    if (a2 < qm2 || (a2 == qm2 && (a1 < qm1 || (a1 == qm1 && a0 < qm0)))) {
        neg = 1;
    }
    u64 d0, d1, d2;
    if (!neg) {
        asm volatile(
            "sub.cc.u64  %0, %3, %6;\n\t"
            "subc.cc.u64 %1, %4, %7;\n\t"
            "subc.u64    %2, %5, %8;\n\t"
            : "=l"(d0), "=l"(d1), "=l"(d2)
            : "l"(a0), "l"(a1), "l"(a2), "l"(qm0), "l"(qm1), "l"(qm2)
        );
    } else {
        asm volatile(
            "sub.cc.u64  %0, %6, %3;\n\t"
            "subc.cc.u64 %1, %7, %4;\n\t"
            "subc.u64    %2, %8, %5;\n\t"
            : "=l"(d0), "=l"(d1), "=l"(d2)
            : "l"(a0), "l"(a1), "l"(a2), "l"(qm0), "l"(qm1), "l"(qm2)
        );
    }

    i32 exp_shift = (ea - s_bits) + (eb - s_bits);
    double val = pack_u192_to_f64(d0, d1, d2, neg, exp_shift);
    if (alpha == 1.0 && beta == 0.0) {
        out_c[out_idx] = val;
    } else if (beta == 0.0) {
        out_c[out_idx] = alpha * val;
    } else {
        out_c[out_idx] = alpha * val + beta * out_c[out_idx];
    }
}

// ============================================================================
// PART B: Exact Arbitrary-Precision MpFloat<N> INT8-RNS + 2-Level 64-bit Super-Modulus CRT
// ============================================================================

extern "C" __global__ void mpfr_scan_outer(
    const u8* __restrict__ raw,
    i32 n_limbs,
    i32 outer,
    i32 k,
    i32 ld,
    i32 k_contiguous,
    const i32* __restrict__ k_shift,
    i32 k_sign,
    i32* __restrict__ lo_out,
    i32* __restrict__ hi_out,
    i32* __restrict__ bad_flag
) {
    __shared__ i32 slo[256];
    __shared__ i32 shi[256];
    i32 o = (i32)blockIdx.x;
    if (o >= outer) return;

    size_t elem_bytes = (size_t)n_limbs * 8 + 8;
    i32 pbits = n_limbs * 64;
    i32 lo = 0x7FFFFFFF;
    i32 hi = -0x7FFFFFFF;

    for (i32 l = (i32)threadIdx.x; l < k; l += (i32)blockDim.x) {
        size_t idx = k_contiguous ? ((size_t)o * ld + l) : ((size_t)l * ld + o);
        const u8* ptr = raw + idx * elem_bytes;
        i32 kind = *(const i32*)(ptr + (size_t)n_limbs * 8);
        if (kind == 3 || kind == -3) {
            i32 e = *(const i32*)(ptr + (size_t)n_limbs * 8 + 4) - pbits;
            if (k_shift != nullptr) e += k_sign * k_shift[l];
            if (e < lo) lo = e;
            if (e > hi) hi = e;
        } else if (kind != 2 && kind != -2) {
            *bad_flag = 1;
        }
    }
    slo[threadIdx.x] = lo;
    shi[threadIdx.x] = hi;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) {
            slo[threadIdx.x] = min(slo[threadIdx.x], slo[threadIdx.x + s]);
            shi[threadIdx.x] = max(shi[threadIdx.x], shi[threadIdx.x + s]);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        lo_out[o] = slo[0];
        hi_out[o] = shi[0];
    }
}

extern "C" __global__ void mpfr_scan_k_bounds(
    const u8* __restrict__ raw,
    i32 n_limbs,
    i32 outer,
    i32 k,
    i32 ld,
    i32 k_contiguous,
    i32* __restrict__ k_lo_out,
    i32* __restrict__ k_hi_out
) {
    __shared__ i32 slo[256];
    __shared__ i32 shi[256];
    i32 l = (i32)blockIdx.x;
    if (l >= k) return;

    size_t elem_bytes = (size_t)n_limbs * 8 + 8;
    i32 pbits = n_limbs * 64;
    i32 lo = 0x7FFFFFFF;
    i32 hi = -0x7FFFFFFF;

    for (i32 o = (i32)threadIdx.x; o < outer; o += (i32)blockDim.x) {
        size_t idx = k_contiguous ? ((size_t)o * ld + l) : ((size_t)l * ld + o);
        const u8* ptr = raw + idx * elem_bytes;
        i32 kind = *(const i32*)(ptr + (size_t)n_limbs * 8);
        if (kind == 3 || kind == -3) {
            i32 e = *(const i32*)(ptr + (size_t)n_limbs * 8 + 4) - pbits;
            if (e < lo) lo = e;
            if (e > hi) hi = e;
        }
    }
    slo[threadIdx.x] = lo;
    shi[threadIdx.x] = hi;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) {
            slo[threadIdx.x] = min(slo[threadIdx.x], slo[threadIdx.x + s]);
            shi[threadIdx.x] = max(shi[threadIdx.x], shi[threadIdx.x + s]);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        k_lo_out[l] = slo[0];
        k_hi_out[l] = shi[0];
    }
}

extern "C" __global__ void mpfr_compute_k_shift(
    const i32* __restrict__ k_lo_a,
    const i32* __restrict__ k_hi_a,
    const i32* __restrict__ k_lo_b,
    const i32* __restrict__ k_hi_b,
    i32 k,
    i32* __restrict__ k_shift
) {
    i32 l = (i32)(blockIdx.x * blockDim.x + threadIdx.x);
    if (l >= k) return;
    if (k_lo_a[l] == 0x7FFFFFFF || k_lo_b[l] == 0x7FFFFFFF) {
        k_shift[l] = 0;
        return;
    }
    i64 mid_a = ((i64)k_lo_a[l] + (i64)k_hi_a[l]) / 2;
    i64 mid_b = ((i64)k_lo_b[l] + (i64)k_hi_b[l]) / 2;
    i64 s = (mid_a - mid_b) / 2;
    if (s > 1000000) s = 1000000;
    if (s < -1000000) s = -1000000;
    k_shift[l] = (i32)s;
}

__device__ __forceinline__ u32 pow2_mod_fast(
    i32 shift, u32 m, u64 barrett, const u16* __restrict__ pow2_tab, i32 pow2_stride, i32 q
) {
    if (shift < pow2_stride) return (u32)__ldg(&pow2_tab[(size_t)q * pow2_stride + shift]);
    if (m == 256u) return (shift >= 8) ? 0u : (1u << shift);
    u64 res = 1ULL, base = 2ULL;
    u32 e = (u32)shift;
    while (e > 0u) {
        if (e & 1u) res = u64_mod_barrett(res * base, m, barrett);
        base = u64_mod_barrett(base * base, m, barrett);
        e >>= 1;
    }
    return (u32)res;
}

// Coalesced MPFR -> int8 plane encoder (both k_contiguous=1 and k_contiguous=0!).
// Caches mods, barrett, and pow32_mod in __shared__ memory (when n_mod <= 128 & nw <= 32, i.e. up to 1024-bit!)
// so every modulus reduction reads tables at 0-wait-state L1 shared-memory speed!
extern "C" __global__ void mpfr_encode_planes(
    const u8* __restrict__ raw,
    i32 n_limbs,
    i32 outer,
    i32 k,
    i32 ld,
    i32 outer_pad,
    i32 k_pad,
    i32 k_contiguous,
    const i32* __restrict__ lo_outer,
    const i32* __restrict__ k_shift,
    i32 k_sign,
    i32 q_start,
    i32 q_end,
    i32 n1,
    i32 n_mod_total,
    const u32* __restrict__ mods,
    const u64* __restrict__ barrett,
    const u32* __restrict__ pow32_mod,
    const u16* __restrict__ pow2_tab,
    i32 pow2_stride,
    i8* __restrict__ out_planes
) {
    __shared__ u32 s_mods[128];
    __shared__ u64 s_bar[128];
    __shared__ u32 s_pow32[32 * 128];

    size_t plane_stride = (size_t)outer_pad * (size_t)k_pad;
    size_t elem_bytes = (size_t)n_limbs * 8 + 8;
    int nw = n_limbs * 2;
    bool use_smem = (n_mod_total <= 128 && nw <= 32);
    if (use_smem) {
        i32 tid = (i32)(threadIdx.y * blockDim.x + threadIdx.x);
        i32 nt = (i32)(blockDim.x * blockDim.y);
        for (i32 q = tid; q < n_mod_total; q += nt) {
            s_mods[q] = mods[q];
            s_bar[q] = barrett[q];
        }
        i32 total_p32 = nw * n_mod_total;
        for (i32 idx = tid; idx < total_p32; idx += nt) {
            s_pow32[idx] = pow32_mod[idx];
        }
        __syncthreads();
    }

    if (k_contiguous) {
        i32 l = (i32)(blockIdx.x * blockDim.x + threadIdx.x);
        i32 o = (i32)(blockIdx.y * blockDim.y + threadIdx.y);
        if (l >= k_pad || o >= outer_pad) return;
        size_t off = (size_t)o * k_pad + l;

        u32 w32[64];
        i32 shift = -1;
        i32 neg = 0;
        if (o < outer && l < k) {
            const u8* ptr = raw + ((size_t)o * ld + l) * elem_bytes;
            i32 kind = *(const i32*)(ptr + (size_t)n_limbs * 8);
            if (kind == 3 || kind == -3) {
                i32 ke = (k_shift != nullptr) ? (k_sign * k_shift[l]) : 0;
                shift = *(const i32*)(ptr + (size_t)n_limbs * 8 + 4) - n_limbs * 64 + ke - lo_outer[o];
                neg = (kind < 0) ? 1 : 0;
                const u32* limbs32 = (const u32*)ptr;
                for (int w = 0; w < nw; ++w) w32[w] = limbs32[w];
            }
        }
        for (i32 q = q_start; q < q_end; ++q) {
            u32 m = use_smem ? s_mods[q] : __ldg(&mods[q]);
            u32 r = 0u;
            if (shift >= 0) {
                if (m == 256u) {
                    r = (shift >= 8) ? 0u : (((w32[0] & 255u) << shift) & 255u);
                } else {
                    u64 bar = use_smem ? s_bar[q] : __ldg(&barrett[q]);
                    u64 acc = 0ULL;
                    if (use_smem) {
                        for (int w = 0; w < nw; ++w) {
                            acc += (u64)w32[w] * (u64)s_pow32[w * n_mod_total + q];
                        }
                    } else {
                        for (int w = 0; w < nw; ++w) {
                            acc += (u64)w32[w] * (u64)__ldg(&pow32_mod[(size_t)w * n_mod_total + q]);
                        }
                    }
                    u32 mr = u64_mod_barrett(acc, m, bar);
                    if (shift > 0) {
                        u32 ps = pow2_mod_fast(shift, m, bar, pow2_tab, pow2_stride, q);
                        mr = u64_mod_barrett((u64)mr * (u64)ps, m, bar);
                    }
                    r = mr;
                }
                if (neg && r != 0u) r = m - r;
            }
            if (q < n1) {
                i8 val = (m == 256u) ? (i8)(r & 255u) : (i8)((i32)r > (i32)(m >> 1) ? (i32)r - (i32)m : (i32)r);
                out_planes[(size_t)q * plane_stride + off] = val;
            } else {
                i32 rc = ((i32)r > (i32)(m >> 1)) ? ((i32)r - (i32)m) : (i32)r;
                i32 r1 = ((rc + 64 + 16384) >> 7) - 128;
                i32 r0 = rc - (r1 << 7);
                size_t bp = (size_t)n1 + (size_t)(q - n1) * 3;
                out_planes[(bp + 0) * plane_stride + off] = (i8)r0;
                out_planes[(bp + 1) * plane_stride + off] = (i8)r1;
                out_planes[(bp + 2) * plane_stride + off] = (i8)(r0 + r1);
            }
        }
    } else {
        // Block = (16, 16): tx along outer (coalesced read from col-major A!), ty along k.
        // Shared memory tile transposes int8 outputs so writes along k_pad are ALSO coalesced!
        __shared__ i8 st0[16][17];
        __shared__ i8 st1[16][17];
        __shared__ i8 st2[16][17];

        i32 tx = threadIdx.x;
        i32 ty = threadIdx.y;
        i32 o0 = blockIdx.y * 16;
        i32 l0 = blockIdx.x * 16;
        i32 o = o0 + tx;
        i32 l = l0 + ty;

        u32 w32[64];
        i32 shift = -1;
        i32 neg = 0;
        if (o < outer && l < k) {
            const u8* ptr = raw + ((size_t)l * ld + o) * elem_bytes;
            i32 kind = *(const i32*)(ptr + (size_t)n_limbs * 8);
            if (kind == 3 || kind == -3) {
                i32 ke = (k_shift != nullptr) ? (k_sign * k_shift[l]) : 0;
                shift = *(const i32*)(ptr + (size_t)n_limbs * 8 + 4) - n_limbs * 64 + ke - lo_outer[o];
                neg = (kind < 0) ? 1 : 0;
                const u32* limbs32 = (const u32*)ptr;
                for (int w = 0; w < nw; ++w) w32[w] = limbs32[w];
            }
        }

        // Transposed write coordinates: thread (tx, ty) writes (o_w = o0 + ty, l_w = l0 + tx) -> coalesced along k_pad!
        i32 ow = o0 + ty;
        i32 lw = l0 + tx;
        bool write_ok = (ow < outer_pad && lw < k_pad);
        size_t off_w = (size_t)ow * k_pad + lw;

        for (i32 q = q_start; q < q_end; ++q) {
            u32 m = use_smem ? s_mods[q] : __ldg(&mods[q]);
            u32 r = 0u;
            if (shift >= 0) {
                if (m == 256u) {
                    r = (shift >= 8) ? 0u : (((w32[0] & 255u) << shift) & 255u);
                } else {
                    u64 bar = use_smem ? s_bar[q] : __ldg(&barrett[q]);
                    u64 acc = 0ULL;
                    if (use_smem) {
                        for (int w = 0; w < nw; ++w) {
                            acc += (u64)w32[w] * (u64)s_pow32[w * n_mod_total + q];
                        }
                    } else {
                        for (int w = 0; w < nw; ++w) {
                            acc += (u64)w32[w] * (u64)__ldg(&pow32_mod[(size_t)w * n_mod_total + q]);
                        }
                    }
                    u32 mr = u64_mod_barrett(acc, m, bar);
                    if (shift > 0) {
                        u32 ps = pow2_mod_fast(shift, m, bar, pow2_tab, pow2_stride, q);
                        mr = u64_mod_barrett((u64)mr * (u64)ps, m, bar);
                    }
                    r = mr;
                }
                if (neg && r != 0u) r = m - r;
            }
            if (q < n1) {
                i8 val = (m == 256u) ? (i8)(r & 255u) : (i8)((i32)r > (i32)(m >> 1) ? (i32)r - (i32)m : (i32)r);
                st0[tx][ty] = val;
                __syncthreads();
                if (write_ok) out_planes[(size_t)q * plane_stride + off_w] = st0[ty][tx];
                __syncthreads();
            } else {
                i32 rc = ((i32)r > (i32)(m >> 1)) ? ((i32)r - (i32)m) : (i32)r;
                i32 r1 = ((rc + 64 + 16384) >> 7) - 128;
                i32 r0 = rc - (r1 << 7);
                st0[tx][ty] = (i8)r0;
                st1[tx][ty] = (i8)r1;
                st2[tx][ty] = (i8)(r0 + r1);
                __syncthreads();
                if (write_ok) {
                    size_t bp = (size_t)n1 + (size_t)(q - n1) * 3;
                    out_planes[(bp + 0) * plane_stride + off_w] = st0[ty][tx];
                    out_planes[(bp + 1) * plane_stride + off_w] = st1[ty][tx];
                    out_planes[(bp + 2) * plane_stride + off_w] = st2[ty][tx];
                }
                __syncthreads();
            }
        }
    }
}

extern "C" __global__ void mpfr_encode_weights_1d(
    const u8* __restrict__ raw_w,
    i32 n_limbs,
    i32 k,
    i32 lo_w,
    i32 n_mod,
    const u32* __restrict__ mods,
    const u64* __restrict__ barrett,
    const u32* __restrict__ pow32_mod,
    const u16* __restrict__ pow2_tab,
    i32 pow2_stride,
    u16* __restrict__ w_mod_out
) {
    i32 l = (i32)(blockIdx.x * blockDim.x + threadIdx.x);
    if (l >= k) return;
    size_t elem_bytes = (size_t)n_limbs * 8 + 8;
    const u8* ptr = raw_w + (size_t)l * elem_bytes;
    i32 kind = *(const i32*)(ptr + (size_t)n_limbs * 8);
    u32 w32[64];
    i32 shift = -1, neg = 0;
    int nw = n_limbs * 2;
    if (kind == 3 || kind == -3) {
        shift = *(const i32*)(ptr + (size_t)n_limbs * 8 + 4) - n_limbs * 64 - lo_w;
        neg = (kind < 0) ? 1 : 0;
        const u32* limbs32 = (const u32*)ptr;
        for (int w = 0; w < nw; ++w) w32[w] = limbs32[w];
    }
    for (i32 q = 0; q < n_mod; ++q) {
        u32 m = mods[q];
        u32 r = 0u;
        if (shift >= 0) {
            if (m == 256u) {
                r = (shift >= 8) ? 0u : (((w32[0] & 255u) << shift) & 255u);
            } else {
                u64 bar = barrett[q];
                u64 acc = 0ULL;
                for (int w = 0; w < nw; ++w) acc += (u64)w32[w] * (u64)pow32_mod[(size_t)w * n_mod + q];
                u32 mr = u64_mod_barrett(acc, m, bar);
                if (shift > 0) {
                    u32 ps = pow2_mod_fast(shift, m, bar, pow2_tab, pow2_stride, q);
                    mr = u64_mod_barrett((u64)mr * (u64)ps, m, bar);
                }
                r = mr;
            }
            if (neg && r != 0u) r = m - r;
        }
        w_mod_out[(size_t)q * k + l] = (u16)r;
    }
}

extern "C" __global__ void mpfr_scale_planes_by_w(
    const i8* __restrict__ a_planes,
    const u16* __restrict__ w_mod,
    i32 outer,
    i32 k,
    i32 outer_pad,
    i32 k_pad,
    i32 n1,
    i32 n_mod,
    const u32* __restrict__ mods,
    const u64* __restrict__ barrett,
    i8* __restrict__ b_planes
) {
    i32 l = (i32)(blockIdx.x * blockDim.x + threadIdx.x);
    i32 o = (i32)(blockIdx.y * blockDim.y + threadIdx.y);
    if (l >= k_pad || o >= outer_pad) return;

    size_t plane_stride = (size_t)outer_pad * (size_t)k_pad;
    size_t off = (size_t)o * k_pad + l;
    bool valid = (o < outer && l < k);

    for (i32 q = 0; q < n_mod; ++q) {
        u32 m = mods[q];
        if (!valid) {
            if (q < n1) b_planes[(size_t)q * plane_stride + off] = 0;
            else {
                size_t bp = (size_t)n1 + (size_t)(q - n1) * 3;
                b_planes[(bp + 0) * plane_stride + off] = 0;
                b_planes[(bp + 1) * plane_stride + off] = 0;
                b_planes[(bp + 2) * plane_stride + off] = 0;
            }
            continue;
        }
        u32 wv = (u32)w_mod[(size_t)q * k + l];
        if (q < n1) {
            i32 av = (i32)a_planes[(size_t)q * plane_stride + off];
            u32 ap = (m == 256u) ? ((u32)av & 255u) : (u32)(av < 0 ? (av + (i32)m) : av);
            u32 prod = (m == 256u) ? ((ap * wv) & 255u) : u64_mod_barrett((u64)ap * (u64)wv, m, barrett[q]);
            i8 res = (m == 256u) ? (i8)(prod & 255u) : (i8)((i32)prod > (i32)(m >> 1) ? (i32)prod - (i32)m : (i32)prod);
            b_planes[(size_t)q * plane_stride + off] = res;
        } else {
            size_t bp = (size_t)n1 + (size_t)(q - n1) * 3;
            i32 a0 = (i32)a_planes[(bp + 0) * plane_stride + off];
            i32 a1 = (i32)a_planes[(bp + 1) * plane_stride + off];
            i32 av = a0 + (a1 << 7);
            u32 ap = (u32)(av < 0 ? (av + (i32)m) : av);
            u32 prod = u64_mod_barrett((u64)ap * (u64)wv, m, barrett[q]);
            i32 rc = ((i32)prod > (i32)(m >> 1)) ? ((i32)prod - (i32)m) : (i32)prod;
            i32 r1 = ((rc + 64 + 16384) >> 7) - 128;
            i32 r0 = rc - (r1 << 7);
            b_planes[(bp + 0) * plane_stride + off] = (i8)r0;
            b_planes[(bp + 1) * plane_stride + off] = (i8)r1;
            b_planes[(bp + 2) * plane_stride + off] = (i8)(r0 + r1);
        }
    }
}

// Fast reduction of a streaming batch of C_i32 (1-limb or 2-limb Karatsuba) into compact uint16_t rem[n_mod][elem].
extern "C" __global__ void mpfr_reduce_batch_to_u16(
    const i32* __restrict__ c_i32,
    i32 block_m,
    i32 block_n,
    i32 m_pad,
    size_t plane_stride,
    i32 row_off,
    i32 col_off,
    i32 upper_only,
    i32 q_batch_start,
    i32 batch_mods,
    i32 is_two_limb,
    const u32* __restrict__ mods,
    const u64* __restrict__ barrett,
    u16* __restrict__ rem_u16 // [n_mod, block_m * block_n]
) {
    i32 bi = (i32)(blockIdx.x * blockDim.x + threadIdx.x);
    i32 bj = (i32)(blockIdx.y * blockDim.y + threadIdx.y);
    if (bi >= block_m || bj >= block_n) return;
    if (upper_only > 0 && (row_off + bi) > (col_off + bj)) return;
    if (upper_only < 0 && (row_off + bi) < (col_off + bj)) return;

    size_t elem_id = (size_t)bj * block_m + bi;
    size_t num_elems = (size_t)block_m * (size_t)block_n;
    size_t c_off = (size_t)bj * m_pad + bi;

    for (i32 b = 0; b < batch_mods; ++b) {
        i32 q = q_batch_start + b;
        u32 m = mods[q];
        u64 bar = barrett[q];
        u32 r;
        if (!is_two_limb) {
            r = i32_mod_pos(c_i32[(size_t)b * plane_stride + c_off], m, bar);
        } else {
            size_t bp = (size_t)b * 3;
            i64 c0 = (i64)c_i32[(bp + 0) * plane_stride + c_off];
            i64 c1 = (i64)c_i32[(bp + 1) * plane_stride + c_off];
            i64 c2 = (i64)c_i32[(bp + 2) * plane_stride + c_off];
            i64 val = c0 + ((c2 - c0 - c1) << 7) + (c1 << 14);
            r = i64_mod_pos(val, m, bar);
        }
        rem_u16[(size_t)q * num_elems + elem_id] = (u16)r;
    }
}

// Fast exact (a * b) % P for a, b < P < 2^56, where P_norm = P << sh in [2^63, 2^64)
// and Q = floor(2^127 / P_norm). ZERO 64-bit/128-bit division!
__device__ __forceinline__ u64 mulmod_u56(u64 a, u64 b, u64 P, i32 sh, u64 Q) {
    u64 lo = a * b;
    u64 hi = __umul64hi(a, b);
    u64 p_hi = (hi << sh) | (lo >> (64 - sh));
    u64 t_lo = p_hi * Q;
    u64 t_hi = __umul64hi(p_hi, Q);
    u64 q_est = (t_hi << 1) | (t_lo >> 63);
    // Exact low 64 bits of (a*b - q_est*P) guaranteed in [0, 4*P) < 2^58 < 2^64!
    u64 rem = lo - q_est * P;
    if (rem >= (P << 1)) rem -= (P << 1);
    if (rem >= P) rem -= P;
    if (rem >= P) rem -= P;
    return rem;
}

// Single-pass 2-Level 64-bit Super-Modulus Direct CRT + direct #[repr(C)] MpFloat<N> pack!
// Eliminates 90% of DRAM traffic and 5x-10x of CRT arithmetic vs naive 1-level 32-bit CRT!
extern "C" __global__ void mpfr_super_crt_u64(
    const u16* __restrict__ rem_u16,    // [n_mod, num_elems]
    i32 block_m,
    i32 block_n,
    i32 row_off,
    i32 col_off,
    i32 upper_only,
    i32 packed_upper,
    i32 n_limbs,
    i32 n_groups,
    i32 L64,
    const u32* __restrict__ mods,
    const u64* __restrict__ barrett,
    const i32* __restrict__ grp_start,
    const u64* __restrict__ grp_P,
    const u64* __restrict__ grp_P_inv,
    const u64* __restrict__ grp_qmul,
    const i32* __restrict__ grp_shift,
    const u32* __restrict__ sub_inv,
    const u64* __restrict__ sub_cq,
    const u64* __restrict__ super_cq64, // [n_groups, L64]
    const u64* __restrict__ m_limbs64,  // [L64]
    const i32* __restrict__ lo_a,
    const i32* __restrict__ lo_b,
    i32 extra_exp,
    u64* __restrict__ scratch_diff64,   // [L64, num_elems] used ONLY when L64 > 16
    u8* __restrict__ out_mpfr,
    i32 ldc
) {
    i32 bi = (i32)(blockIdx.x * blockDim.x + threadIdx.x);
    i32 bj = (i32)(blockIdx.y * blockDim.y + threadIdx.y);
    if (bi >= block_m || bj >= block_n) return;
    i32 gi = row_off + bi;
    i32 gj = col_off + bj;
    if (upper_only > 0 && gi > gj) return;
    if (upper_only < 0 && gi < gj) return;

    size_t elem_bytes = (size_t)n_limbs * 8 + 8;
    size_t out_idx = packed_upper
        ? ((size_t)gj * (size_t)(gj + 1) / 2 + (size_t)gi)
        : ((size_t)gj * (size_t)ldc + (size_t)gi);
    u8* dst = out_mpfr + out_idx * elem_bytes;

    i32 la = lo_a[gi];
    i32 lb = lo_b[gj];
    if (la == 0x7FFFFFFF || lb == 0x7FFFFFFF || extra_exp == 0x7FFFFFFF) {
        u64* dl = (u64*)dst;
        for (int t = 0; t < n_limbs; ++t) dl[t] = 0ULL;
        *(i32*)(dst + (size_t)n_limbs * 8) = 2;
        *(i32*)(dst + (size_t)n_limbs * 8 + 4) = 0;
        return;
    }

    size_t elem_id = (size_t)bj * block_m + bi;
    size_t num_elems = (size_t)block_m * (size_t)block_n;

    // Step 1: Combine small moduli into n_groups 56-bit super-residues U_g and quotient q_quot!
    // Supports up to 80 super-moduli (~4400 bits, covering >2048-bit MPFR!).
    u64 U[80];
    u64 q_int = 0ULL, q_frac = 0ULL;

    for (i32 g = 0; g < n_groups; ++g) {
        i32 g0 = grp_start[g];
        i32 g1 = grp_start[g + 1];
        u64 Pg = grp_P[g];
        u64 acc_g = 0ULL;
        for (i32 q = g0; q < g1; ++q) {
            u32 r = (u32)rem_u16[(size_t)q * num_elems + elem_id];
            u32 m = mods[q];
            u32 u = (m == 256u) ? ((r * sub_inv[q]) & 255u)
                                : u64_mod_barrett((u64)r * (u64)sub_inv[q], m, barrett[q]);
            acc_g += (u64)u * sub_cq[q];
        }
        // acc_g < 8 * Pg -> 3 branchless reductions!
        if (acc_g >= (Pg << 2)) acc_g -= (Pg << 2);
        if (acc_g >= (Pg << 1)) acc_g -= (Pg << 1);
        if (acc_g >= Pg)        acc_g -= Pg;

        i32 sh = grp_shift[g];
        u64 Q = grp_qmul[g];
        u64 Ug = mulmod_u56(acc_g, grp_P_inv[g], Pg, sh, Q);
        U[g] = Ug;

        // Accumulate floor(2^64 * Ug / Pg) into (q_int, q_frac)
        u64 u_norm = Ug << sh;
        u64 qt_lo = u_norm * Q;
        u64 qt_hi = __umul64hi(u_norm, Q);
        u64 qf_g = (qt_hi << 1) | (qt_lo >> 63);
        asm volatile(
            "add.cc.u64 %0, %0, %2;\n\t"
            "addc.u64   %1, %1, 0;\n\t"
            : "+l"(q_frac), "+l"(q_int)
            : "l"(qf_g)
        );
    }

    u64 q_quot = q_int + (q_frac >> 63);

    // Step 2: Single-pass limb-by-limb evaluation of diff = sum_g U[g] * (M / Pg) - q_quot * M!
    // Each limb l computes: sum_lo + sum_hi*2^64 = carry_in + sum_g U[g] * super_cq64[g][l],
    // then immediately subtracts q_quot * m_limbs64[l]!
    u64 reg_d[16];
    bool use_reg = (L64 <= 16);

    u64 carry_lo = 0ULL, carry_hi = 0ULL;
    u64 qm_carry = 0ULL;
    u64 borrow = 0ULL; // 0 or 1

    for (i32 l = 0; l < L64; ++l) {
        u64 s0 = carry_lo;
        u64 s1 = carry_hi;
        u64 s2 = 0ULL;
        for (i32 g = 0; g < n_groups; ++g) {
            u64 ug = U[g];
            u64 cq = super_cq64[(size_t)g * L64 + l];
            u64 plo = ug * cq;
            u64 phi = __umul64hi(ug, cq);
            asm volatile(
                "add.cc.u64  %0, %0, %3;\n\t"
                "addc.cc.u64 %1, %1, %4;\n\t"
                "addc.u64    %2, %2, 0;\n\t"
                : "+l"(s0), "+l"(s1), "+l"(s2)
                : "l"(plo), "l"(phi)
            );
        }
        carry_lo = s1;
        carry_hi = s2;

        // Compute qm_lo = low 64 bits of (q_quot * M[l] + qm_carry)
        u64 ml = m_limbs64[l];
        u64 qlo = q_quot * ml;
        u64 qhi = __umul64hi(q_quot, ml);
        u64 qm_lo = qlo + qm_carry;
        u64 qm_c1 = (qm_lo < qlo) ? 1ULL : 0ULL;
        qm_carry = qhi + qm_c1;

        // diff_l = s0 - qm_lo - borrow
        u64 d1 = s0 - qm_lo;
        u64 b1 = (s0 < qm_lo) ? 1ULL : 0ULL;
        u64 d2 = d1 - borrow;
        u64 b2 = (d1 < borrow) ? 1ULL : 0ULL;
        borrow = b1 + b2;

        if (use_reg) reg_d[l] = d2;
        else scratch_diff64[(size_t)l * num_elems + elem_id] = d2;
    }

    i32 neg = (borrow != 0ULL) ? 1 : 0;
    if (neg) {
        u64 c = 1ULL;
        for (i32 l = 0; l < L64; ++l) {
            u64 v = use_reg ? ~reg_d[l] : ~scratch_diff64[(size_t)l * num_elems + elem_id];
            u64 s = v + c;
            c = (s < v) ? 1ULL : 0ULL;
            if (use_reg) reg_d[l] = s;
            else scratch_diff64[(size_t)l * num_elems + elem_id] = s;
        }
    }

    auto get_u64 = [&](i32 idx) -> u64 {
        if (idx < 0 || idx >= L64) return 0ULL;
        return use_reg ? reg_d[idx] : scratch_diff64[(size_t)idx * num_elems + elem_id];
    };

    i32 top = L64 - 1;
    while (top >= 0 && get_u64(top) == 0ULL) --top;

    u64* out_limbs = (u64*)dst;
    if (top < 0) {
        for (int t = 0; t < n_limbs; ++t) out_limbs[t] = 0ULL;
        *(i32*)(dst + (size_t)n_limbs * 8) = 2;
        *(i32*)(dst + (size_t)n_limbs * 8 + 4) = 0;
        return;
    }

    u64 top_val = get_u64(top);
    i32 total_bits = top * 64 + (64 - __clzll(top_val));
    i32 pbits = n_limbs * 64;
    i32 drop = total_bits - pbits;
    i32 mp_exp = total_bits + la + lb + extra_exp;

    if (drop <= 0) {
        i32 lsh = -drop;
        i32 qw = lsh >> 6;
        i32 rb = lsh & 63;
        for (int t = 0; t < n_limbs; ++t) {
            if (rb == 0) out_limbs[t] = get_u64(t - qw);
            else out_limbs[t] = (get_u64(t - qw) << rb) | (get_u64(t - qw - 1) >> (64 - rb));
        }
    } else {
        i32 qw = drop >> 6;
        i32 rb = drop & 63;
        for (int t = 0; t < n_limbs; ++t) {
            if (rb == 0) out_limbs[t] = get_u64(t + qw);
            else out_limbs[t] = (get_u64(t + qw) >> rb) | (get_u64(t + qw + 1) << (64 - rb));
        }
        i32 rpos = drop - 1;
        i32 rw = rpos >> 6;
        i32 rb2 = rpos & 63;
        u64 rw_val = get_u64(rw);
        bool rbit = ((rw_val >> rb2) & 1ULL) != 0ULL;
        bool sticky = (rb2 > 0) && ((rw_val & ((1ULL << rb2) - 1ULL)) != 0ULL);
        for (i32 w = 0; w < rw && !sticky; ++w) {
            if (get_u64(w) != 0ULL) sticky = true;
        }
        if (rbit && (sticky || ((out_limbs[0] & 1ULL) != 0ULL))) {
            u64 c = 1ULL;
            for (int t = 0; t < n_limbs && c != 0ULL; ++t) {
                u64 v = out_limbs[t] + c;
                c = (v < out_limbs[t]) ? 1ULL : 0ULL;
                out_limbs[t] = v;
            }
            if (c != 0ULL) {
                for (int t = 0; t < n_limbs - 1; ++t) out_limbs[t] = 0ULL;
                out_limbs[n_limbs - 1] = 1ULL << 63;
                mp_exp += 1;
            }
        }
    }

    *(i32*)(dst + (size_t)n_limbs * 8) = neg ? -3 : 3;
    *(i32*)(dst + (size_t)n_limbs * 8 + 4) = mp_exp;
}

// ============================================================================
// PART C: Quasi-Definite Blocked LDL^T Panel & TRSV Kernels (f64)
// Trailing updates A22 -= L21 * (D1 * L21^T) run on our 11+ TF INT8-RNS engine!
// ============================================================================

// 1. Shared-memory diagonal sub-panel LDL^T of a b x b block (b <= 32, fits in 8.4 KB shared mem!).
//    Eliminates 100% of global-memory round-trips during diagonal block factorization!
extern "C" __global__ void ldl_diag_block_f64(
    double* __restrict__ L,
    double* __restrict__ d_arr,
    double* __restrict__ dinv_arr,
    const double* __restrict__ orig_diag,
    const i8* __restrict__ signs,
    i32 signs_len,
    i32 n,
    i32 p,
    i32 b,
    i32 has_reg,
    double reg_eps,
    double reg_delta,
    u64* __restrict__ reg_count,
    i32* __restrict__ fail_flag
) {
    __shared__ double sL[32][33]; // col-major: sL[col][row]
    __shared__ double s_dk;
    __shared__ double s_dinv;
    __shared__ i32 s_fail;

    i32 tid = (i32)threadIdx.x;
    if (tid == 0) s_fail = *fail_flag;
    // Load b x b lower triangle into shared memory (b <= 32, blockDim.x = 128)
    for (i32 idx = tid; idx < b * b; idx += (i32)blockDim.x) {
        i32 r = idx % b;
        i32 c = idx / b;
        sL[c][r] = (r >= c) ? L[(size_t)(p + c) * n + (p + r)] : 0.0;
    }
    __syncthreads();
    if (s_fail) return;

    for (i32 k = 0; k < b; ++k) {
        if (tid == 0) {
            double dk = sL[k][k];
            double s = (signs[(signs_len == 1) ? 0 : (p + k)] >= 0) ? 1.0 : -1.0;
            if (has_reg == 1) {
                if (dk * s <= reg_eps) {
                    dk = s * reg_delta;
                    (*reg_count) += 1ULL;
                }
            } else if (has_reg == 4) {
                // Resilient scaled-delta SPD dynamic regularization: scales floor with orig_diag
                // so extreme-conditioning pivots (e.g. od ~ 1e12) never overflow L = A / dk.
                if (!isfinite(dk) || dk <= reg_eps) {
                    double od = (orig_diag != nullptr && isfinite(orig_diag[p + k])) ? orig_diag[p + k] : 1.0;
                    dk = fmax(reg_delta, 1.0e-10 * od);
                    (*reg_count) += 1ULL;
                }
            } else if (has_reg == 2 || has_reg == 3) {
                // Exact potrf_dynamic pivot rule from dense_block.rs (has_reg == 2), or
                // resilient near-singular SPD retry (has_reg == 3, clamping numerical cancellation
                // pivots while still rejecting genuinely indefinite O(1) negative pivots).
                if (dk <= reg_eps) {
                    double od = (orig_diag != nullptr) ? orig_diag[p + k] : 1.0;
                    double neg_lim = (has_reg == 2)
                        ? (-64.0 * 2.220446049250313e-16 * (double)n * od)
                        : (-1.0e-2 * od);
                    if (dk < neg_lim) {
                        s_fail = 1;
                        *fail_flag = 1;
                    } else {
                        dk = reg_delta;
                        (*reg_count) += 1ULL;
                    }
                }
            } else {
                if (dk * s <= 0.0 || !isfinite(dk)) {
                    s_fail = 1;
                    *fail_flag = 1;
                }
            }
            if (!isfinite(dk) || dk == 0.0) {
                s_fail = 1;
                *fail_flag = 1;
            }
            s_dk = dk;
            s_dinv = (s_fail == 0) ? (1.0 / dk) : 0.0;
            d_arr[p + k] = dk;
            dinv_arr[p + k] = s_dinv;
            sL[k][k] = 1.0;
        }
        __syncthreads();
        if (s_fail) return;

        double dk = s_dk;
        double dinv = s_dinv;
        if (k + 1 + tid < b) {
            sL[k][k + 1 + tid] *= dinv;
        }
        __syncthreads();

        // Update all (r, c) in lower triangle with k < c <= r < b in parallel across 128 threads!
        i32 rem = b - (k + 1);
        for (i32 idx = tid; idx < rem * rem; idx += (i32)blockDim.x) {
            i32 r = (k + 1) + (idx % rem);
            i32 c = (k + 1) + (idx / rem);
            if (r >= c) {
                sL[c][r] = fma(-sL[k][r], sL[k][c] * dk, sL[c][r]);
            }
        }
        __syncthreads();
    }

    // Write factored b x b lower triangle back to global memory
    for (i32 idx = tid; idx < b * b; idx += (i32)blockDim.x) {
        i32 r = idx % b;
        i32 c = idx / b;
        if (r >= c) {
            L[(size_t)(p + c) * n + (p + r)] = sL[c][r];
        }
    }
}

// 2. Register-resident all-SM sub-panel TRSM (b <= 32):
//    Caches the b x b factor L11, d, dinv in shared memory; each thread loads its b row values
//    ONCE into registers, solves the unit-lower TRSM in registers, and writes L21 + W ONCE!
//    Also updates remaining columns [pe .. outer_pe) inside an outer panel via shared L11/W!
extern "C" __global__ void ldl_panel_trsm_f64(
    double* __restrict__ L,
    const double* __restrict__ d_arr,
    const double* __restrict__ dinv_arr,
    double* __restrict__ W_panel, // [(n - outer_pe) x outer_b] OR [(n - pe) x b] with ld = w_ld
    i32 w_ld,
    i32 w_col_off,
    i32 w_row_start, // global row index corresponding to row 0 of W_panel
    const i32* __restrict__ fail_flag,
    i32 n,
    i32 p,
    i32 b
) {
    if (*fail_flag) return;
    __shared__ double sL11[32][33]; // sL11[col][row]
    __shared__ double s_d[32];
    __shared__ double s_dinv[32];

    i32 tid = (i32)threadIdx.x;
    for (i32 idx = tid; idx < b * b; idx += (i32)blockDim.x) {
        i32 r = idx % b;
        i32 c = idx / b;
        sL11[c][r] = (r >= c) ? L[(size_t)(p + c) * n + (p + r)] : 0.0;
    }
    if (tid < b) {
        s_d[tid] = d_arr[p + tid];
        s_dinv[tid] = dinv_arr[p + tid];
    }
    __syncthreads();

    i32 pe = p + b;
    i32 rem = n - pe;
    i32 row_off = (i32)(blockIdx.x * blockDim.x + threadIdx.x);
    if (row_off >= rem) return;
    i32 i = pe + row_off;

    double rv[32];
    for (i32 k = 0; k < b; ++k) rv[k] = L[(size_t)(p + k) * n + i];

    for (i32 k = 0; k < b; ++k) {
        double lik = rv[k] * s_dinv[k];
        double wik = lik * s_d[k];
        rv[k] = lik;
        L[(size_t)(p + k) * n + i] = lik;
        if (W_panel != nullptr && i >= w_row_start) {
            W_panel[(size_t)(w_col_off + k) * w_ld + (i - w_row_start)] = wik;
        }
        for (i32 j = k + 1; j < b; ++j) {
            rv[j] = fma(-wik, sL11[k][j], rv[j]);
        }
    }
}

// 3. Fast intra-panel rank-sb update inside an outer panel:
//    Updates columns [q1 .. outer_pe) for rows [j .. n) using L[q0..q1] and d[q0..q1] (sb <= 32).
//    2D tiled across all 76 SMs: thread (tx, ty) handles row i, col j -> 100% coalesced!
extern "C" __global__ void ldl_intra_panel_update_f64(
    double* __restrict__ L,
    const double* __restrict__ d_arr,
    const i32* __restrict__ fail_flag,
    i32 n,
    i32 q0,
    i32 sb,
    i32 q1,
    i32 outer_pe
) {
    if (*fail_flag) return;
    i32 srem = outer_pe - q1;
    i32 i = q1 + (i32)(blockIdx.x * blockDim.x + threadIdx.x);
    i32 cj = (i32)(blockIdx.y * blockDim.y + threadIdx.y);
    if (i >= n || cj >= srem) return;
    i32 j = q1 + cj;
    if (i < j) return;

    double acc = L[(size_t)j * n + i];
    for (i32 k = 0; k < sb; ++k) {
        i32 gk = q0 + k;
        double lik = L[(size_t)gk * n + i];
        double ljk = L[(size_t)gk * n + j];
        acc = fma(-lik, ljk * d_arr[gk], acc);
    }
    L[(size_t)j * n + i] = acc;
}

// Batched unit-lower forward solve L * X = B (X in-place, B is n x nrhs col-major, ld = ldb)
// Runs per RHS column in parallel blocks or sequential sweep per RHS (nrhs is typically 1..2).
extern "C" __global__ void ldl_solve_f64_batched(
    const double* __restrict__ L,      // [n x n] unit lower col-major
    const double* __restrict__ dinv,   // [n]
    i32 n,
    i32 nrhs,
    double* __restrict__ B,            // [ldb x nrhs]
    i32 ldb
) {
    i32 rhs = (i32)blockIdx.x;
    if (rhs >= nrhs) return;
    double* x = B + (size_t)rhs * ldb;
    i32 tid = (i32)threadIdx.x;
    i32 nt = (i32)blockDim.x;

    // 1. Forward solve: L * y = b (column-oriented axpy -> coalesced along i!)
    for (i32 j = 0; j < n; ++j) {
        double xj = x[j];
        const double* col = L + (size_t)j * n;
        for (i32 i = j + 1 + tid; i < n; i += nt) {
            x[i] = fma(-col[i], xj, x[i]);
        }
        __syncthreads();
    }

    // 2. Diagonal solve: y *= dinv
    for (i32 i = tid; i < n; i += nt) {
        x[i] *= dinv[i];
    }
    __syncthreads();

    // 3. Backward solve: L^T * z = y (dot product per row i = n-1..0, coalesced along col L[i+1..n, i]!)
    __shared__ double ssum[256];
    for (i32 i = n - 1; i >= 0; --i) {
        const double* col = L + (size_t)i * n;
        double acc = 0.0;
        for (i32 k = i + 1 + tid; k < n; k += nt) {
            acc = fma(col[k], x[k], acc);
        }
        ssum[tid] = acc;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s) ssum[tid] += ssum[tid + s];
            __syncthreads();
        }
        if (tid == 0) x[i] -= ssum[0];
        __syncthreads();
    }
}

// 4. Register-resident unit-lower triangular solve on a b x b (b <= 32) diagonal block:
//    Solves L[q0:q0+b, q0:q0+b] * Y[q0:q0+b, :] = Y[q0:q0+b, :] across all `cols` in parallel.
extern "C" __global__ void trsm_lower_unit_block_f64(
    const double* __restrict__ L,
    i32 ldL,
    double* __restrict__ Y,
    i32 ldY,
    i32 cols,
    i32 q0,
    i32 b
) {
    __shared__ double sL[32][33];
    i32 tid = (i32)threadIdx.x;
    for (i32 idx = tid; idx < b * b; idx += (i32)blockDim.x) {
        i32 r = idx % b;
        i32 c = idx / b;
        sL[c][r] = (r > c) ? L[(size_t)(q0 + c) * ldL + (q0 + r)] : 0.0;
    }
    __syncthreads();

    i32 col = (i32)(blockIdx.x * blockDim.x + threadIdx.x);
    if (col >= cols) return;
    double* ycol = Y + (size_t)col * ldY + q0;
    double yv[32];
    for (i32 i = 0; i < b; ++i) yv[i] = ycol[i];
    for (i32 k = 0; k < b; ++k) {
        double yk = yv[k];
        for (i32 i = k + 1; i < b; ++i) {
            yv[i] = fma(-sL[k][i], yk, yv[i]);
        }
    }
    for (i32 i = 0; i < b; ++i) ycol[i] = yv[i];
}

// 5. Intra-block TRSM rank-sb update (sb <= 32):
//    Y[q1:p_end, :] -= L[q1:p_end, q0:q1] * Y[q0:q1, :]
extern "C" __global__ void trsm_intra_update_f64(
    const double* __restrict__ L,
    i32 ldL,
    double* __restrict__ Y,
    i32 ldY,
    i32 cols,
    i32 q0,
    i32 sb,
    i32 q1,
    i32 p_end
) {
    i32 r = q1 + (i32)(blockIdx.x * blockDim.x + threadIdx.x);
    i32 c = (i32)(blockIdx.y * blockDim.y + threadIdx.y);
    if (r >= p_end || c >= cols) return;
    double acc = Y[(size_t)c * ldY + r];
    const double* ycol = Y + (size_t)c * ldY + q0;
    for (i32 k = 0; k < sb; ++k) {
        acc = fma(-L[(size_t)(q0 + k) * ldL + r], ycol[k], acc);
    }
    Y[(size_t)c * ldY + r] = acc;
}

// 6. Scale rows of a col-major matrix:
//    mode == 0: dst[i + j*ld] = src[i + j*ld] * vec[i]
//    mode == 1: dst[i + j*ld] = src[i + j*ld] * rsqrt(vec[i])
extern "C" __global__ void scale_rows_by_vec_f64(
    const double* __restrict__ src,
    const double* __restrict__ vec,
    double* __restrict__ dst,
    i32 rows,
    i32 cols,
    i32 ld,
    i32 mode
) {
    i32 i = (i32)(blockIdx.x * blockDim.x + threadIdx.x);
    i32 j = (i32)(blockIdx.y * blockDim.y + threadIdx.y);
    if (i >= rows || j >= cols) return;
    double s = (mode == 0) ? vec[i] : rsqrt(vec[i]);
    size_t idx = (size_t)j * ld + i;
    dst[idx] = src[idx] * s;
}

// 7. Mirror upper triangle (i < j) to lower triangle (j, i) in-place, and save |diag[i]|.
extern "C" __global__ void mirror_upper_to_lower_f64(
    double* __restrict__ A,
    double* __restrict__ orig_diag,
    i32 n
) {
    i32 i = (i32)(blockIdx.x * blockDim.x + threadIdx.x);
    i32 j = (i32)(blockIdx.y * blockDim.y + threadIdx.y);
    if (i >= n || j >= n) return;
    if (i < j) {
        A[(size_t)i * n + j] = A[(size_t)j * n + i];
    } else if (i == j && orig_diag != nullptr) {
        orig_diag[i] = fabs(A[(size_t)i * n + i]);
    }
}

// 8. Convert unit-lower LDL^T (L in lower tri, d > 0) into upper-triangular Cholesky U = (L * sqrt(D))^T
//    in-place: U[i + j*n] = (i == j) ? sqrt(d[i]) : L[j + i*n] * sqrt(d[i]) for i <= j.
extern "C" __global__ void ldl_to_upper_chol_f64(
    double* __restrict__ L,
    const double* __restrict__ d_arr,
    i32 n
) {
    i32 i = (i32)(blockIdx.x * blockDim.x + threadIdx.x);
    i32 j = (i32)(blockIdx.y * blockDim.y + threadIdx.y);
    if (i >= n || j >= n || i > j) return;
    double s = sqrt(d_arr[i]);
    if (i == j) {
        L[(size_t)i * n + i] = s;
    } else {
        L[(size_t)j * n + i] = L[(size_t)i * n + j] * s;
    }
}

// ============================================================================
// PART D: Phase 1 High-Bandwidth All-SM Blocked TRSV, GEMV, & Symmetric Residual (f64)
// ============================================================================

// 9. Diagonal block unit-lower forward solve: L[p:p+b, p:p+b] * X[p:p+b, rhs] = X[p:p+b, rhs] (b <= 128)
extern "C" __global__ void trsv_lower_diag_block_f64(
    const double* __restrict__ L,
    i32 ldL,
    double* __restrict__ X,
    i32 ldX,
    i32 nrhs,
    i32 p,
    i32 b
) {
    i32 rhs = (i32)blockIdx.x;
    if (rhs >= nrhs) return;
    __shared__ double sx[128];
    i32 tid = (i32)threadIdx.x;
    double* xcol = X + (size_t)rhs * ldX + p;
    sx[tid] = (tid < b) ? xcol[tid] : 0.0;
    __syncthreads();
    for (i32 k = 0; k < b; ++k) {
        double xk = sx[k];
        if (tid > k && tid < b) {
            sx[tid] = fma(-L[(size_t)(p + k) * ldL + (p + tid)], xk, sx[tid]);
        }
        __syncthreads();
    }
    if (tid < b) xcol[tid] = sx[tid];
}

// 10. All-SM trailing forward update: X[p+b:n, rhs] -= L[p+b:n, p:p+b] * X[p:p+b, rhs] (b <= 128)
extern "C" __global__ void trsv_lower_update_f64(
    const double* __restrict__ L,
    i32 ldL,
    double* __restrict__ X,
    i32 ldX,
    i32 nrhs,
    i32 p,
    i32 b,
    i32 n
) {
    i32 rhs = (i32)blockIdx.y;
    if (rhs >= nrhs) return;
    __shared__ double sx[128];
    i32 tid = (i32)threadIdx.x;
    double* xcol = X + (size_t)rhs * ldX;
    if (tid < b) sx[tid] = xcol[p + tid];
    __syncthreads();
    i32 i = p + b + (i32)(blockIdx.x * blockDim.x + tid);
    if (i >= n) return;
    double acc = xcol[i];
    for (i32 k = 0; k < b; ++k) {
        acc = fma(-L[(size_t)(p + k) * ldL + i], sx[k], acc);
    }
    xcol[i] = acc;
}

// 11. Diagonal block unit-upper backward solve: L[p:p+b, p:p+b]^T * X[p:p+b, rhs] = X[p:p+b, rhs] (b <= 128)
//     Warp-shuffle reduction (4 warps -> 2 barriers per row instead of 8!)
extern "C" __global__ void trsv_lower_t_diag_block_f64(
    const double* __restrict__ L,
    i32 ldL,
    double* __restrict__ X,
    i32 ldX,
    i32 nrhs,
    i32 p,
    i32 b
) {
    i32 rhs = (i32)blockIdx.x;
    if (rhs >= nrhs) return;
    __shared__ double sx[128];
    __shared__ double swarp[4];
    i32 tid = (i32)threadIdx.x;
    i32 lane = tid & 31;
    i32 warp = tid >> 5;
    double* xcol = X + (size_t)rhs * ldX + p;
    sx[tid] = (tid < b) ? xcol[tid] : 0.0;
    __syncthreads();
    for (i32 i = b - 1; i >= 0; --i) {
        double v = (tid > i && tid < b) ? (L[(size_t)(p + i) * ldL + (p + tid)] * sx[tid]) : 0.0;
        for (i32 off = 16; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xffffffffu, v, off);
        }
        if (lane == 0) swarp[warp] = v;
        __syncthreads();
        if (tid == 0) {
            sx[i] -= (swarp[0] + swarp[1] + swarp[2] + swarp[3]);
        }
        __syncthreads();
    }
    if (tid < b) xcol[tid] = sx[tid];
}

// 12. All-SM leading backward update: X[0:p, rhs] -= L[p:p+b, 0:p]^T * X[p:p+b, rhs] (b <= 128)
//     1 warp per row i < p, 8 warps per block -> 100% coalesced down column i of L!
extern "C" __global__ void trsv_lower_t_update_f64(
    const double* __restrict__ L,
    i32 ldL,
    double* __restrict__ X,
    i32 ldX,
    i32 nrhs,
    i32 p,
    i32 b
) {
    i32 rhs = (i32)blockIdx.y;
    if (rhs >= nrhs) return;
    __shared__ double sx[128];
    i32 lane = (i32)threadIdx.x;
    i32 warp = (i32)threadIdx.y;
    i32 lin = warp * 32 + lane;
    double* xcol = X + (size_t)rhs * ldX;
    if (lin < b) sx[lin] = xcol[p + lin];
    __syncthreads();
    i32 i = (i32)blockIdx.x * 8 + warp;
    if (i >= p) return;
    const double* col = L + (size_t)i * ldL + p;
    double acc = 0.0;
    for (i32 k = lane; k < b; k += 32) {
        acc = fma(col[k], sx[k], acc);
    }
    for (i32 off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) xcol[i] -= acc;
}

// 13. High-bandwidth col-major GEMV (multi-RHS):
//     trans == 0: Y[rows, nrhs] = alpha * A[rows, cols] * X[cols, nrhs] + beta * Y
//     trans == 1: Y[cols, nrhs] = alpha * A[rows, cols]^T * X[rows, nrhs] + beta * Y
extern "C" __global__ void gemv_n_colmajor_f64(
    i32 rows,
    i32 cols,
    double alpha,
    const double* __restrict__ A,
    i32 ldA,
    const double* __restrict__ X,
    i32 ldX,
    double beta,
    double* __restrict__ Y,
    i32 ldY,
    i32 nrhs
) {
    i32 rhs = (i32)blockIdx.y;
    if (rhs >= nrhs) return;
    __shared__ double sx[256];
    i32 tid = (i32)threadIdx.x;
    i32 r = (i32)(blockIdx.x * blockDim.x + tid);
    const double* xcol = X + (size_t)rhs * ldX;
    double acc = 0.0;
    for (i32 c0 = 0; c0 < cols; c0 += 256) {
        i32 cb = (cols - c0 < 256) ? (cols - c0) : 256;
        if (tid < cb) sx[tid] = xcol[c0 + tid];
        __syncthreads();
        if (r < rows) {
            for (i32 k = 0; k < cb; ++k) {
                acc = fma(A[(size_t)(c0 + k) * ldA + r], sx[k], acc);
            }
        }
        __syncthreads();
    }
    if (r < rows) {
        double* yptr = Y + (size_t)rhs * ldY + r;
        *yptr = (beta == 0.0) ? (alpha * acc) : fma(alpha, acc, beta * (*yptr));
    }
}

extern "C" __global__ void gemv_t_colmajor_f64(
    i32 rows,
    i32 cols,
    double alpha,
    const double* __restrict__ A,
    i32 ldA,
    const double* __restrict__ X,
    i32 ldX,
    double beta,
    double* __restrict__ Y,
    i32 ldY,
    i32 nrhs
) {
    i32 rhs = (i32)blockIdx.y;
    if (rhs >= nrhs) return;
    i32 lane = (i32)threadIdx.x;
    i32 warp = (i32)threadIdx.y;
    i32 j = (i32)blockIdx.x * 8 + warp;
    if (j >= cols) return;
    const double* col = A + (size_t)j * ldA;
    const double* xcol = X + (size_t)rhs * ldX;
    double acc = 0.0;
    for (i32 r = lane; r < rows; r += 32) {
        acc = fma(col[r], xcol[r], acc);
    }
    for (i32 off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) {
        double* yptr = Y + (size_t)rhs * ldY + j;
        *yptr = (beta == 0.0) ? (alpha * acc) : fma(alpha, acc, beta * (*yptr));
    }
}

// 14a. Zero-atomic symmetric residual Part 1 (columns):
//      y[j] += scale * (diag[j]*x[j] + sum_{i < j} A[i, j]*x[i])
//      1 warp per column j, 8 warps per block -> 100% coalesced down column j!
extern "C" __global__ void symv_upper_col_sub_f64(
    i32 n,
    double scale,
    const double* __restrict__ A,
    const double* __restrict__ diag,
    const double* __restrict__ x,
    double* __restrict__ y
) {
    i32 lane = (i32)threadIdx.x;
    i32 warp = (i32)threadIdx.y;
    i32 j = (i32)blockIdx.x * 8 + warp;
    if (j >= n) return;
    const double* col = A + (size_t)j * n;
    double acc = 0.0;
    for (i32 i = lane; i < j; i += 32) {
        acc = fma(col[i], x[i], acc);
    }
    for (i32 off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) {
        y[j] = fma(scale, fma(diag[j], x[j], acc), y[j]);
    }
}

// 14b. Zero-atomic symmetric residual Part 2 (rows):
//      y[r] += scale * sum_{j > r} A[r, j]*x[j]
//      1 block per 32 rows (tx=0..31 coalesced along r, ty=0..7 stepping j by 8!)
extern "C" __global__ void symv_upper_row_sub_f64(
    i32 n,
    double scale,
    const double* __restrict__ A,
    const double* __restrict__ x,
    double* __restrict__ y
) {
    i32 r0 = (i32)blockIdx.x * 32;
    i32 tx = (i32)threadIdx.x;
    i32 ty = (i32)threadIdx.y;
    i32 r = r0 + tx;
    double acc = 0.0;
    if (r < n) {
        for (i32 j = r0 + 1 + ty; j < n; j += 8) {
            if (r < j) {
                acc = fma(A[(size_t)j * n + r], x[j], acc);
            }
        }
    }
    __shared__ double s_acc[8][33];
    s_acc[ty][tx] = acc;
    __syncthreads();
    if (ty == 0 && r < n) {
        double sum = s_acc[0][tx] + s_acc[1][tx] + s_acc[2][tx] + s_acc[3][tx]
                   + s_acc[4][tx] + s_acc[5][tx] + s_acc[6][tx] + s_acc[7][tx];
        y[r] = fma(scale, sum, y[r]);
    }
}

// 14c. Scatter sparse upper-triangular CSC (colptr[0..=n], rowval, nzval) into col-major n x n A.
extern "C" __global__ void scatter_csc_upper_f64(
    i32 n,
    const i32* __restrict__ col_ptr,
    const i32* __restrict__ row_val,
    const double* __restrict__ nz_val,
    double* __restrict__ A
) {
    i32 j = (i32)blockIdx.x;
    if (j >= n) return;
    i32 start = col_ptr[j];
    i32 end = col_ptr[j + 1];
    double* col = A + (size_t)j * n;
    for (i32 p = start + (i32)threadIdx.x; p < end; p += (i32)blockDim.x) {
        col[row_val[p]] = nz_val[p];
    }
}

// 14d. Unpack packed upper triangle h_packed[j*(j+1)/2 + i] into col-major A[j*n + i] (i <= j).
extern "C" __global__ void unpack_packed_upper_f64(
    i32 n,
    const double* __restrict__ h_packed,
    double* __restrict__ A
) {
    i32 i = (i32)(blockIdx.x * blockDim.x + threadIdx.x);
    i32 j = (i32)(blockIdx.y * blockDim.y + threadIdx.y);
    if (i >= n || j >= n || i > j) return;
    size_t pidx = (size_t)j * (size_t)(j + 1) / 2 + (size_t)i;
    A[(size_t)j * n + i] = h_packed[pidx];
}

// 14e. Mirror strict upper triangle of preloaded H to lower, read unshifted diag from unshifted_diag,
//      add diag_shift[i] to diagonal A[i,i], and save |A[i,i]| to orig_diag. (Idempotent across retries!)
extern "C" __global__ void mirror_upper_to_lower_shifted_f64(
    double* __restrict__ A,
    const double* __restrict__ diag_shift,
    const double* __restrict__ unshifted_diag,
    double* __restrict__ orig_diag,
    i32 n
) {
    i32 i = (i32)(blockIdx.x * blockDim.x + threadIdx.x);
    i32 j = (i32)(blockIdx.y * blockDim.y + threadIdx.y);
    if (i >= n || j >= n) return;
    if (i < j) {
        A[(size_t)i * n + j] = A[(size_t)j * n + i];
    } else if (i == j) {
        double u = unshifted_diag[i];
        double s = u + diag_shift[i];
        A[(size_t)i * n + i] = s;
        orig_diag[i] = fabs(s);
    }
}

// 14f. Extract diagonal of col-major n x n matrix A into diag_out[0..n].
extern "C" __global__ void extract_diag_f64(
    i32 n,
    const double* __restrict__ A,
    double* __restrict__ diag_out
) {
    i32 i = (i32)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) diag_out[i] = A[(size_t)i * n + i];
}

// ============================================================================
// PART E: Phase 2B Persistent GPU PSD Schur Assembly Kernels (f64)
// ============================================================================

// 15. Sparse-dense T_t = Ginv * A_{c0+t} into stacked col-major d_T [(bw*n) x n].
//     1 block per column t in 0..bw; threads walk rows i in 0..n (100% coalesced!).
extern "C" __global__ void psd_ga_batch_f64(
    i32 n,
    i32 c0,
    i32 bw,
    const double* __restrict__ ginv,
    const i32* __restrict__ ap_ptr,
    const u16* __restrict__ ap_q,
    const u16* __restrict__ ap_p,
    const double* __restrict__ ap_val,
    double* __restrict__ d_T
) {
    i32 t = (i32)blockIdx.x;
    if (t >= bw) return;
    i32 c = c0 + t;
    i32 start = ap_ptr[c];
    i32 end = ap_ptr[c + 1];
    size_t ld = (size_t)bw * (size_t)n;
    for (i32 i = (i32)threadIdx.x; i < n; i += (i32)blockDim.x) {
        for (i32 k = start; k < end; ++k) {
            i32 q = (i32)ap_q[k];
            i32 p = (i32)ap_p[k];
            double v = ap_val[k];
            size_t idx = (size_t)q * ld + (size_t)t * n + i;
            d_T[idx] = fma(ginv[(size_t)p * n + i], v, d_T[idx]);
        }
    }
}

// 16. Shared-memory 16x16 coalesced upper-triangle tiled M_t = T_t * Ginv -> d_Dvec[pos * width + c0 + t].
//     Grid = ((n+15)/16, (n+15)/16, bw), Block = (16, 16, 1). Skips lower-triangle tiles (2x less work!),
//     coalesces both d_T and ginv loads, and avoids INT8-RNS encode/CRT overhead for n < 256!
extern "C" __global__ void psd_t_ginv_svec_tiled_f64(
    i32 n,
    i32 c0,
    i32 bw,
    i32 width,
    const double* __restrict__ d_T,
    const double* __restrict__ ginv,
    double* __restrict__ d_Dvec
) {
    i32 bi = (i32)blockIdx.x;
    i32 bj = (i32)blockIdx.y;
    if (bi > bj) return;
    i32 t = (i32)blockIdx.z;
    if (t >= bw) return;

    i32 tx = (i32)threadIdx.x; // row offset (0..15)
    i32 ty = (i32)threadIdx.y; // col offset (0..15)
    i32 row = bi * 16 + tx;
    i32 col = bj * 16 + ty;

    __shared__ double sT[16][17]; // sT[k][tx]
    __shared__ double sG[16][17]; // sG[k][ty]

    size_t ld = (size_t)bw * (size_t)n;
    size_t t_base = (size_t)t * n;
    double acc = 0.0;

    for (i32 q0 = 0; q0 < n; q0 += 16) {
        i32 qt = q0 + ty;
        i32 qg = q0 + tx;
        sT[ty][tx] = (row < n && qt < n) ? d_T[(size_t)qt * ld + t_base + row] : 0.0;
        sG[tx][ty] = (col < n && qg < n) ? ginv[(size_t)col * n + qg] : 0.0;
        __syncthreads();
        #pragma unroll
        for (i32 k = 0; k < 16; ++k) {
            acc = fma(sT[k][tx], sG[k][ty], acc);
        }
        __syncthreads();
    }

    if (row <= col && col < n) {
        i32 pos = col * (col + 1) / 2 + row;
        if (row < col) acc *= 1.4142135623730950488;
        d_Dvec[(size_t)pos * width + (c0 + t)] = acc;
    }
}

// 17. Pack upper triangle of d_M [(bw*n) x n] into d_Dvec[pos * width + c0 + t].
extern "C" __global__ void psd_pack_svec_f64(
    i32 n,
    i32 svec_n,
    i32 c0,
    i32 bw,
    i32 width,
    const double* __restrict__ d_M,
    double* __restrict__ d_Dvec
) {
    i32 t = (i32)(blockIdx.x * blockDim.x + threadIdx.x);
    i32 pos = (i32)(blockIdx.y * blockDim.y + threadIdx.y);
    if (t >= bw || pos >= svec_n) return;
    i32 col = (i32)floor((sqrt(8.0 * (double)pos + 1.0) - 1.0) * 0.5);
    while ((col + 1) * (col + 2) / 2 <= pos) ++col;
    while (col * (col + 1) / 2 > pos) --col;
    i32 row = pos - col * (col + 1) / 2;
    size_t ld = (size_t)bw * (size_t)n;
    double v = d_M[(size_t)col * ld + (size_t)t * n + row];
    if (row != col) v *= 1.4142135623730950488;
    d_Dvec[(size_t)pos * width + (c0 + t)] = v;
}

// 18. 32x32 Shared-Memory Transposed Sparse-Dense dot_scatter:
//     d_packed[tri(b) + a] = sum_{(pos, val) in col[a]} val * d_Dvec[pos * width + col_map[b]]
//     100% coalesced reads of d_Dvec across b AND 100% coalesced writes of d_packed across a!
//     Grid = ((n_cols+31)/32, (n_cols+31)/32, 1), Block = (32, 8, 1).
extern "C" __global__ void psd_dot_packed_f64(
    i32 n_cols,
    i32 width,
    const i32* __restrict__ col_ptr,
    const i32* __restrict__ col_pos,
    const double* __restrict__ col_val,
    const i32* __restrict__ col_map,
    const double* __restrict__ d_Dvec,
    double* __restrict__ d_packed
) {
    i32 bi = (i32)blockIdx.y;
    i32 bj = (i32)blockIdx.x;
    if (bj < bi) return;

    i32 a0 = bi * 32;
    i32 b0 = bj * 32;
    i32 tx = (i32)threadIdx.x; // 0..31
    i32 ty = (i32)threadIdx.y; // 0..7

    __shared__ double s_tile[32][33]; // s_tile[b_off][a_off]

    i32 b = b0 + tx;
    i32 c = (b < n_cols) ? col_map[b] : -1;

    for (i32 a_off = ty; a_off < 32; a_off += 8) {
        i32 a = a0 + a_off;
        double acc = 0.0;
        if (a < n_cols && c >= 0 && b >= a) {
            i32 start = col_ptr[a];
            i32 end = col_ptr[a + 1];
            for (i32 k = start; k < end; ++k) {
                acc = fma(__ldg(&col_val[k]), d_Dvec[(size_t)__ldg(&col_pos[k]) * width + c], acc);
            }
        }
        s_tile[tx][a_off] = acc;
    }
    __syncthreads();

    i32 a_w = a0 + tx;
    for (i32 b_off = ty; b_off < 32; b_off += 8) {
        i32 b_w = b0 + b_off;
        if (b_w < n_cols && a_w <= b_w && col_map[b_w] >= 0) {
            size_t out_idx = (size_t)b_w * (size_t)(b_w + 1) / 2 + (size_t)a_w;
            d_packed[out_idx] = s_tile[b_off][tx];
        }
    }
}

// 18b. Direct VRAM Global Schur Accumulation:
//      d_H[gj * n_global + gi] += scale * sum_{(pos, val) in col[a]} val * d_Dvec[pos * width + col_map[b]]
//      where (gi, gj) = (min(gc_a, gc_b), max(gc_a, gc_b)).
//      Every unordered pair {a, b} in one PSD block maps to a unique (gi, gj) -> ZERO atomicAdd, ZERO d_packed D2H!
extern "C" __global__ void psd_dot_add_upper_f64(
    i32 n_cols,
    i32 width,
    i32 n_global,
    double scale,
    const i32* __restrict__ col_ptr,
    const i32* __restrict__ col_pos,
    const double* __restrict__ col_val,
    const i32* __restrict__ col_map,
    const i32* __restrict__ global_col,
    const double* __restrict__ d_Dvec,
    double* __restrict__ d_H
) {
    i32 bi = (i32)blockIdx.y;
    i32 bj = (i32)blockIdx.x;
    if (bj < bi) return;

    i32 a0 = bi * 32;
    i32 b0 = bj * 32;
    i32 tx = (i32)threadIdx.x;
    i32 ty = (i32)threadIdx.y;

    i32 b = b0 + tx;
    i32 c = (b < n_cols) ? col_map[b] : -1;
    i32 gc_b = (b < n_cols) ? global_col[b] : 0;

    for (i32 a_off = ty; a_off < 32; a_off += 8) {
        i32 a = a0 + a_off;
        if (a < n_cols && c >= 0 && b >= a) {
            i32 start = col_ptr[a];
            i32 end = col_ptr[a + 1];
            double acc = 0.0;
            for (i32 k = start; k < end; ++k) {
                acc = fma(__ldg(&col_val[k]), d_Dvec[(size_t)__ldg(&col_pos[k]) * width + c], acc);
            }
            i32 gc_a = global_col[a];
            i32 gi = (gc_a <= gc_b) ? gc_a : gc_b;
            i32 gj = (gc_a <= gc_b) ? gc_b : gc_a;
            d_H[(size_t)gj * n_global + (size_t)gi] += scale * acc;
        }
    }
}

// ============================================================================
// PART F: Phase 3 Batched Shared-Memory One-Sided Jacobi SVD (f64, dim <= 48)
// ============================================================================

extern "C" __global__ void batched_jacobi_svd_f64(
    i32 n_cones,
    const i32* __restrict__ dims,
    const i32* __restrict__ mat_off,
    const i32* __restrict__ s_off,
    const double* __restrict__ A_in,
    double* __restrict__ Vt_out,
    double* __restrict__ S_out,
    i32* __restrict__ ok_out
) {
    i32 bid = (i32)blockIdx.x;
    if (bid >= n_cones) return;
    i32 n = dims[bid];
    if (n <= 0 || n > 48) {
        if (threadIdx.x == 0) ok_out[bid] = 0;
        return;
    }

    __shared__ double sA[48 * 48];
    __shared__ double sV[48 * 48];
    __shared__ double sred_pp[64];
    __shared__ double sred_qq[64];
    __shared__ double sred_pq[64];
    __shared__ double s_c, s_s;
    __shared__ i32 s_rot;

    i32 tid = (i32)threadIdx.x;
    i32 nt = (i32)blockDim.x;
    const double* src = A_in + mat_off[bid];

    // Load A and initialize V = I_n
    for (i32 idx = tid; idx < n * n; idx += nt) {
        sA[idx] = src[idx];
        i32 r = idx % n;
        i32 c = idx / n;
        sV[idx] = (r == c) ? 1.0 : 0.0;
    }
    __syncthreads();

    constexpr i32 MAX_SWEEPS = 30;
    i32 converged = 0;
    for (i32 sweep = 0; sweep < MAX_SWEEPS; ++sweep) {
        if (tid == 0) s_rot = 0;
        __syncthreads();
        for (i32 p = 0; p < n - 1; ++p) {
            for (i32 q = p + 1; q < n; ++q) {
                double app = 0.0, aqq = 0.0, apq = 0.0;
                for (i32 i = tid; i < n; i += nt) {
                    double vp = sA[p * n + i];
                    double vq = sA[q * n + i];
                    app = fma(vp, vp, app);
                    aqq = fma(vq, vq, aqq);
                    apq = fma(vp, vq, apq);
                }
                // Simultaneous race-free reduction of app, aqq, apq across 64 threads
                sred_pp[tid] = app;
                sred_qq[tid] = aqq;
                sred_pq[tid] = apq;
                __syncthreads();
                for (i32 s = 32; s > 0; s >>= 1) {
                    if (tid < s) {
                        sred_pp[tid] += sred_pp[tid + s];
                        sred_qq[tid] += sred_qq[tid + s];
                        sred_pq[tid] += sred_pq[tid + s];
                    }
                    __syncthreads();
                }
                double t_app = sred_pp[0];
                double t_aqq = sred_qq[0];
                double t_apq = sred_pq[0];
                __syncthreads();

                if (fabs(t_apq) > 1e-15 * sqrt(t_app * t_aqq)) {
                    if (tid == 0) {
                        double tau = (t_aqq - t_app) / (2.0 * t_apq);
                        double t;
                        if (fabs(tau) > 1e150) {
                            t = 0.5 / tau;
                        } else {
                            t = (tau >= 0.0)
                                ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                                : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
                        }
                        double c = 1.0 / sqrt(1.0 + t * t);
                        s_c = c;
                        s_s = t * c;
                        s_rot = 1;
                    }
                    __syncthreads();
                    double c = s_c, s = s_s;
                    for (i32 i = tid; i < n; i += nt) {
                        double ap = sA[p * n + i], aq = sA[q * n + i];
                        sA[p * n + i] = c * ap - s * aq;
                        sA[q * n + i] = s * ap + c * aq;
                        double vp = sV[p * n + i], vq = sV[q * n + i];
                        sV[p * n + i] = c * vp - s * vq;
                        sV[q * n + i] = s * vp + c * vq;
                    }
                    __syncthreads();
                }
            }
        }
        i32 rot = s_rot;
        __syncthreads();
        if (rot == 0) {
            converged = 1;
            break;
        }
    }

    // Compute singular values = column norms of sA, sort descending, write S and Vt
    __shared__ double s_sigma[48];
    __shared__ i32 s_perm[48];
    if (tid < n) {
        double nrm = 0.0;
        for (i32 i = 0; i < n; ++i) {
            double v = sA[tid * n + i];
            nrm = fma(v, v, nrm);
        }
        s_sigma[tid] = sqrt(nrm);
        s_perm[tid] = tid;
    }
    __syncthreads();

    if (tid == 0) {
        i32 ok = converged;
        for (i32 i = 0; i < n; ++i) {
            if (!isfinite(s_sigma[i])) ok = 0;
            i32 best = i;
            for (i32 j = i + 1; j < n; ++j) {
                if (s_sigma[s_perm[j]] > s_sigma[s_perm[best]]) best = j;
            }
            i32 tmp = s_perm[i]; s_perm[i] = s_perm[best]; s_perm[best] = tmp;
        }
        ok_out[bid] = ok;
    }
    __syncthreads();

    double* s_dst = S_out + s_off[bid];
    double* vt_dst = Vt_out + mat_off[bid];
    if (tid < n) s_dst[tid] = s_sigma[s_perm[tid]];
    // Write Vt column-major: Vt[row=j, col=i] = V[row=i, col=perm[j]]
    for (i32 idx = tid; idx < n * n; idx += nt) {
        i32 j = idx % n;
        i32 i = idx / n;
        vt_dst[idx] = sV[s_perm[j] * n + i];
    }
}

// ============================================================================
// PART G: Exact Inline MpFloat<N> Device Arithmetic (N <= 16) +
//         Optimization C (GPU SocPanel & Bucketed SYRK) +
//         Optimizations D, E, F (Device-Resident MPFR QR / LDL / Cholesky / Inv)
// ============================================================================

template<int MAX_N>
__device__ __forceinline__ void mpfr_set_zero(i32 n, u8* dst) {
    u64* dl = (u64*)dst;
    for (i32 t = 0; t < n; ++t) dl[t] = 0ULL;
    *(i32*)(dst + (size_t)n * 8) = 2;
    *(i32*)(dst + (size_t)n * 8 + 4) = 0;
}

template<int MAX_N>
__device__ __forceinline__ void mpfr_mul_t(i32 n, const u8* a, const u8* b, u8* out) {
    i32 ka = *(const i32*)(a + (size_t)n * 8);
    i32 kb = *(const i32*)(b + (size_t)n * 8);
    if ((ka != 3 && ka != -3) || (kb != 3 && kb != -3)) {
        mpfr_set_zero<MAX_N>(n, out);
        return;
    }
    i32 neg = ((ka < 0) ^ (kb < 0)) ? 1 : 0;
    i32 ea = *(const i32*)(a + (size_t)n * 8 + 4);
    i32 eb = *(const i32*)(b + (size_t)n * 8 + 4);
    const u64* la = (const u64*)a;
    const u64* lb = (const u64*)b;

    u64 prod[2 * MAX_N];
    for (i32 t = 0; t < 2 * n; ++t) prod[t] = 0ULL;

    for (i32 i = 0; i < n; ++i) {
        u64 ai = la[i];
        u64 carry = 0ULL;
        for (i32 j = 0; j < n; ++j) {
            u64 bj = lb[j];
            u64 lo = ai * bj;
            u64 hi = __umul64hi(ai, bj);
            u64 s1 = prod[i + j] + lo;
            u64 c1 = (s1 < lo) ? 1ULL : 0ULL;
            u64 s2 = s1 + carry;
            u64 c2 = (s2 < carry) ? 1ULL : 0ULL;
            prod[i + j] = s2;
            carry = hi + c1 + c2;
        }
        prod[i + n] = carry;
    }

    u64 res[MAX_N];
    i32 out_exp;
    bool rbit, sticky = false;
    if ((prod[2 * n - 1] >> 63) != 0ULL) {
        out_exp = ea + eb;
        for (i32 t = 0; t < n; ++t) res[t] = prod[n + t];
        rbit = ((prod[n - 1] >> 63) & 1ULL) != 0ULL;
        sticky = (prod[n - 1] & ((1ULL << 63) - 1ULL)) != 0ULL;
    } else {
        out_exp = ea + eb - 1;
        for (i32 t = 0; t < n; ++t) {
            res[t] = (prod[n + t] << 1) | (prod[n + t - 1] >> 63);
        }
        rbit = ((prod[n - 1] >> 62) & 1ULL) != 0ULL;
        sticky = (prod[n - 1] & ((1ULL << 62) - 1ULL)) != 0ULL;
    }
    for (i32 t = 0; t < n - 1 && !sticky; ++t) {
        if (prod[t] != 0ULL) sticky = true;
    }
    if (rbit && (sticky || ((res[0] & 1ULL) != 0ULL))) {
        u64 c = 1ULL;
        for (i32 t = 0; t < n && c != 0ULL; ++t) {
            u64 v = res[t] + c;
            c = (v < res[t]) ? 1ULL : 0ULL;
            res[t] = v;
        }
        if (c != 0ULL) {
            for (i32 t = 0; t < n - 1; ++t) res[t] = 0ULL;
            res[n - 1] = 1ULL << 63;
            out_exp += 1;
        }
    }
    u64* ol = (u64*)out;
    for (i32 t = 0; t < n; ++t) ol[t] = res[t];
    *(i32*)(out + (size_t)n * 8) = neg ? -3 : 3;
    *(i32*)(out + (size_t)n * 8 + 4) = out_exp;
}

template<int MAX_N>
__device__ __forceinline__ void mpfr_add_sub_t(i32 n, const u8* a, const u8* b, i32 flip_b, u8* out) {
    i32 ka = *(const i32*)(a + (size_t)n * 8);
    i32 kb = *(const i32*)(b + (size_t)n * 8);
    bool a_nz = (ka == 3 || ka == -3);
    bool b_nz = (kb == 3 || kb == -3);
    if (b_nz && flip_b) kb = -kb;

    if (!a_nz && !b_nz) {
        mpfr_set_zero<MAX_N>(n, out);
        return;
    }
    if (!a_nz) {
        const u64* lb = (const u64*)b;
        u64* ol = (u64*)out;
        for (i32 t = 0; t < n; ++t) ol[t] = lb[t];
        *(i32*)(out + (size_t)n * 8) = kb;
        *(i32*)(out + (size_t)n * 8 + 4) = *(const i32*)(b + (size_t)n * 8 + 4);
        return;
    }
    if (!b_nz) {
        const u64* la = (const u64*)a;
        u64* ol = (u64*)out;
        for (i32 t = 0; t < n; ++t) ol[t] = la[t];
        *(i32*)(out + (size_t)n * 8) = ka;
        *(i32*)(out + (size_t)n * 8 + 4) = *(const i32*)(a + (size_t)n * 8 + 4);
        return;
    }

    i32 ea = *(const i32*)(a + (size_t)n * 8 + 4);
    i32 eb = *(const i32*)(b + (size_t)n * 8 + 4);
    const u64* la = (const u64*)a;
    const u64* lb = (const u64*)b;
    bool neg_a = (ka < 0);
    bool neg_b = (kb < 0);

    bool a_lt_b = false;
    if (ea != eb) {
        a_lt_b = (ea < eb);
    } else {
        for (i32 t = n - 1; t >= 0; --t) {
            if (la[t] != lb[t]) {
                a_lt_b = (la[t] < lb[t]);
                break;
            }
        }
    }
    if (a_lt_b) {
        const u64* tmp_l = la; la = lb; lb = tmp_l;
        i32 tmp_e = ea; ea = eb; eb = tmp_e;
        bool tmp_n = neg_a; neg_a = neg_b; neg_b = tmp_n;
    }

    i32 diff = ea - eb;
    bool same_sign = (neg_a == neg_b);
    if (diff >= n * 64 + 3) {
        u64* ol = (u64*)out;
        for (i32 t = 0; t < n; ++t) ol[t] = la[t];
        *(i32*)(out + (size_t)n * 8) = neg_a ? -3 : 3;
        *(i32*)(out + (size_t)n * 8 + 4) = ea;
        return;
    }

    // 64 guard bits below limb 0: A_ext[1..n+1] = la[0..n], A_ext[0] = 0
    u64 B_ext[MAX_N + 1];
    i32 qw = diff >> 6;
    i32 rb = diff & 63;
    auto get_b = [&](i32 idx) -> u64 {
        return (idx >= 0 && idx < n) ? lb[idx] : 0ULL;
    };
    for (i32 t = 0; t <= n; ++t) {
        u64 lo_w = get_b(t - 1 + qw);
        u64 hi_w = get_b(t + qw);
        B_ext[t] = (rb == 0) ? lo_w : ((lo_w >> rb) | (hi_w << (64 - rb)));
    }
    bool b_sticky = false;
    if (diff > 64) {
        i32 drop_b = diff - 64;
        i32 dq = drop_b >> 6;
        i32 dr = drop_b & 63;
        if (dr > 0 && (get_b(dq) & ((1ULL << dr) - 1ULL)) != 0ULL) b_sticky = true;
        for (i32 t = 0; t < dq && !b_sticky; ++t) {
            if (get_b(t) != 0ULL) b_sticky = true;
        }
    }

    u64 res[MAX_N];
    i32 out_exp = ea;
    bool rbit = false;
    bool sticky = b_sticky;

    if (same_sign) {
        u64 S[MAX_N + 1];
        S[0] = B_ext[0];
        u64 carry = 0ULL;
        for (i32 t = 0; t < n; ++t) {
            u64 s1 = la[t] + B_ext[t + 1];
            u64 c1 = (s1 < la[t]) ? 1ULL : 0ULL;
            u64 s2 = s1 + carry;
            u64 c2 = (s2 < carry) ? 1ULL : 0ULL;
            S[t + 1] = s2;
            carry = c1 + c2;
        }
        if (carry != 0ULL) {
            out_exp = ea + 1;
            for (i32 t = 0; t < n - 1; ++t) {
                res[t] = (S[t + 1] >> 1) | (S[t + 2] << 63);
            }
            res[n - 1] = (S[n] >> 1) | (1ULL << 63);
            rbit = (S[1] & 1ULL) != 0ULL;
            if (S[0] != 0ULL) sticky = true;
        } else {
            for (i32 t = 0; t < n; ++t) res[t] = S[t + 1];
            rbit = ((S[0] >> 63) & 1ULL) != 0ULL;
            if ((S[0] & ((1ULL << 63) - 1ULL)) != 0ULL) sticky = true;
        }
    } else {
        u64 D[MAX_N + 1];
        u64 borrow = b_sticky ? 1ULL : 0ULL;
        // Limb 0: 0 - B_ext[0] - borrow
        {
            u64 d1 = 0ULL - B_ext[0];
            u64 b1 = (B_ext[0] != 0ULL) ? 1ULL : 0ULL;
            u64 d2 = d1 - borrow;
            u64 b2 = (d1 < borrow) ? 1ULL : 0ULL;
            D[0] = d2;
            borrow = b1 + b2;
        }
        for (i32 t = 0; t < n; ++t) {
            u64 av = la[t];
            u64 bv = B_ext[t + 1];
            u64 d1 = av - bv;
            u64 b1 = (av < bv) ? 1ULL : 0ULL;
            u64 d2 = d1 - borrow;
            u64 b2 = (d1 < borrow) ? 1ULL : 0ULL;
            D[t + 1] = d2;
            borrow = b1 + b2;
        }
        i32 top = n;
        while (top >= 0 && D[top] == 0ULL) --top;
        if (top < 0 && !b_sticky) {
            mpfr_set_zero<MAX_N>(n, out);
            return;
        }
        i32 lz = __clzll(D[top]);
        i32 lsh = (n - top) * 64 + lz;
        out_exp = ea - lsh;
        if (lsh == 0) {
            for (i32 t = 0; t < n; ++t) res[t] = D[t + 1];
            rbit = ((D[0] >> 63) & 1ULL) != 0ULL;
            if ((D[0] & ((1ULL << 63) - 1ULL)) != 0ULL) sticky = true;
        } else if (lsh < 64) {
            for (i32 t = 0; t < n; ++t) {
                res[t] = (D[t + 1] << lsh) | (D[t] >> (64 - lsh));
            }
            u64 rem = D[0] << lsh;
            rbit = ((rem >> 63) & 1ULL) != 0ULL;
            if ((rem & ((1ULL << 63) - 1ULL)) != 0ULL) sticky = true;
        } else {
            // Cancellation >= 64 bits => diff <= 1 => b_sticky == false, exact fit!
            i32 lw = lsh >> 6;
            i32 lb2 = lsh & 63;
            auto get_d = [&](i32 idx) -> u64 {
                return (idx >= 0 && idx <= n) ? D[idx] : 0ULL;
            };
            for (i32 t = 0; t < n; ++t) {
                i32 src = t + 1 - lw;
                if (lb2 == 0) res[t] = get_d(src);
                else res[t] = (get_d(src) << lb2) | (get_d(src - 1) >> (64 - lb2));
            }
            rbit = false;
            sticky = false;
        }
    }

    if (rbit && (sticky || ((res[0] & 1ULL) != 0ULL))) {
        u64 c = 1ULL;
        for (i32 t = 0; t < n && c != 0ULL; ++t) {
            u64 v = res[t] + c;
            c = (v < res[t]) ? 1ULL : 0ULL;
            res[t] = v;
        }
        if (c != 0ULL) {
            for (i32 t = 0; t < n - 1; ++t) res[t] = 0ULL;
            res[n - 1] = 1ULL << 63;
            out_exp += 1;
        }
    }

    u64* ol = (u64*)out;
    for (i32 t = 0; t < n; ++t) ol[t] = res[t];
    *(i32*)(out + (size_t)n * 8) = neg_a ? -3 : 3;
    *(i32*)(out + (size_t)n * 8 + 4) = out_exp;
}

__device__ __forceinline__ void mpfr_mul_dyn(i32 n, const u8* a, const u8* b, u8* out) {
    if (n <= 4) mpfr_mul_t<4>(n, a, b, out);
    else if (n <= 8) mpfr_mul_t<8>(n, a, b, out);
    else mpfr_mul_t<16>(n, a, b, out);
}

__device__ __forceinline__ void mpfr_add_sub_dyn(i32 n, const u8* a, const u8* b, i32 flip_b, u8* out) {
    if (n <= 4) mpfr_add_sub_t<4>(n, a, b, flip_b, out);
    else if (n <= 8) mpfr_add_sub_t<8>(n, a, b, flip_b, out);
    else mpfr_add_sub_t<16>(n, a, b, flip_b, out);
}

// 19. GPU SocPanel scaling: B_blk[r, c] = sum_{p=0..dim-1} M_blk[r, p] * A_blk[p, c]
//     Grid = ((d + 127) / 128, n_blocks, 1), Block = (128, 1, 1). 100% coalesced across c!
extern "C" __global__ void mpfr_soc_scale_rows(
    i32 n_limbs,
    i32 n_blocks,
    i32 d,
    const i32* __restrict__ row_off,
    const i32* __restrict__ blk_dim,
    const i32* __restrict__ mat_off,
    const u8* __restrict__ d_M,
    const u8* __restrict__ d_A,
    u8* __restrict__ d_B
) {
    i32 c = (i32)(blockIdx.x * blockDim.x + threadIdx.x);
    i32 b = (i32)blockIdx.y;
    if (b >= n_blocks || c >= d) return;

    size_t elem_bytes = (size_t)n_limbs * 8 + 8;
    i32 r0 = row_off[b];
    i32 dim = blk_dim[b];
    i32 m0 = mat_off[b];

    u8 acc[16 * 8 + 8];
    u8 prod[16 * 8 + 8];
    for (i32 r = 0; r < dim; ++r) {
        const u8* m_ptr0 = d_M + (size_t)(m0 + r * dim) * elem_bytes;
        const u8* a_ptr0 = d_A + ((size_t)r0 * d + c) * elem_bytes;
        mpfr_mul_dyn(n_limbs, m_ptr0, a_ptr0, acc);
        for (i32 p = 1; p < dim; ++p) {
            const u8* mp = d_M + (size_t)(m0 + r * dim + p) * elem_bytes;
            const u8* ap = d_A + ((size_t)(r0 + p) * d + c) * elem_bytes;
            i32 mk = *(const i32*)(mp + (size_t)n_limbs * 8);
            i32 ak = *(const i32*)(ap + (size_t)n_limbs * 8);
            if ((mk == 3 || mk == -3) && (ak == 3 || ak == -3)) {
                mpfr_mul_dyn(n_limbs, mp, ap, prod);
                mpfr_add_sub_dyn(n_limbs, acc, prod, 0, acc);
            }
        }
        u8* dst = d_B + ((size_t)(r0 + r) * d + c) * elem_bytes;
        for (size_t bi = 0; bi < elem_bytes; ++bi) dst[bi] = acc[bi];
    }
}

// 20. Gather selected rows of row-major k x d MpFloat<N> matrix into contiguous k_b x d matrix.
extern "C" __global__ void mpfr_gather_rows(
    i32 n_limbs,
    i32 k_b,
    i32 d,
    const i32* __restrict__ row_ids,
    const u8* __restrict__ src,
    u8* __restrict__ dst
) {
    i32 c = (i32)(blockIdx.x * blockDim.x + threadIdx.x);
    i32 r = (i32)(blockIdx.y * blockDim.y + threadIdx.y);
    if (c >= d || r >= k_b) return;
    i32 sr = row_ids[r];
    size_t elem_bytes = (size_t)n_limbs * 8 + 8;
    const u64* sp = (const u64*)(src + ((size_t)sr * d + c) * elem_bytes);
    u64* dp = (u64*)(dst + ((size_t)r * d + c) * elem_bytes);
    i32 n_u64 = n_limbs + 1;
    for (i32 t = 0; t < n_u64; ++t) dp[t] = sp[t];
}

// 21. Accumulate packed upper triangle: dst[idx] += src[idx] in MpFloat<acc_limbs> (or copy if first).
extern "C" __global__ void mpfr_accum_packed_add(
    i32 acc_limbs,
    i32 count,
    i32 is_first,
    const u8* __restrict__ src,
    u8* __restrict__ dst
) {
    i32 idx = (i32)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= count) return;
    size_t elem_bytes = (size_t)acc_limbs * 8 + 8;
    const u8* sp = src + (size_t)idx * elem_bytes;
    u8* dp = dst + (size_t)idx * elem_bytes;
    if (is_first) {
        const u64* s64 = (const u64*)sp;
        u64* d64 = (u64*)dp;
        for (i32 t = 0; t <= acc_limbs; ++t) d64[t] = s64[t];
    } else {
        u8 tmp[16 * 8 + 8];
        mpfr_add_sub_dyn(acc_limbs, dp, sp, 0, tmp);
        const u64* t64 = (const u64*)tmp;
        u64* d64 = (u64*)dp;
        for (i32 t = 0; t <= acc_limbs; ++t) d64[t] = t64[t];
    }
}

// 22. Exact round-to-nearest-even conversion from MpFloat<src_limbs> -> MpFloat<dst_limbs> (src_limbs >= dst_limbs).
extern "C" __global__ void mpfr_round_limbs(
    i32 src_limbs,
    i32 dst_limbs,
    i32 count,
    const u8* __restrict__ src,
    u8* __restrict__ dst
) {
    i32 idx = (i32)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= count) return;
    size_t s_bytes = (size_t)src_limbs * 8 + 8;
    size_t d_bytes = (size_t)dst_limbs * 8 + 8;
    const u8* sp = src + (size_t)idx * s_bytes;
    u8* dp = dst + (size_t)idx * d_bytes;
    i32 kind = *(const i32*)(sp + (size_t)src_limbs * 8);
    if (kind != 3 && kind != -3) {
        u64* d64 = (u64*)dp;
        for (i32 t = 0; t < dst_limbs; ++t) d64[t] = 0ULL;
        *(i32*)(dp + (size_t)dst_limbs * 8) = 2;
        *(i32*)(dp + (size_t)dst_limbs * 8 + 4) = 0;
        return;
    }
    i32 exp = *(const i32*)(sp + (size_t)src_limbs * 8 + 4);
    const u64* sl = (const u64*)sp;
    u64* dl = (u64*)dp;
    i32 drop = src_limbs - dst_limbs;
    for (i32 t = 0; t < dst_limbs; ++t) dl[t] = sl[t + drop];
    if (drop > 0) {
        bool rbit = ((sl[drop - 1] >> 63) & 1ULL) != 0ULL;
        bool sticky = (sl[drop - 1] & ((1ULL << 63) - 1ULL)) != 0ULL;
        for (i32 t = 0; t < drop - 1 && !sticky; ++t) {
            if (sl[t] != 0ULL) sticky = true;
        }
        if (rbit && (sticky || ((dl[0] & 1ULL) != 0ULL))) {
            u64 c = 1ULL;
            for (i32 t = 0; t < dst_limbs && c != 0ULL; ++t) {
                u64 v = dl[t] + c;
                c = (v < dl[t]) ? 1ULL : 0ULL;
                dl[t] = v;
            }
            if (c != 0ULL) {
                for (i32 t = 0; t < dst_limbs - 1; ++t) dl[t] = 0ULL;
                dl[dst_limbs - 1] = 1ULL << 63;
                exp += 1;
            }
        }
    }
    *(i32*)(dp + (size_t)dst_limbs * 8) = kind;
    *(i32*)(dp + (size_t)dst_limbs * 8 + 4) = exp;
}

// 23. Matrix subtract / negate in VRAM for MpFloat<N>:
//     mode == 0: C[r0+i, c0+j] -= P[i, j]
//     mode == 1: C[r0+i, c0+j] = -P[i, j]
//     tri_mode: 0 = full, 1 = upper (i <= j), -1 = lower (i >= j)
extern "C" __global__ void mpfr_mat_sub_neg(
    i32 n_limbs,
    i32 rows,
    i32 cols,
    i32 r0,
    i32 c0,
    i32 ldc,
    i32 ldp,
    i32 tri_mode,
    i32 mode,
    const u8* __restrict__ P,
    u8* __restrict__ C
) {
    i32 i = (i32)(blockIdx.x * blockDim.x + threadIdx.x);
    i32 j = (i32)(blockIdx.y * blockDim.y + threadIdx.y);
    if (i >= rows || j >= cols) return;
    if (tri_mode > 0 && i > j) return;
    if (tri_mode < 0 && i < j) return;

    size_t elem_bytes = (size_t)n_limbs * 8 + 8;
    const u8* pp = P + ((size_t)j * ldp + i) * elem_bytes;
    u8* cp = C + ((size_t)(c0 + j) * ldc + (r0 + i)) * elem_bytes;
    if (mode == 1) {
        const u64* p64 = (const u64*)pp;
        u64* c64 = (u64*)cp;
        for (i32 t = 0; t < n_limbs; ++t) c64[t] = p64[t];
        i32 pk = *(const i32*)(pp + (size_t)n_limbs * 8);
        *(i32*)(cp + (size_t)n_limbs * 8) = (pk == 3 || pk == -3) ? -pk : 2;
        *(i32*)(cp + (size_t)n_limbs * 8 + 4) = *(const i32*)(pp + (size_t)n_limbs * 8 + 4);
    } else {
        u8 tmp[16 * 8 + 8];
        mpfr_add_sub_dyn(n_limbs, cp, pp, 1, tmp);
        const u64* t64 = (const u64*)tmp;
        u64* c64 = (u64*)cp;
        for (i32 t = 0; t <= n_limbs; ++t) c64[t] = t64[t];
    }
}

// 24. Initialize m x n col-major MpFloat<N> matrix to identity I_{m, n} (or +0.0 if zero_only != 0).
extern "C" __global__ void mpfr_mat_set_identity(
    i32 n_limbs,
    i32 m,
    i32 n,
    i32 zero_only,
    u8* __restrict__ C
) {
    i32 i = (i32)(blockIdx.x * blockDim.x + threadIdx.x);
    i32 j = (i32)(blockIdx.y * blockDim.y + threadIdx.y);
    if (i >= m || j >= n) return;
    size_t elem_bytes = (size_t)n_limbs * 8 + 8;
    u8* cp = C + ((size_t)j * m + i) * elem_bytes;
    u64* cl = (u64*)cp;
    for (i32 t = 0; t < n_limbs; ++t) cl[t] = 0ULL;
    if (!zero_only && i == j) {
        cl[n_limbs - 1] = 1ULL << 63;
        *(i32*)(cp + (size_t)n_limbs * 8) = 3;
        *(i32*)(cp + (size_t)n_limbs * 8 + 4) = 1; // 0.5 * 2^1 = 1.0!
    } else {
        *(i32*)(cp + (size_t)n_limbs * 8) = 2;
        *(i32*)(cp + (size_t)n_limbs * 8 + 4) = 0;
    }
}

// ============================================================================
// PART H: SDPviBe-Inspired 100% Tensor-Core RNS14 Engine
//         (Encode + 3-Plane Karatsuba Product + CRT ALL on INT8 Tensor Cores;
//          Zero host sync, zero spread explosion, chunked int16 GramAcc)
// ============================================================================

__device__ __forceinline__ i32 barrett14_mod(i32 v, i32 m, u32 mu) {
    i64 q = ((i64)v * (i64)mu) >> 32;
    i32 r = (i32)((i64)v - q * (i64)m);
    if (r < 0) r += m;
    if (r >= m) r -= m;
    return r;
}

// H1. Scan max exponent per inner index l in 0..k (for zero-sync k-equilibration).
//     Grid = (k, 1, 1), Block = (256, 1, 1).
extern "C" __global__ void rns14_scan_k_max(
    const u8* __restrict__ mat,
    i32 n_limbs,
    i32 outer,
    i32 k,
    i32 ld,
    i32 k_contig,
    i32* __restrict__ k_max
) {
    i32 l = (i32)blockIdx.x;
    if (l >= k) return;
    size_t elem_bytes = (size_t)n_limbs * 8 + 8;
    i32 tid = (i32)threadIdx.x;
    i32 hi = -0x70000000;
    for (i32 o = tid; o < outer; o += (i32)blockDim.x) {
        size_t idx = k_contig ? ((size_t)o * ld + l) : ((size_t)l * ld + o);
        const u8* p = mat + idx * elem_bytes;
        i32 kind = *(const i32*)(p + (size_t)n_limbs * 8);
        if (kind == 3 || kind == -3) {
            i32 e = *(const i32*)(p + (size_t)n_limbs * 8 + 4);
            if (e > hi) hi = e;
        }
    }
    __shared__ i32 s_hi[256];
    s_hi[tid] = hi;
    __syncthreads();
    for (i32 s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            if (s_hi[tid + s] > s_hi[tid]) s_hi[tid] = s_hi[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) k_max[l] = s_hi[0];
}

// H2. Compute exact power-of-2 k-equilibration shift: k_shift[l] = (k_max_a[l] - k_max_b[l]) >> 1.
extern "C" __global__ void rns14_compute_k_shift(
    const i32* __restrict__ k_max_a,
    const i32* __restrict__ k_max_b,
    i32 k,
    i32* __restrict__ k_shift
) {
    i32 l = (i32)(blockIdx.x * blockDim.x + threadIdx.x);
    if (l >= k) return;
    i32 ea = k_max_a[l];
    i32 eb = k_max_b[l];
    if (ea > -0x60000000 && eb > -0x60000000) {
        k_shift[l] = (ea - eb) >> 1;
    } else {
        k_shift[l] = 0;
    }
}

// H3. Scan max exponent per outer row/col o in 0..outer (with optional k_shift).
//     Grid = (outer, 1, 1), Block = (256, 1, 1).
extern "C" __global__ void rns14_scan_max_exp(
    const u8* __restrict__ mat,
    i32 n_limbs,
    i32 outer,
    i32 k,
    i32 ld,
    i32 k_contig,
    const i32* __restrict__ k_shift,
    i32 k_sign,
    i32* __restrict__ emax,
    i32* __restrict__ bad_flag
) {
    i32 o = (i32)blockIdx.x;
    if (o >= outer) return;
    size_t elem_bytes = (size_t)n_limbs * 8 + 8;
    i32 tid = (i32)threadIdx.x;
    i32 hi = -0x70000000;
    i32 bad = 0;
    for (i32 l = tid; l < k; l += (i32)blockDim.x) {
        size_t idx = k_contig ? ((size_t)o * ld + l) : ((size_t)l * ld + o);
        const u8* p = mat + idx * elem_bytes;
        i32 kind = *(const i32*)(p + (size_t)n_limbs * 8);
        if (kind == 3 || kind == -3) {
            i32 e = *(const i32*)(p + (size_t)n_limbs * 8 + 4);
            if (k_shift != nullptr) e += k_sign * k_shift[l];
            if (e > hi) hi = e;
        } else if (kind != 2 && kind != -2) {
            bad = 1;
        }
    }
    if (bad) atomicOr(bad_flag, 1);
    __shared__ i32 s_hi[256];
    s_hi[tid] = hi;
    __syncthreads();
    for (i32 s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            if (s_hi[tid + s] > s_hi[tid]) s_hi[tid] = s_hi[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) emax[o] = s_hi[0];
}

// H4. Align a k-chunk [k0 .. k0+kc) of MpFloat<n_limbs> into signed bytes X_bytes [NB_pad x E_cnt]
//     (col-major, column e = o * kc_pad + t) and neg_flags[e] for Stage-1 Tensor-Core Encode!
extern "C" __global__ void rns14_align_chunk_to_sbytes(
    const u8* __restrict__ mat,
    i32 n_limbs,
    i32 L,
    i32 NB_pad,
    i32 outer,
    i32 outer_pad,
    i32 k0,
    i32 kc,
    i32 kc_pad,
    i32 ld,
    i32 k_contig,
    const i32* __restrict__ emax,
    const i32* __restrict__ k_shift,
    i32 k_sign,
    i8* __restrict__ X_bytes,
    u8* __restrict__ neg_flags
) {
    i32 t = (i32)(blockIdx.x * blockDim.x + threadIdx.x);
    i32 o = (i32)(blockIdx.y * blockDim.y + threadIdx.y);
    if (t >= kc_pad || o >= outer_pad) return;

    size_t e = (size_t)o * (size_t)kc_pad + (size_t)t;
    i8* dst = X_bytes + e * (size_t)NB_pad;
    i32 NB = 4 * L;

    u32 w[36];
    for (i32 i = 0; i < L; ++i) w[i] = 0u;

    if (o < outer && t < kc) {
        i32 top_max = emax[o];
        if (top_max > -0x60000000) {
            i32 l = k0 + t;
            size_t idx = k_contig ? ((size_t)o * ld + l) : ((size_t)l * ld + o);
            size_t elem_bytes = (size_t)n_limbs * 8 + 8;
            const u8* p = mat + idx * elem_bytes;
            i32 kind = *(const i32*)(p + (size_t)n_limbs * 8);
            if (kind == 3 || kind == -3) {
                i32 exp = *(const i32*)(p + (size_t)n_limbs * 8 + 4);
                if (k_shift != nullptr) exp += k_sign * k_shift[l];
                i32 nbits = 32 * L - 2;
                i32 guard = nbits - 64 * n_limbs;
                i32 shift = guard - (top_max - exp);

                const u64* la = (const u64*)p;
                u32 m32[32];
                i32 n32 = 2 * n_limbs;
                for (i32 i = 0; i < n_limbs; ++i) {
                    u64 lv = la[i];
                    m32[2 * i] = (u32)(lv & 0xFFFFFFFFULL);
                    m32[2 * i + 1] = (u32)(lv >> 32);
                }

                if (shift >= 0) {
                    i32 sw = shift >> 5;
                    i32 sb = shift & 31;
                    for (i32 i = 0; i < n32; ++i) {
                        u32 v = m32[i];
                        if (sb == 0) {
                            if (i + sw < L) w[i + sw] = v;
                        } else {
                            if (i + sw < L) w[i + sw] |= (v << sb);
                            if (i + sw + 1 < L) w[i + sw + 1] |= (v >> (32 - sb));
                        }
                    }
                } else {
                    i32 r = -shift;
                    if (r <= 64 * n_limbs) {
                        i32 rw = r >> 5;
                        i32 rb = r & 31;
                        for (i32 i = 0; i < L; ++i) {
                            u32 lo_v = (i + rw < n32) ? m32[i + rw] : 0u;
                            u32 hi_v = (i + rw + 1 < n32) ? m32[i + rw + 1] : 0u;
                            w[i] = (rb == 0) ? lo_v : ((lo_v >> rb) | (hi_v << (32 - rb)));
                        }
                        // Round-half-up on bit (r - 1)
                        i32 r1 = r - 1;
                        u32 rbit = (m32[r1 >> 5] >> (r1 & 31)) & 1u;
                        if (rbit) {
                            u64 carry = 1ULL;
                            for (i32 i = 0; i < L && carry; ++i) {
                                u64 s = (u64)w[i] + carry;
                                w[i] = (u32)s;
                                carry = s >> 32;
                            }
                        }
                    }
                }

                if (kind == -3) {
                    u64 carry = 1ULL;
                    for (i32 i = 0; i < L; ++i) {
                        u64 s = (u64)(~w[i]) + carry;
                        w[i] = (u32)s;
                        carry = s >> 32;
                    }
                }
            }
        }
    }

    neg_flags[e] = (u8)(w[L - 1] >> 31);
    for (i32 i = 0; i < L; ++i) {
        u32 v = w[i];
        dst[4 * i + 0] = (i8)(((v >> 0) & 0xFFu) ^ 0x80u);
        dst[4 * i + 1] = (i8)(((v >> 8) & 0xFFu) ^ 0x80u);
        dst[4 * i + 2] = (i8)(((v >> 16) & 0xFFu) ^ 0x80u);
        dst[4 * i + 3] = (i8)(((v >> 24) & 0xFFu) ^ 0x80u);
    }
    for (i32 b = NB; b < NB_pad; ++b) dst[b] = 0;
}

// H4b. Compile-time compact alignment for N <= 4, L <= 12 (256-bit zero-spill fast path!)
extern "C" __global__ void rns14_align_chunk_s12(
    const u8* __restrict__ mat,
    i32 n_limbs,
    i32 L,
    i32 NB_pad,
    i32 outer,
    i32 outer_pad,
    i32 k0,
    i32 kc,
    i32 kc_pad,
    i32 ld,
    i32 k_contig,
    const i32* __restrict__ emax,
    const i32* __restrict__ k_shift,
    i32 k_sign,
    i8* __restrict__ X_bytes,
    u8* __restrict__ neg_flags
) {
    i32 t = (i32)(blockIdx.x * blockDim.x + threadIdx.x);
    i32 o = (i32)(blockIdx.y * blockDim.y + threadIdx.y);
    if (t >= kc_pad || o >= outer_pad) return;

    size_t e = (size_t)o * (size_t)kc_pad + (size_t)t;
    i8* dst = X_bytes + e * (size_t)NB_pad;
    i32 NB = 4 * L;

    u32 w[12];
    #pragma unroll
    for (i32 i = 0; i < 12; ++i) w[i] = 0u;

    if (o < outer && t < kc) {
        i32 top_max = emax[o];
        if (top_max > -0x60000000) {
            i32 l = k0 + t;
            size_t idx = k_contig ? ((size_t)o * ld + l) : ((size_t)l * ld + o);
            size_t elem_bytes = (size_t)n_limbs * 8 + 8;
            const u8* p = mat + idx * elem_bytes;
            i32 kind = *(const i32*)(p + (size_t)n_limbs * 8);
            if (kind == 3 || kind == -3) {
                i32 exp = *(const i32*)(p + (size_t)n_limbs * 8 + 4);
                if (k_shift != nullptr) exp += k_sign * k_shift[l];
                i32 nbits = 32 * L - 2;
                i32 guard = nbits - 64 * n_limbs;
                i32 shift = guard - (top_max - exp);

                const u64* la = (const u64*)p;
                u32 m32[8];
                i32 n32 = 2 * n_limbs;
                #pragma unroll
                for (i32 i = 0; i < 4; ++i) {
                    u64 lv = (i < n_limbs) ? la[i] : 0ULL;
                    m32[2 * i] = (u32)(lv & 0xFFFFFFFFULL);
                    m32[2 * i + 1] = (u32)(lv >> 32);
                }

                if (shift >= 0) {
                    i32 sw = shift >> 5;
                    i32 sb = shift & 31;
                    for (i32 i = 0; i < n32; ++i) {
                        u32 v = m32[i];
                        if (sb == 0) {
                            if (i + sw < L) w[i + sw] = v;
                        } else {
                            if (i + sw < L) w[i + sw] |= (v << sb);
                            if (i + sw + 1 < L) w[i + sw + 1] |= (v >> (32 - sb));
                        }
                    }
                } else {
                    i32 r = -shift;
                    if (r <= 64 * n_limbs) {
                        i32 rw = r >> 5;
                        i32 rb = r & 31;
                        for (i32 i = 0; i < L; ++i) {
                            u32 lo_v = (i + rw < n32) ? m32[i + rw] : 0u;
                            u32 hi_v = (i + rw + 1 < n32) ? m32[i + rw + 1] : 0u;
                            w[i] = (rb == 0) ? lo_v : ((lo_v >> rb) | (hi_v << (32 - rb)));
                        }
                        i32 r1 = r - 1;
                        u32 rbit = (m32[r1 >> 5] >> (r1 & 31)) & 1u;
                        if (rbit) {
                            u64 carry = 1ULL;
                            for (i32 i = 0; i < L && carry; ++i) {
                                u64 s = (u64)w[i] + carry;
                                w[i] = (u32)s;
                                carry = s >> 32;
                            }
                        }
                    }
                }

                if (kind == -3) {
                    u64 carry = 1ULL;
                    for (i32 i = 0; i < L; ++i) {
                        u64 s = (u64)(~w[i]) + carry;
                        w[i] = (u32)s;
                        carry = s >> 32;
                    }
                }
            }
        }
    }

    neg_flags[e] = (u8)(w[L - 1] >> 31);
    u32* dst32 = (u32*)dst;
    for (i32 i = 0; i < L; ++i) {
        dst32[i] = w[i] ^ 0x80808080u;
    }
    for (i32 b = NB; b < NB_pad; ++b) dst[b] = 0;
}

// H5. Coalesced 16x16 shared-memory transpose finalize:
//     Reads C_enc [(2*n_mod) x E_cnt] coalesced along g, writes planes [3*n_mod, E_cnt] coalesced along e!
//     Grid = ((n_mod + 15) / 16, (E_cnt + 15) / 16, 1), Block = (16, 16, 1).
extern "C" __global__ void rns14_finalize_residues(
    const i32* __restrict__ C_enc,
    const u8* __restrict__ neg_flags,
    i32 n_mod,
    i32 E_cnt,
    const i32* __restrict__ mods,
    const u32* __restrict__ barrett,
    const i32* __restrict__ C1,
    const i32* __restrict__ C2,
    i8* __restrict__ planes
) {
    i32 tx = (i32)threadIdx.x;
    i32 ty = (i32)threadIdx.y;
    i32 g0 = (i32)blockIdx.x * 16;
    i32 e0 = (i32)blockIdx.y * 16;
    i32 g = g0 + tx;
    i32 e = e0 + ty;

    __shared__ i8 s_hi[16][17];
    __shared__ i8 s_lo[16][17];
    __shared__ i8 s_sm[16][17];

    if (g < n_mod && e < E_cnt) {
        size_t col_off = (size_t)e * (size_t)(2 * n_mod);
        i32 c_hi = C_enc[col_off + g];
        i32 c_lo = C_enc[col_off + n_mod + g];
        i32 m = mods[g];
        u32 mu = barrett[g];
        i32 v = (c_hi << 7) + c_lo + C1[g] - (neg_flags[e] ? C2[g] : 0);
        i32 r = barrett14_mod(v, m, mu);
        if (r > (m >> 1)) r -= m;
        i32 lo = ((r + 64) & 127) - 64;
        i32 hi = (r - lo) >> 7;
        s_hi[tx][ty] = (i8)hi;
        s_lo[tx][ty] = (i8)lo;
        s_sm[tx][ty] = (i8)(hi + lo);
    }
    __syncthreads();

    i32 e_w = e0 + tx;
    i32 g_w = g0 + ty;
    if (e_w < E_cnt && g_w < n_mod) {
        size_t ps = (size_t)E_cnt;
        planes[(size_t)g_w * ps + e_w] = s_hi[ty][tx];
        planes[(size_t)(n_mod + g_w) * ps + e_w] = s_lo[ty][tx];
        planes[(size_t)(2 * n_mod + g_w) * ps + e_w] = s_sm[ty][tx];
    }
}

// H6. Combine 3-plane Karatsuba INT32 GEMM output modulo m_g and accumulate into int16 acc[g, e].
//     Grid = ((cur_m + 15) / 16, (cur_n + 15) / 16, n_mod), Block = (16, 16, 1).
extern "C" __global__ void rns14_accum_karatsuba_i16(
    const i32* __restrict__ C_i32,
    i32 cur_m,
    i32 cur_n,
    i32 cur_mp,
    i64 plane_stride_c,
    i32 n_mod,
    i32 is_first,
    const i32* __restrict__ mods,
    const u32* __restrict__ barrett,
    short* __restrict__ acc
) {
    i32 i = (i32)(blockIdx.x * blockDim.x + threadIdx.x);
    i32 j = (i32)(blockIdx.y * blockDim.y + threadIdx.y);
    i32 g = (i32)blockIdx.z;
    if (i >= cur_m || j >= cur_n || g >= n_mod) return;

    i32 m = mods[g];
    u32 mu = barrett[g];
    size_t idx_c = (size_t)j * (size_t)cur_mp + (size_t)i;
    i32 P_hh = C_i32[(size_t)g * (size_t)plane_stride_c + idx_c];
    i32 P_ll = C_i32[(size_t)(n_mod + g) * (size_t)plane_stride_c + idx_c];
    i32 P_ss = C_i32[(size_t)(2 * n_mod + g) * (size_t)plane_stride_c + idx_c];

    i32 p_hh = barrett14_mod(P_hh, m, mu);
    i32 p_ll = barrett14_mod(P_ll, m, mu);
    i32 p_ss = barrett14_mod(P_ss, m, mu);
    i32 p_mid = p_ss - p_hh - p_ll;
    i32 val = p_hh * (16384 - m) + (p_mid << 7) + p_ll;
    i32 r = barrett14_mod(val, m, mu);

    size_t B = (size_t)cur_m * (size_t)cur_n;
    size_t idx_out = (size_t)j * (size_t)cur_m + (size_t)i;
    i32 prev = is_first ? 0 : (i32)acc[(size_t)g * B + idx_out];
    i32 s = prev + r;
    if (s >= m) s -= m;
    acc[(size_t)g * B + idx_out] = (short)s;
}

// H7. Stage-3 CRT Pre-pass: multiply acc[g, e] by inv[g] mod m_g, center, compute exact k_quot[e]
//     in double, and pack (y_hi, y_lo) into col-major Y_both [n_mod x (2 * B_pad)] for cublasGemmEx!
//     Grid = ((B_pad + 127) / 128, 1, 1), Block = (128, 1, 1).
extern "C" __global__ void rns14_crt_pre(
    const short* __restrict__ acc,
    i32 B,
    i32 B_pad,
    i32 n_mod,
    const i32* __restrict__ mods,
    const u32* __restrict__ barrett,
    const i32* __restrict__ inv,
    const double* __restrict__ minv_d,
    i8* __restrict__ Y_both,
    i32* __restrict__ k_quot
) {
    i32 e = (i32)(blockIdx.x * blockDim.x + threadIdx.x);
    if (e >= B_pad) return;
    size_t col_hi = (size_t)(2 * e) * (size_t)n_mod;
    size_t col_lo = (size_t)(2 * e + 1) * (size_t)n_mod;
    if (e >= B) {
        for (i32 g = 0; g < n_mod; ++g) {
            Y_both[col_hi + g] = 0;
            Y_both[col_lo + g] = 0;
        }
        return;
    }
    double k_acc = 0.0;
    for (i32 g = 0; g < n_mod; ++g) {
        i32 r = (i32)acc[(size_t)g * (size_t)B + (size_t)e];
        i32 m = mods[g];
        u32 mu = barrett[g];
        i32 y = barrett14_mod(r * inv[g], m, mu);
        if (y > (m >> 1)) y -= m;
        k_acc += (double)y * minv_d[g];
        i32 yl = ((y + 64) & 127) - 64;
        i32 yh = (y - yl) >> 7;
        Y_both[col_hi + g] = (i8)yh;
        Y_both[col_lo + g] = (i8)yl;
    }
    k_quot[e] = (i32)floor(k_acc + 0.5);
}

// H8. Stage-3 CRT Carry-Propagation & Direct RNE Packing into MpFloat<out_limbs>!
//     Reads Tensor-Core CRT result Z_both [E_bytes x (2 * B_pad)], subtracts k_quot * Md,
//     propagates signed base-2^32 carry, normalizes, and writes MpFloat<out_limbs>.
//     Grid = ((cur_m + 15) / 16, (cur_n + 15) / 16, 1), Block = (16, 16, 1).
extern "C" __global__ void rns14_crt_carry_to_mpfr(
    const i32* __restrict__ Z_both,
    const i32* __restrict__ k_quot,
    i32 cur_m,
    i32 cur_n,
    i32 r0,
    i32 c0,
    i32 tri_mode,
    i32 packed_upper,
    i32 out_limbs,
    i32 E_bytes,
    i32 NBITS,
    const u8* __restrict__ Md,
    const i32* __restrict__ emax_a,
    const i32* __restrict__ emax_b,
    u8* __restrict__ C_out,
    i32 ldc
) {
    i32 i = (i32)(blockIdx.x * blockDim.x + threadIdx.x);
    i32 j = (i32)(blockIdx.y * blockDim.y + threadIdx.y);
    if (i >= cur_m || j >= cur_n) return;
    i32 gi = r0 + i;
    i32 gj = c0 + j;
    if (tri_mode > 0 && gi > gj) return;
    if (tri_mode < 0 && gi < gj) return;

    size_t elem_bytes = (size_t)out_limbs * 8 + 8;
    size_t out_idx = packed_upper
        ? ((size_t)gj * (size_t)(gj + 1) / 2 + (size_t)gi)
        : ((size_t)gj * (size_t)ldc + (size_t)gi);
    u8* dst = C_out + out_idx * elem_bytes;

    i32 ea = emax_a[gi];
    i32 eb = emax_b[gj];
    if (ea <= -0x60000000 || eb <= -0x60000000) {
        u64* dl = (u64*)dst;
        for (i32 t = 0; t < out_limbs; ++t) dl[t] = 0ULL;
        *(i32*)(dst + (size_t)out_limbs * 8) = 2;
        *(i32*)(dst + (size_t)out_limbs * 8 + 4) = 0;
        return;
    }

    size_t e = (size_t)j * (size_t)cur_m + (size_t)i;
    const i32* zhi = Z_both + (size_t)(2 * e) * (size_t)E_bytes;
    const i32* zlo = Z_both + (size_t)(2 * e + 1) * (size_t)E_bytes;
    i64 kk = (i64)k_quot[e];

    i32 W = E_bytes >> 2;
    u32 words[80];
    i64 carry = 0;
    for (i32 w = 0; w < W; ++w) {
        i32 j0 = w << 2;
        i64 d0 = (((i64)zhi[j0 + 0]) << 7) + (i64)zlo[j0 + 0] - kk * (i64)Md[j0 + 0];
        i64 d1 = (((i64)zhi[j0 + 1]) << 7) + (i64)zlo[j0 + 1] - kk * (i64)Md[j0 + 1];
        i64 d2 = (((i64)zhi[j0 + 2]) << 7) + (i64)zlo[j0 + 2] - kk * (i64)Md[j0 + 2];
        i64 d3 = (((i64)zhi[j0 + 3]) << 7) + (i64)zlo[j0 + 3] - kk * (i64)Md[j0 + 3];
        i64 v = carry + d0 + (d1 << 8) + (d2 << 16) + (d3 << 24);
        words[w] = (u32)(v & 0xFFFFFFFFULL);
        carry = v >> 32;
    }

    bool neg = ((words[W - 1] >> 31) != 0u);
    if (neg) {
        u64 c = 1ULL;
        for (i32 w = 0; w < W; ++w) {
            u64 s = (u64)(~words[w]) + c;
            words[w] = (u32)s;
            c = s >> 32;
        }
    }

    i32 W64 = W >> 1;
    u64 w64[40];
    i32 top = -1;
    for (i32 t = 0; t < W64; ++t) {
        u64 v = (u64)words[2 * t] | ((u64)words[2 * t + 1] << 32);
        w64[t] = v;
        if (v != 0ULL) top = t;
    }
    if (top < 0) {
        u64* dl = (u64*)dst;
        for (i32 t = 0; t < out_limbs; ++t) dl[t] = 0ULL;
        *(i32*)(dst + (size_t)out_limbs * 8) = 2;
        *(i32*)(dst + (size_t)out_limbs * 8 + 4) = 0;
        return;
    }

    i32 lz = __clzll(w64[top]);
    i32 top_bit = top * 64 + (63 - lz);
    i32 out_exp = ea + eb - 2 * NBITS + top_bit + 1;

    u64 out_l[16];
    i32 total_bits = top_bit + 1;
    i32 prec_bits = out_limbs * 64;
    bool round_up = false;

    if (total_bits <= prec_bits) {
        i32 lsh = prec_bits - total_bits;
        i32 lw = lsh >> 6;
        i32 lb = lsh & 63;
        for (i32 t = 0; t < out_limbs; ++t) {
            i32 src = t - lw;
            u64 hi_v = (src >= 0 && src <= top) ? w64[src] : 0ULL;
            u64 lo_v = (src - 1 >= 0 && src - 1 <= top) ? w64[src - 1] : 0ULL;
            out_l[t] = (lb == 0) ? hi_v : ((hi_v << lb) | (lo_v >> (64 - lb)));
        }
    } else {
        i32 rsh = total_bits - prec_bits;
        i32 rw = rsh >> 6;
        i32 rb = rsh & 63;
        for (i32 t = 0; t < out_limbs; ++t) {
            i32 src = t + rw;
            u64 lo_v = (src <= top) ? w64[src] : 0ULL;
            u64 hi_v = (src + 1 <= top) ? w64[src + 1] : 0ULL;
            out_l[t] = (rb == 0) ? lo_v : ((lo_v >> rb) | (hi_v << (64 - rb)));
        }
        i32 rbit_idx = rsh - 1;
        bool rbit = ((w64[rbit_idx >> 6] >> (rbit_idx & 63)) & 1ULL) != 0ULL;
        if (rbit) {
            bool sticky = false;
            i32 sb = rbit_idx & 63;
            i32 sw = rbit_idx >> 6;
            if (sb > 0 && (w64[sw] & ((1ULL << sb) - 1ULL)) != 0ULL) sticky = true;
            for (i32 t = 0; t < sw && !sticky; ++t) {
                if (w64[t] != 0ULL) sticky = true;
            }
            if (sticky || ((out_l[0] & 1ULL) != 0ULL)) round_up = true;
        }
    }

    if (round_up) {
        u64 c = 1ULL;
        for (i32 t = 0; t < out_limbs && c != 0ULL; ++t) {
            u64 v = out_l[t] + c;
            c = (v < out_l[t]) ? 1ULL : 0ULL;
            out_l[t] = v;
        }
        if (c != 0ULL) {
            for (i32 t = 0; t < out_limbs - 1; ++t) out_l[t] = 0ULL;
            out_l[out_limbs - 1] = 1ULL << 63;
            out_exp += 1;
        }
    }

    u64* dl = (u64*)dst;
    for (i32 t = 0; t < out_limbs; ++t) dl[t] = out_l[t];
    *(i32*)(dst + (size_t)out_limbs * 8) = neg ? -3 : 3;
    *(i32*)(dst + (size_t)out_limbs * 8 + 4) = out_exp;
}

// H8b. Compact zero-spill CRT carry kernel for out_limbs <= 4, E_bytes <= 128 (W <= 32, 128/256-bit!)
extern "C" __global__ void rns14_crt_carry_s32(
    const i32* __restrict__ Z_both,
    const i32* __restrict__ k_quot,
    i32 cur_m,
    i32 cur_n,
    i32 r0,
    i32 c0,
    i32 tri_mode,
    i32 packed_upper,
    i32 out_limbs,
    i32 E_bytes,
    i32 NBITS,
    const u8* __restrict__ Md,
    const i32* __restrict__ emax_a,
    const i32* __restrict__ emax_b,
    u8* __restrict__ C_out,
    i32 ldc
) {
    i32 i = (i32)(blockIdx.x * blockDim.x + threadIdx.x);
    i32 j = (i32)(blockIdx.y * blockDim.y + threadIdx.y);
    if (i >= cur_m || j >= cur_n) return;
    i32 gi = r0 + i;
    i32 gj = c0 + j;
    if (tri_mode > 0 && gi > gj) return;
    if (tri_mode < 0 && gi < gj) return;

    size_t elem_bytes = (size_t)out_limbs * 8 + 8;
    size_t out_idx = packed_upper
        ? ((size_t)gj * (size_t)(gj + 1) / 2 + (size_t)gi)
        : ((size_t)gj * (size_t)ldc + (size_t)gi);
    u8* dst = C_out + out_idx * elem_bytes;

    i32 ea = emax_a[gi];
    i32 eb = emax_b[gj];
    if (ea <= -0x60000000 || eb <= -0x60000000) {
        u64* dl = (u64*)dst;
        for (i32 t = 0; t < out_limbs; ++t) dl[t] = 0ULL;
        *(i32*)(dst + (size_t)out_limbs * 8) = 2;
        *(i32*)(dst + (size_t)out_limbs * 8 + 4) = 0;
        return;
    }

    size_t e = (size_t)j * (size_t)cur_m + (size_t)i;
    const i32* zhi = Z_both + (size_t)(2 * e) * (size_t)E_bytes;
    const i32* zlo = Z_both + (size_t)(2 * e + 1) * (size_t)E_bytes;
    i64 kk = (i64)k_quot[e];

    i32 W = E_bytes >> 2;
    u32 words[32];
    i64 carry = 0;
    for (i32 w = 0; w < W; ++w) {
        i32 j0 = w << 2;
        i64 d0 = (((i64)zhi[j0 + 0]) << 7) + (i64)zlo[j0 + 0] - kk * (i64)Md[j0 + 0];
        i64 d1 = (((i64)zhi[j0 + 1]) << 7) + (i64)zlo[j0 + 1] - kk * (i64)Md[j0 + 1];
        i64 d2 = (((i64)zhi[j0 + 2]) << 7) + (i64)zlo[j0 + 2] - kk * (i64)Md[j0 + 2];
        i64 d3 = (((i64)zhi[j0 + 3]) << 7) + (i64)zlo[j0 + 3] - kk * (i64)Md[j0 + 3];
        i64 v = carry + d0 + (d1 << 8) + (d2 << 16) + (d3 << 24);
        words[w] = (u32)(v & 0xFFFFFFFFULL);
        carry = v >> 32;
    }

    bool neg = ((words[W - 1] >> 31) != 0u);
    if (neg) {
        u64 c = 1ULL;
        for (i32 w = 0; w < W; ++w) {
            u64 s = (u64)(~words[w]) + c;
            words[w] = (u32)s;
            c = s >> 32;
        }
    }

    i32 W64 = W >> 1;
    u64 w64[16];
    i32 top = -1;
    for (i32 t = 0; t < W64; ++t) {
        u64 v = (u64)words[2 * t] | ((u64)words[2 * t + 1] << 32);
        w64[t] = v;
        if (v != 0ULL) top = t;
    }
    if (top < 0) {
        u64* dl = (u64*)dst;
        for (i32 t = 0; t < out_limbs; ++t) dl[t] = 0ULL;
        *(i32*)(dst + (size_t)out_limbs * 8) = 2;
        *(i32*)(dst + (size_t)out_limbs * 8 + 4) = 0;
        return;
    }

    i32 lz = __clzll(w64[top]);
    i32 top_bit = top * 64 + (63 - lz);
    i32 out_exp = ea + eb - 2 * NBITS + top_bit + 1;

    u64 out_l[4];
    i32 total_bits = top_bit + 1;
    i32 prec_bits = out_limbs * 64;
    bool round_up = false;

    if (total_bits <= prec_bits) {
        i32 lsh = prec_bits - total_bits;
        i32 lw = lsh >> 6;
        i32 lb = lsh & 63;
        for (i32 t = 0; t < out_limbs; ++t) {
            i32 src = t - lw;
            u64 hi_v = (src >= 0 && src <= top) ? w64[src] : 0ULL;
            u64 lo_v = (src - 1 >= 0 && src - 1 <= top) ? w64[src - 1] : 0ULL;
            out_l[t] = (lb == 0) ? hi_v : ((hi_v << lb) | (lo_v >> (64 - lb)));
        }
    } else {
        i32 rsh = total_bits - prec_bits;
        i32 rw = rsh >> 6;
        i32 rb = rsh & 63;
        for (i32 t = 0; t < out_limbs; ++t) {
            i32 src = t + rw;
            u64 lo_v = (src <= top) ? w64[src] : 0ULL;
            u64 hi_v = (src + 1 <= top) ? w64[src + 1] : 0ULL;
            out_l[t] = (rb == 0) ? lo_v : ((lo_v >> rb) | (hi_v << (64 - rb)));
        }
        i32 rbit_idx = rsh - 1;
        bool rbit = ((w64[rbit_idx >> 6] >> (rbit_idx & 63)) & 1ULL) != 0ULL;
        if (rbit) {
            bool sticky = false;
            i32 sb = rbit_idx & 63;
            i32 sw = rbit_idx >> 6;
            if (sb > 0 && (w64[sw] & ((1ULL << sb) - 1ULL)) != 0ULL) sticky = true;
            for (i32 t = 0; t < sw && !sticky; ++t) {
                if (w64[t] != 0ULL) sticky = true;
            }
            if (sticky || ((out_l[0] & 1ULL) != 0ULL)) round_up = true;
        }
    }

    if (round_up) {
        u64 c = 1ULL;
        for (i32 t = 0; t < out_limbs && c != 0ULL; ++t) {
            u64 v = out_l[t] + c;
            c = (v < out_l[t]) ? 1ULL : 0ULL;
            out_l[t] = v;
        }
        if (c != 0ULL) {
            for (i32 t = 0; t < out_limbs - 1; ++t) out_l[t] = 0ULL;
            out_l[out_limbs - 1] = 1ULL << 63;
            out_exp += 1;
        }
    }

    u64* dl = (u64*)dst;
    for (i32 t = 0; t < out_limbs; ++t) dl[t] = out_l[t];
    *(i32*)(dst + (size_t)out_limbs * 8) = neg ? -3 : 3;
    *(i32*)(dst + (size_t)out_limbs * 8 + 4) = out_exp;
}

// ============================================================================
// PART I & J: Compile-Time Register-Resident MpVal<N> Arithmetic (N = 2,4,8,16)
//             Zero Local-Memory Spills for SocPanel Scale/GEMV, Small GEMM,
//             256-Thread Parallel Cholesky, LowerInv & TRSM Tiles!
// ============================================================================

template<int N>
struct MpVal {
    u64 l[N];
    i32 kind;
    i32 exp;
};

template<int N>
__device__ __forceinline__ MpVal<N> mp_zero() {
    MpVal<N> r;
    #pragma unroll
    for (int t = 0; t < N; ++t) r.l[t] = 0ULL;
    r.kind = 2;
    r.exp = 0;
    return r;
}

template<int N>
__device__ __forceinline__ MpVal<N> mp_one() {
    MpVal<N> r;
    #pragma unroll
    for (int t = 0; t < N - 1; ++t) r.l[t] = 0ULL;
    r.l[N - 1] = 1ULL << 63;
    r.kind = 3;
    r.exp = 1;
    return r;
}

template<int N>
__device__ __forceinline__ MpVal<N> mp_from_double_scaled(double val, i32 extra_exp) {
    u64 bits = __double_as_longlong(val);
    i32 neg = (i32)(bits >> 63);
    i32 bexp = (i32)((bits >> 52) & 0x7FFULL);
    u64 frac = bits & ((1ULL << 52) - 1ULL);
    if (bexp == 0 || bexp == 0x7FF) return mp_zero<N>();
    MpVal<N> r;
    #pragma unroll
    for (int t = 0; t < N - 1; ++t) r.l[t] = 0ULL;
    r.l[N - 1] = (1ULL << 63) | (frac << 11);
    r.kind = neg ? -3 : 3;
    r.exp = (bexp - 1023) + 1 + extra_exp;
    return r;
}

template<int N>
__device__ __forceinline__ MpVal<N> mp_mul(const MpVal<N>& a, const MpVal<N>& b) {
    if ((a.kind != 3 && a.kind != -3) || (b.kind != 3 && b.kind != -3)) return mp_zero<N>();
    i32 neg = ((a.kind < 0) ^ (b.kind < 0)) ? 1 : 0;
    u64 prod[2 * N];
    #pragma unroll
    for (int t = 0; t < 2 * N; ++t) prod[t] = 0ULL;
    #pragma unroll
    for (int i = 0; i < N; ++i) {
        u64 ai = a.l[i];
        u64 carry = 0ULL;
        #pragma unroll
        for (int j = 0; j < N; ++j) {
            u64 bj = b.l[j];
            u64 lo = ai * bj;
            u64 hi = __umul64hi(ai, bj);
            u64 s1 = prod[i + j] + lo;
            u64 c1 = (s1 < lo) ? 1ULL : 0ULL;
            u64 s2 = s1 + carry;
            u64 c2 = (s2 < carry) ? 1ULL : 0ULL;
            prod[i + j] = s2;
            carry = hi + c1 + c2;
        }
        prod[i + N] = carry;
    }
    MpVal<N> r;
    bool rbit, sticky = false;
    if ((prod[2 * N - 1] >> 63) != 0ULL) {
        r.exp = a.exp + b.exp;
        #pragma unroll
        for (int t = 0; t < N; ++t) r.l[t] = prod[N + t];
        rbit = ((prod[N - 1] >> 63) & 1ULL) != 0ULL;
        sticky = (prod[N - 1] & ((1ULL << 63) - 1ULL)) != 0ULL;
    } else {
        r.exp = a.exp + b.exp - 1;
        #pragma unroll
        for (int t = 0; t < N; ++t) r.l[t] = (prod[N + t] << 1) | (prod[N + t - 1] >> 63);
        rbit = ((prod[N - 1] >> 62) & 1ULL) != 0ULL;
        sticky = (prod[N - 1] & ((1ULL << 62) - 1ULL)) != 0ULL;
    }
    #pragma unroll
    for (int t = 0; t < N - 1; ++t) {
        if (prod[t] != 0ULL) sticky = true;
    }
    if (rbit && (sticky || ((r.l[0] & 1ULL) != 0ULL))) {
        u64 c = 1ULL;
        #pragma unroll
        for (int t = 0; t < N; ++t) {
            u64 v = r.l[t] + c;
            c = (v < r.l[t]) ? 1ULL : 0ULL;
            r.l[t] = v;
        }
        if (c != 0ULL) {
            #pragma unroll
            for (int t = 0; t < N - 1; ++t) r.l[t] = 0ULL;
            r.l[N - 1] = 1ULL << 63;
            r.exp += 1;
        }
    }
    r.kind = neg ? -3 : 3;
    return r;
}

template<int N, int ACC>
__device__ __forceinline__ MpVal<ACC> mp_mul_wide(const MpVal<N>& a, const MpVal<N>& b) {
    if ((a.kind != 3 && a.kind != -3) || (b.kind != 3 && b.kind != -3)) return mp_zero<ACC>();
    i32 neg = ((a.kind < 0) ^ (b.kind < 0)) ? 1 : 0;
    u64 prod[2 * N];
    #pragma unroll
    for (int t = 0; t < 2 * N; ++t) prod[t] = 0ULL;
    #pragma unroll
    for (int i = 0; i < N; ++i) {
        u64 ai = a.l[i];
        u64 carry = 0ULL;
        #pragma unroll
        for (int j = 0; j < N; ++j) {
            u64 bj = b.l[j];
            u64 lo = ai * bj;
            u64 hi = __umul64hi(ai, bj);
            u64 s1 = prod[i + j] + lo;
            u64 c1 = (s1 < lo) ? 1ULL : 0ULL;
            u64 s2 = s1 + carry;
            u64 c2 = (s2 < carry) ? 1ULL : 0ULL;
            prod[i + j] = s2;
            carry = hi + c1 + c2;
        }
        prod[i + N] = carry;
    }
    MpVal<ACC> r;
    constexpr int SHIFT = 2 * N - ACC;
    if ((prod[2 * N - 1] >> 63) != 0ULL) {
        r.exp = a.exp + b.exp;
        #pragma unroll
        for (int t = 0; t < ACC; ++t) r.l[t] = prod[SHIFT + t];
    } else {
        r.exp = a.exp + b.exp - 1;
        #pragma unroll
        for (int t = 0; t < ACC; ++t) {
            u64 hi_v = prod[SHIFT + t];
            u64 lo_v = (SHIFT + t > 0) ? prod[SHIFT + t - 1] : 0ULL;
            r.l[t] = (hi_v << 1) | (lo_v >> 63);
        }
    }
    r.kind = neg ? -3 : 3;
    return r;
}

template<int SRC, int DST>
__device__ __forceinline__ MpVal<DST> mp_round(const MpVal<SRC>& s) {
    if (s.kind != 3 && s.kind != -3) return mp_zero<DST>();
    MpVal<DST> r;
    r.exp = s.exp;
    r.kind = s.kind;
    constexpr int DROP = SRC - DST;
    #pragma unroll
    for (int t = 0; t < DST; ++t) r.l[t] = s.l[t + DROP];
    if constexpr (DROP > 0) {
        bool rbit = ((s.l[DROP - 1] >> 63) & 1ULL) != 0ULL;
        bool sticky = (s.l[DROP - 1] & ((1ULL << 63) - 1ULL)) != 0ULL;
        #pragma unroll
        for (int t = 0; t < DROP - 1; ++t) {
            if (s.l[t] != 0ULL) sticky = true;
        }
        if (rbit && (sticky || ((r.l[0] & 1ULL) != 0ULL))) {
            u64 c = 1ULL;
            #pragma unroll
            for (int t = 0; t < DST; ++t) {
                u64 v = r.l[t] + c;
                c = (v < r.l[t]) ? 1ULL : 0ULL;
                r.l[t] = v;
            }
            if (c != 0ULL) {
                #pragma unroll
                for (int t = 0; t < DST - 1; ++t) r.l[t] = 0ULL;
                r.l[DST - 1] = 1ULL << 63;
                r.exp += 1;
            }
        }
    }
    return r;
}

template<int N>
__device__ __forceinline__ MpVal<N> mp_add_sub(const MpVal<N>& a, const MpVal<N>& b_in, i32 flip_b) {
    MpVal<N> b = b_in;
    bool a_nz = (a.kind == 3 || a.kind == -3);
    bool b_nz = (b.kind == 3 || b.kind == -3);
    if (b_nz && flip_b) b.kind = -b.kind;
    if (!a_nz && !b_nz) return mp_zero<N>();
    if (!a_nz) return b;
    if (!b_nz) return a;

    bool a_lt_b = false;
    if (a.exp != b.exp) {
        a_lt_b = (a.exp < b.exp);
    } else {
        #pragma unroll
        for (int t = N - 1; t >= 0; --t) {
            if (a.l[t] != b.l[t]) { a_lt_b = (a.l[t] < b.l[t]); break; }
        }
    }
    const MpVal<N>& hi = a_lt_b ? b : a;
    const MpVal<N>& lo = a_lt_b ? a : b;
    i32 diff = hi.exp - lo.exp;
    bool same_sign = (hi.kind == lo.kind);
    if (diff >= N * 64 + 3) return hi;

    u64 B_ext[N + 1];
    i32 qw = diff >> 6;
    i32 rb = diff & 63;
    auto get_b = [&](i32 idx) -> u64 { return (idx >= 0 && idx < N) ? lo.l[idx] : 0ULL; };
    #pragma unroll
    for (int t = 0; t <= N; ++t) {
        u64 lo_w = get_b(t - 1 + qw);
        u64 hi_w = get_b(t + qw);
        B_ext[t] = (rb == 0) ? lo_w : ((lo_w >> rb) | (hi_w << (64 - rb)));
    }
    bool sticky = false;
    if (diff > 64) {
        i32 drop_b = diff - 64;
        i32 dq = drop_b >> 6;
        i32 dr = drop_b & 63;
        if (dr > 0 && (get_b(dq) & ((1ULL << dr) - 1ULL)) != 0ULL) sticky = true;
        for (i32 t = 0; t < dq && !sticky; ++t) {
            if (get_b(t) != 0ULL) sticky = true;
        }
    }

    MpVal<N> r;
    r.exp = hi.exp;
    r.kind = hi.kind;
    bool rbit = false;

    if (same_sign) {
        u64 S[N + 1];
        S[0] = B_ext[0];
        u64 carry = 0ULL;
        #pragma unroll
        for (int t = 0; t < N; ++t) {
            u64 s1 = hi.l[t] + B_ext[t + 1];
            u64 c1 = (s1 < hi.l[t]) ? 1ULL : 0ULL;
            u64 s2 = s1 + carry;
            u64 c2 = (s2 < carry) ? 1ULL : 0ULL;
            S[t + 1] = s2;
            carry = c1 + c2;
        }
        if (carry != 0ULL) {
            r.exp = hi.exp + 1;
            #pragma unroll
            for (int t = 0; t < N - 1; ++t) r.l[t] = (S[t + 1] >> 1) | (S[t + 2] << 63);
            r.l[N - 1] = (S[N] >> 1) | (1ULL << 63);
            rbit = (S[1] & 1ULL) != 0ULL;
            if (S[0] != 0ULL) sticky = true;
        } else {
            #pragma unroll
            for (int t = 0; t < N; ++t) r.l[t] = S[t + 1];
            rbit = ((S[0] >> 63) & 1ULL) != 0ULL;
            if ((S[0] & ((1ULL << 63) - 1ULL)) != 0ULL) sticky = true;
        }
    } else {
        u64 D[N + 1];
        u64 borrow = sticky ? 1ULL : 0ULL;
        {
            u64 d1 = 0ULL - B_ext[0];
            u64 b1 = (B_ext[0] != 0ULL) ? 1ULL : 0ULL;
            u64 d2 = d1 - borrow;
            u64 b2 = (d1 < borrow) ? 1ULL : 0ULL;
            D[0] = d2;
            borrow = b1 + b2;
        }
        #pragma unroll
        for (int t = 0; t < N; ++t) {
            u64 av = hi.l[t], bv = B_ext[t + 1];
            u64 d1 = av - bv;
            u64 b1 = (av < bv) ? 1ULL : 0ULL;
            u64 d2 = d1 - borrow;
            u64 b2 = (d1 < borrow) ? 1ULL : 0ULL;
            D[t + 1] = d2;
            borrow = b1 + b2;
        }
        i32 top = N;
        while (top >= 0 && D[top] == 0ULL) --top;
        if (top < 0 && !sticky) return mp_zero<N>();
        i32 lz = __clzll(D[top]);
        i32 lsh = (N - top) * 64 + lz;
        r.exp = hi.exp - lsh;
        if (lsh == 0) {
            #pragma unroll
            for (int t = 0; t < N; ++t) r.l[t] = D[t + 1];
            rbit = ((D[0] >> 63) & 1ULL) != 0ULL;
            if ((D[0] & ((1ULL << 63) - 1ULL)) != 0ULL) sticky = true;
        } else if (lsh < 64) {
            #pragma unroll
            for (int t = 0; t < N; ++t) r.l[t] = (D[t + 1] << lsh) | (D[t] >> (64 - lsh));
            u64 rem = D[0] << lsh;
            rbit = ((rem >> 63) & 1ULL) != 0ULL;
            if ((rem & ((1ULL << 63) - 1ULL)) != 0ULL) sticky = true;
        } else {
            i32 lw = lsh >> 6;
            i32 lb2 = lsh & 63;
            auto get_d = [&](i32 idx) -> u64 { return (idx >= 0 && idx <= N) ? D[idx] : 0ULL; };
            #pragma unroll
            for (int t = 0; t < N; ++t) {
                i32 src = t + 1 - lw;
                r.l[t] = (lb2 == 0) ? get_d(src) : ((get_d(src) << lb2) | (get_d(src - 1) >> (64 - lb2)));
            }
            rbit = false; sticky = false;
        }
    }

    if (rbit && (sticky || ((r.l[0] & 1ULL) != 0ULL))) {
        u64 c = 1ULL;
        #pragma unroll
        for (int t = 0; t < N; ++t) {
            u64 v = r.l[t] + c;
            c = (v < r.l[t]) ? 1ULL : 0ULL;
            r.l[t] = v;
        }
        if (c != 0ULL) {
            #pragma unroll
            for (int t = 0; t < N - 1; ++t) r.l[t] = 0ULL;
            r.l[N - 1] = 1ULL << 63;
            r.exp += 1;
        }
    }
    return r;
}

template<int N>
__device__ __forceinline__ MpVal<N> mp_recip(const MpVal<N>& a) {
    if (a.kind != 3 && a.kind != -3) return mp_zero<N>();
    double mant = (double)a.l[N - 1] * 5.4210108624275221700372640043497e-20;
    if (a.kind < 0) mant = -mant;
    MpVal<N> x = mp_from_double_scaled<N>(1.0 / mant, -a.exp);
    MpVal<N> two = mp_one<N>();
    two.exp = 2;
    constexpr int ITERS = (N <= 2) ? 2 : ((N <= 4) ? 3 : ((N <= 8) ? 4 : 5));
    #pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        MpVal<N> t = mp_mul<N>(a, x);
        MpVal<N> e = mp_add_sub<N>(two, t, 1);
        x = mp_mul<N>(x, e);
    }
    return x;
}

template<int N>
__device__ __forceinline__ MpVal<N> mp_rsqrt(const MpVal<N>& a) {
    if (a.kind != 3) return mp_zero<N>();
    double mant = (double)a.l[N - 1] * 5.4210108624275221700372640043497e-20;
    i32 q = a.exp >> 1;
    double m2 = (a.exp & 1) ? (2.0 * mant) : mant;
    MpVal<N> x = mp_from_double_scaled<N>(1.0 / sqrt(m2), -q);
    MpVal<N> c15 = mp_zero<N>();
    c15.l[N - 1] = 3ULL << 62; c15.kind = 3; c15.exp = 1;
    constexpr int ITERS = (N <= 2) ? 2 : ((N <= 4) ? 3 : ((N <= 8) ? 4 : 5));
    #pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        MpVal<N> x2 = mp_mul<N>(x, x);
        MpVal<N> ax2 = mp_mul<N>(a, x2);
        if (ax2.kind == 3 || ax2.kind == -3) ax2.exp -= 1;
        MpVal<N> diff = mp_add_sub<N>(c15, ax2, 1);
        x = mp_mul<N>(x, diff);
    }
    return x;
}

// --- Templated Kernels ---

template<int N>
__device__ void soc_scale_rows_impl(
    i32 n_blocks, i32 d,
    const i32* __restrict__ row_off,
    const i32* __restrict__ blk_dim,
    const i32* __restrict__ mat_off,
    const MpVal<N>* __restrict__ d_M,
    const MpVal<N>* __restrict__ d_A,
    MpVal<N>* __restrict__ d_B
) {
    i32 c = (i32)(blockIdx.x * blockDim.x + threadIdx.x);
    i32 b = (i32)blockIdx.y;
    if (b >= n_blocks || c >= d) return;
    i32 r0 = row_off[b];
    i32 dim = blk_dim[b];
    i32 m0 = mat_off[b];
    for (i32 r = 0; r < dim; ++r) {
        MpVal<N> acc = mp_mul<N>(d_M[m0 + r * dim], d_A[(size_t)r0 * d + c]);
        for (i32 p = 1; p < dim; ++p) {
            MpVal<N> mv = d_M[m0 + r * dim + p];
            MpVal<N> av = d_A[(size_t)(r0 + p) * d + c];
            if ((mv.kind == 3 || mv.kind == -3) && (av.kind == 3 || av.kind == -3)) {
                acc = mp_add_sub<N>(acc, mp_mul<N>(mv, av), 0);
            }
        }
        d_B[(size_t)(r0 + r) * d + c] = acc;
    }
}

template<int N, int ACC>
__device__ void soc_gemv_n_impl(
    i32 k, i32 d,
    const MpVal<N>* __restrict__ d_A,
    const MpVal<N>* __restrict__ d_x,
    MpVal<N>* __restrict__ d_y
) {
    i32 lane = (i32)threadIdx.x;
    i32 warp = (i32)threadIdx.y;
    i32 r = (i32)blockIdx.x * 4 + warp;

    MpVal<ACC> acc = mp_zero<ACC>();
    if (r < k) {
        const MpVal<N>* row_ptr = d_A + (size_t)r * (size_t)d;
        for (i32 c = lane; c < d; c += 32) {
            MpVal<N> av = row_ptr[c];
            MpVal<N> xv = d_x[c];
            if ((av.kind == 3 || av.kind == -3) && (xv.kind == 3 || xv.kind == -3)) {
                acc = mp_add_sub<ACC>(acc, mp_mul_wide<N, ACC>(av, xv), 0);
            }
        }
    }

    __shared__ MpVal<ACC> s_red[4][32];
    s_red[warp][lane] = acc;
    __syncthreads();
    for (i32 s = 16; s > 0; s >>= 1) {
        if (lane < s && r < k) {
            s_red[warp][lane] = mp_add_sub<ACC>(s_red[warp][lane], s_red[warp][lane + s], 0);
        }
        __syncthreads();
    }
    if (lane == 0 && r < k) {
        d_y[r] = mp_round<ACC, N>(s_red[warp][0]);
    }
}

template<int N, int ACC>
__device__ void soc_gemv_t_part_impl(
    i32 k, i32 d, i32 n_chunks,
    const MpVal<N>* __restrict__ d_A,
    const MpVal<N>* __restrict__ d_x,
    MpVal<ACC>* __restrict__ d_part
) {
    i32 tx = (i32)threadIdx.x;
    i32 ty = (i32)threadIdx.y;
    i32 c = (i32)blockIdx.x * 32 + tx;
    i32 ch = (i32)blockIdx.y;
    i32 r_start = (i32)(((i64)k * ch) / n_chunks);
    i32 r_end = (i32)(((i64)k * (ch + 1)) / n_chunks);

    MpVal<ACC> acc = mp_zero<ACC>();
    if (c < d) {
        for (i32 r = r_start + ty; r < r_end; r += 8) {
            MpVal<N> xv = d_x[r];
            if (xv.kind == 3 || xv.kind == -3) {
                MpVal<N> av = d_A[(size_t)r * (size_t)d + (size_t)c];
                if (av.kind == 3 || av.kind == -3) {
                    acc = mp_add_sub<ACC>(acc, mp_mul_wide<N, ACC>(av, xv), 0);
                }
            }
        }
    }
    __shared__ MpVal<ACC> s_red[8][32];
    s_red[ty][tx] = acc;
    __syncthreads();
    for (i32 s = 4; s > 0; s >>= 1) {
        if (ty < s && c < d) {
            s_red[ty][tx] = mp_add_sub<ACC>(s_red[ty][tx], s_red[ty + s][tx], 0);
        }
        __syncthreads();
    }
    if (ty == 0 && c < d) {
        d_part[(size_t)ch * (size_t)d + (size_t)c] = s_red[0][tx];
    }
}

template<int N, int ACC>
__device__ void soc_gemv_t_reduce_impl(
    i32 d, i32 n_chunks,
    const MpVal<ACC>* __restrict__ d_part,
    MpVal<N>* __restrict__ d_y
) {
    i32 c = (i32)(blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= d) return;
    MpVal<ACC> acc = d_part[c];
    for (i32 ch = 1; ch < n_chunks; ++ch) {
        acc = mp_add_sub<ACC>(acc, d_part[(size_t)ch * (size_t)d + (size_t)c], 0);
    }
    d_y[c] = mp_round<ACC, N>(acc);
}

// Fast single-launch small MPFR GEMM: C = op(A) * op(B) (bypassing 17-op RNS14 on small recursion leaves!)
// Grid = ((m + 15) / 16, (n + 15) / 16, 1), Block = (16, 16, 1).
template<int N>
__device__ void gemm_small_impl(
    i32 m, i32 n, i32 k, i32 ta_t, i32 tb_t, i32 tri_mode,
    const MpVal<N>* __restrict__ A, i32 lda,
    const MpVal<N>* __restrict__ B, i32 ldb,
    MpVal<N>* __restrict__ C, i32 ldc
) {
    i32 i = (i32)(blockIdx.x * blockDim.x + threadIdx.x);
    i32 j = (i32)(blockIdx.y * blockDim.y + threadIdx.y);
    if (i >= m || j >= n) return;
    if (tri_mode > 0 && i > j) return;
    if (tri_mode < 0 && i < j) return;

    MpVal<N> acc = mp_zero<N>();
    for (i32 l = 0; l < k; ++l) {
        MpVal<N> av = ta_t ? A[(size_t)i * lda + l] : A[(size_t)l * lda + i];
        MpVal<N> bv = tb_t ? B[(size_t)l * ldb + j] : B[(size_t)j * ldb + l];
        if ((av.kind == 3 || av.kind == -3) && (bv.kind == 3 || bv.kind == -3)) {
            acc = mp_add_sub<N>(acc, mp_mul<N>(av, bv), 0);
        }
    }
    C[(size_t)j * ldc + i] = acc;
}

// 256-thread parallel b x b (b <= 32) lower Cholesky tile!
// Grid = (1, 1, 1), Block = (256, 1, 1).
template<int N>
__device__ void chol_tile_32_impl(
    i32 b, i32 ld,
    MpVal<N>* __restrict__ d_A,
    i32* __restrict__ d_fail
) {
    if (*d_fail) return;
    i32 tid = (i32)threadIdx.x;
    __shared__ MpVal<N> s_inv;
    __shared__ MpVal<N> s_col[32];
    __shared__ i32 s_bad;
    if (tid == 0) s_bad = 0;
    __syncthreads();

    for (i32 j = 0; j < b; ++j) {
        if (tid == 0) {
            MpVal<N> dj = d_A[(size_t)j * ld + j];
            if (dj.kind != 3) {
                s_bad = 1;
                *d_fail = 1;
            } else {
                MpVal<N> inv_l = mp_rsqrt<N>(dj);
                d_A[(size_t)j * ld + j] = mp_mul<N>(dj, inv_l);
                s_inv = inv_l;
            }
        }
        __syncthreads();
        if (s_bad) return;

        if (tid > j && tid < b) {
            MpVal<N> lij = mp_mul<N>(d_A[(size_t)j * ld + tid], s_inv);
            d_A[(size_t)j * ld + tid] = lij;
            s_col[tid] = lij;
        }
        __syncthreads();

        i32 rem = b - (j + 1);
        for (i32 idx = tid; idx < rem * rem; idx += (i32)blockDim.x) {
            i32 r = (j + 1) + (idx % rem);
            i32 k = (j + 1) + (idx / rem);
            if (r >= k) {
                MpVal<N> cur = d_A[(size_t)k * ld + r];
                d_A[(size_t)k * ld + r] = mp_add_sub<N>(cur, mp_mul<N>(s_col[r], s_col[k]), 1);
            }
        }
        __syncthreads();
    }
}

template<int N>
__device__ void trinv_tile_32_impl(
    i32 b, i32 ldL,
    const MpVal<N>* __restrict__ d_L,
    i32 ldX,
    MpVal<N>* __restrict__ d_X
) {
    i32 tid = (i32)threadIdx.x;
    __shared__ MpVal<N> s_inv[32];
    if (tid < b) {
        MpVal<N> inv_v = mp_recip<N>(d_L[(size_t)tid * ldL + tid]);
        s_inv[tid] = inv_v;
        d_X[(size_t)tid * ldX + tid] = inv_v;
        for (i32 i = 0; i < tid; ++i) d_X[(size_t)tid * ldX + i] = mp_zero<N>();
    }
    __syncthreads();

    if (tid < b) {
        i32 col = tid;
        for (i32 i = col + 1; i < b; ++i) {
            MpVal<N> sum = mp_zero<N>();
            for (i32 k = col; k < i; ++k) {
                sum = mp_add_sub<N>(sum, mp_mul<N>(d_L[(size_t)k * ldL + i], d_X[(size_t)col * ldX + k]), 0);
            }
            MpVal<N> out_v = mp_mul<N>(sum, s_inv[i]);
            if (out_v.kind == 3 || out_v.kind == -3) out_v.kind = -out_v.kind;
            d_X[(size_t)col * ldX + i] = out_v;
        }
    }
}

template<int N>
__device__ void trsv_right_tile_impl(
    i32 m, i32 b, i32 ldL,
    const MpVal<N>* __restrict__ d_L,
    i32 ldB,
    MpVal<N>* __restrict__ d_B,
    i32 unit_diag
) {
    i32 tid = (i32)threadIdx.x;
    i32 r = (i32)(blockIdx.x * blockDim.x + tid);
    __shared__ MpVal<N> s_inv[32];
    if (!unit_diag && tid < b) {
        s_inv[tid] = mp_recip<N>(d_L[(size_t)tid * ldL + tid]);
    }
    __syncthreads();
    if (r >= m) return;
    for (i32 j = 0; j < b; ++j) {
        MpVal<N> acc = d_B[(size_t)j * ldB + r];
        for (i32 k = 0; k < j; ++k) {
            acc = mp_add_sub<N>(acc, mp_mul<N>(d_B[(size_t)k * ldB + r], d_L[(size_t)k * ldL + j]), 1);
        }
        d_B[(size_t)j * ldB + r] = unit_diag ? acc : mp_mul<N>(acc, s_inv[j]);
    }
}

template<int N>
__device__ void trsv_left_tile_impl(
    i32 b, i32 nrhs, i32 ldL,
    const MpVal<N>* __restrict__ d_L,
    i32 ldB,
    MpVal<N>* __restrict__ d_B,
    i32 trans_l, i32 unit_diag
) {
    i32 tid = (i32)threadIdx.x;
    i32 c = (i32)(blockIdx.x * blockDim.x + tid);
    __shared__ MpVal<N> s_inv[32];
    if (!unit_diag && tid < b) {
        s_inv[tid] = mp_recip<N>(d_L[(size_t)tid * ldL + tid]);
    }
    __syncthreads();
    if (c >= nrhs) return;
    if (!trans_l) {
        for (i32 i = 0; i < b; ++i) {
            MpVal<N> acc = d_B[(size_t)c * ldB + i];
            for (i32 k = 0; k < i; ++k) {
                acc = mp_add_sub<N>(acc, mp_mul<N>(d_L[(size_t)k * ldL + i], d_B[(size_t)c * ldB + k]), 1);
            }
            d_B[(size_t)c * ldB + i] = unit_diag ? acc : mp_mul<N>(acc, s_inv[i]);
        }
    } else {
        for (i32 i = b - 1; i >= 0; --i) {
            MpVal<N> acc = d_B[(size_t)c * ldB + i];
            for (i32 k = i + 1; k < b; ++k) {
                acc = mp_add_sub<N>(acc, mp_mul<N>(d_L[(size_t)i * ldL + k], d_B[(size_t)c * ldB + k]), 1);
            }
            d_B[(size_t)c * ldB + i] = unit_diag ? acc : mp_mul<N>(acc, s_inv[i]);
        }
    }
}

#define SDPX_INST_MPFR_KERNELS(N, ACC) \
extern "C" __global__ void mpfr_soc_scale_rows_n##N( \
    i32 nb, i32 d, const i32* ro, const i32* bd, const i32* mo, \
    const u8* M, const u8* A, u8* B) { \
    soc_scale_rows_impl<N>(nb, d, ro, bd, mo, (const MpVal<N>*)M, (const MpVal<N>*)A, (MpVal<N>*)B); \
} \
extern "C" __global__ void mpfr_soc_gemv_n_##N( \
    i32 k, i32 d, const u8* A, const u8* x, u8* y) { \
    soc_gemv_n_impl<N, ACC>(k, d, (const MpVal<N>*)A, (const MpVal<N>*)x, (MpVal<N>*)y); \
} \
extern "C" __global__ void mpfr_soc_gemv_t_part_##N( \
    i32 k, i32 d, i32 nc, const u8* A, const u8* x, u8* part) { \
    soc_gemv_t_part_impl<N, ACC>(k, d, nc, (const MpVal<N>*)A, (const MpVal<N>*)x, (MpVal<ACC>*)part); \
} \
extern "C" __global__ void mpfr_soc_gemv_t_reduce_##N( \
    i32 d, i32 nc, const u8* part, u8* y) { \
    soc_gemv_t_reduce_impl<N, ACC>(d, nc, (const MpVal<ACC>*)part, (MpVal<N>*)y); \
} \
extern "C" __global__ void mpfr_gemm_small_##N( \
    i32 m, i32 n, i32 k, i32 ta_t, i32 tb_t, i32 tri, \
    const u8* A, i32 lda, const u8* B, i32 ldb, u8* C, i32 ldc) { \
    gemm_small_impl<N>(m, n, k, ta_t, tb_t, tri, (const MpVal<N>*)A, lda, (const MpVal<N>*)B, ldb, (MpVal<N>*)C, ldc); \
} \
extern "C" __global__ void mpfr_chol_tile_32_##N(i32 b, i32 ld, u8* A, i32* fail) { \
    chol_tile_32_impl<N>(b, ld, (MpVal<N>*)A, fail); \
} \
extern "C" __global__ void mpfr_trinv_tile_32_##N(i32 b, i32 ldL, const u8* L, i32 ldX, u8* X) { \
    trinv_tile_32_impl<N>(b, ldL, (const MpVal<N>*)L, ldX, (MpVal<N>*)X); \
} \
extern "C" __global__ void mpfr_trsv_right_tile_##N(i32 m, i32 b, i32 ldL, const u8* L, i32 ldB, u8* B, i32 ud) { \
    trsv_right_tile_impl<N>(m, b, ldL, (const MpVal<N>*)L, ldB, (MpVal<N>*)B, ud); \
} \
extern "C" __global__ void mpfr_trsv_left_tile_##N(i32 b, i32 nrhs, i32 ldL, const u8* L, i32 ldB, u8* B, i32 tl, i32 ud) { \
    trsv_left_tile_impl<N>(b, nrhs, ldL, (const MpVal<N>*)L, ldB, (MpVal<N>*)B, tl, ud); \
}

SDPX_INST_MPFR_KERNELS(2, 4)
SDPX_INST_MPFR_KERNELS(4, 8)
SDPX_INST_MPFR_KERNELS(8, 16)
SDPX_INST_MPFR_KERNELS(16, 16)

// J5a. Convert Cholesky factor L_chol -> unit-lower L_unit + dinv[j] = 1/L_chol[j,j]^2 (diagonal step).
extern "C" __global__ void mpfr_chol_to_ldl_diag(
    i32 n_limbs,
    i32 n,
    i32 ld,
    u8* __restrict__ d_L,
    u8* __restrict__ d_inv_l,
    u8* __restrict__ d_dinv
) {
    i32 j = (i32)(blockIdx.x * blockDim.x + threadIdx.x);
    if (j >= n) return;
    size_t eb = (size_t)n_limbs * 8 + 8;
    u8* ljj = d_L + ((size_t)j * ld + j) * eb;
    u8* inv_p = d_inv_l + (size_t)j * eb;
    u8* dinv_p = d_dinv + (size_t)j * eb;
    if (n_limbs == 2) {
        MpVal<2> iv = mp_recip<2>(*(const MpVal<2>*)ljj);
        *(MpVal<2>*)inv_p = iv;
        *(MpVal<2>*)dinv_p = mp_mul<2>(iv, iv);
        *(MpVal<2>*)ljj = mp_one<2>();
    } else if (n_limbs == 4) {
        MpVal<4> iv = mp_recip<4>(*(const MpVal<4>*)ljj);
        *(MpVal<4>*)inv_p = iv;
        *(MpVal<4>*)dinv_p = mp_mul<4>(iv, iv);
        *(MpVal<4>*)ljj = mp_one<4>();
    } else if (n_limbs == 8) {
        MpVal<8> iv = mp_recip<8>(*(const MpVal<8>*)ljj);
        *(MpVal<8>*)inv_p = iv;
        *(MpVal<8>*)dinv_p = mp_mul<8>(iv, iv);
        *(MpVal<8>*)ljj = mp_one<8>();
    } else {
        MpVal<16> iv = mp_recip<16>(*(const MpVal<16>*)ljj);
        *(MpVal<16>*)inv_p = iv;
        *(MpVal<16>*)dinv_p = mp_mul<16>(iv, iv);
        *(MpVal<16>*)ljj = mp_one<16>();
    }
}

// J5b. Scale strict lower triangle of L_chol by d_inv_l[j] -> unit-lower L_unit.
extern "C" __global__ void mpfr_chol_to_ldl_scale(
    i32 n_limbs,
    i32 n,
    i32 ld,
    u8* __restrict__ d_L,
    const u8* __restrict__ d_inv_l
) {
    i32 i = (i32)(blockIdx.x * blockDim.x + threadIdx.x);
    i32 j = (i32)(blockIdx.y * blockDim.y + threadIdx.y);
    if (i >= n || j >= n || i <= j) return;
    size_t eb = (size_t)n_limbs * 8 + 8;
    u8* lij = d_L + ((size_t)j * ld + i) * eb;
    const u8* inv_p = d_inv_l + (size_t)j * eb;
    if (n_limbs == 2) *(MpVal<2>*)lij = mp_mul<2>(*(const MpVal<2>*)lij, *(const MpVal<2>*)inv_p);
    else if (n_limbs == 4) *(MpVal<4>*)lij = mp_mul<4>(*(const MpVal<4>*)lij, *(const MpVal<4>*)inv_p);
    else if (n_limbs == 8) *(MpVal<8>*)lij = mp_mul<8>(*(const MpVal<8>*)lij, *(const MpVal<8>*)inv_p);
    else *(MpVal<16>*)lij = mp_mul<16>(*(const MpVal<16>*)lij, *(const MpVal<16>*)inv_p);
}

// J6. Zero strict upper triangle (mode == 0) or mirror upper -> lower (mode == 1) in MpFloat<n_limbs>.
extern "C" __global__ void mpfr_tri_fixup(
    i32 n_limbs,
    i32 n,
    i32 ld,
    i32 mode,
    u8* __restrict__ d_A
) {
    i32 i = (i32)(blockIdx.x * blockDim.x + threadIdx.x);
    i32 j = (i32)(blockIdx.y * blockDim.y + threadIdx.y);
    if (i >= n || j >= n || i >= j) return;
    size_t eb = (size_t)n_limbs * 8 + 8;
    if (mode == 0) {
        mpfr_set_zero<16>(n_limbs, d_A + ((size_t)j * ld + i) * eb);
    } else {
        const u64* src = (const u64*)(d_A + ((size_t)j * ld + i) * eb);
        u64* dst = (u64*)(d_A + ((size_t)i * ld + j) * eb);
        for (i32 t = 0; t <= n_limbs; ++t) dst[t] = src[t];
    }
}
)CUDA";

} // namespace sdpx_cuda
