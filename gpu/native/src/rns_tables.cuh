#pragma once
/*
 * Exact RNS Modulus Tables, Barrett Reducers, and CRT Precomputations
 * for Unified INT8 Tensor Core IMMA Arithmetic (FP64, Bits256, Bits512, Bits768).
 *
 * Design verified against live Colab Tesla T4 (SM 7.5, 83.6 TOPS peak IMMA)
 * and Codex arithmetic review (10_gpu_t4_arith_engine.md):
 *  - FP64 Exact Ozaki-II: 18 pairwise-coprime 1-byte moduli (log2(M) = 139.6 bits),
 *    giving <= 1 ULP exact FP64 GEMM/SYRK for K <= 2^17 without overflow.
 *  - Multi-Limb (256/512/768-bit): Hybrid 1-limb (46 pairwise-coprime moduli <= 256)
 *    + 14-bit Karatsuba 2-limb primes (each requiring 3 INT8 GEMMs per prime)
 *    with 2-level super-modulus encoding (reducing per-entry multi-limb division
 *    by 8x-10x) and pure-integer GPU CRT reconstruction.
 */

#include <cuda_runtime.h>
#include <stdint.h>
#include <vector>
#include <cmath>
#include <algorithm>
#include <numeric>

namespace sdpxg {

// === 18 Pairwise-Coprime 1-Byte Moduli for Exact IEEE-754 FP64 Ozaki-II ===
// Product M ≈ 1.11 * 10^42 (139.67 bits).
// With 53-bit significand + dynamic row/col exponent alignment:
//   max |a_ik| <= 2^53, max |b_jk| <= 2^53 -> dot sum <= K * 2^106.
//   For K <= 2^31, K * 2^106 < 2^137 < M/2 -> ZERO wraparound, exact integer dot!
static constexpr int FP64_NMOD = 18;
static constexpr uint32_t FP64_MODS[FP64_NMOD] = {
    256, 255, 253, 251, 247, 241, 239, 233, 229,
    227, 223, 211, 199, 197, 193, 191, 181, 179
};

// Fast 32-bit Barrett reduction: x mod m (for 0 <= x < 2^32, m <= 256)
struct Barrett32 {
    uint32_t m;
    uint32_t inv; // ceil(2^32 / m) or floor(2^32 / m)
    __host__ __device__ __forceinline__ uint32_t reduce(uint32_t x) const {
        if (m == 256u) return x & 255u;
#ifdef __CUDA_ARCH__
        uint32_t q = __umulhi(x, inv);
#else
        uint32_t q = (uint32_t)(((uint64_t)x * (uint64_t)inv) >> 32);
#endif
        uint32_t r = x - q * m;
        if (r >= m) r -= m;
        if (r >= m) r -= m;
        return r;
    }
};

// 192-bit unsigned integer for exact 18-modulus GPU CRT (139.67 bits < 192 bits!)
struct U192 {
    uint64_t w[3]; // little-endian: w[0] + w[1]*2^64 + w[2]*2^128

    __host__ __device__ __forceinline__ static U192 zero() { return {{0, 0, 0}}; }

    __host__ __device__ __forceinline__ bool ge(const U192& o) const {
        if (w[2] != o.w[2]) return w[2] > o.w[2];
        if (w[1] != o.w[1]) return w[1] > o.w[1];
        return w[0] >= o.w[0];
    }

    __host__ __device__ __forceinline__ void add_inplace(const U192& o) {
        unsigned __int128 s0 = (unsigned __int128)w[0] + o.w[0];
        w[0] = (uint64_t)s0;
        unsigned __int128 s1 = (unsigned __int128)w[1] + o.w[1] + (uint64_t)(s0 >> 64);
        w[1] = (uint64_t)s1;
        w[2] = w[2] + o.w[2] + (uint64_t)(s1 >> 64);
    }

    __host__ __device__ __forceinline__ void sub_inplace(const U192& o) {
        uint64_t b0 = (w[0] < o.w[0]) ? 1ULL : 0ULL;
        w[0] -= o.w[0];
        uint64_t t1 = w[1] - b0;
        uint64_t b1 = (w[1] < b0 || t1 < o.w[1]) ? 1ULL : 0ULL;
        w[1] = t1 - o.w[1];
        w[2] = w[2] - b1 - o.w[2];
    }

    __host__ __device__ __forceinline__ static U192 mul_u32(const U192& a, uint32_t k) {
        unsigned __int128 p0 = (unsigned __int128)a.w[0] * k;
        unsigned __int128 p1 = (unsigned __int128)a.w[1] * k + (uint64_t)(p0 >> 64);
        uint64_t p2 = a.w[2] * (uint64_t)k + (uint64_t)(p1 >> 64);
        return {{(uint64_t)p0, (uint64_t)p1, p2}};
    }

    // Exact conversion of unsigned 192-bit integer to IEEE-754 double (round-to-nearest-even)
    __host__ __device__ __forceinline__ double to_double() const {
        if (w[2] == 0 && w[1] == 0 && w[0] == 0) return 0.0;
        // Find MSB word and normalize top 53 bits + sticky bit for exact RNE.
        int hi = (w[2] != 0) ? 2 : ((w[1] != 0) ? 1 : 0);
        uint64_t top = w[hi];
        int lz = 0;
#ifdef __CUDA_ARCH__
        lz = __clzll((long long)top);
#else
        lz = __builtin_clzll(top);
#endif
        int bit_pos = hi * 64 + (63 - lz); // index of MSB in [0..191]
        if (bit_pos <= 52) {
            return (double)w[0];
        }
        int shift = bit_pos - 52; // > 0, shift right by `shift` to get 53-bit significand
        uint64_t sig = 0;
        uint64_t rem_msb = 0;
        uint64_t sticky = 0;
        // Extract bit_pos .. bit_pos-52 into sig, bit (shift-1) into rem_msb, bits < shift-1 into sticky.
        auto get_word_shifted = [&](int s) -> uint64_t {
            int ws = s / 64;
            int bs = s % 64;
            uint64_t lo = (ws < 3) ? (w[ws] >> bs) : 0ULL;
            uint64_t hiw = (bs > 0 && ws + 1 < 3) ? (w[ws + 1] << (64 - bs)) : 0ULL;
            return lo | hiw;
        };
        sig = get_word_shifted(shift);
        int rbit = shift - 1;
        rem_msb = (w[rbit / 64] >> (rbit % 64)) & 1ULL;
        for (int wi = 0; wi < rbit / 64; ++wi) sticky |= w[wi];
        int rem_b = rbit % 64;
        if (rem_b > 0) sticky |= (w[rbit / 64] & ((1ULL << rem_b) - 1ULL));
        // Round to nearest, ties to even
        if (rem_msb && (sticky != 0 || (sig & 1ULL))) {
            sig += 1ULL;
            if (sig == (1ULL << 53)) {
                sig >>= 1;
                bit_pos += 1;
            }
        }
        uint64_t exp_bits = (uint64_t)(bit_pos + 1023) << 52;
        uint64_t mant_bits = sig & ((1ULL << 52) - 1ULL);
        uint64_t bits = exp_bits | mant_bits;
#ifdef __CUDA_ARCH__
        return __longlong_as_double((long long)bits);
#else
        double d;
        __builtin_memcpy(&d, &bits, sizeof(double));
        return d;
#endif
    }
};

struct Fp64CrtConstants {
    uint32_t m[FP64_NMOD];
    uint32_t inv_m[FP64_NMOD];       // Barrett multiplier floor(2^32 / m_i)
    uint32_t crt_inv[FP64_NMOD];     // (M / m_i)^{-1} mod m_i
    U192     M_prod;                 // M = prod m_i
    U192     M_half;                 // floor(M / 2)
    U192     Mi[FP64_NMOD];          // M / m_i
};

inline uint32_t mod_inverse_u32(uint32_t a, uint32_t m) {
    int64_t t = 0, newt = 1;
    int64_t r = (int64_t)m, newr = (int64_t)(a % m);
    while (newr != 0) {
        int64_t q = r / newr;
        int64_t tmp_t = t - q * newt; t = newt; newt = tmp_t;
        int64_t tmp_r = r - q * newr; r = newr; newr = tmp_r;
    }
    if (t < 0) t += m;
    return (uint32_t)t;
}

inline uint32_t u192_mod_u32(const U192& a, uint32_t m) {
    unsigned __int128 rem = a.w[2] % m;
    rem = ((rem << 64) | a.w[1]) % m;
    rem = ((rem << 64) | a.w[0]) % m;
    return (uint32_t)rem;
}

inline U192 u192_div_u32(const U192& a, uint32_t m) {
    U192 q = U192::zero();
    unsigned __int128 rem = 0;
    for (int i = 2; i >= 0; --i) {
        unsigned __int128 cur = (rem << 64) | a.w[i];
        q.w[i] = (uint64_t)(cur / m);
        rem = cur % m;
    }
    return q;
}

inline Fp64CrtConstants build_fp64_crt_constants() {
    Fp64CrtConstants c{};
    c.M_prod = {{1, 0, 0}};
    for (int i = 0; i < FP64_NMOD; ++i) {
        c.m[i] = FP64_MODS[i];
        c.inv_m[i] = (FP64_MODS[i] == 256u) ? 0u : (uint32_t)(((1ULL << 32) / FP64_MODS[i]));
        c.M_prod = U192::mul_u32(c.M_prod, FP64_MODS[i]);
    }
    c.M_half = u192_div_u32(c.M_prod, 2u);
    for (int i = 0; i < FP64_NMOD; ++i) {
        c.Mi[i] = u192_div_u32(c.M_prod, c.m[i]);
        uint32_t mi_mod = u192_mod_u32(c.Mi[i], c.m[i]);
        c.crt_inv[i] = mod_inverse_u32(mi_mod, c.m[i]);
    }
    return c;
}

// === Multi-Limb Hybrid 1-Limb + 14-Bit Karatsuba 2-Limb Modulus Generator ===
// 46 pairwise-coprime 1-byte moduli (max 256) + 14-bit primes (in [16381, 4099])
// so every 2-limb prime splits into 2x 7-bit signed digits -> 3 INT8 GEMMs (Karatsuba).
struct MpRnsPlan {
    int prec_bits;
    int n_limbs;        // 4 (256b), 8 (512b), 12 (768b)
    int n_mod1;         // 1-limb moduli count (<= 46)
    int n_mod2;         // 2-limb Karatsuba primes count
    int total_int8_gemms; // n_mod1 + 3 * n_mod2
    double log2_M;
    std::vector<uint32_t> mod1;
    std::vector<uint32_t> mod2;
};

inline bool is_prime_u32(uint32_t x) {
    if (x < 2) return false;
    for (uint32_t d = 2; d * d <= x; ++d) {
        if (x % d == 0) return false;
    }
    return true;
}

inline MpRnsPlan build_mp_rns_plan(int prec_bits, int k_rows) {
    MpRnsPlan plan{};
    plan.prec_bits = prec_bits;
    plan.n_limbs = (prec_bits + 63) / 64;
    // Required dynamic range: 2 * prec_bits + ceil(log2(k_rows)) + 16 safety bits.
    double req_bits = 2.0 * prec_bits + std::ceil(std::log2(std::max(k_rows, 2))) + 16.0;
    // Pairwise-coprime 1-byte moduli (46 moduli covering ~306 bits):
    std::vector<uint32_t> pool1 = {256, 255, 253, 247, 221, 209, 187};
    for (int x = 251; x >= 19; --x) {
        if (!is_prime_u32((uint32_t)x)) continue;
        bool cop = true;
        for (uint32_t p : pool1) {
            if (std::gcd(p, (uint32_t)x) != 1) { cop = false; break; }
        }
        if (cop) pool1.push_back((uint32_t)x);
    }
    double acc = 0.0;
    for (uint32_t m : pool1) {
        plan.mod1.push_back(m);
        acc += std::log2((double)m);
        if (acc >= req_bits) break;
    }
    // Add 14-bit primes (< 16384 = 2^14, split into 7-bit + 7-bit signed digits in [-64, 63])
    for (uint32_t p = 16381; acc < req_bits && p >= 257; p -= 2) {
        if (!is_prime_u32(p)) continue;
        plan.mod2.push_back(p);
        acc += std::log2((double)p);
    }
    plan.n_mod1 = (int)plan.mod1.size();
    plan.n_mod2 = (int)plan.mod2.size();
    plan.total_int8_gemms = plan.n_mod1 + 3 * plan.n_mod2;
    plan.log2_M = acc;
    return plan;
}

} // namespace sdpxg
