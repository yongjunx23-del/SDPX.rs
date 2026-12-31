#pragma once
/*
 * Exact Pairwise-Coprime RNS Modulus Tables, 2-Level Super-Modulus Reducers,
 * Balanced 14-bit Karatsuba Digit Packing, Closed-Form COL32/COL4_4R2_8C Addressing,
 * and Arbitrary-Width Pure-Integer GPU CRT Precomputations.
 *
 * Covers ALL SDPX GPU precisions:
 *   53 (FP64), 128, 192, 256, 384, 512, 768, 1024, 1536, 2048 bits!
 *
 * Verified properties (Codex Module 1 & Module 6 audits):
 *  - FP64 Exact Ozaki-II: 18 pairwise-coprime 1-byte moduli (log2(M) = 140.17 bits).
 *  - Multi-Limb Small Pool: 46 strictly pairwise-coprime prime powers <= 256
 *    (log2(M1) = 324.16 bits -> covers Bits128 with ZERO 2-limb Karatsuba primes!).
 *  - Multi-Limb Large Pool: descending 14-bit primes in [16381, 4099] (>1,300 primes,
 *    >18,000 bits -> easily covers Bits192 through Bits2048+!).
 *  - Max safe INT32 IMMA inner dimension per panel: K_PANEL = 131,040 (< 131,071).
 */

#include "mp_float.cuh"
#include <cuda_runtime.h>
#include <stdint.h>
#include <vector>
#include <cmath>
#include <algorithm>
#include <numeric>
#include <cassert>

namespace sdpxg {

// Max safe multiple-of-32 inner dimension for signed int8 * int8 -> int32 IMMA:
// |a_ik * b_jk| <= 128^2 = 16384; floor((2^31 - 1) / 16384) = 131071 -> 131040.
static constexpr int IMMA_K_PANEL = 131040;

// === 18 Pairwise-Coprime 1-Byte Moduli for Exact IEEE-754 FP64 Ozaki-II ===
static constexpr int FP64_NMOD = 18;
static constexpr uint32_t FP64_MODS[FP64_NMOD] = {
    256, 255, 253, 251, 247, 241, 239, 233, 229,
    227, 223, 211, 199, 197, 193, 191, 181, 179
};

// === 46 Strictly Pairwise-Coprime Prime-Power 1-Byte Moduli (log2(M1) = 324.16 bits) ===
static constexpr int MP_SMALL_POOL_SIZE = 46;
static constexpr uint32_t MP_SMALL_MODS[MP_SMALL_POOL_SIZE] = {
    256, 251, 243, 241, 239, 233, 229, 227,
    223, 211, 199, 197, 193, 191, 181, 179,
    173, 169, 167, 163, 157, 151, 149, 139,
    137, 131, 127, 125, 121, 113, 109, 107,
    103, 101,  97,  89,  83,  79,  73,  71,
     67,  61,  59,  53,  49,  47
};

// === Closed-Form Exact Turing/Ampere IMMA Layout Address Permutations ===
// Eliminates cublasLtMatrixTransform completely!
SDPXG_HD size_t addr_col32(size_t i, size_t j, size_t rows_pad) {
    return (j >> 5) * (32ULL * rows_pad) + 32ULL * i + (j & 31ULL);
}

SDPXG_HD size_t addr_col4_4r2_8c(size_t i, size_t j, size_t rows_pad) {
    return (j >> 5) * (32ULL * rows_pad)
         + (i >> 3) * 256ULL
         + (i & 1ULL) * 128ULL
         + ((j >> 2) & 7ULL) * 16ULL
         + ((i >> 1) & 3ULL) * 4ULL
         + (j & 3ULL);
}

// === Balanced Signed INT8 & Radix-128 Karatsuba Digit Splitting ===
SDPXG_HD int8_t rns_small_to_i8(uint32_t v, uint32_t m) {
    return (int8_t)((int32_t)v - ((2u * v >= m) ? (int32_t)m : 0));
}

struct KaratsubaDigits {
    int8_t lo;
    int8_t hi;
    int8_t sum; // lo + hi in [-128, 126], fits in int8_t!
};

// Exact split for 14-bit prime p <= 16381 into lo, hi in [-64, 63] with lo + 128*hi == v (mod p)
SDPXG_HD KaratsubaDigits split_karatsuba_14(uint32_t v, uint32_t p) {
    int32_t t = (int32_t)v - ((v > 8127u) ? (int32_t)p : 0);
    uint32_t z = (uint32_t)(t + 8256);
    int32_t lo = (int32_t)(z & 127u) - 64;
    int32_t hi = (int32_t)(z >> 7) - 64;
    return {(int8_t)lo, (int8_t)hi, (int8_t)(lo + hi)};
}

// Exact signed modulo `v mod p` in [0, p-1] using IEEE-754 double reciprocal.
// Bit-exact for all |v| < 2^52 and 1 <= p <= 16384 (replaces slow 64-bit GPU %).
SDPXG_HD uint32_t mod_d_i64(int64_t v, uint32_t p, double inv_p) {
    double q = rint((double)v * inv_p);
    int64_t r = v - (int64_t)q * (int64_t)p;
    if (r < 0) r += (int64_t)p;
    if (r >= (int64_t)p) r -= (int64_t)p;
    return (uint32_t)r;
}

// Exact Karatsuba 3-product recombination mod p using double reciprocal (|v| < 2^46 < 2^52)
SDPXG_HD uint32_t combine_karatsuba_14(int32_t raw0, int32_t raw1, int32_t raw2, uint32_t p, double inv_p) {
    int64_t c0 = raw0, c1 = raw1, c2 = raw2;
    int64_t mid = c2 - c0 - c1;
    int64_t v = c0 + (mid << 7) + (c1 << 14);
    return mod_d_i64(v, p, inv_p);
}

// === Fast 32-bit Barrett Reduction (for m <= 16384) ===
struct Barrett32 {
    uint32_t m;
    uint32_t inv; // floor(2^32 / m)
    SDPXG_HD uint32_t reduce(uint32_t x) const {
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

// === 2-Level Super-Modulus 64-bit Reducer (Zero Device Multi-Word Division!) ===
// Given 0 <= r < G <= 2^63-1, 64-bit limb w, and mu = floor(2^128 / G) = u*2^64 + v:
// computes (r * 2^64 + w) mod G in 4 mul64hi instructions!
SDPXG_HD uint64_t supermod_step(uint64_t r, uint64_t w, uint64_t G, uint64_t u, uint64_t v) {
    uint64_t a = umul64_hi(w, v);
    uint64_t t = r * v + a;
    uint64_t th = umul64_hi(r, v) + (uint64_t)(t < a);
    uint64_t y = w * u + t;
    uint64_t yh = umul64_hi(w, u) + (uint64_t)(y < t);
    uint64_t q = r * u + th + yh;
    uint64_t z = w - q * G;
    return (z >= G) ? (z - G) : z;
}

// Child modulus reduction: r mod m using rho = floor(2^64 / m)
SDPXG_HD uint32_t supermod_child(uint64_t r, uint32_t m, uint64_t rho) {
    if (m == 256u) return (uint32_t)(r & 255ULL);
    uint64_t z = r - umul64_hi(r, rho) * (uint64_t)m;
    return (uint32_t)((z >= (uint64_t)m) ? (z - (uint64_t)m) : z);
}

// === 192-bit Unsigned Integer for Exact 18-Modulus FP64 GPU CRT ===
struct U192 {
    uint64_t w[3];
    SDPXG_HD static U192 zero() { return {{0, 0, 0}}; }
    SDPXG_HD bool ge(const U192& o) const {
        if (w[2] != o.w[2]) return w[2] > o.w[2];
        if (w[1] != o.w[1]) return w[1] > o.w[1];
        return w[0] >= o.w[0];
    }
    SDPXG_HD void add_inplace(const U192& o) {
        unsigned __int128 s0 = (unsigned __int128)w[0] + o.w[0];
        w[0] = (uint64_t)s0;
        unsigned __int128 s1 = (unsigned __int128)w[1] + o.w[1] + (uint64_t)(s0 >> 64);
        w[1] = (uint64_t)s1;
        w[2] = w[2] + o.w[2] + (uint64_t)(s1 >> 64);
    }
    SDPXG_HD void sub_inplace(const U192& o) {
        uint64_t b0 = (w[0] < o.w[0]) ? 1ULL : 0ULL;
        w[0] -= o.w[0];
        uint64_t t1 = w[1] - b0;
        uint64_t b1 = (w[1] < b0 || t1 < o.w[1]) ? 1ULL : 0ULL;
        w[1] = t1 - o.w[1];
        w[2] = w[2] - b1 - o.w[2];
    }
    SDPXG_HD static U192 mul_u32(const U192& a, uint32_t k) {
        unsigned __int128 p0 = (unsigned __int128)a.w[0] * k;
        unsigned __int128 p1 = (unsigned __int128)a.w[1] * k + (uint64_t)(p0 >> 64);
        uint64_t p2 = a.w[2] * (uint64_t)k + (uint64_t)(p1 >> 64);
        return {{(uint64_t)p0, (uint64_t)p1, p2}};
    }
    SDPXG_HD double to_double() const {
        if (w[2] == 0 && w[1] == 0 && w[0] == 0) return 0.0;
        int hi = (w[2] != 0) ? 2 : ((w[1] != 0) ? 1 : 0);
        int bit_pos = hi * 64 + (63 - clz64_nonzero(w[hi]));
        if (bit_pos <= 52) return (double)w[0];
        int shift = bit_pos - 52;
        int ws = shift >> 6, bs = shift & 63;
        uint64_t lo = (ws < 3) ? (w[ws] >> bs) : 0ULL;
        uint64_t hiw = (bs > 0 && ws + 1 < 3) ? (w[ws + 1] << (64 - bs)) : 0ULL;
        uint64_t sig = lo | hiw;
        int rbit = shift - 1;
        uint64_t rem_msb = (w[rbit >> 6] >> (rbit & 63)) & 1ULL;
        uint64_t sticky = 0;
        for (int wi = 0; wi < (rbit >> 6); ++wi) sticky |= w[wi];
        int rem_b = rbit & 63;
        if (rem_b > 0) sticky |= (w[rbit >> 6] & ((1ULL << rem_b) - 1ULL));
        if (rem_msb && (sticky != 0 || (sig & 1ULL))) {
            sig += 1ULL;
            if (sig == (1ULL << 53)) { sig >>= 1; bit_pos += 1; }
        }
        uint64_t bits = ((uint64_t)(bit_pos + 1023) << 52) | (sig & ((1ULL << 52) - 1ULL));
#ifdef __CUDA_ARCH__
        return __longlong_as_double((long long)bits);
#else
        double d; std::memcpy(&d, &bits, sizeof(double)); return d;
#endif
    }
};

struct Fp64CrtConstants {
    uint32_t m[FP64_NMOD];
    uint32_t inv_m[FP64_NMOD];
    uint32_t crt_inv[FP64_NMOD];
    U192     M_prod;
    U192     M_half;
    U192     Mi[FP64_NMOD];
};

inline uint32_t mod_inverse_u32(uint32_t a, uint32_t m) {
    int64_t t = 0, newt = 1;
    int64_t r = (int64_t)m, newr = (int64_t)(a % m);
    while (newr != 0) {
        int64_t q = r / newr;
        int64_t tmp_t = t - q * newt; t = newt; newt = tmp_t;
        int64_t tmp_r = r - q * newr; r = newr; newr = tmp_r;
    }
    assert(r == 1 && "mod_inverse_u32: modulus not coprime!");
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
        c.inv_m[i] = (FP64_MODS[i] == 256u) ? 0u : (uint32_t)((1ULL << 32) / FP64_MODS[i]);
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

// ============================================================================
// Arbitrary-Width Multi-Precision RNS & Pure-Integer CRT Plan (128..2048 bits)
// ============================================================================

inline bool is_prime_u32(uint32_t x) {
    if (x < 2) return false;
    for (uint32_t d = 2; d <= x / d; ++d) {
        if (x % d == 0) return false;
    }
    return true;
}

// Exact division of 2^128 by 64-bit G (1 <= G <= 2^63-1), returning (u, v) = floor(2^128 / G) = u*2^64 + v
inline void div_pow128_by_u64(uint64_t G, uint64_t& u_out, uint64_t& v_out) {
    // Long division of (1, 0, 0) in base 2^64 by G:
    // Step 1: (1 * 2^64 + 0) / G
    unsigned __int128 num1 = ((unsigned __int128)1ULL) << 64;
    uint64_t q1 = (uint64_t)(num1 / G);
    uint64_t r1 = (uint64_t)(num1 % G);
    // Step 2: (r1 * 2^64 + 0) / G
    unsigned __int128 num2 = ((unsigned __int128)r1) << 64;
    uint64_t q0 = (uint64_t)(num2 / G);
    u_out = q1;
    v_out = q0;
}

struct SuperModGroup {
    uint64_t G;          // product of child moduli <= 2^63 - 1
    uint64_t mu_u;       // high 64 bits of floor(2^128 / G)
    uint64_t mu_v;       // low  64 bits of floor(2^128 / G)
    uint32_t first_mod;  // index in all_mods
    uint32_t count;      // number of child moduli in this group
};

struct MpRnsPlan {
    int prec_bits;
    int n_limbs;          // L = prec_bits / 64
    int n_mod1;           // count of 1-byte moduli (<= 46)
    int n_mod2;           // count of 14-bit Karatsuba primes
    int total_mods;       // n_mod1 + n_mod2
    int total_int8_gemms; // n_mod1 + 3 * n_mod2
    int crt_words;        // number of 64-bit limbs for M_prod (with +1 headroom bit)
    double log2_M;

    std::vector<uint32_t> mod1;
    std::vector<uint32_t> mod2;
    std::vector<uint32_t> all_mods;     // [mod1..., mod2...]
    std::vector<double>   inv_mods;     // 1.0 / (double)all_mods[j] for exact mod_d_i64 & CRT quotient
    std::vector<uint64_t> child_rho;    // floor(2^64 / m_j)
    std::vector<uint32_t> crt_inv;      // (M / m_j)^{-1} mod m_j
    std::vector<uint64_t> M_prod;       // [crt_words] little-endian
    std::vector<uint64_t> M_half;       // [crt_words] floor(M_prod / 2)
    std::vector<uint64_t> Mi_table;     // [total_mods * crt_words] flattened M / m_j
    std::vector<SuperModGroup> groups;
};

// Host arbitrary-width unsigned helpers for CRT precomputation
inline void big_mul_u32(std::vector<uint64_t>& a, uint32_t m) {
    unsigned __int128 carry = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        unsigned __int128 p = (unsigned __int128)a[i] * m + carry;
        a[i] = (uint64_t)p;
        carry = p >> 64;
    }
    if (carry > 0) a.push_back((uint64_t)carry);
}

inline uint32_t big_mod_u32(const std::vector<uint64_t>& a, uint32_t m) {
    unsigned __int128 rem = 0;
    for (int i = (int)a.size() - 1; i >= 0; --i) {
        rem = ((rem << 64) | a[i]) % m;
    }
    return (uint32_t)rem;
}

inline std::vector<uint64_t> big_div_u32(const std::vector<uint64_t>& a, uint32_t m, int out_words) {
    std::vector<uint64_t> q(out_words, 0);
    unsigned __int128 rem = 0;
    for (int i = (int)a.size() - 1; i >= 0; --i) {
        unsigned __int128 cur = (rem << 64) | a[i];
        uint64_t qi = (uint64_t)(cur / m);
        rem = cur % m;
        if (i < out_words) q[i] = qi;
    }
    return q;
}

inline int big_bitlength(const std::vector<uint64_t>& a) {
    for (int i = (int)a.size() - 1; i >= 0; --i) {
        if (a[i] != 0) return i * 64 + (64 - clz64_nonzero(a[i]));
    }
    return 0;
}

// Build verified pairwise-coprime RNS + CRT + Super-Modulus plan for ANY precision (128..2048+ bits)
// and inner dimension k_rows, with extra headroom bits (e.g., 16 for aligned fixed-point or 128 for shift<=63).
inline MpRnsPlan build_mp_rns_plan(int prec_bits, int k_rows, int extra_bits = 24) {
    MpRnsPlan plan{};
    plan.prec_bits = prec_bits;
    plan.n_limbs = (prec_bits + 63) / 64;
    int req_bits = 2 * prec_bits + (int)std::ceil(std::log2((double)std::max(k_rows, 2))) + extra_bits + 1;

    std::vector<uint64_t> M(1, 1ULL);
    double acc_log = 0.0;

    // 1. Add strictly pairwise-coprime 1-byte prime powers (up to 46 moduli, 324.16 bits)
    for (int i = 0; i < MP_SMALL_POOL_SIZE; ++i) {
        uint32_t m = MP_SMALL_MODS[i];
        plan.mod1.push_back(m);
        plan.all_mods.push_back(m);
        big_mul_u32(M, m);
        acc_log += std::log2((double)m);
        if (big_bitlength(M) > req_bits) break;
    }

    // 2. Append descending 14-bit primes (< 16384, >= 4099) until exact bitlength(M) > req_bits
    for (uint32_t p = 16381; big_bitlength(M) <= req_bits && p >= 257; p -= 2) {
        if (!is_prime_u32(p)) continue;
        // Skip if not coprime to any small prime power (primes > 256 are automatically coprime to all <= 256!)
        plan.mod2.push_back(p);
        plan.all_mods.push_back(p);
        big_mul_u32(M, p);
        acc_log += std::log2((double)p);
    }

    // Mandatory pairwise-coprimality startup assertion!
    for (size_t i = 0; i < plan.all_mods.size(); ++i) {
        for (size_t j = i + 1; j < plan.all_mods.size(); ++j) {
            assert(std::gcd(plan.all_mods[i], plan.all_mods[j]) == 1u);
        }
    }

    plan.n_mod1 = (int)plan.mod1.size();
    plan.n_mod2 = (int)plan.mod2.size();
    plan.total_mods = (int)plan.all_mods.size();
    plan.total_int8_gemms = plan.n_mod1 + 3 * plan.n_mod2;
    plan.log2_M = acc_log;

    // Extra +1 bit headroom guarantees X + t*M_j < 2*M fits in crt_words without carry overflow!
    int blen = big_bitlength(M);
    plan.crt_words = (blen + 1 + 63) / 64;
    M.resize(plan.crt_words, 0ULL);
    plan.M_prod = M;
    plan.M_half = big_div_u32(M, 2u, plan.crt_words);

    plan.inv_mods.resize(plan.total_mods);
    plan.child_rho.resize(plan.total_mods);
    plan.crt_inv.resize(plan.total_mods);
    plan.Mi_table.resize((size_t)plan.total_mods * plan.crt_words, 0ULL);

    for (int j = 0; j < plan.total_mods; ++j) {
        uint32_t m = plan.all_mods[j];
        plan.inv_mods[j] = 1.0 / (double)m;
        plan.child_rho[j] = (m == 256u) ? 0ULL : (uint64_t)(((unsigned __int128)1ULL << 64) / m);
        std::vector<uint64_t> Mj = big_div_u32(plan.M_prod, m, plan.crt_words);
        uint32_t mj_mod = big_mod_u32(Mj, m);
        plan.crt_inv[j] = mod_inverse_u32(mj_mod, m);
        assert(((uint64_t)mj_mod * plan.crt_inv[j]) % m == 1ULL);
        for (int w = 0; w < plan.crt_words; ++w) {
            plan.Mi_table[(size_t)j * plan.crt_words + w] = Mj[w];
        }
    }

    // 3. Build 2-level super-modulus groups (G_q <= 2^63 - 1)
    uint32_t idx = 0;
    while (idx < (uint32_t)plan.total_mods) {
        uint64_t G = 1;
        uint32_t start = idx;
        while (idx < (uint32_t)plan.total_mods) {
            uint64_t m = plan.all_mods[idx];
            if (G > ((uint64_t)INT64_MAX) / m) break;
            G *= m;
            ++idx;
        }
        uint64_t mu_u = 0, mu_v = 0;
        div_pow128_by_u64(G, mu_u, mu_v);
        plan.groups.push_back({G, mu_u, mu_v, start, idx - start});
    }
    return plan;
}

} // namespace sdpxg
