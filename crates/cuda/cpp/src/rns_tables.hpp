#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace sdpx_cuda {

// Unified optimal nested modulus table:
//   - First 51 entries: all maximal prime powers in [29, 256], sorted descending (349.97 bits).
//   - Remaining entries: primes descending from 16381 down to 257 (4.64-4.67 bits/GEMM via Karatsuba).

constexpr int MAX_MOD1 = 51;
constexpr int F64_MOD1 = 18; // Top 18 1-limb prime powers = 139.01 bits

static constexpr uint16_t kMod1Table[MAX_MOD1] = {
    256, 251, 243, 241, 239, 233, 229, 227, 223, 211,
    199, 197, 193, 191, 181, 179, 173, 169, 167, 163,
    157, 151, 149, 139, 137, 131, 127, 125, 121, 113,
    109, 107, 103, 101,  97,  89,  83,  79,  73,  71,
     67,  61,  59,  53,  49,  47,  43,  41,  37,  31,
     29
};

inline const std::vector<uint16_t>& mod2_table() {
    static const std::vector<uint16_t> primes = []() {
        constexpr int MAXP = 16381;
        std::vector<uint8_t> is_prime(MAXP + 1, 1);
        is_prime[0] = is_prime[1] = 0;
        for (int i = 2; i * i <= MAXP; ++i) {
            if (is_prime[i]) {
                for (int j = i * i; j <= MAXP; j += i) is_prime[j] = 0;
            }
        }
        std::vector<uint16_t> out;
        for (int p = MAXP; p >= 257; --p) {
            if (is_prime[p]) out.push_back(static_cast<uint16_t>(p));
        }
        return out;
    }();
    return primes;
}

inline uint64_t mod_inverse_u64(uint64_t a, uint64_t m) {
    __int128 t = 0, newt = 1;
    __int128 r = static_cast<__int128>(m), newr = static_cast<__int128>(a % m);
    while (newr != 0) {
        __int128 q = r / newr;
        __int128 tmp_t = t - q * newt; t = newt; newt = tmp_t;
        __int128 tmp_r = r - q * newr; r = newr; newr = tmp_r;
    }
    if (t < 0) t += static_cast<__int128>(m);
    return static_cast<uint64_t>(t);
}

inline uint64_t compute_quot_mul(uint32_t m) {
    __uint128_t one = static_cast<__uint128_t>(1) << 64;
    return static_cast<uint64_t>((one + m / 2) / m);
}

inline uint64_t compute_barrett64(uint32_t m) {
    __uint128_t one = static_cast<__uint128_t>(1) << 64;
    return static_cast<uint64_t>(one / m);
}

struct RnsPlanHost {
    int n1 = 0;
    int n2 = 0;
    int n_mod = 0;
    int n_planes = 0;
    int crt_limbs32 = 0;
    int crt_limbs64 = 0;
    double total_bits = 0.0;

    std::vector<uint32_t> mods;         // [n_mod]
    std::vector<uint32_t> inv_mod;      // [n_mod]
    std::vector<uint64_t> quot_mul;     // [n_mod]
    std::vector<uint64_t> barrett64;    // [n_mod]
    std::vector<uint32_t> m_limbs32;    // [crt_limbs32]
    std::vector<uint64_t> m_limbs64;    // [crt_limbs64]
    std::vector<uint64_t> cq_limbs64;   // [n_mod * crt_limbs64] (for f64 18-mod)
    std::vector<uint32_t> pow32_mod;    // [64 * n_mod]

    // 2-Level Hierarchical Super-Modulus CRT (groups small moduli into P_g < 2^57):
    // Cuts outer multi-limb CRT loop count by 4x-7x AND uses 64-bit limbs (another 2x)!
    int n_groups = 0;
    std::vector<int32_t>  grp_start;      // [n_groups + 1] prefix offsets into mods[0..n_mod-1]
    std::vector<uint64_t> grp_P;          // [n_groups]: P_g = prod_{q in g} m_q < 2^57
    std::vector<uint64_t> grp_P_inv;      // [n_groups]: (M / P_g)^-1 mod P_g
    std::vector<uint64_t> grp_qmul;       // [n_groups]: floor(2^127 / (P_g << grp_shift[g]))
    std::vector<int32_t>  grp_shift;      // [n_groups]: clz64(P_g) so P_g << shift in [2^63, 2^64)
    std::vector<uint32_t> sub_inv;        // [n_mod]: (P_g / m_q)^-1 mod m_q
    std::vector<uint64_t> sub_cq;         // [n_mod]: P_g / m_q (< 2^57)
    std::vector<uint64_t> super_cq64;     // [n_groups * crt_limbs64]: (M / P_g) in little-endian u64!
};

inline RnsPlanHost build_rns_plan(int n1, int n2) {
    RnsPlanHost plan;
    plan.n1 = n1;
    plan.n2 = n2;
    plan.n_mod = n1 + n2;
    plan.n_planes = n1 + 3 * n2;
    plan.mods.reserve(plan.n_mod);
    plan.total_bits = 0.0;

    for (int i = 0; i < n1; ++i) {
        plan.mods.push_back(kMod1Table[i]);
        plan.total_bits += std::log2(static_cast<double>(kMod1Table[i]));
    }
    const auto& p2 = mod2_table();
    for (int i = 0; i < n2; ++i) {
        plan.mods.push_back(p2[i]);
        plan.total_bits += std::log2(static_cast<double>(p2[i]));
    }

    // Build super-modulus groups greedily: keep P_g < 2^56 so sum_{q in g} u_q * (P_g / m_q) < 8 * 2^56 = 2^59 < 2^64!
    constexpr uint64_t MAX_PG = (1ULL << 56);
    plan.grp_start.push_back(0);
    {
        int q = 0;
        while (q < plan.n_mod) {
            uint64_t Pg = 1;
            int count = 0;
            while (q < plan.n_mod && count < 8) {
                uint64_t m = plan.mods[q];
                if (Pg > MAX_PG / m) break;
                Pg *= m;
                ++q;
                ++count;
            }
            plan.grp_P.push_back(Pg);
            plan.grp_start.push_back(q);
        }
        plan.n_groups = static_cast<int>(plan.grp_P.size());
    }

    // Compute M = prod(grp_P) in little-endian uint64_t limbs
    std::vector<uint64_t> M(1, 1);
    for (uint64_t Pg : plan.grp_P) {
        __uint128_t carry = 0;
        for (size_t i = 0; i < M.size(); ++i) {
            __uint128_t v = static_cast<__uint128_t>(M[i]) * Pg + carry;
            M[i] = static_cast<uint64_t>(v);
            carry = v >> 64;
        }
        if (carry) M.push_back(static_cast<uint64_t>(carry));
    }

    // Add 1 full 64-bit headroom limb so sum_g U_g * (M / P_g) < n_groups * M never overflows!
    int L64 = static_cast<int>(M.size()) + 1;
    plan.crt_limbs64 = L64;
    plan.crt_limbs32 = L64 * 2;
    plan.m_limbs64.assign(L64, 0);
    for (size_t i = 0; i < M.size(); ++i) plan.m_limbs64[i] = M[i];

    plan.m_limbs32.resize(plan.crt_limbs32);
    for (int i = 0; i < L64; ++i) {
        plan.m_limbs32[2 * i]     = static_cast<uint32_t>(plan.m_limbs64[i]);
        plan.m_limbs32[2 * i + 1] = static_cast<uint32_t>(plan.m_limbs64[i] >> 32);
    }

    // Per-modulus tables (used by f64 18-mod and encoding)
    plan.inv_mod.resize(plan.n_mod);
    plan.quot_mul.resize(plan.n_mod);
    plan.barrett64.resize(plan.n_mod);
    plan.cq_limbs64.assign(static_cast<size_t>(plan.n_mod) * L64, 0);
    for (int q = 0; q < plan.n_mod; ++q) {
        uint32_t m = plan.mods[q];
        plan.quot_mul[q] = compute_quot_mul(m);
        plan.barrett64[q] = compute_barrett64(m);
        __uint128_t rem = 0;
        uint64_t* cq = &plan.cq_limbs64[static_cast<size_t>(q) * L64];
        for (int i = static_cast<int>(M.size()) - 1; i >= 0; --i) {
            __uint128_t cur = (rem << 64) | M[i];
            cq[i] = static_cast<uint64_t>(cur / m);
            rem = cur % m;
        }
        __uint128_t cq_mod = 0;
        for (int i = static_cast<int>(M.size()) - 1; i >= 0; --i) {
            cq_mod = ((cq_mod << 64) | cq[i]) % m;
        }
        plan.inv_mod[q] = static_cast<uint32_t>(mod_inverse_u64(static_cast<uint64_t>(cq_mod), m));
    }

    // 2-Level super-modulus CRT tables
    plan.grp_P_inv.resize(plan.n_groups);
    plan.grp_qmul.resize(plan.n_groups);
    plan.grp_shift.resize(plan.n_groups);
    plan.sub_inv.resize(plan.n_mod);
    plan.sub_cq.resize(plan.n_mod);
    plan.super_cq64.assign(static_cast<size_t>(plan.n_groups) * L64, 0);

    for (int g = 0; g < plan.n_groups; ++g) {
        uint64_t Pg = plan.grp_P[g];
        int sh = __builtin_clzll(Pg); // Pg << sh in [2^63, 2^64)
        plan.grp_shift[g] = sh;
        uint64_t P_norm = Pg << sh;
        __uint128_t two127 = static_cast<__uint128_t>(1) << 127;
        plan.grp_qmul[g] = static_cast<uint64_t>(two127 / P_norm);

        // Inner-group CRT weights: sub_cq[q] = Pg / m_q, sub_inv[q] = (Pg / m_q)^-1 mod m_q
        for (int q = plan.grp_start[g]; q < plan.grp_start[g + 1]; ++q) {
            uint64_t m = plan.mods[q];
            uint64_t scq = Pg / m;
            plan.sub_cq[q] = scq;
            plan.sub_inv[q] = static_cast<uint32_t>(mod_inverse_u64(scq % m, m));
        }

        // Outer-group CRT weights: super_cq64[g] = M / Pg, grp_P_inv[g] = (M / Pg)^-1 mod Pg
        __uint128_t rem = 0;
        uint64_t* scq = &plan.super_cq64[static_cast<size_t>(g) * L64];
        for (int i = static_cast<int>(M.size()) - 1; i >= 0; --i) {
            __uint128_t cur = (rem << 64) | M[i];
            scq[i] = static_cast<uint64_t>(cur / Pg);
            rem = cur % Pg;
        }
        __uint128_t scq_mod = 0;
        for (int i = static_cast<int>(M.size()) - 1; i >= 0; --i) {
            scq_mod = ((scq_mod << 64) | scq[i]) % Pg;
        }
        plan.grp_P_inv[g] = mod_inverse_u64(static_cast<uint64_t>(scq_mod), Pg);
    }

    // Precompute 2^(32*w) mod m_q for w = 0..63
    constexpr int MAX_W32 = 64;
    plan.pow32_mod.resize(static_cast<size_t>(MAX_W32) * plan.n_mod);
    for (int q = 0; q < plan.n_mod; ++q) {
        uint32_t m = plan.mods[q];
        uint64_t cur = 1 % m;
        uint64_t step = (1ULL << 32) % m;
        for (int w = 0; w < MAX_W32; ++w) {
            plan.pow32_mod[static_cast<size_t>(w) * plan.n_mod + q] = static_cast<uint32_t>(cur);
            cur = (cur * step) % m;
        }
    }

    return plan;
}

inline void select_moduli_for_bits(double needed_bits, int& out_n1, int& out_n2) {
    double bits = 0.0;
    out_n1 = 0;
    out_n2 = 0;
    for (int i = 0; i < MAX_MOD1 && bits < needed_bits; ++i) {
        bits += std::log2(static_cast<double>(kMod1Table[i]));
        ++out_n1;
    }
    if (bits < needed_bits) {
        const auto& p2 = mod2_table();
        for (size_t i = 0; i < p2.size() && bits < needed_bits; ++i) {
            bits += std::log2(static_cast<double>(p2[i]));
            ++out_n2;
        }
    }
}

} // namespace sdpx_cuda
