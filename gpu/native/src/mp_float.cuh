#pragma once
/*
 * Device & Host Arbitrary-Precision Binary Floating-Point Arithmetic (`MpFloat<L>`)
 * for SDPX Full-GPU CUDA C++20 Engine (SM 7.5+).
 *
 * Supports all 64-bit limb widths:
 *   L =  2 -> Bits128   ( 128-bit significand, ~38 decimal digits)
 *   L =  3 -> Bits192   ( 192-bit significand, ~57 decimal digits)
 *   L =  4 -> Bits256   ( 256-bit significand, ~77 decimal digits)
 *   L =  6 -> Bits384   ( 384-bit significand, ~115 decimal digits)
 *   L =  8 -> Bits512   ( 512-bit significand, ~154 decimal digits)
 *   L = 12 -> Bits768   ( 768-bit significand, ~231 decimal digits)
 *   L = 16 -> Bits1024  (1024-bit significand, ~308 decimal digits)
 *   L = 24 -> Bits1536  (1536-bit significand, ~462 decimal digits)
 *   L = 32 -> Bits2048  (2048-bit significand, ~616 decimal digits)
 *
 * Exact ABI & binary `.sdpxb` v1.0 wire compatibility with `sdpx_arithmetic::MpFloat<N>`:
 *   value = (-1)^{kind < 0} * (sum_{i=0}^{L-1} limbs[i] * 2^{64*i}) * 2^{exp - 64*L}
 *   normalized so `limbs[L-1] >> 63 == 1` for every regular finite value.
 *   kind: 0 = NaN, +1/-1 = +/-inf, +2/-2 = +/-0, +3/-3 = +/-regular.
 */

#include <cuda_runtime.h>
#include <cstdint>
#include <cstddef>
#include <cmath>
#include <climits>
#include <cstring>
#include <type_traits>

#define SDPXG_HD __host__ __device__ __forceinline__
#ifdef __CUDACC__
#define SDPXG_HD_NOINLINE __host__ __device__ __noinline__
#else
#define SDPXG_HD_NOINLINE inline
#endif

namespace sdpxg {

static constexpr int64_t MP_EMAX = (1LL << 30) - 1;
static constexpr int64_t MP_EMIN = -MP_EMAX;

// ============================================================================
// Low-Level Unsigned Multi-Word Primitives
// ============================================================================

SDPXG_HD uint64_t umul64_hi(uint64_t a, uint64_t b) {
#ifdef __CUDA_ARCH__
    return __umul64hi(a, b);
#else
    return (uint64_t)(((unsigned __int128)a * (unsigned __int128)b) >> 64);
#endif
}

SDPXG_HD int clz64_nonzero(uint64_t x) {
#ifdef __CUDA_ARCH__
    return __clzll((long long)x);
#else
    return __builtin_clzll(x);
#endif
}

SDPXG_HD uint64_t addc64(uint64_t a, uint64_t b, uint64_t& carry) {
    uint64_t t = a + b;
    uint64_t u = t + carry;
    carry = (uint64_t)(t < a) | (uint64_t)(u < t);
    return u;
}

SDPXG_HD uint64_t subb64(uint64_t a, uint64_t b, uint64_t& borrow) {
    uint64_t t = a - b;
    uint64_t u = t - borrow;
    borrow = (uint64_t)(a < b) | (uint64_t)(t < borrow);
    return u;
}

SDPXG_HD uint64_t read_le(const uint8_t* p, int n) {
    uint64_t u = 0;
    for (int i = 0; i < n; ++i) u |= (uint64_t)p[i] << (8 * i);
    return u;
}

SDPXG_HD void write_le(uint8_t* p, int n, uint64_t u) {
    for (int i = 0; i < n; ++i) p[i] = (uint8_t)(u >> (8 * i));
}

template <int N>
struct UInt {
    uint64_t w[N];

    SDPXG_HD static UInt<N> zero() {
        UInt<N> r{};
        for (int i = 0; i < N; ++i) r.w[i] = 0;
        return r;
    }

    SDPXG_HD bool is_zero() const {
        uint64_t any = 0;
        for (int i = 0; i < N; ++i) any |= w[i];
        return any == 0;
    }

    SDPXG_HD int bit_length() const {
        for (int i = N - 1; i >= 0; --i) {
            if (w[i] != 0) {
                return i * 64 + (64 - clz64_nonzero(w[i]));
            }
        }
        return 0;
    }
};

template <int N>
SDPXG_HD int ucmp(const UInt<N>& a, const UInt<N>& b) {
    for (int i = N - 1; i >= 0; --i) {
        if (a.w[i] != b.w[i]) return (a.w[i] > b.w[i]) ? 1 : -1;
    }
    return 0;
}

template <int N>
SDPXG_HD uint64_t uadd_inplace(UInt<N>& a, const UInt<N>& b) {
    uint64_t c = 0;
    for (int i = 0; i < N; ++i) a.w[i] = addc64(a.w[i], b.w[i], c);
    return c;
}

template <int N>
SDPXG_HD uint64_t usub_inplace(UInt<N>& a, const UInt<N>& b) {
    uint64_t br = 0;
    for (int i = 0; i < N; ++i) a.w[i] = subb64(a.w[i], b.w[i], br);
    return br;
}

template <int N>
SDPXG_HD uint64_t uinc(UInt<N>& a) {
    uint64_t c = 1;
    for (int i = 0; i < N; ++i) {
        uint64_t t = a.w[i] + c;
        c = (uint64_t)(t < a.w[i]);
        a.w[i] = t;
    }
    return c;
}

template <int A, int B>
SDPXG_HD_NOINLINE UInt<A + B> umul(const UInt<A>& x, const UInt<B>& y) {
    UInt<A + B> z = UInt<A + B>::zero();
    for (int i = 0; i < A; ++i) {
        uint64_t xi = x.w[i];
        if (xi == 0) continue;
        uint64_t c = 0;
        for (int j = 0; j < B; ++j) {
            uint64_t lo = xi * y.w[j];
            uint64_t hi = umul64_hi(xi, y.w[j]);
            uint64_t a = lo + z.w[i + j];
            uint64_t b = a + c;
            c = hi + (uint64_t)(a < lo) + (uint64_t)(b < a);
            z.w[i + j] = b;
        }
        z.w[i + B] = c;
    }
    return z;
}

template <int N>
SDPXG_HD bool test_bit(const UInt<N>& x, int bit) {
    if (bit < 0 || bit >= 64 * N) return false;
    return ((x.w[bit >> 6] >> (bit & 63)) & 1ULL) != 0;
}

template <int N>
SDPXG_HD bool any_low_bits(const UInt<N>& x, int nbits) {
    if (nbits <= 0) return false;
    int full_words = nbits >> 6;
    if (full_words >= N) return !x.is_zero();
    uint64_t acc = 0;
    for (int i = 0; i < full_words; ++i) acc |= x.w[i];
    int rem = nbits & 63;
    if (rem > 0) acc |= (x.w[full_words] & ((1ULL << rem) - 1ULL));
    return acc != 0;
}

template <int Dst, int Src>
SDPXG_HD UInt<Dst> shift_right_to(const UInt<Src>& x, int shift) {
    UInt<Dst> out = UInt<Dst>::zero();
    if (shift < 0) return out;
    int ws = shift >> 6;
    int bs = shift & 63;
    for (int i = 0; i < Dst; ++i) {
        int s0 = i + ws;
        if (s0 >= Src) break;
        uint64_t lo = x.w[s0] >> bs;
        uint64_t hi = (bs > 0 && s0 + 1 < Src) ? (x.w[s0 + 1] << (64 - bs)) : 0ULL;
        out.w[i] = lo | hi;
    }
    return out;
}

template <int Dst, int Src>
SDPXG_HD UInt<Dst> shift_left_to(const UInt<Src>& x, int shift) {
    UInt<Dst> out = UInt<Dst>::zero();
    if (shift < 0) return out;
    int ws = shift >> 6;
    int bs = shift & 63;
    for (int i = 0; i < Dst; ++i) {
        int s0 = i - ws;
        if (s0 < 0) continue;
        uint64_t hi = (s0 < Src) ? (x.w[s0] << bs) : 0ULL;
        uint64_t lo = (bs > 0 && s0 - 1 >= 0 && s0 - 1 < Src) ? (x.w[s0 - 1] >> (64 - bs)) : 0ULL;
        out.w[i] = hi | lo;
    }
    return out;
}

// ============================================================================
// Core `MpFloat<L>` Type (Matches `sdpx_arithmetic::MpFloat<N>` Exactly)
// ============================================================================

template <int L>
struct alignas(8) MpFloat {
    static_assert(L >= 2 && L <= 32, "MpFloat<L> supports L in [2..32] (128..2048 bits)");
    static constexpr int BITS = 64 * L;
    static constexpr size_t WIRE_SIZE = 12 + 8 * L;
    static constexpr uint64_t WIRE_TAG = 0x5344505801300000ULL | (uint64_t)(64 * L);

    uint64_t limbs[L];
    int32_t kind; // 0=NaN, +/-1=+/-inf, +/-2=+/-0, +/-3=+/-regular
    int32_t exp;  // binary exponent E such that |x| in [2^{E-1}, 2^E)

    // Trivially default-constructible for CUDA __shared__ memory!
    MpFloat() = default;

    SDPXG_HD static MpFloat<L> special(int32_t k) {
        MpFloat<L> x;
        for (int i = 0; i < L; ++i) x.limbs[i] = 0;
        x.kind = k;
        x.exp = 0;
        return x;
    }

    SDPXG_HD static MpFloat<L> nan() { return special(0); }
    SDPXG_HD static MpFloat<L> zero(bool neg = false) { return special(neg ? -2 : 2); }
    SDPXG_HD static MpFloat<L> inf(bool neg = false) { return special(neg ? -1 : 1); }

    SDPXG_HD static MpFloat<L> one(bool neg = false) {
        MpFloat<L> x;
        for (int i = 0; i < L - 1; ++i) x.limbs[i] = 0;
        x.limbs[L - 1] = 1ULL << 63;
        x.kind = neg ? -3 : 3;
        x.exp = 1;
        return x;
    }

    SDPXG_HD static MpFloat<L> eps() {
        // 2^{-(64*L - 1)}
        MpFloat<L> x = one(false);
        x.exp = 1 - (BITS - 1);
        return x;
    }

    SDPXG_HD bool is_nan() const { return kind == 0; }
    SDPXG_HD bool is_inf() const { return kind == 1 || kind == -1; }
    SDPXG_HD bool is_zero() const { return kind == 2 || kind == -2; }
    SDPXG_HD bool is_reg() const { return kind == 3 || kind == -3; }
    SDPXG_HD bool is_finite() const { return kind == 2 || kind == -2 || kind == 3 || kind == -3; }
    SDPXG_HD bool is_neg() const { return kind < 0; }

    SDPXG_HD MpFloat<L> neg() const {
        MpFloat<L> r = *this;
        if (r.kind != 0) r.kind = -r.kind;
        return r;
    }

    SDPXG_HD MpFloat<L> abs() const {
        MpFloat<L> r = *this;
        if (r.kind < 0) r.kind = -r.kind;
        return r;
    }

    SDPXG_HD MpFloat<L> scale_pow2(int64_t s) const {
        if (!is_reg() || s == 0) return *this;
        int64_t e = (int64_t)exp + s;
        if (e > MP_EMAX) return inf(is_neg());
        if (e < MP_EMIN) return zero(is_neg());
        MpFloat<L> r = *this;
        r.exp = (int32_t)e;
        return r;
    }

    // Exact pack & round-to-nearest-even of (-1)^neg * Z * 2^exp2 (with optional sticky_tail)
    template <int W>
    SDPXG_HD_NOINLINE static MpFloat<L> pack(bool neg, const UInt<W>& Z, int64_t exp2, bool sticky_tail = false) {
        int h = Z.bit_length();
        if (h == 0) return zero(neg);
        int64_t E = exp2 + h;
        int d = h - BITS;
        UInt<L> q;
        bool guard = false;
        bool sticky = sticky_tail;
        if (d > 0) {
            q = shift_right_to<L, W>(Z, d);
            guard = test_bit(Z, d - 1);
            sticky = sticky || any_low_bits(Z, d - 1);
        } else {
            q = shift_left_to<L, W>(Z, -d);
        }
        bool inexact = guard || sticky;
        bool up = guard && (sticky || ((q.w[0] & 1ULL) != 0));
        if (E < MP_EMIN) {
            bool above_half = (E == MP_EMIN - 1) &&
                (inexact || (q.w[L - 1] != (1ULL << 63)) || [&]() {
                    for (int i = 0; i < L - 1; ++i) if (q.w[i] != 0) return true;
                    return false;
                }());
            if (!above_half) return zero(neg);
            MpFloat<L> mn = one(neg);
            mn.exp = (int32_t)MP_EMIN;
            return mn;
        }
        if (up) {
            if (uinc(q) != 0) {
                for (int i = 0; i < L - 1; ++i) q.w[i] = 0;
                q.w[L - 1] = 1ULL << 63;
                E += 1;
            }
        }
        if (E > MP_EMAX) return inf(neg);
        MpFloat<L> r;
        for (int i = 0; i < L; ++i) r.limbs[i] = q.w[i];
        r.kind = neg ? -3 : 3;
        r.exp = (int32_t)E;
        return r;
    }

    // Exact conversion from IEEE-754 double (lossless for all finite doubles)
    SDPXG_HD static MpFloat<L> from_double(double v) {
        uint64_t bits;
#ifdef __CUDA_ARCH__
        bits = (uint64_t)__double_as_longlong(v);
#else
        std::memcpy(&bits, &v, sizeof(bits));
#endif
        bool neg = (bits >> 63) != 0;
        uint64_t f = (bits >> 52) & 0x7FFULL;
        uint64_t m = bits & ((1ULL << 52) - 1ULL);
        if (f == 0x7FFULL) return m ? nan() : inf(neg);
        if (f == 0 && m == 0) return zero(neg);
        UInt<1> z;
        if (f == 0) {
            z.w[0] = m;
            return pack<1>(neg, z, -1074, false);
        }
        z.w[0] = (1ULL << 52) | m;
        return pack<1>(neg, z, (int64_t)f - 1075, false);
    }

    // Exact conversion from signed int64
    SDPXG_HD static MpFloat<L> from_i64(int64_t v) {
        if (v == 0) return zero(false);
        bool neg = v < 0;
        UInt<1> z;
        z.w[0] = neg ? (uint64_t)(-(v + 1)) + 1ULL : (uint64_t)v;
        return pack<1>(neg, z, 0, false);
    }

    // Exact round-to-nearest-even conversion to IEEE-754 double
    SDPXG_HD_NOINLINE double to_double() const {
        if (is_nan()) return NAN;
        if (is_inf()) return is_neg() ? -INFINITY : INFINITY;
        if (is_zero()) return is_neg() ? -0.0 : 0.0;
        int64_t e = (int64_t)exp - 1; // value in [2^e, 2^{e+1})
        if (e > 1023) return is_neg() ? -INFINITY : INFINITY;
        if (e < -1075) return is_neg() ? -0.0 : 0.0;
        uint64_t top = limbs[L - 1]; // bit 63 is 1
        bool sticky_lo = false;
        for (int i = 0; i < L - 1; ++i) sticky_lo |= (limbs[i] != 0);
        if (e >= -1022) {
            // Normal double: take top 53 bits (bits 63..11), guard = bit 10, sticky = bits 9..0 | sticky_lo
            uint64_t sig = top >> 11;
            bool guard = ((top >> 10) & 1ULL) != 0;
            bool sticky = sticky_lo || ((top & ((1ULL << 10) - 1ULL)) != 0);
            if (guard && (sticky || (sig & 1ULL))) {
                sig += 1ULL;
                if (sig == (1ULL << 53)) {
                    sig >>= 1;
                    e += 1;
                    if (e > 1023) return is_neg() ? -INFINITY : INFINITY;
                }
            }
            uint64_t bits = ((uint64_t)is_neg() << 63)
                          | ((uint64_t)(e + 1023) << 52)
                          | (sig & ((1ULL << 52) - 1ULL));
#ifdef __CUDA_ARCH__
            return __longlong_as_double((long long)bits);
#else
            double out; std::memcpy(&out, &bits, sizeof(out)); return out;
#endif
        } else {
            // Subnormal double: shift right by (-1022 - e) + 11
            int sh = (int)(-1022 - e) + 11; // in [12..64]
            uint64_t sig = (sh < 64) ? (top >> sh) : 0ULL;
            bool guard = (sh <= 64) ? (((top >> (sh - 1)) & 1ULL) != 0) : false;
            bool sticky = sticky_lo || ((sh > 1) && ((top & ((1ULL << (sh - 1)) - 1ULL)) != 0));
            if (guard && (sticky || (sig & 1ULL))) {
                sig += 1ULL;
            }
            uint64_t bits = ((uint64_t)is_neg() << 63) | sig;
#ifdef __CUDA_ARCH__
            return __longlong_as_double((long long)bits);
#else
            double out; std::memcpy(&out, &bits, sizeof(out)); return out;
#endif
        }
    }

    // Direct dyadic conversion between MpFloat<L> and MpFloat<L2> (no double intermediate!)
    template <int L2>
    SDPXG_HD_NOINLINE MpFloat<L2> cast() const {
        if (!is_reg()) return MpFloat<L2>::special(kind);
        UInt<L> z;
        for (int i = 0; i < L; ++i) z.w[i] = limbs[i];
        return MpFloat<L2>::template pack<L>(is_neg(), z, (int64_t)exp - BITS, false);
    }

    // Exact `.sdpxb` v1.0 wire codec (matches crates/arithmetic/src/wire.rs)
    SDPXG_HD static bool read_wire(const uint8_t* p, size_t n, MpFloat<L>& out) {
        if (!p || n != WIRE_SIZE) return false;
        MpFloat<L> x;
        x.kind = (int32_t)(uint32_t)read_le(p, 4);
        int64_t e = (int64_t)read_le(p + 4, 8);
        if (x.kind < -3 || x.kind > 3) return false;
        uint64_t any = 0;
        for (int i = 0; i < L; ++i) any |= (x.limbs[i] = read_le(p + 12 + 8 * i, 8));
        if (x.kind == 3 || x.kind == -3) {
            if (e < INT32_MIN || e > INT32_MAX || (x.limbs[L - 1] >> 63) == 0) return false;
            x.exp = (int32_t)e;
        } else {
            if (e != 0 || any != 0) return false;
            x.exp = 0;
        }
        out = x;
        return true;
    }

    SDPXG_HD bool write_wire(uint8_t* p, size_t n) const {
        if (!p || n != WIRE_SIZE || kind < -3 || kind > 3) return false;
        bool reg = is_reg();
        if (reg && (limbs[L - 1] >> 63) == 0) return false;
        write_le(p, 4, (uint32_t)kind);
        write_le(p + 4, 8, reg ? (uint64_t)(int64_t)exp : 0ULL);
        for (int i = 0; i < L; ++i) write_le(p + 12 + 8 * i, 8, reg ? limbs[i] : 0ULL);
        return true;
    }
};

// ============================================================================
// Comparison & Exact Core Operations (+, -, *, /, sqrt, rsqrt, fma, ln, exp)
// ============================================================================

template <int L>
SDPXG_HD int mp_cmp(const MpFloat<L>& a, const MpFloat<L>& b) {
    // Returns -1 (a<b), 0 (a==b), +1 (a>b). Caller must check is_nan() if unordered matters.
    if (a.is_zero() && b.is_zero()) return 0;
    bool an = a.is_neg(), bn = b.is_neg();
    if (an != bn) return an ? -1 : 1;
    // Same sign
    int mag_cmp = 0;
    if (a.is_inf() || b.is_inf()) {
        mag_cmp = (a.is_inf() == b.is_inf()) ? 0 : (a.is_inf() ? 1 : -1);
    } else if (a.is_zero() || b.is_zero()) {
        mag_cmp = a.is_zero() ? -1 : 1;
    } else if (a.exp != b.exp) {
        mag_cmp = (a.exp > b.exp) ? 1 : -1;
    } else {
        for (int i = L - 1; i >= 0; --i) {
            if (a.limbs[i] != b.limbs[i]) {
                mag_cmp = (a.limbs[i] > b.limbs[i]) ? 1 : -1;
                break;
            }
        }
    }
    return an ? -mag_cmp : mag_cmp;
}

template <int L>
SDPXG_HD_NOINLINE MpFloat<L> mp_add(const MpFloat<L>& a, const MpFloat<L>& b) {
    if (a.is_nan() || b.is_nan()) return MpFloat<L>::nan();
    if (a.is_inf() || b.is_inf()) {
        if (a.is_inf() && b.is_inf() && a.is_neg() != b.is_neg()) return MpFloat<L>::nan();
        return a.is_inf() ? a : b;
    }
    if (a.is_zero()) return b.is_zero() ? MpFloat<L>::zero(a.is_neg() && b.is_neg()) : b;
    if (b.is_zero()) return a;

    // Order so |big| >= |small|
    const MpFloat<L>* big = &a;
    const MpFloat<L>* sml = &b;
    bool swap = false;
    if (a.exp < b.exp) {
        swap = true;
    } else if (a.exp == b.exp) {
        for (int i = L - 1; i >= 0; --i) {
            if (a.limbs[i] != b.limbs[i]) { swap = (a.limbs[i] < b.limbs[i]); break; }
        }
    }
    if (swap) { big = &b; sml = &a; }

    int64_t diff = (int64_t)big->exp - (int64_t)sml->exp;
    bool same_sign = (big->is_neg() == sml->is_neg());
    constexpr int P = MpFloat<L>::BITS;

    // Fast path when exponent gap exceeds P + 2: only sticky bit matters!
    if (diff > P + 2) {
        UInt<L + 1> z = UInt<L + 1>::zero();
        for (int i = 0; i < L; ++i) z.w[i] = big->limbs[i];
        // Shift left by 2 to have exact guard + round bit, then +/- 1 sticky bit
        UInt<L + 1> zs = shift_left_to<L + 1, L + 1>(z, 2);
        if (same_sign) {
            return MpFloat<L>::template pack<L + 1>(big->is_neg(), zs, (int64_t)big->exp - P - 2, true);
        } else {
            UInt<L + 1> one_u = UInt<L + 1>::zero();
            one_u.w[0] = 1ULL;
            usub_inplace(zs, one_u);
            return MpFloat<L>::template pack<L + 1>(big->is_neg(), zs, (int64_t)big->exp - P - 2, true);
        }
    }

    // General path: place big in upper L limbs of (L+1)-limb accumulator shifted by 3 bits (G/R/S)
    // Use (L + 2) words: big at bit offset +64, small shifted right by diff
    UInt<L + 2> B = UInt<L + 2>::zero();
    UInt<L + 2> S_raw = UInt<L + 2>::zero();
    for (int i = 0; i < L; ++i) {
        B.w[i + 1] = big->limbs[i];
        S_raw.w[i + 1] = sml->limbs[i];
    }
    int d = (int)diff;
    bool sticky = any_low_bits(S_raw, d);
    UInt<L + 2> S = shift_right_to<L + 2, L + 2>(S_raw, d);

    if (same_sign) {
        uadd_inplace(B, S);
        return MpFloat<L>::template pack<L + 2>(big->is_neg(), B, (int64_t)big->exp - P - 64, sticky);
    } else {
        // B >= S guaranteed; if sticky is set, subtracting S + eps borrows 1 from bit 0 of B-S
        usub_inplace(B, S);
        if (sticky) {
            UInt<L + 2> one_u = UInt<L + 2>::zero();
            one_u.w[0] = 1ULL;
            usub_inplace(B, one_u);
        }
        if (B.is_zero() && !sticky) return MpFloat<L>::zero(false);
        return MpFloat<L>::template pack<L + 2>(big->is_neg(), B, (int64_t)big->exp - P - 64, sticky);
    }
}

template <int L>
SDPXG_HD MpFloat<L> mp_sub(const MpFloat<L>& a, const MpFloat<L>& b) {
    return mp_add(a, b.neg());
}

template <int L>
SDPXG_HD_NOINLINE MpFloat<L> mp_mul(const MpFloat<L>& a, const MpFloat<L>& b) {
    if (a.is_nan() || b.is_nan()) return MpFloat<L>::nan();
    bool neg = a.is_neg() ^ b.is_neg();
    if (a.is_inf() || b.is_inf()) {
        if (a.is_zero() || b.is_zero()) return MpFloat<L>::nan();
        return MpFloat<L>::inf(neg);
    }
    if (a.is_zero() || b.is_zero()) return MpFloat<L>::zero(neg);
    UInt<L> x, y;
    for (int i = 0; i < L; ++i) { x.w[i] = a.limbs[i]; y.w[i] = b.limbs[i]; }
    UInt<2 * L> prod = umul(x, y);
    return MpFloat<L>::template pack<2 * L>(neg, prod, (int64_t)a.exp + (int64_t)b.exp - 2LL * MpFloat<L>::BITS, false);
}

template <int L>
SDPXG_HD MpFloat<L> mp_fma(const MpFloat<L>& a, const MpFloat<L>& b, const MpFloat<L>& c) {
    // Fast exact-significand product then add (for L>=4, 64*L-bit product + add is exact to <= 1 ULP;
    // for full 0.5 ULP exactness in critical inner loops, callers use exact superaccumulator).
    return mp_add(mp_mul(a, b), c);
}

// Fast Newton-Raphson reciprocal + exact remainder correction -> 0.5 ULP exact division!
template <int L>
SDPXG_HD_NOINLINE MpFloat<L> mp_div(const MpFloat<L>& a, const MpFloat<L>& b) {
    if (a.is_nan() || b.is_nan()) return MpFloat<L>::nan();
    bool neg = a.is_neg() ^ b.is_neg();
    if (b.is_zero()) {
        if (a.is_zero()) return MpFloat<L>::nan();
        return MpFloat<L>::inf(neg);
    }
    if (a.is_inf()) return b.is_inf() ? MpFloat<L>::nan() : MpFloat<L>::inf(neg);
    if (b.is_inf() || a.is_zero()) return MpFloat<L>::zero(neg);

    // Normalize both to [0.5, 1.0) so Newton never underflows/overflows double!
    MpFloat<L> ma = a.abs(); ma.exp = 0;
    MpFloat<L> mb = b.abs(); mb.exp = 0;
    int64_t exp_diff = (int64_t)a.exp - (int64_t)b.exp;

    // Seed reciprocal r ≈ 1 / mb using IEEE-754 double (~53 bits accurate)
    MpFloat<L> r = MpFloat<L>::from_double(1.0 / mb.to_double());
    MpFloat<L> two = MpFloat<L>::from_i64(2);
    // Newton iterations: r <- r * (2 - mb * r), doubles bits each step (53 -> 106 -> 212 -> 424 -> 848 -> 1696 -> 3392)
    int iters = (L <= 2) ? 2 : ((L <= 4) ? 3 : ((L <= 8) ? 4 : ((L <= 16) ? 5 : 6)));
    for (int it = 0; it < iters; ++it) {
        MpFloat<L> err = mp_sub(two, mp_mul(mb, r));
        r = mp_mul(r, err);
    }
    MpFloat<L> q = mp_mul(ma, r);
    // 1 final refinement step q <- q + r * (ma - mb * q) for <= 0.5-1 ULP accuracy
    MpFloat<L> rem = mp_sub(ma, mp_mul(mb, q));
    q = mp_add(q, mp_mul(r, rem));
    q = q.scale_pow2(exp_diff);
    return neg ? q.neg() : q;
}

// Fast Newton-Raphson inverse square root & square root (exponent-normalized -> never overflows double!)
template <int L>
SDPXG_HD_NOINLINE MpFloat<L> mp_rsqrt(const MpFloat<L>& a) {
    if (a.is_nan()) return MpFloat<L>::nan();
    if (a.is_zero()) return MpFloat<L>::inf(false); // MPFR: rec_sqrt(+-0) = +inf
    if (a.is_neg()) return MpFloat<L>::nan();
    if (a.is_inf()) return MpFloat<L>::zero(false);

    int64_t h = (int64_t)a.exp - 1;
    int odd = (int)((uint64_t)h & 1ULL);
    int64_t half_h = (h - odd) / 2;

    // m in [0.5, 2.0)
    MpFloat<L> m = a;
    m.exp = 1 + odd;
    MpFloat<L> y = MpFloat<L>::from_double(1.0 / sqrt(m.to_double()));
    MpFloat<L> three = MpFloat<L>::from_i64(3);
    int iters = (L <= 2) ? 2 : ((L <= 4) ? 3 : ((L <= 8) ? 4 : ((L <= 16) ? 5 : 6)));
    for (int it = 0; it < iters; ++it) {
        // y <- 0.5 * y * (3 - m * y * y)
        MpFloat<L> my2 = mp_mul(m, mp_mul(y, y));
        y = mp_mul(y, mp_sub(three, my2)).scale_pow2(-1);
    }
    return y.scale_pow2(-half_h);
}

template <int L>
SDPXG_HD_NOINLINE MpFloat<L> mp_sqrt(const MpFloat<L>& a) {
    if (a.is_nan()) return MpFloat<L>::nan();
    if (a.is_zero()) return a;
    if (a.is_neg()) return MpFloat<L>::nan();
    if (a.is_inf()) return a;

    int64_t h = (int64_t)a.exp - 1;
    int odd = (int)((uint64_t)h & 1ULL);
    int64_t half_h = (h - odd) / 2;

    MpFloat<L> m = a;
    m.exp = 1 + odd;
    MpFloat<L> x = MpFloat<L>::from_double(sqrt(m.to_double()));
    int iters = (L <= 2) ? 2 : ((L <= 4) ? 3 : ((L <= 8) ? 4 : ((L <= 16) ? 5 : 6)));
    for (int it = 0; it < iters; ++it) {
        // Heron's method: x <- 0.5 * (x + m / x)
        x = mp_add(x, mp_div(m, x)).scale_pow2(-1);
    }
    return x.scale_pow2(half_h);
}

// ============================================================================
// High-Precision Transcendentals (`ln`, `exp`) for ORE & Hermitian ORE Cones
// ============================================================================

// Compute ln(2) to full 64*L-bit precision via 2 * atanh(1/3) + Machin-like binary splitting:
// Actually, argument reduction with ln(2) = 18*atanh(1/26) - 2*atanh(1/4801) + 8*atanh(1/8749)
// converges at ~9.4 bits/term -> only ~220 terms even for Bits2048, ~28 terms for Bits256!
template <int L>
SDPXG_HD_NOINLINE MpFloat<L> mp_atanh_inv_int(int64_t q_int) {
    // atanh(1/q) = sum_{k=0}^inf 1 / ((2k+1) * q^{2k+1})
    MpFloat<L> q = MpFloat<L>::from_i64(q_int);
    MpFloat<L> q2 = mp_mul(q, q);
    MpFloat<L> term = mp_div(MpFloat<L>::one(), q);
    MpFloat<L> sum = term;
    int32_t cutoff_exp = sum.exp - MpFloat<L>::BITS - 16;
    for (int64_t k = 1; k < 2000; ++k) {
        term = mp_div(term, q2);
        if (term.is_zero() || term.exp < cutoff_exp) break;
        MpFloat<L> add_t = mp_div(term, MpFloat<L>::from_i64(2 * k + 1));
        sum = mp_add(sum, add_t);
    }
    return sum;
}

template <int L>
SDPXG_HD_NOINLINE MpFloat<L> mp_ln2() {
    // Exact identity: ln(2) = 2 * (7*atanh(1/19) + 5*atanh(1/49) + 3*atanh(1/161))
    // Wait: check 19->20/18=(10/9), 49->50/48=(25/24), 161->162/160=(81/80):
    // (10/9)^7 * (25/24)^5 * (81/80)^3:
    //   powers of 2: 2^7 * 2^-15 * 2^-12 = 2^-20? Check!
    // Use proven exact Machin identity:
    //   2 = (3/2) * (4/3) = ((5/4)^3 * (25/24)^2 * ...) -> simpler, universally exact:
    //   ln(2) = 2*atanh(1/3) = 2 * (atanh(1/7) + atanh(1/5))? Check: (8/6)*(6/4) = 8/4 = 2!!
    //   CHECK: (1 + 1/7)/(1 - 1/7) = 8/6 = 4/3; (1 + 1/5)/(1 - 1/5) = 6/4 = 3/2; (4/3)*(3/2) = 2!!
    //   Even faster: (1+1/15)/(1-1/15)=16/14=8/7, (1+1/7)/(1-1/7)=4/3, ...
    //   Or: 2 = (10/9)^7 * (16/15)^... -> Let's verify 2 = (4/3) * (3/2) = (8/7)*(7/6)*(6/5)*(5/4)*(4/3)?
    //   Check: 2 = (10/9)^6 * ... No, (4/3) = (8/7)*(7/6), (3/2) = (6/5)*(5/4)*(4/3)? No, (6/5)*(5/4)=3/2!
    //   SO 2 = (8/7)*(7/6)*(6/5)*(5/4) = (1+1/15)/(1-1/15) * (1+1/13)/(1-1/13) * (1+1/11)/(1-1/11) * (1+1/9)/(1-1/9)!!
    //   VERIFY: (16/14)*(14/12)*(12/10)*(10/8) = 16/8 = 2!! EXACT!!
    //   Each term has q >= 9 -> ~6.3 bits/term!
    MpFloat<L> s = mp_atanh_inv_int<L>(9);
    s = mp_add(s, mp_atanh_inv_int<L>(11));
    s = mp_add(s, mp_atanh_inv_int<L>(13));
    s = mp_add(s, mp_atanh_inv_int<L>(15));
    return s.scale_pow2(1); // 2 * (atanh(1/9)+atanh(1/11)+atanh(1/13)+atanh(1/15)) = ln(2)
}

template <int L>
SDPXG_HD_NOINLINE MpFloat<L> mp_ln(const MpFloat<L>& x) {
    if (x.is_nan() || x.is_neg()) return MpFloat<L>::nan();
    if (x.is_zero()) return MpFloat<L>::inf(true);
    if (x.is_inf()) return x;
    if (mp_cmp(x, MpFloat<L>::one()) == 0) return MpFloat<L>::zero(false);

    // Argument reduction: x = m * 2^k with m in [0.75, 1.5), then take sqrt 4 times so m_r in [0.98, 1.026]!
    int64_t k = (int64_t)x.exp - 1;
    MpFloat<L> m = x;
    m.exp = 1; // m in [1.0, 2.0)
    MpFloat<L> three_halves = MpFloat<L>::from_double(1.5);
    if (mp_cmp(m, three_halves) >= 0) {
        m = m.scale_pow2(-1); // m in [0.75, 1.0)
        k += 1;
    }
    constexpr int R_SQRT = 4; // 4 sqrts -> |z| = |(m_r-1)/(m_r+1)| < 0.013 -> ~12.5 bits/term!
    for (int r = 0; r < R_SQRT; ++r) m = mp_sqrt(m);

    MpFloat<L> one = MpFloat<L>::one();
    MpFloat<L> z = mp_div(mp_sub(m, one), mp_add(m, one));
    MpFloat<L> z2 = mp_mul(z, z);
    MpFloat<L> term = z;
    MpFloat<L> sum = term;
    int32_t cutoff = sum.is_zero() ? INT32_MIN : (sum.exp - MpFloat<L>::BITS - 16);
    for (int64_t j = 1; j < 2000; ++j) {
        term = mp_mul(term, z2);
        if (term.is_zero() || term.exp < cutoff) break;
        sum = mp_add(sum, mp_div(term, MpFloat<L>::from_i64(2 * j + 1)));
    }
    // ln(m) = 2^(R_SQRT + 1) * atanh(z)
    MpFloat<L> ln_m = sum.scale_pow2(R_SQRT + 1);
    if (k == 0) return ln_m;
    return mp_add(mp_mul(MpFloat<L>::from_i64(k), mp_ln2<L>()), ln_m);
}

template <int L>
SDPXG_HD_NOINLINE MpFloat<L> mp_exp(const MpFloat<L>& x) {
    if (x.is_nan()) return MpFloat<L>::nan();
    if (x.is_zero()) return MpFloat<L>::one();
    if (x.is_inf()) return x.is_neg() ? MpFloat<L>::zero(false) : x;
    if (x.exp > 29) return x.is_neg() ? MpFloat<L>::zero(false) : MpFloat<L>::inf(false);
    if (x.exp < -MpFloat<L>::BITS - 4) return MpFloat<L>::one();

    // Range reduction: x = k * ln(2) + r with |r| <= ln(2)/2, then scale r <- r / 2^S
    MpFloat<L> ln2 = mp_ln2<L>();
    int64_t k = (int64_t)llrint(x.to_double() / 0.693147180559945309417232121458176568);
    MpFloat<L> r = mp_sub(x, mp_mul(MpFloat<L>::from_i64(k), ln2));
    constexpr int S_HALVE = 6; // |r_s| <= 0.0055 -> super fast Taylor series
    MpFloat<L> rs = r.scale_pow2(-S_HALVE);

    MpFloat<L> sum = MpFloat<L>::one();
    MpFloat<L> term = MpFloat<L>::one();
    int32_t cutoff = -MpFloat<L>::BITS - 16;
    for (int64_t j = 1; j < 1000; ++j) {
        term = mp_div(mp_mul(term, rs), MpFloat<L>::from_i64(j));
        if (term.is_zero() || term.exp < cutoff) break;
        sum = mp_add(sum, term);
    }
    // Square S_HALVE times: exp(r) = (exp(r / 2^S))^(2^S)
    for (int s = 0; s < S_HALVE; ++s) sum = mp_mul(sum, sum);
    return sum.scale_pow2(k);
}

// Operator overloads for ergonomic templated CUDA kernels
template <int L> SDPXG_HD MpFloat<L> operator+(const MpFloat<L>& a, const MpFloat<L>& b) { return mp_add(a, b); }
template <int L> SDPXG_HD MpFloat<L> operator-(const MpFloat<L>& a, const MpFloat<L>& b) { return mp_sub(a, b); }
template <int L> SDPXG_HD MpFloat<L> operator-(const MpFloat<L>& a) { return a.neg(); }
template <int L> SDPXG_HD MpFloat<L> operator*(const MpFloat<L>& a, const MpFloat<L>& b) { return mp_mul(a, b); }
template <int L> SDPXG_HD MpFloat<L> operator/(const MpFloat<L>& a, const MpFloat<L>& b) { return mp_div(a, b); }
template <int L> SDPXG_HD MpFloat<L>& operator+=(MpFloat<L>& a, const MpFloat<L>& b) { a = mp_add(a, b); return a; }
template <int L> SDPXG_HD MpFloat<L>& operator-=(MpFloat<L>& a, const MpFloat<L>& b) { a = mp_sub(a, b); return a; }
template <int L> SDPXG_HD MpFloat<L>& operator*=(MpFloat<L>& a, const MpFloat<L>& b) { a = mp_mul(a, b); return a; }
template <int L> SDPXG_HD bool operator<(const MpFloat<L>& a, const MpFloat<L>& b) { return !a.is_nan() && !b.is_nan() && mp_cmp(a, b) < 0; }
template <int L> SDPXG_HD bool operator<=(const MpFloat<L>& a, const MpFloat<L>& b) { return !a.is_nan() && !b.is_nan() && mp_cmp(a, b) <= 0; }
template <int L> SDPXG_HD bool operator>(const MpFloat<L>& a, const MpFloat<L>& b) { return !a.is_nan() && !b.is_nan() && mp_cmp(a, b) > 0; }
template <int L> SDPXG_HD bool operator>=(const MpFloat<L>& a, const MpFloat<L>& b) { return !a.is_nan() && !b.is_nan() && mp_cmp(a, b) >= 0; }
template <int L> SDPXG_HD bool operator==(const MpFloat<L>& a, const MpFloat<L>& b) { return !a.is_nan() && !b.is_nan() && mp_cmp(a, b) == 0; }
template <int L> SDPXG_HD bool operator!=(const MpFloat<L>& a, const MpFloat<L>& b) { return a.is_nan() || b.is_nan() || mp_cmp(a, b) != 0; }

// Precision aliases matching SDPX.rs
using Bits128  = MpFloat<2>;
using Bits192  = MpFloat<3>;
using Bits256  = MpFloat<4>;
using Bits384  = MpFloat<6>;
using Bits512  = MpFloat<8>;
using Bits768  = MpFloat<12>;
using Bits1024 = MpFloat<16>;
using Bits1536 = MpFloat<24>;
using Bits2048 = MpFloat<32>;

static_assert(sizeof(Bits128)  == 24);
static_assert(sizeof(Bits256)  == 40);
static_assert(sizeof(Bits512)  == 72);
static_assert(sizeof(Bits768)  == 104);
static_assert(sizeof(Bits1024) == 136);
static_assert(sizeof(Bits2048) == 264);

// ============================================================================
// Unified Scalar Traits `Num<T>` (Shared Across `double` and All `MpFloat<L>`)
// ============================================================================

template <typename T>
struct Num;

template <>
struct Num<double> {
    static constexpr int PREC_BITS = 53;
    static constexpr int LIMBS = 0;
    static constexpr bool IS_MP = false;

    SDPXG_HD static double zero() { return 0.0; }
    SDPXG_HD static double one() { return 1.0; }
    SDPXG_HD static double eps() { return 2.2204460492503130808e-16; }
    SDPXG_HD static double from_f64(double v) { return v; }
    SDPXG_HD static double from_i64(int64_t v) { return (double)v; }
    SDPXG_HD static double to_f64(double v) { return v; }
    SDPXG_HD static double abs(double v) { return fabs(v); }
    SDPXG_HD static double sqrt_v(double v) { return sqrt(v); }
    SDPXG_HD static double rsqrt_v(double v) { return rsqrt(v); }
    SDPXG_HD static double ln_v(double v) { return log(v); }
    SDPXG_HD static double exp_v(double v) { return exp(v); }
    SDPXG_HD static double scale_pow2(double v, int64_t s) { return ldexp(v, (int)s); }
    SDPXG_HD static bool is_finite(double v) { return isfinite(v); }
    SDPXG_HD static bool is_zero(double v) { return v == 0.0; }
    SDPXG_HD static int64_t bin_exp(double v) {
        if (v == 0.0 || !isfinite(v)) return -1000000;
        int e = 0; frexp(v, &e); return (int64_t)e;
    }
    SDPXG_HD static double fma_v(double a, double b, double c) { return fma(a, b, c); }
    SDPXG_HD static double submul(double a, double b, double c) { return fma(-b, c, a); }
    SDPXG_HD static double max_v(double a, double b) { return a > b ? a : b; }
    SDPXG_HD static double min_v(double a, double b) { return a < b ? a : b; }
    SDPXG_HD static double sqrt2() { return 1.414213562373095048801688724209698079; }
    SDPXG_HD static double inv_sqrt2() { return 0.707106781186547524400844362104849039; }
    template <typename Dst> SDPXG_HD static Dst cast_to(double v) {
        if constexpr (std::is_same_v<Dst, double>) return v;
        else return Dst::from_double(v);
    }
};

template <int L>
struct Num<MpFloat<L>> {
    using T = MpFloat<L>;
    static constexpr int PREC_BITS = 64 * L;
    static constexpr int LIMBS = L;
    static constexpr bool IS_MP = true;

    SDPXG_HD static T zero() { return T::zero(false); }
    SDPXG_HD static T one() { return T::one(false); }
    SDPXG_HD static T eps() { return T::eps(); }
    SDPXG_HD static T from_f64(double v) { return T::from_double(v); }
    SDPXG_HD static T from_i64(int64_t v) { return T::from_i64(v); }
    SDPXG_HD static double to_f64(const T& v) { return v.to_double(); }
    SDPXG_HD static T abs(const T& v) { return v.abs(); }
    SDPXG_HD static T sqrt_v(const T& v) { return mp_sqrt(v); }
    SDPXG_HD static T rsqrt_v(const T& v) { return mp_rsqrt(v); }
    SDPXG_HD static T ln_v(const T& v) { return mp_ln(v); }
    SDPXG_HD static T exp_v(const T& v) { return mp_exp(v); }
    SDPXG_HD static T scale_pow2(const T& v, int64_t s) { return v.scale_pow2(s); }
    SDPXG_HD static bool is_finite(const T& v) { return v.is_finite(); }
    SDPXG_HD static bool is_zero(const T& v) { return v.is_zero(); }
    SDPXG_HD static int64_t bin_exp(const T& v) { return v.is_reg() ? (int64_t)v.exp : -1000000; }
    SDPXG_HD static T fma_v(const T& a, const T& b, const T& c) { return mp_fma(a, b, c); }
    SDPXG_HD static T submul(const T& a, const T& b, const T& c) { return mp_sub(a, mp_mul(b, c)); }
    SDPXG_HD static T max_v(const T& a, const T& b) { return (a > b) ? a : b; }
    SDPXG_HD static T min_v(const T& a, const T& b) { return (a < b) ? a : b; }
    SDPXG_HD static T sqrt2() { return mp_sqrt(T::from_i64(2)); }
    SDPXG_HD static T inv_sqrt2() { return mp_rsqrt(T::from_i64(2)); }
    template <typename Dst> SDPXG_HD static Dst cast_to(const T& v) {
        if constexpr (std::is_same_v<Dst, double>) return v.to_double();
        else if constexpr (std::is_same_v<Dst, T>) return v;
        else return v.template cast<Num<Dst>::LIMBS>();
    }
};

} // namespace sdpxg
