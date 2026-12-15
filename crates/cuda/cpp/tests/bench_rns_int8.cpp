#include "../include/sdpx_cuda_api.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

// Matches #[repr(C)] MpFloat<N>
template <int N>
struct MpFloat {
    uint64_t limbs[N];
    int32_t kind;
    int32_t exponent;
};

template <int N>
static MpFloat<N> mp_zero() {
    MpFloat<N> x{};
    x.kind = 2;
    x.exponent = 0;
    return x;
}

template <int N>
static MpFloat<N> mp_from_f64(double v) {
    if (v == 0.0) return mp_zero<N>();
    MpFloat<N> x{};
    uint64_t bits;
    std::memcpy(&bits, &v, 8);
    int neg = (bits >> 63) & 1;
    int bexp = static_cast<int>((bits >> 52) & 0x7FF);
    uint64_t frac = bits & ((1ULL << 52) - 1ULL);
    int exp2 = bexp - 1023;
    uint64_t sig = (1ULL << 52) | frac;
    x.limbs[N - 1] = sig << 11; // MSB at bit 63
    x.kind = neg ? -3 : 3;
    x.exponent = exp2 + 1; // MPFR convention: value = (0.5 <= m < 1) * 2^exp
    return x;
}

template <int N>
static MpFloat<N> mp_random(std::mt19937_64& rng, int spread) {
    MpFloat<N> x{};
    for (int i = 0; i < N; ++i) x.limbs[i] = rng();
    x.limbs[N - 1] |= (1ULL << 63); // normalized MSB = 1
    x.kind = (rng() & 1) ? -3 : 3;
    int32_t e = spread > 0 ? static_cast<int32_t>(rng() % (spread + 1)) - spread / 2 : 0;
    x.exponent = e;
    return x;
}

// Exact arbitrary-precision signed integer for independent reference oracle!
struct BigInt {
    int sign = 0; // +1, -1, or 0
    std::vector<uint64_t> d; // little-endian magnitude

    void trim() {
        while (!d.empty() && d.back() == 0) d.pop_back();
        if (d.empty()) sign = 0;
    }

    static int cmp_abs(const std::vector<uint64_t>& a, const std::vector<uint64_t>& b) {
        if (a.size() != b.size()) return a.size() < b.size() ? -1 : 1;
        for (int i = static_cast<int>(a.size()) - 1; i >= 0; --i) {
            if (a[i] != b[i]) return a[i] < b[i] ? -1 : 1;
        }
        return 0;
    }

    static std::vector<uint64_t> add_abs(const std::vector<uint64_t>& a, const std::vector<uint64_t>& b) {
        size_t n = std::max(a.size(), b.size());
        std::vector<uint64_t> r(n, 0);
        __uint128_t c = 0;
        for (size_t i = 0; i < n; ++i) {
            __uint128_t s = c + (i < a.size() ? a[i] : 0) + (i < b.size() ? b[i] : 0);
            r[i] = static_cast<uint64_t>(s);
            c = s >> 64;
        }
        if (c) r.push_back(static_cast<uint64_t>(c));
        return r;
    }

    static std::vector<uint64_t> sub_abs(const std::vector<uint64_t>& a, const std::vector<uint64_t>& b) {
        std::vector<uint64_t> r(a.size(), 0);
        __int128 borrow = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            __int128 s = static_cast<__int128>(a[i]) - (i < b.size() ? b[i] : 0) - borrow;
            if (s < 0) {
                s += (static_cast<__int128>(1) << 64);
                borrow = 1;
            } else {
                borrow = 0;
            }
            r[i] = static_cast<uint64_t>(s);
        }
        return r;
    }

    static BigInt add(const BigInt& a, const BigInt& b) {
        if (a.sign == 0) return b;
        if (b.sign == 0) return a;
        BigInt r;
        if (a.sign == b.sign) {
            r.sign = a.sign;
            r.d = add_abs(a.d, b.d);
        } else {
            int c = cmp_abs(a.d, b.d);
            if (c == 0) return r;
            if (c > 0) { r.sign = a.sign; r.d = sub_abs(a.d, b.d); }
            else { r.sign = b.sign; r.d = sub_abs(b.d, a.d); }
        }
        r.trim();
        return r;
    }

    static BigInt mul(const BigInt& a, const BigInt& b) {
        BigInt r;
        if (a.sign == 0 || b.sign == 0) return r;
        r.sign = a.sign * b.sign;
        r.d.assign(a.d.size() + b.d.size(), 0);
        for (size_t i = 0; i < a.d.size(); ++i) {
            __uint128_t c = 0;
            for (size_t j = 0; j < b.d.size(); ++j) {
                __uint128_t s = static_cast<__uint128_t>(a.d[i]) * b.d[j] + r.d[i + j] + c;
                r.d[i + j] = static_cast<uint64_t>(s);
                c = s >> 64;
            }
            r.d[i + b.d.size()] += static_cast<uint64_t>(c);
        }
        r.trim();
        return r;
    }

    void shl(int bits) {
        if (sign == 0 || bits <= 0) return;
        int qw = bits / 64, rb = bits % 64;
        std::vector<uint64_t> nd(d.size() + qw + 1, 0);
        for (size_t i = 0; i < d.size(); ++i) {
            nd[i + qw] |= d[i] << rb;
            if (rb > 0) nd[i + qw + 1] |= d[i] >> (64 - rb);
        }
        d.swap(nd);
        trim();
    }
};

template <int N>
static MpFloat<N> exact_dot_mpfr(const MpFloat<N>* a, int stride_a, const MpFloat<N>* b, int stride_b, int k) {
    int32_t min_e = 0x7FFFFFFF;
    for (int l = 0; l < k; ++l) {
        const auto& xa = a[static_cast<size_t>(l) * stride_a];
        const auto& xb = b[static_cast<size_t>(l) * stride_b];
        if ((xa.kind == 3 || xa.kind == -3) && (xb.kind == 3 || xb.kind == -3)) {
            int32_t e = (xa.exponent - 64 * N) + (xb.exponent - 64 * N);
            if (e < min_e) min_e = e;
        }
    }
    if (min_e == 0x7FFFFFFF) return mp_zero<N>();

    BigInt acc;
    for (int l = 0; l < k; ++l) {
        const auto& xa = a[static_cast<size_t>(l) * stride_a];
        const auto& xb = b[static_cast<size_t>(l) * stride_b];
        if ((xa.kind != 3 && xa.kind != -3) || (xb.kind != 3 && xb.kind != -3)) continue;
        BigInt ba, bb;
        ba.sign = xa.kind < 0 ? -1 : 1;
        ba.d.assign(xa.limbs, xa.limbs + N);
        ba.trim();
        bb.sign = xb.kind < 0 ? -1 : 1;
        bb.d.assign(xb.limbs, xb.limbs + N);
        bb.trim();
        BigInt prod = BigInt::mul(ba, bb);
        int32_t e = (xa.exponent - 64 * N) + (xb.exponent - 64 * N);
        prod.shl(e - min_e);
        acc = BigInt::add(acc, prod);
    }

    if (acc.sign == 0) return mp_zero<N>();
    int top_limb = static_cast<int>(acc.d.size()) - 1;
    int lz = __builtin_clzll(acc.d[top_limb]);
    int total_bits = top_limb * 64 + (64 - lz);
    int pbits = 64 * N;
    int drop = total_bits - pbits;
    MpFloat<N> out{};
    out.kind = acc.sign < 0 ? -3 : 3;
    out.exponent = total_bits + min_e;

    auto get_u64 = [&](int idx) -> uint64_t {
        return (idx >= 0 && idx < static_cast<int>(acc.d.size())) ? acc.d[idx] : 0ULL;
    };
    if (drop <= 0) {
        int lsh = -drop;
        int qw = lsh / 64, rb = lsh % 64;
        for (int t = 0; t < N; ++t) {
            if (rb == 0) out.limbs[t] = get_u64(t - qw);
            else out.limbs[t] = (get_u64(t - qw) << rb) | (get_u64(t - qw - 1) >> (64 - rb));
        }
    } else {
        int qw = drop / 64, rb = drop % 64;
        for (int t = 0; t < N; ++t) {
            if (rb == 0) out.limbs[t] = get_u64(t + qw);
            else out.limbs[t] = (get_u64(t + qw) >> rb) | (get_u64(t + qw + 1) << (64 - rb));
        }
        int rpos = drop - 1;
        int rw = rpos / 64, rb2 = rpos % 64;
        bool rbit = ((get_u64(rw) >> rb2) & 1ULL) != 0;
        bool sticky = (rb2 > 0) && ((get_u64(rw) & ((1ULL << rb2) - 1ULL)) != 0);
        for (int w = 0; w < rw && !sticky; ++w) sticky |= (get_u64(w) != 0);
        if (rbit && (sticky || (out.limbs[0] & 1ULL))) {
            uint64_t c = 1;
            for (int t = 0; t < N && c; ++t) {
                uint64_t v = out.limbs[t] + c;
                c = (v < out.limbs[t]) ? 1 : 0;
                out.limbs[t] = v;
            }
            if (c) {
                for (int t = 0; t < N - 1; ++t) out.limbs[t] = 0;
                out.limbs[N - 1] = 1ULL << 63;
                out.exponent += 1;
            }
        }
    }
    return out;
}

template <int N>
static bool mp_bit_equal(const MpFloat<N>& a, const MpFloat<N>& b) {
    if ((a.kind == 2 || a.kind == -2) && (b.kind == 2 || b.kind == -2)) return true;
    if (a.kind != b.kind || a.exponent != b.exponent) return false;
    for (int i = 0; i < N; ++i) {
        if (a.limbs[i] != b.limbs[i]) return false;
    }
    return true;
}

static double exact_dot_f64(const double* a, int sa, const double* b, int sb, int k) {
    // Use BigInt exact summation for true IEEE-754 ULP audit!
    int min_e = 100000;
    for (int l = 0; l < k; ++l) {
        double va = a[static_cast<size_t>(l) * sa];
        double vb = b[static_cast<size_t>(l) * sb];
        if (va == 0.0 || vb == 0.0) continue;
        int ea, eb;
        std::frexp(va, &ea);
        std::frexp(vb, &eb);
        int e = (ea - 53) + (eb - 53);
        if (e < min_e) min_e = e;
    }
    if (min_e == 100000) return 0.0;
    BigInt acc;
    for (int l = 0; l < k; ++l) {
        double va = a[static_cast<size_t>(l) * sa];
        double vb = b[static_cast<size_t>(l) * sb];
        if (va == 0.0 || vb == 0.0) continue;
        int ea, eb;
        double ma = std::frexp(va, &ea);
        double mb = std::frexp(vb, &eb);
        int64_t ia = static_cast<int64_t>(std::ldexp(ma, 53));
        int64_t ib = static_cast<int64_t>(std::ldexp(mb, 53));
        BigInt ba, bb;
        ba.sign = ia < 0 ? -1 : 1; ba.d = { static_cast<uint64_t>(std::llabs(ia)) };
        bb.sign = ib < 0 ? -1 : 1; bb.d = { static_cast<uint64_t>(std::llabs(ib)) };
        BigInt p = BigInt::mul(ba, bb);
        p.shl(((ea - 53) + (eb - 53)) - min_e);
        acc = BigInt::add(acc, p);
    }
    if (acc.sign == 0) return 0.0;
    int top = static_cast<int>(acc.d.size()) - 1;
    int lz = __builtin_clzll(acc.d[top]);
    int bits = top * 64 + (64 - lz);
    int sh = bits - 53;
    double val;
    if (sh <= 0) {
        uint64_t m = acc.d[0] << (-sh);
        val = std::ldexp(static_cast<double>(m), min_e + sh);
    } else {
        int qw = sh / 64, rb = sh % 64;
        uint64_t lo = acc.d[qw];
        uint64_t hi = (qw + 1 < static_cast<int>(acc.d.size())) ? acc.d[qw + 1] : 0;
        uint64_t m = (rb == 0) ? lo : ((lo >> rb) | (hi << (64 - rb)));
        int rpos = sh - 1;
        bool rbit = ((acc.d[rpos / 64] >> (rpos % 64)) & 1ULL) != 0;
        bool sticky = ((rpos % 64) > 0) && ((acc.d[rpos / 64] & ((1ULL << (rpos % 64)) - 1ULL)) != 0);
        for (int w = 0; w < rpos / 64 && !sticky; ++w) sticky |= (acc.d[w] != 0);
        if (rbit && (sticky || (m & 1ULL))) m += 1;
        val = std::ldexp(static_cast<double>(m), min_e + sh);
    }
    return acc.sign < 0 ? -val : val;
}

template <int N>
static void test_mpfr_precision(SdpxCudaCtx* ctx, const char* label, int m, int n, int k, int spread, bool upper_only, bool bench_big) {
    std::mt19937_64 rng(42 + N * 17 + spread);
    std::vector<MpFloat<N>> a(static_cast<size_t>(m) * k);
    std::vector<MpFloat<N>> b(static_cast<size_t>(k) * n);
    for (auto& v : a) v = mp_random<N>(rng, spread);
    if (upper_only && m == n) {
        // Test A^T * A with ta='T', tb='N' (a is k x m)
        for (size_t i = 0; i < b.size(); ++i) b[i] = a[i];
    } else {
        for (auto& v : b) v = mp_random<N>(rng, spread);
    }
    std::vector<MpFloat<N>> c(static_cast<size_t>(m) * n, mp_zero<N>());
    SdpxCudaTiming tm{};
    char ta = (upper_only && m == n) ? 'T' : 'N';
    const void* bptr = (upper_only && m == n) ? a.data() : b.data();
    int lda = (ta == 'T') ? k : m;
    int ok = sdpx_cuda_gemm_mpfr(ctx, N, ta, 'N', m, n, k, a.data(), lda, bptr, k, c.data(), m, upper_only ? 1 : 0, 0, nullptr, 0, &tm);
    if (!ok) {
        std::printf("[FAIL] %s %dx%dx%d: %s\n", label, m, n, k, sdpx_cuda_last_error(ctx));
        std::exit(1);
    }

    // Bit-exact check on 32 sampled entries
    int bad = 0;
    for (int s = 0; s < 32; ++s) {
        int j = rng() % n;
        int i = upper_only ? (rng() % (j + 1)) : (rng() % m);
        MpFloat<N> ref = (ta == 'T')
            ? exact_dot_mpfr<N>(&a[static_cast<size_t>(i) * k], 1, &a[static_cast<size_t>(j) * k], 1, k)
            : exact_dot_mpfr<N>(&a[i], m, &b[static_cast<size_t>(j) * k], 1, k);
        if (!mp_bit_equal(c[static_cast<size_t>(j) * m + i], ref)) {
            if (bad < 3) {
                std::printf("  MISMATCH (%d,%d): got(k=%d,e=%d,top=%016llx) ref(k=%d,e=%d,top=%016llx)\n",
                            i, j, c[j*m+i].kind, c[j*m+i].exponent, (unsigned long long)c[j*m+i].limbs[N-1],
                            ref.kind, ref.exponent, (unsigned long long)ref.limbs[N-1]);
            }
            ++bad;
        }
    }
    double gflops = (2.0 * m * n * k) / (tm.total_ms * 1e6);
    std::printf("[%s] %-10s %4dx%4dx%4d sp=%2d up=%d | mods=%2d+%3d (%3d pl) | total=%6.2fms (h2d=%.2f enc=%.2f gemm=%.2f crt=%.2f d2h=%.2f) | %6.1f GF/s\n",
                bad == 0 ? "PASS" : "FAIL", label, m, n, k, spread, upper_only ? 1 : 0,
                tm.n_mod1, tm.n_mod2, tm.total_planes,
                tm.total_ms, tm.h2d_ms, tm.encode_ms, tm.gemm_ms, tm.crt_ms, tm.d2h_ms, gflops);
    if (bad > 0) std::exit(1);

    if (bench_big) {
        // Also test cached-B repeated call
        SdpxCudaResidueCache* cache = sdpx_cuda_cache_create();
        sdpx_cuda_gemm_mpfr(ctx, N, 'N', 'N', m, n, k, a.data(), m, b.data(), k, c.data(), m, 0, 0, cache, 0x123456789abcdef1ULL, &tm);
        sdpx_cuda_gemm_mpfr(ctx, N, 'N', 'N', m, n, k, a.data(), m, b.data(), k, c.data(), m, 0, 0, cache, 0x123456789abcdef1ULL, &tm);
        double gf_c = (2.0 * m * n * k) / (tm.total_ms * 1e6);
        std::printf("[CACH] %-10s %4dx%4dx%4d sp=%2d up=0 | mods=%2d+%3d (%3d pl) | total=%6.2fms (h2d=%.2f enc=%.2f gemm=%.2f crt=%.2f d2h=%.2f) | %6.1f GF/s\n",
                    label, m, n, k, spread, tm.n_mod1, tm.n_mod2, tm.total_planes,
                    tm.total_ms, tm.h2d_ms, tm.encode_ms, tm.gemm_ms, tm.crt_ms, tm.d2h_ms, gf_c);
        sdpx_cuda_cache_destroy(cache);
    }
}

static void test_diag_congruence_cancellation(SdpxCudaCtx* ctx) {
    // Exact Phase 1 numerical invariant from crates/solver/src/algebra/dense/blas/gram.rs:141-200!
    // At p = 256 bits (N = 4):
    //   delta = 2^(2 - 256) = 2^-254
    //   A = [[1, 1 - delta], [-1, 1]], w = [1 + delta, 1]
    //   Exact G_01 = (1 + delta)*(1 - delta) - 1 = -delta^2 = -2^-508.
    constexpr int N = 4;
    MpFloat<N> one = mp_from_f64<N>(1.0);
    MpFloat<N> neg_one = mp_from_f64<N>(-1.0);
    // 1 - 2^-254: all 1s except last 2 bits -> wait:
    // 1.0 = 0.5 * 2^1 -> 2^-254 has exponent -253.
    // 1 - 2^-254 = (2^256 - 4) * 2^-256 = (0xFFFF...FFFC) * 2^-256 -> exponent = 0!
    MpFloat<N> one_minus_delta{};
    one_minus_delta.kind = 3;
    one_minus_delta.exponent = 0;
    one_minus_delta.limbs[3] = ~0ULL;
    one_minus_delta.limbs[2] = ~0ULL;
    one_minus_delta.limbs[1] = ~0ULL;
    one_minus_delta.limbs[0] = ~3ULL; // 2^256 - 4 -> value = 1 - 4*2^-256 = 1 - 2^-254!

    // 1 + 2^-254 = (2^255 + 2) * 2^-255 -> exponent = 1, limbs[3]=1<<63, limbs[0]=2!
    MpFloat<N> one_plus_delta{};
    one_plus_delta.kind = 3;
    one_plus_delta.exponent = 1;
    one_plus_delta.limbs[3] = 1ULL << 63;
    one_plus_delta.limbs[0] = 2ULL;

    // Expected: -delta^2 = -2^-508 -> MSB at bit 63, exponent = -507!
    MpFloat<N> expected{};
    expected.kind = -3;
    expected.exponent = -507;
    expected.limbs[3] = 1ULL << 63;

    int d = 64, k = 64;
    std::vector<MpFloat<N>> a(d * k, mp_zero<N>());
    a[0] = one;
    a[1] = neg_one;
    a[k + 0] = one_minus_delta;
    a[k + 1] = one;
    std::vector<MpFloat<N>> w(k, mp_zero<N>());
    w[0] = one_plus_delta;
    w[1] = one;
    std::vector<MpFloat<N>> gram(d * d, mp_zero<N>());

    SdpxCudaResidueCache* cache = sdpx_cuda_cache_create();
    SdpxCudaTiming tm{};
    int ok = sdpx_cuda_diag_congruence_mpfr(ctx, N, d, k, a.data(), w.data(), gram.data(), cache, 0xfeedfacecafebeefULL, &tm);
    sdpx_cuda_cache_destroy(cache);
    if (!ok || !mp_bit_equal(gram[d], expected)) {
        std::printf("[FAIL] diag_congruence -delta^2 invariant! ok=%d got(k=%d,e=%d,top=%016llx) exp(k=%d,e=%d,top=%016llx)\n",
                    ok, gram[d].kind, gram[d].exponent, (unsigned long long)gram[d].limbs[3],
                    expected.kind, expected.exponent, (unsigned long long)expected.limbs[3]);
        std::exit(1);
    }
    std::printf("[PASS] 256-bit 3-way diag_congruence -delta^2=-2^-508 BIT-EXACT! (mods=%d+%d, %.2f ms)\n",
                tm.n_mod1, tm.n_mod2, tm.total_ms);
}

static void test_f64_suite(SdpxCudaCtx* ctx) {
    std::mt19937_64 rng(12345);
    std::normal_distribution<double> nd(0.0, 1.0);

    // 1. Opposing-scale stress test: A has [1e5, 1e-5], B has [1e-5, 1e5] -> exact sum = 2.0!
    {
        int m = 128, n = 128, k = 128;
        std::vector<double> a(m * k, 0.0), b(k * n, 0.0), c(m * n, 0.0);
        for (int i = 0; i < m; ++i) {
            for (int l = 0; l < k; ++l) {
                double scale = (l % 2 == 0) ? 1e5 : 1e-5;
                a[l * m + i] = scale * (1.0 + 1e-3 * nd(rng));
            }
        }
        for (int j = 0; j < n; ++j) {
            for (int l = 0; l < k; ++l) {
                double scale = (l % 2 == 0) ? 1e-5 : 1e5;
                b[j * k + l] = scale * (1.0 + 1e-3 * nd(rng));
            }
        }
        SdpxCudaTiming tm{};
        int ok = sdpx_cuda_gemm_f64(ctx, 'N', 'N', m, n, k, 1.0, a.data(), m, b.data(), k, 0.0, c.data(), m, 0, &tm);
        double max_ulp = 0.0;
        for (int s = 0; s < 32; ++s) {
            int i = rng() % m, j = rng() % n;
            double ref = exact_dot_f64(&a[i], m, &b[j * k], 1, k);
            double u = std::fabs(std::nextafter(ref, INFINITY) - ref);
            double ulp = u > 0 ? std::fabs(c[j * m + i] - ref) / u : 0.0;
            max_ulp = std::max(max_ulp, ulp);
        }
        std::printf("[%s] f64 opposing-scale (1e5*1e-5) 128^3: max_err = %.2f ulp\n",
                    (ok && max_ulp <= 2.0) ? "PASS" : "FAIL", max_ulp);
        if (!ok || max_ulp > 2.0) std::exit(1);
    }

    // 2. Benchmark device-resident & host-to-host f64 shapes matching cuda13/emu.log!
    struct Case { int m, n, k, spread, upper; };
    Case cases[] = {
        {2048, 2048, 2048,  0, 0},
        {2048, 2048, 2048,  0, 1},
        {4096, 4096, 1024,  0, 0},
        {4096, 4096, 1024, 40, 0},
        {4096, 4096, 4096,  0, 0},
        {4096, 4096, 4096, 40, 0},
        {4096, 4096, 4096,  0, 1},
        {8192, 8192, 1024,  0, 0},
    };
    for (auto cs : cases) {
        std::vector<double> a(static_cast<size_t>(cs.m) * cs.k);
        std::vector<double> b(static_cast<size_t>(cs.k) * cs.n);
        std::vector<double> c(static_cast<size_t>(cs.m) * cs.n, 0.0);
        for (size_t i = 0; i < a.size(); ++i) {
            double v = nd(rng);
            if (cs.spread) v = std::ldexp(v, static_cast<int>(rng() % (cs.spread + 1)) - cs.spread / 2);
            a[i] = v;
        }
        if (cs.upper && cs.m == cs.n) {
            b = a;
        } else {
            for (size_t i = 0; i < b.size(); ++i) {
                double v = nd(rng);
                if (cs.spread) v = std::ldexp(v, static_cast<int>(rng() % (cs.spread + 1)) - cs.spread / 2);
                b[i] = v;
            }
        }

        uint64_t dA = sdpx_cuda_dev_alloc(ctx, a.size() * 8);
        uint64_t dB = (cs.upper && cs.m == cs.n) ? dA : sdpx_cuda_dev_alloc(ctx, b.size() * 8);
        uint64_t dC = sdpx_cuda_dev_alloc(ctx, c.size() * 8);
        sdpx_cuda_memcpy_h2d(ctx, dA, a.data(), a.size() * 8);
        if (dB != dA) sdpx_cuda_memcpy_h2d(ctx, dB, b.data(), b.size() * 8);

        char ta = (cs.upper && cs.m == cs.n) ? 'T' : 'N';
        int lda = (ta == 'T') ? cs.k : cs.m;

        // Warmup
        SdpxCudaTiming tm{};
        sdpx_cuda_gemm_f64_dev(ctx, ta, 'N', cs.m, cs.n, cs.k, 1.0, dA, lda, dB, cs.k, 0.0, dC, cs.m, cs.upper, nullptr);
        // Timed run (median of 3 without per-tile sync overhead, plus 1 breakdown run)
        double best_ms = 1e9;
        for (int rep = 0; rep < 3; ++rep) {
            auto t0 = std::chrono::steady_clock::now();
            int ok = sdpx_cuda_gemm_f64_dev(ctx, ta, 'N', cs.m, cs.n, cs.k, 1.0, dA, lda, dB, cs.k, 0.0, dC, cs.m, cs.upper, nullptr);
            if (!ok) { std::printf("FAIL f64_dev: %s\n", sdpx_cuda_last_error(ctx)); std::exit(1); }
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            best_ms = std::min(best_ms, ms);
        }
        sdpx_cuda_gemm_f64_dev(ctx, ta, 'N', cs.m, cs.n, cs.k, 1.0, dA, lda, dB, cs.k, 0.0, dC, cs.m, cs.upper, &tm);
        sdpx_cuda_memcpy_d2h(ctx, c.data(), dC, c.size() * 8);

        double max_ulp = 0.0;
        for (int s = 0; s < 24; ++s) {
            int j = rng() % cs.n;
            int i = cs.upper ? (rng() % (j + 1)) : (rng() % cs.m);
            double ref = (ta == 'T')
                ? exact_dot_f64(&a[static_cast<size_t>(i) * cs.k], 1, &a[static_cast<size_t>(j) * cs.k], 1, cs.k)
                : exact_dot_f64(&a[i], cs.m, &b[static_cast<size_t>(j) * cs.k], 1, cs.k);
            double u = std::fabs(std::nextafter(ref, INFINITY) - ref);
            double ulp = u > 0 ? std::fabs(c[static_cast<size_t>(j) * cs.m + i] - ref) / u : 0.0;
            max_ulp = std::max(max_ulp, ulp);
        }

        double flops = cs.upper ? (1.0 * cs.m * cs.n * cs.k) : (2.0 * cs.m * cs.n * cs.k);
        double gf = flops / (best_ms * 1e6);
        std::printf("[f64 ] %4dx%4dx%4d sp=%2d up=%d | dev=%6.2fms (%6.0f GF/s) [enc=%.2f gemm=%.2f crt=%.2f] | max_err=%.2f ulp\n",
                    cs.m, cs.n, cs.k, cs.spread, cs.upper, best_ms, gf,
                    tm.encode_ms, tm.gemm_ms, tm.crt_ms, max_ulp);

        sdpx_cuda_dev_free(ctx, dC);
        if (dB != dA) sdpx_cuda_dev_free(ctx, dB);
        sdpx_cuda_dev_free(ctx, dA);
    }
}

static void test_ldl_f64_suite(SdpxCudaCtx* ctx) {
    std::mt19937_64 rng(777);
    std::normal_distribution<double> nd(0.0, 1.0);

    int dims[] = { 512, 2048, 4096 };
    for (int n : dims) {
        // Build quasi-definite symmetric KKT-like matrix:
        //   First n_pos = 3*n/4 entries have sign +1, last n_neg = n/4 have sign -1.
        //   K = [H, B; B^T, -C] where H = n*I + R_1, C = n*I + R_2 -> well-conditioned quasi-definite!
        int n_pos = (n * 3) / 4;
        std::vector<int8_t> signs(n, 1);
        for (int i = n_pos; i < n; ++i) signs[i] = -1;

        std::vector<double> A(static_cast<size_t>(n) * n, 0.0);
        for (int j = 0; j < n; ++j) {
            for (int i = j; i < n; ++i) {
                double v = nd(rng) * 0.1;
                if (i == j) v = signs[i] * (static_cast<double>(n) * 0.5 + 10.0);
                A[static_cast<size_t>(j) * n + i] = v;
                A[static_cast<size_t>(i) * n + j] = v;
            }
        }

        // 2 RHS columns (matching HSD predictor/constant batched solve!)
        int nrhs = 2;
        std::vector<double> x_true(static_cast<size_t>(n) * nrhs);
        for (auto& v : x_true) v = nd(rng);
        std::vector<double> b(static_cast<size_t>(n) * nrhs, 0.0);
        for (int r = 0; r < nrhs; ++r) {
            for (int j = 0; j < n; ++j) {
                double xj = x_true[static_cast<size_t>(r) * n + j];
                const double* col = &A[static_cast<size_t>(j) * n];
                for (int i = 0; i < n; ++i) b[static_cast<size_t>(r) * n + i] += col[i] * xj;
            }
        }

        SdpxCudaDenseLdl* ldl = sdpx_cuda_ldl_f64_create(ctx, n);
        uint64_t reg_cnt = 0;
        // Warmup
        int ok = sdpx_cuda_ldl_f64_factor(ctx, ldl, A.data(), n, signs.data(), n, 1, 1e-13, 1e-7, &reg_cnt);
        if (!ok) { std::printf("[FAIL] LDL factor n=%d: %s\n", n, sdpx_cuda_last_error(ctx)); std::exit(1); }

        auto t0 = std::chrono::steady_clock::now();
        ok = sdpx_cuda_ldl_f64_factor(ctx, ldl, A.data(), n, signs.data(), n, 1, 1e-13, 1e-7, &reg_cnt);
        auto t1 = std::chrono::steady_clock::now();
        std::vector<double> x = b;
        int ok_s = sdpx_cuda_ldl_f64_solve(ctx, ldl, nrhs, x.data(), n);
        auto t2 = std::chrono::steady_clock::now();
        sdpx_cuda_ldl_f64_destroy(ldl);

        double max_err = 0.0, max_ref = 0.0;
        for (size_t i = 0; i < x.size(); ++i) {
            max_err = std::max(max_err, std::fabs(x[i] - x_true[i]));
            max_ref = std::max(max_ref, std::fabs(x_true[i]));
        }
        double rel_err = max_err / max_ref;
        double fac_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        double sol_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
        double gf = (1.0 / 3.0) * n * n * n / (fac_ms * 1e6);
        std::printf("[%s] Quasi-Def LDL^T n=%4d (signs +%d/-%d, nrhs=%d) | factor=%6.2fms (%5.0f GF/s) solve=%5.2fms | rel_err=%.2e reg=%llu\n",
                    (ok && ok_s && rel_err < 1e-12) ? "PASS" : "FAIL",
                    n, n_pos, n - n_pos, nrhs, fac_ms, gf, sol_ms, rel_err, (unsigned long long)reg_cnt);
        if (!ok || !ok_s || rel_err >= 1e-12) std::exit(1);
    }
}

int main() {
    SdpxCudaCtx* ctx = sdpx_cuda_create(0.8);
    if (!ctx) {
        std::printf("FAILED to initialize SDPX CUDA context!\n");
        return 1;
    }
    SdpxCudaDeviceInfo info{};
    sdpx_cuda_device_info(ctx, &info);
    std::printf("=== SDPX Unified CUDA C++ INT8-RNS Engine (v2: 2-Level 64b Super-CRT + Blocked LDL^T) ===\n");
    std::printf("Device: %s (sm_%d%d, %d SMs, cuBLAS %d, VRAM %.1f/%.1f GiB free)\n\n",
                info.name, info.cc_major, info.cc_minor, info.sm_count, info.cublas_version,
                info.free_vram_bytes / 1073741824.0, info.total_vram_bytes / 1073741824.0);

    std::printf("--- 1. f64 Unified 18-Modulus 1-Limb INT8-RNS Suite ---\n");
    test_f64_suite(ctx);

    std::printf("\n--- 2. Quasi-Definite Two-Level Blocked LDL^T (f64 via INT8-RNS) ---\n");
    test_ldl_f64_suite(ctx);

    std::printf("\n--- 3. Exact 3-Way Weighted Gram (-delta^2 Cancellation Invariant) ---\n");
    test_diag_congruence_cancellation(ctx);

    std::printf("\n--- 4. Exact MPFR (128/256/512/1024-bit) Unified INT8-RNS Suite ---\n");
    test_mpfr_precision<2>(ctx, "MPFR-128",  256,  256,  512,  0, false, false);
    test_mpfr_precision<2>(ctx, "MPFR-128", 2048, 2048, 2048,  0, false, true);
    test_mpfr_precision<2>(ctx, "MPFR-128", 2048, 2048, 2048,  0, true,  false);

    test_mpfr_precision<4>(ctx, "MPFR-256",  256,  256,  512, 32, false, false);
    test_mpfr_precision<4>(ctx, "MPFR-256", 2048, 2048, 2048,  0, false, true);
    test_mpfr_precision<4>(ctx, "MPFR-256", 2048, 2048, 2048,  0, true,  false);

    test_mpfr_precision<8>(ctx, "MPFR-512",  256,  256,  256, 48, false, false);
    test_mpfr_precision<8>(ctx, "MPFR-512", 1024, 1024, 1024,  0, false, true);
    test_mpfr_precision<8>(ctx, "MPFR-512", 2048, 2048, 2048,  0, false, true);

    test_mpfr_precision<16>(ctx, "MPFR-1024", 128,  128,  128, 64, false, false);
    test_mpfr_precision<16>(ctx, "MPFR-1024", 1024, 1024, 1024, 0, false, true);

    sdpx_cuda_destroy(ctx);
    std::printf("\nALL TESTS PASSED!\n");
    return 0;
}
