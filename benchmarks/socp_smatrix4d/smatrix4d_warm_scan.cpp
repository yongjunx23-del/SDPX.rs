// 4D Massive Scalar Primal S-Matrix Bootstrap Benchmark Harness
// Generates identical 512-bit MPFR constraints for:
//   1. scone (native .cone format with U unitarity discs |1 + i g.a| <= 1)
//   2. SDPB  (PMP JSON with exact 2x2 real symmetric PSD embedding of each disc)
//   3. SDPX.rs (native Q_3 SecondOrderConeT(3) via C-ABI v4 binary MPFR wire,
//               both raw 512-bit and 512-bit MGS QR + 128-bit MPFR)
//
// Physics: identical real scalars m=1, s+t+u=4, s0=4/3, crossing-symmetric
// rho-series T(s,t,u) = sum_{0<=a<=b<=c, a+b+c<=N} alpha_{abc} S[rho_s^a rho_t^b rho_u^c],
// maximizing -c_0 = -(1/(32*pi)) * T(4/3, 4/3, 4/3) = -alpha_{000} / (32*pi).

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <fstream>
#include <string>
#include <tuple>
#include <vector>

#include <gmp.h>
#include <mpfr.h>
#include <omp.h>
#include "sdpx.h"

namespace {

using Clock = std::chrono::steady_clock;
double elapsed_sec(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double>(t1 - t0).count();
}

void read_proc_mem_mib(double &rss_mib, double &hwm_mib) {
    rss_mib = -1.0; hwm_mib = -1.0;
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("VmRSS:", 0) == 0) {
            long kb = 0;
            if (std::sscanf(line.c_str() + 6, "%ld", &kb) == 1) rss_mib = kb / 1024.0;
        } else if (line.rfind("VmHWM:", 0) == 0) {
            long kb = 0;
            if (std::sscanf(line.c_str() + 6, "%ld", &kb) == 1) hwm_mib = kb / 1024.0;
        }
    }
}

struct Mp {
    mpfr_t v;
    explicit Mp(mpfr_prec_t prec = 512) { mpfr_init2(v, prec); mpfr_set_ui(v, 0, MPFR_RNDN); }
    Mp(const Mp &o) { mpfr_init2(v, mpfr_get_prec(o.v)); mpfr_set(v, o.v, MPFR_RNDN); }
    Mp &operator=(const Mp &o) {
        if (this != &o) { mpfr_set_prec(v, mpfr_get_prec(o.v)); mpfr_set(v, o.v, MPFR_RNDN); }
        return *this;
    }
    Mp(Mp &&o) noexcept { mpfr_init2(v, 2); mpfr_swap(v, o.v); }
    Mp &operator=(Mp &&o) noexcept { if (this != &o) mpfr_swap(v, o.v); return *this; }
    ~Mp() { mpfr_clear(v); }
};

inline void write_le_i32(uint8_t *dst, int32_t v) {
    uint32_t u = static_cast<uint32_t>(v);
    for (int i = 0; i < 4; ++i) dst[i] = static_cast<uint8_t>((u >> (8 * i)) & 0xFFu);
}
inline void write_le_i64(uint8_t *dst, int64_t v) {
    uint64_t u = static_cast<uint64_t>(v);
    for (int i = 0; i < 8; ++i) dst[i] = static_cast<uint8_t>((u >> (8 * i)) & 0xFFu);
}
inline void write_le_u64(uint8_t *dst, uint64_t u) {
    for (int i = 0; i < 8; ++i) dst[i] = static_cast<uint8_t>((u >> (8 * i)) & 0xFFu);
}
inline int32_t read_le_i32(const uint8_t *src) {
    uint32_t u = 0;
    for (int i = 0; i < 4; ++i) u |= static_cast<uint32_t>(src[i]) << (8 * i);
    return static_cast<int32_t>(u);
}
inline int64_t read_le_i64(const uint8_t *src) {
    uint64_t u = 0;
    for (int i = 0; i < 8; ++i) u |= static_cast<uint64_t>(src[i]) << (8 * i);
    return static_cast<int64_t>(u);
}
inline uint64_t read_le_u64(const uint8_t *src) {
    uint64_t u = 0;
    for (int i = 0; i < 8; ++i) u |= static_cast<uint64_t>(src[i]) << (8 * i);
    return u;
}

void encode_mpfr_wire(const mpfr_t x, int n_limbs, uint8_t *out) {
    int32_t kind = static_cast<int32_t>(mpfr_custom_get_kind(x));
    int32_t abs_kind = kind < 0 ? -kind : kind;
    write_le_i32(out, kind);
    if (abs_kind == MPFR_REGULAR_KIND) {
        int64_t exp = static_cast<int64_t>(mpfr_custom_get_exp(x));
        write_le_i64(out + 4, exp);
        const mp_limb_t *limbs = x->_mpfr_d;
        for (int i = 0; i < n_limbs; ++i) write_le_u64(out + 12 + 8 * i, static_cast<uint64_t>(limbs[i]));
    } else {
        write_le_i64(out + 4, 0);
        std::memset(out + 12, 0, static_cast<size_t>(n_limbs) * 8);
    }
}

void decode_mpfr_wire(const uint8_t *in, int n_limbs, mpfr_t out) {
    int32_t kind = read_le_i32(in);
    int32_t abs_kind = kind < 0 ? -kind : kind;
    if (abs_kind == MPFR_REGULAR_KIND) {
        int64_t exp = read_le_i64(in + 4);
        mpfr_set_ui(out, 1, MPFR_RNDN);
        mp_limb_t *limbs = out->_mpfr_d;
        for (int i = 0; i < n_limbs; ++i) limbs[i] = static_cast<mp_limb_t>(read_le_u64(in + 12 + 8 * i));
        mpfr_set_exp(out, static_cast<mpfr_exp_t>(exp));
        if (kind < 0) mpfr_neg(out, out, MPFR_RNDN);
    } else if (abs_kind == MPFR_ZERO_KIND) {
        mpfr_set_zero(out, kind < 0 ? -1 : 1);
    } else {
        mpfr_set_nan(out);
    }
}

std::string mpfr_to_dec(const mpfr_t x, int digits = 160) {
    if (mpfr_zero_p(x)) return "0";
    char *buf = nullptr;
    mpfr_asprintf(&buf, "%.*Re", digits, x);
    std::string s(buf);
    mpfr_free_str(buf);
    return s;
}

// Compute Nq-point Gauss-Legendre nodes & weights on [-1, 1] in MPFR prec bits
void gauss_legendre_mp(int Nq, mpfr_prec_t prec, std::vector<Mp> &nodes, std::vector<Mp> &weights) {
    nodes.clear(); weights.clear();
    nodes.reserve(Nq); weights.reserve(Nq);
    for (int i = 0; i < Nq; ++i) { nodes.emplace_back(prec); weights.emplace_back(prec); }

    Mp pi(prec), x(prec), p0(prec), p1(prec), p2(prec), dp(prec), t1(prec), t2(prec);
    mpfr_const_pi(pi.v, MPFR_RNDN);

    int m = (Nq + 1) / 2;
    for (int i = 0; i < m; ++i) {
        // Initial guess cos(pi*(i + 0.75)/(Nq + 0.5))
        double guess = std::cos(M_PI * (i + 0.75) / (Nq + 0.5));
        mpfr_set_d(x.v, guess, MPFR_RNDN);
        for (int it = 0; it < 30; ++it) {
            mpfr_set_ui(p0.v, 1, MPFR_RNDN);
            mpfr_set(p1.v, x.v, MPFR_RNDN);
            for (int k = 2; k <= Nq; ++k) {
                mpfr_mul(t1.v, x.v, p1.v, MPFR_RNDN);
                mpfr_mul_ui(t1.v, t1.v, static_cast<unsigned long>(2 * k - 1), MPFR_RNDN);
                mpfr_mul_ui(t2.v, p0.v, static_cast<unsigned long>(k - 1), MPFR_RNDN);
                mpfr_sub(p2.v, t1.v, t2.v, MPFR_RNDN);
                mpfr_div_ui(p2.v, p2.v, static_cast<unsigned long>(k), MPFR_RNDN);
                mpfr_set(p0.v, p1.v, MPFR_RNDN);
                mpfr_set(p1.v, p2.v, MPFR_RNDN);
            }
            // dp = Nq * (x * p1 - p0) / (x^2 - 1)
            mpfr_mul(t1.v, x.v, p1.v, MPFR_RNDN);
            mpfr_sub(t1.v, t1.v, p0.v, MPFR_RNDN);
            mpfr_mul_ui(t1.v, t1.v, static_cast<unsigned long>(Nq), MPFR_RNDN);
            mpfr_mul(t2.v, x.v, x.v, MPFR_RNDN);
            mpfr_sub_ui(t2.v, t2.v, 1, MPFR_RNDN);
            mpfr_div(dp.v, t1.v, t2.v, MPFR_RNDN);

            mpfr_div(t1.v, p1.v, dp.v, MPFR_RNDN);
            mpfr_sub(x.v, x.v, t1.v, MPFR_RNDN);
            mpfr_abs(t1.v, t1.v, MPFR_RNDN);
            if (mpfr_zero_p(t1.v) || mpfr_get_exp(t1.v) < -(prec - 16)) break;
        }
        // w = 2 / ((1 - x^2) * dp^2)
        mpfr_mul(t1.v, x.v, x.v, MPFR_RNDN);
        mpfr_ui_sub(t1.v, 1, t1.v, MPFR_RNDN);
        mpfr_mul(t2.v, dp.v, dp.v, MPFR_RNDN);
        mpfr_mul(t1.v, t1.v, t2.v, MPFR_RNDN);
        mpfr_ui_div(t2.v, 2, t1.v, MPFR_RNDN);

        mpfr_neg(nodes[i].v, x.v, MPFR_RNDN);
        mpfr_set(nodes[Nq - 1 - i].v, x.v, MPFR_RNDN);
        mpfr_set(weights[i].v, t2.v, MPFR_RNDN);
        mpfr_set(weights[Nq - 1 - i].v, t2.v, MPFR_RNDN);
    }
}

// =============================================================================
// Mode 1: Generate 4D Massive Scalar Primal S-Matrix Files (cone + sdpb + bin)
// =============================================================================
int run_generate(int N, int Lmax, int Ngrid, int prec, int threads, const std::string &outdir) {
    auto t0 = Clock::now();
    omp_set_num_threads(threads);

    // Build exact Paulos et al. (2017) S3-symmetrized (0, b, c) basis:
    // 0 = a <= b <= c, b+c <= N (eliminates the s+t+u=4 triple-product polynomial identity,
    // guaranteeing full column rank at every truncation order N, with n_var = (N/2 + 1)^2 for even N).
    std::vector<std::tuple<int, int, int>> basis;
    for (int d = 0; d <= N; ++d) {
        int a = 0;
        for (int b = 0; b <= d; ++b) {
            int c = d - b;
            if (c >= b) basis.emplace_back(a, b, c);
        }
    }
    const int n_var = static_cast<int>(basis.size());
    const int n_spins = Lmax / 2 + 1;
    const int n_disc = Ngrid * n_spins;
    const int Nq = Lmax + 2 * N + 24; // exact quadrature for partial waves

    // Precompute Gauss-Legendre nodes/weights on [-1, 1] and Legendre P_ell(z_q)
    std::vector<Mp> z_nodes, z_weights;
    gauss_legendre_mp(Nq, prec, z_nodes, z_weights);

    // P_ell(z_q) for ell = 0..Lmax, q = 0..Nq-1
    std::vector<Mp> P_leg;
    P_leg.reserve(static_cast<size_t>(Lmax + 1) * Nq);
    for (size_t i = 0; i < static_cast<size_t>(Lmax + 1) * Nq; ++i) P_leg.emplace_back(prec);
    {
        Mp t1(prec), t2(prec);
        for (int q = 0; q < Nq; ++q) {
            mpfr_set_ui(P_leg[0 * Nq + q].v, 1, MPFR_RNDN);
            if (Lmax >= 1) mpfr_set(P_leg[1 * Nq + q].v, z_nodes[q].v, MPFR_RNDN);
            for (int ell = 2; ell <= Lmax; ++ell) {
                mpfr_mul(t1.v, z_nodes[q].v, P_leg[(ell - 1) * Nq + q].v, MPFR_RNDN);
                mpfr_mul_ui(t1.v, t1.v, static_cast<unsigned long>(2 * ell - 1), MPFR_RNDN);
                mpfr_mul_ui(t2.v, P_leg[(ell - 2) * Nq + q].v, static_cast<unsigned long>(ell - 1), MPFR_RNDN);
                mpfr_sub(t1.v, t1.v, t2.v, MPFR_RNDN);
                mpfr_div_ui(P_leg[ell * Nq + q].v, t1.v, static_cast<unsigned long>(ell), MPFR_RNDN);
            }
        }
    }

    // Output arrays: Re(g[disc][var]), Im(g[disc][var])
    // where S_ell(s) = 1 + i * g . alpha, so |1 + i g . alpha| <= 1
    std::vector<Mp> G_re(static_cast<size_t>(n_disc) * n_var, Mp(prec));
    std::vector<Mp> G_im(static_cast<size_t>(n_disc) * n_var, Mp(prec));

    Mp pi_mp(prec), sqrt_8_3(prec);
    mpfr_const_pi(pi_mp.v, MPFR_RNDN);
    mpfr_set_ui(sqrt_8_3.v, 8, MPFR_RNDN);
    mpfr_div_ui(sqrt_8_3.v, sqrt_8_3.v, 3, MPFR_RNDN);
    mpfr_sqrt(sqrt_8_3.v, sqrt_8_3.v, MPFR_RNDN);

    #pragma omp parallel for schedule(dynamic, 1)
    for (int k = 0; k < Ngrid; ++k) {
        // Chebyshev interior nodes phi_k in (0, pi)
        Mp phi(prec), half_phi(prec), tan_h(prec), s_val(prec), s_m4(prec);
        Mp pref(prec), cos_p(prec), sin_p(prec), tmp1(prec), tmp2(prec);
        mpfr_set_ui(tmp1.v, static_cast<unsigned long>(2 * k + 1), MPFR_RNDN);
        mpfr_mul(tmp1.v, tmp1.v, pi_mp.v, MPFR_RNDN);
        mpfr_div_ui(phi.v, tmp1.v, static_cast<unsigned long>(2 * Ngrid), MPFR_RNDN);

        // s(phi) = 4 + (8/3) * tan^2(phi/2)
        mpfr_div_ui(half_phi.v, phi.v, 2, MPFR_RNDN);
        mpfr_tan(tan_h.v, half_phi.v, MPFR_RNDN);
        mpfr_mul(s_m4.v, tan_h.v, tan_h.v, MPFR_RNDN);
        mpfr_mul_ui(s_m4.v, s_m4.v, 8, MPFR_RNDN);
        mpfr_div_ui(s_m4.v, s_m4.v, 3, MPFR_RNDN);
        mpfr_add_ui(s_val.v, s_m4.v, 4, MPFR_RNDN);

        // Unitarity kinematic prefactor: sqrt(s-4) / (32 * pi * sqrt(s))
        // (includes the 1/2 in f_ell = (1/2) int_{-1}^1 dz P_ell(z) T and 1/(16*pi))
        mpfr_div(tmp1.v, s_m4.v, s_val.v, MPFR_RNDN);
        mpfr_sqrt(tmp1.v, tmp1.v, MPFR_RNDN);
        mpfr_mul_ui(tmp2.v, pi_mp.v, 32, MPFR_RNDN);
        mpfr_div(pref.v, tmp1.v, tmp2.v, MPFR_RNDN);

        // Powers of rho_s = exp(i * phi) = cos(phi) + i sin(phi) for p = 0..N
        std::vector<Mp> rs_re(N + 1, Mp(prec)), rs_im(N + 1, Mp(prec));
        mpfr_set_ui(rs_re[0].v, 1, MPFR_RNDN);
        mpfr_set_ui(rs_im[0].v, 0, MPFR_RNDN);
        for (int p = 1; p <= N; ++p) {
            mpfr_mul_ui(tmp1.v, phi.v, static_cast<unsigned long>(p), MPFR_RNDN);
            mpfr_sin_cos(rs_im[p].v, rs_re[p].v, tmp1.v, MPFR_RNDN);
        }

        // For each quadrature point q, compute rho_t^p and rho_u^p (real on physical cut t,u <= 0!)
        // Since z_q is symmetric, t(z) = -(s-4)(1-z)/2 <= 0, u(z) = -(s-4)(1+z)/2 <= 0
        // For even spin ell, P_ell(z) = P_ell(-z), and T is symmetric in t <-> u!
        // We still integrate over all Nq points for complete clarity.
        std::vector<Mp> rt_pow(static_cast<size_t>(Nq) * (N + 1), Mp(prec));
        std::vector<Mp> ru_pow(static_cast<size_t>(Nq) * (N + 1), Mp(prec));
        Mp t_val(prec), u_val(prec), sq_t(prec), sq_u(prec), rt(prec), ru(prec);

        for (int q = 0; q < Nq; ++q) {
            // 4 - t = 4 + (s-4)(1 - z)/2
            mpfr_ui_sub(tmp1.v, 1, z_nodes[q].v, MPFR_RNDN);
            mpfr_mul(tmp1.v, tmp1.v, s_m4.v, MPFR_RNDN);
            mpfr_div_ui(tmp1.v, tmp1.v, 2, MPFR_RNDN);
            mpfr_add_ui(tmp1.v, tmp1.v, 4, MPFR_RNDN);
            mpfr_sqrt(sq_t.v, tmp1.v, MPFR_RNDN);
            mpfr_sub(tmp1.v, sqrt_8_3.v, sq_t.v, MPFR_RNDN);
            mpfr_add(tmp2.v, sqrt_8_3.v, sq_t.v, MPFR_RNDN);
            mpfr_div(rt.v, tmp1.v, tmp2.v, MPFR_RNDN);

            // 4 - u = 4 + (s-4)(1 + z)/2
            mpfr_add_ui(tmp1.v, z_nodes[q].v, 1, MPFR_RNDN);
            mpfr_mul(tmp1.v, tmp1.v, s_m4.v, MPFR_RNDN);
            mpfr_div_ui(tmp1.v, tmp1.v, 2, MPFR_RNDN);
            mpfr_add_ui(tmp1.v, tmp1.v, 4, MPFR_RNDN);
            mpfr_sqrt(sq_u.v, tmp1.v, MPFR_RNDN);
            mpfr_sub(tmp1.v, sqrt_8_3.v, sq_u.v, MPFR_RNDN);
            mpfr_add(tmp2.v, sqrt_8_3.v, sq_u.v, MPFR_RNDN);
            mpfr_div(ru.v, tmp1.v, tmp2.v, MPFR_RNDN);

            size_t base = static_cast<size_t>(q) * (N + 1);
            mpfr_set_ui(rt_pow[base].v, 1, MPFR_RNDN);
            mpfr_set_ui(ru_pow[base].v, 1, MPFR_RNDN);
            for (int p = 1; p <= N; ++p) {
                mpfr_mul(rt_pow[base + p].v, rt_pow[base + p - 1].v, rt.v, MPFR_RNDN);
                mpfr_mul(ru_pow[base + p].v, ru_pow[base + p - 1].v, ru.v, MPFR_RNDN);
            }
        }

        // Precompute real integrals I[sidx][p1][p2] = int_{-1}^1 dz P_{2*sidx}(z) rho_t^{p1} rho_u^{p2}
        // Only need p1 <= p2 since P_{even}(z) is even under t <-> u!
        // Store full (N+1)x(N+1) table per spin for fast lookup.
        std::vector<Mp> I_tab(static_cast<size_t>(n_spins) * (N + 1) * (N + 1), Mp(prec));
        for (int p1 = 0; p1 <= N; ++p1) {
            for (int p2 = p1; p1 + p2 <= N; ++p2) {
                std::vector<Mp> prod_w(Nq, Mp(prec));
                for (int q = 0; q < Nq; ++q) {
                    size_t base = static_cast<size_t>(q) * (N + 1);
                    mpfr_mul(tmp1.v, rt_pow[base + p1].v, ru_pow[base + p2].v, MPFR_RNDN);
                    mpfr_mul(prod_w[q].v, tmp1.v, z_weights[q].v, MPFR_RNDN);
                }
                for (int sidx = 0; sidx < n_spins; ++sidx) {
                    int ell = 2 * sidx;
                    mpfr_set_ui(tmp2.v, 0, MPFR_RNDN);
                    for (int q = 0; q < Nq; ++q) {
                        mpfr_fma(tmp2.v, P_leg[ell * Nq + q].v, prod_w[q].v, tmp2.v, MPFR_RNDN);
                    }
                    mpfr_mul(tmp2.v, tmp2.v, pref.v, MPFR_RNDN);
                    size_t idx1 = (static_cast<size_t>(sidx) * (N + 1) + p1) * (N + 1) + p2;
                    size_t idx2 = (static_cast<size_t>(sidx) * (N + 1) + p2) * (N + 1) + p1;
                    mpfr_set(I_tab[idx1].v, tmp2.v, MPFR_RNDN);
                    mpfr_set(I_tab[idx2].v, tmp2.v, MPFR_RNDN);
                }
            }
        }

        // Now assemble G_re, G_im for each spin sidx and each symmetrized basis element (a,b,c)
        // Symmetrized sum over distinct permutations of (a,b,c):
        //   if a==b==c: 1 term: (a,a,a)
        //   if a==b<c:  3 terms: (a,a,c), (a,c,a), (c,a,a)
        //   if a<b==c:  3 terms: (a,b,b), (b,a,b), (b,b,a)
        //   if a<b<c:   6 terms: all 6 perms
        for (int sidx = 0; sidx < n_spins; ++sidx) {
            int disc = k * n_spins + sidx;
            for (int v = 0; v < n_var; ++v) {
                int a, b, c;
                std::tie(a, b, c) = basis[v];
                int perms[6][3];
                int nperm = 0;
                if (a == b && b == c) {
                    perms[0][0] = a; perms[0][1] = a; perms[0][2] = a; nperm = 1;
                } else if (a == b) {
                    perms[0][0] = a; perms[0][1] = a; perms[0][2] = c;
                    perms[1][0] = a; perms[1][1] = c; perms[1][2] = a;
                    perms[2][0] = c; perms[2][1] = a; perms[2][2] = a; nperm = 3;
                } else if (b == c) {
                    perms[0][0] = a; perms[0][1] = b; perms[0][2] = b;
                    perms[1][0] = b; perms[1][1] = a; perms[1][2] = b;
                    perms[2][0] = b; perms[2][1] = b; perms[2][2] = a; nperm = 3;
                } else {
                    perms[0][0] = a; perms[0][1] = b; perms[0][2] = c;
                    perms[1][0] = a; perms[1][1] = c; perms[1][2] = b;
                    perms[2][0] = b; perms[2][1] = a; perms[2][2] = c;
                    perms[3][0] = b; perms[3][1] = c; perms[3][2] = a;
                    perms[4][0] = c; perms[4][1] = a; perms[4][2] = b;
                    perms[5][0] = c; perms[5][1] = b; perms[5][2] = a; nperm = 6;
                }
                mpfr_set_ui(tmp1.v, 0, MPFR_RNDN);
                mpfr_set_ui(tmp2.v, 0, MPFR_RNDN);
                for (int pi_idx = 0; pi_idx < nperm; ++pi_idx) {
                    int ps = perms[pi_idx][0], pt = perms[pi_idx][1], pu = perms[pi_idx][2];
                    size_t iidx = (static_cast<size_t>(sidx) * (N + 1) + pt) * (N + 1) + pu;
                    mpfr_fma(tmp1.v, rs_re[ps].v, I_tab[iidx].v, tmp1.v, MPFR_RNDN);
                    mpfr_fma(tmp2.v, rs_im[ps].v, I_tab[iidx].v, tmp2.v, MPFR_RNDN);
                }
                size_t gidx = static_cast<size_t>(disc) * n_var + v;
                mpfr_set(G_re[gidx].v, tmp1.v, MPFR_RNDN);
                mpfr_set(G_im[gidx].v, tmp2.v, MPFR_RNDN);
            }
        }
    }

    // Objective vector b for maximize b.alpha = -c_0 = -alpha_{000} / (32*pi)
    Mp b0_coeff(prec);
    mpfr_mul_ui(b0_coeff.v, pi_mp.v, 32, MPFR_RNDN);
    mpfr_si_div(b0_coeff.v, -1, b0_coeff.v, MPFR_RNDN);

    auto t_gen = Clock::now();

    // 1. Write binary dump DIR/problem.bin (canonical 512-bit MPFR wire)
    {
        const int n_limbs = prec / 64;
        const size_t stride = 12 + 8 * static_cast<size_t>(n_limbs);
        std::ofstream fb(outdir + "/problem.bin", std::ios::binary);
        uint64_t hdr[4] = {static_cast<uint64_t>(n_var), static_cast<uint64_t>(n_disc),
                           static_cast<uint64_t>(prec), static_cast<uint64_t>(stride)};
        fb.write(reinterpret_cast<const char *>(hdr), sizeof(hdr));
        std::vector<uint8_t> buf(stride);
        // b[0..n_var-1]
        encode_mpfr_wire(b0_coeff.v, n_limbs, buf.data());
        fb.write(reinterpret_cast<const char *>(buf.data()), stride);
        Mp zero_mp(prec);
        encode_mpfr_wire(zero_mp.v, n_limbs, buf.data());
        for (int v = 1; v < n_var; ++v) fb.write(reinterpret_cast<const char *>(buf.data()), stride);
        // G_re, G_im row-major (n_disc * n_var)
        std::vector<uint8_t> row_buf(static_cast<size_t>(n_var) * stride);
        for (int j = 0; j < n_disc; ++j) {
            for (int v = 0; v < n_var; ++v)
                encode_mpfr_wire(G_re[static_cast<size_t>(j) * n_var + v].v, n_limbs, row_buf.data() + v * stride);
            fb.write(reinterpret_cast<const char *>(row_buf.data()), row_buf.size());
        }
        for (int j = 0; j < n_disc; ++j) {
            for (int v = 0; v < n_var; ++v)
                encode_mpfr_wire(G_im[static_cast<size_t>(j) * n_var + v].v, n_limbs, row_buf.data() + v * stride);
            fb.write(reinterpret_cast<const char *>(row_buf.data()), row_buf.size());
        }
    }

    // 2. Write scone native cone file DIR/problem.cone
    {
        int digits = static_cast<int>(std::ceil(prec * 0.30103)) + 5;
        FILE *fc = std::fopen((outdir + "/problem.cone").c_str(), "w");
        std::fprintf(fc, "scone-cone-problem 3\n");
        std::fprintf(fc, "n %d\n", n_var);
        std::fprintf(fc, "objective 0 %s", mpfr_to_dec(b0_coeff.v, digits).c_str());
        for (int v = 1; v < n_var; ++v) std::fprintf(fc, " 0");
        std::fprintf(fc, "\n");
        for (int j = 0; j < n_disc; ++j) {
            std::fprintf(fc, "U");
            for (int v = 0; v < n_var; ++v) {
                size_t gidx = static_cast<size_t>(j) * n_var + v;
                std::fprintf(fc, " %s %s",
                             mpfr_to_dec(G_re[gidx].v, digits).c_str(),
                             mpfr_to_dec(G_im[gidx].v, digits).c_str());
            }
            std::fprintf(fc, "\n");
        }
        std::fclose(fc);
    }

    // 3. Write SDPB PMP JSON file DIR/problem_sdpb.json (exact 2x2 real symmetric PSD for each disc!)
    // Variables y = (1, alpha_0, ..., alpha_{n_var-1}) via normalization = [1, 0, ..., 0]
    // For each disc j: [[2 - Im(g.a), Re(g.a)], [Re(g.a), Im(g.a)]] >= 0
    {
        int digits = static_cast<int>(std::ceil(prec * 0.30103)) + 5;
        FILE *fj = std::fopen((outdir + "/problem_sdpb.json").c_str(), "w");
        std::fprintf(fj, "{\n  \"objective\": [\"0\", \"%s\"", mpfr_to_dec(b0_coeff.v, digits).c_str());
        for (int v = 1; v < n_var; ++v) std::fprintf(fj, ", \"0\"");
        std::fprintf(fj, "],\n  \"normalization\": [\"1\"");
        for (int v = 0; v < n_var; ++v) std::fprintf(fj, ", \"0\"");
        std::fprintf(fj, "],\n  \"PositiveMatrixWithPrefactorArray\": [\n");
        Mp neg_im(prec);
        for (int j = 0; j < n_disc; ++j) {
            std::fprintf(fj, "    {\n      \"DampedRational\": {\"base\": \"0.5\", \"constant\": \"1\", \"poles\": []},\n");
            std::fprintf(fj, "      \"polynomials\": [\n");
            // Row 0: col 0 = 2 - Im(g.a), col 1 = Re(g.a)
            std::fprintf(fj, "        [ [[\"2\"]");
            for (int v = 0; v < n_var; ++v) {
                mpfr_neg(neg_im.v, G_im[static_cast<size_t>(j) * n_var + v].v, MPFR_RNDN);
                std::fprintf(fj, ",[\"%s\"]", mpfr_to_dec(neg_im.v, digits).c_str());
            }
            std::fprintf(fj, "], [[\"0\"]");
            for (int v = 0; v < n_var; ++v) {
                std::fprintf(fj, ",[\"%s\"]", mpfr_to_dec(G_re[static_cast<size_t>(j) * n_var + v].v, digits).c_str());
            }
            std::fprintf(fj, "] ],\n");
            // Row 1: col 0 = Re(g.a), col 1 = Im(g.a)
            std::fprintf(fj, "        [ [[\"0\"]");
            for (int v = 0; v < n_var; ++v) {
                std::fprintf(fj, ",[\"%s\"]", mpfr_to_dec(G_re[static_cast<size_t>(j) * n_var + v].v, digits).c_str());
            }
            std::fprintf(fj, "], [[\"0\"]");
            for (int v = 0; v < n_var; ++v) {
                std::fprintf(fj, ",[\"%s\"]", mpfr_to_dec(G_im[static_cast<size_t>(j) * n_var + v].v, digits).c_str());
            }
            std::fprintf(fj, "] ]\n      ]\n    }%s\n", (j + 1 < n_disc) ? "," : "");
        }
        std::fprintf(fj, "  ]\n}\n");
        std::fclose(fj);
    }

    auto t_end = Clock::now();
    std::printf("GENERATED N=%d Lmax=%d Ngrid=%d prec=%d n_var=%d n_disc=%d gen_s=%.3f write_s=%.3f\n",
                N, Lmax, Ngrid, prec, n_var, n_disc, elapsed_sec(t0, t_gen), elapsed_sec(t_gen, t_end));
    return 0;
}

// =============================================================================
// Mode 2 & 3: Solve with SDPX.rs (Raw 512-bit Q_3 OR 512-bit QR + low-prec Q_3)
// =============================================================================
int run_sdpx(const std::string &indir, bool use_qr, int precision, int threads,
             const std::string &gap_str, const std::string &feas_str,
             int max_iter, int kkt_form, int preproc, bool use_boost, bool verbose) {
    auto t0 = Clock::now();
    omp_set_num_threads(threads);

    std::ifstream fb(indir + "/problem.bin", std::ios::binary);
    if (!fb) { std::fprintf(stderr, "Cannot open %s/problem.bin\n", indir.c_str()); return 1; }
    uint64_t hdr[4];
    fb.read(reinterpret_cast<char *>(hdr), sizeof(hdr));
    const int n_var = static_cast<int>(hdr[0]);
    const int n_disc = static_cast<int>(hdr[1]);
    const int in_prec = static_cast<int>(hdr[2]);
    const size_t in_stride = static_cast<size_t>(hdr[3]);
    const int in_limbs = in_prec / 64;

    std::vector<Mp> b_obj(n_var, Mp(in_prec));
    std::vector<Mp> G_re(static_cast<size_t>(n_disc) * n_var, Mp(in_prec));
    std::vector<Mp> G_im(static_cast<size_t>(n_disc) * n_var, Mp(in_prec));

    {
        std::vector<uint8_t> buf(static_cast<size_t>(n_var) * in_stride);
        fb.read(reinterpret_cast<char *>(buf.data()), buf.size());
        for (int v = 0; v < n_var; ++v) decode_mpfr_wire(buf.data() + v * in_stride, in_limbs, b_obj[v].v);
        for (int j = 0; j < n_disc; ++j) {
            fb.read(reinterpret_cast<char *>(buf.data()), buf.size());
            for (int v = 0; v < n_var; ++v) decode_mpfr_wire(buf.data() + v * in_stride, in_limbs, G_re[static_cast<size_t>(j) * n_var + v].v);
        }
        for (int j = 0; j < n_disc; ++j) {
            fb.read(reinterpret_cast<char *>(buf.data()), buf.size());
            for (int v = 0; v < n_var; ++v) decode_mpfr_wire(buf.data() + v * in_stride, in_limbs, G_im[static_cast<size_t>(j) * n_var + v].v);
        }
    }
    auto t_read = Clock::now();

    double qr_s = 0.0;
    if (use_qr) {
        // One-time high-precision Modified Gram-Schmidt QR (with 2-pass re-orthogonalization)
        // on stacked real matrix M = [G_im; -G_re] of shape (2*n_disc x n_var):
        //   M = Q R  (Q^T Q = I),  tilde_alpha = R * alpha  =>  M alpha = Q tilde_alpha
        //   objective b^T alpha = (R^{-T} b)^T tilde_alpha
        auto tq0 = Clock::now();
        const int Mrows = 2 * n_disc;
        // Store Q column-major for fast inner products & column updates
        std::vector<Mp> Q(static_cast<size_t>(n_var) * Mrows, Mp(in_prec));
        #pragma omp parallel for schedule(static)
        for (int v = 0; v < n_var; ++v) {
            size_t base = static_cast<size_t>(v) * Mrows;
            for (int j = 0; j < n_disc; ++j) {
                mpfr_set(Q[base + 2 * j].v, G_im[static_cast<size_t>(j) * n_var + v].v, MPFR_RNDN);
                mpfr_neg(Q[base + 2 * j + 1].v, G_re[static_cast<size_t>(j) * n_var + v].v, MPFR_RNDN);
            }
        }
        std::vector<Mp> R(static_cast<size_t>(n_var) * n_var, Mp(in_prec));
        for (int k = 0; k < n_var; ++k) {
            size_t ck = static_cast<size_t>(k) * Mrows;
            // 2-pass MGS against previous columns 0..k-1
            for (int pass = 0; pass < 2; ++pass) {
                for (int i = 0; i < k; ++i) {
                    size_t ci = static_cast<size_t>(i) * Mrows;
                    // dot = Q[:, i] . Q[:, k]
                    std::vector<Mp> partials(threads, Mp(in_prec));
                    #pragma omp parallel
                    {
                        int tid = omp_get_thread_num();
                        Mp acc(in_prec);
                        #pragma omp for schedule(static)
                        for (int r = 0; r < Mrows; ++r) {
                            mpfr_fma(acc.v, Q[ci + r].v, Q[ck + r].v, acc.v, MPFR_RNDN);
                        }
                        mpfr_set(partials[tid].v, acc.v, MPFR_RNDN);
                    }
                    Mp dot(in_prec);
                    for (int t = 0; t < threads; ++t) mpfr_add(dot.v, dot.v, partials[t].v, MPFR_RNDN);
                    mpfr_add(R[static_cast<size_t>(i) * n_var + k].v, R[static_cast<size_t>(i) * n_var + k].v, dot.v, MPFR_RNDN);
                    #pragma omp parallel for schedule(static)
                    for (int r = 0; r < Mrows; ++r) {
                        Mp neg_dot(in_prec);
                        mpfr_neg(neg_dot.v, dot.v, MPFR_RNDN);
                        mpfr_fma(Q[ck + r].v, neg_dot.v, Q[ci + r].v, Q[ck + r].v, MPFR_RNDN);
                    }
                }
            }
            // norm = ||Q[:, k]||_2
            std::vector<Mp> partials(threads, Mp(in_prec));
            #pragma omp parallel
            {
                int tid = omp_get_thread_num();
                Mp acc(in_prec);
                #pragma omp for schedule(static)
                for (int r = 0; r < Mrows; ++r) {
                    mpfr_fma(acc.v, Q[ck + r].v, Q[ck + r].v, acc.v, MPFR_RNDN);
                }
                mpfr_set(partials[tid].v, acc.v, MPFR_RNDN);
            }
            Mp nrm2(in_prec), nrm(in_prec), inv_nrm(in_prec);
            for (int t = 0; t < threads; ++t) mpfr_add(nrm2.v, nrm2.v, partials[t].v, MPFR_RNDN);
            mpfr_sqrt(nrm.v, nrm2.v, MPFR_RNDN);
            mpfr_set(R[static_cast<size_t>(k) * n_var + k].v, nrm.v, MPFR_RNDN);
            mpfr_ui_div(inv_nrm.v, 1, nrm.v, MPFR_RNDN);
            #pragma omp parallel for schedule(static)
            for (int r = 0; r < Mrows; ++r) {
                mpfr_mul(Q[ck + r].v, Q[ck + r].v, inv_nrm.v, MPFR_RNDN);
            }
        }
        // Solve R^T tilde_b = b_obj (forward substitution since R^T is lower triangular)
        std::vector<Mp> b_new(n_var, Mp(in_prec));
        for (int k = 0; k < n_var; ++k) {
            Mp s(b_obj[k]);
            for (int i = 0; i < k; ++i) {
                Mp neg_r(in_prec);
                mpfr_neg(neg_r.v, R[static_cast<size_t>(i) * n_var + k].v, MPFR_RNDN);
                mpfr_fma(s.v, neg_r.v, b_new[i].v, s.v, MPFR_RNDN);
            }
            mpfr_div(b_new[k].v, s.v, R[static_cast<size_t>(k) * n_var + k].v, MPFR_RNDN);
        }
        b_obj = std::move(b_new);

        // Copy Q back into G_im = Q[2*j], G_re = -Q[2*j+1]
        #pragma omp parallel for schedule(static)
        for (int v = 0; v < n_var; ++v) {
            size_t base = static_cast<size_t>(v) * Mrows;
            for (int j = 0; j < n_disc; ++j) {
                mpfr_set(G_im[static_cast<size_t>(j) * n_var + v].v, Q[base + 2 * j].v, MPFR_RNDN);
                mpfr_neg(G_re[static_cast<size_t>(j) * n_var + v].v, Q[base + 2 * j + 1].v, MPFR_RNDN);
            }
        }
        qr_s = elapsed_sec(tq0, Clock::now());
    }

    // Build native Q_3 conic problem for SDPX.rs:
    //   min (-b_obj) . alpha  s.t.  A alpha + s = b_rhs,  s in (Q_3)^{n_disc}
    //   For disc j (rows 3j, 3j+1, 3j+2), with optional exact SO+(1,1) Lorentz boost gamma_j in (0, 1]:
    //     s_{3j}   = 1 + ((gamma_j^{-2} - 1)/2) * v_j  => A_{3j}   = -((gamma_j^{-2} - 1)/2) * g_{j,im}, b_{3j}   = 1
    //     s_{3j+1} = 1 - ((gamma_j^{-2} + 1)/2) * v_j  => A_{3j+1} =  ((gamma_j^{-2} + 1)/2) * g_{j,im}, b_{3j+1} = 1
    //     s_{3j+2} = gamma_j^{-1} * u_j                => A_{3j+2} = -gamma_j^{-1} * g_{j,re},           b_{3j+2} = 0
    //   Check: s_{3j}^2 - s_{3j+1}^2 - s_{3j+2}^2 = gamma_j^{-2} * (2*v_j - v_j^2 - u_j^2) >= 0.
    //   When gamma_j = 1 (use_boost=false), row 3j is structurally zero (only 2 nonzeros per disc per var).
    std::vector<int> boost_exp(n_disc, 0);
    if (use_boost) {
        // Exact MPFR exponent-based SO+(1,1) boost: zero double underflow even at 1e-160!
        // Clamp exponent so 1 - rho^2 ~ 4 * 2^(2*exp2) retains >= 64 bits in working precision.
        const int min_exp = -(precision / 2 - 32);
        #pragma omp parallel for schedule(static)
        for (int j = 0; j < n_disc; ++j) {
            bool has_im = false, has_re = false;
            long max_exp_im = -1000000000L, max_exp_re = -1000000000L;
            for (int v = 0; v < n_var; ++v) {
                size_t gidx = static_cast<size_t>(j) * n_var + v;
                if (mpfr_regular_p(G_im[gidx].v)) {
                    long e = static_cast<long>(mpfr_get_exp(G_im[gidx].v));
                    if (!has_im || e > max_exp_im) { max_exp_im = e; has_im = true; }
                }
                if (mpfr_regular_p(G_re[gidx].v)) {
                    long e = static_cast<long>(mpfr_get_exp(G_re[gidx].v));
                    if (!has_re || e > max_exp_re) { max_exp_re = e; has_re = true; }
                }
            }
            if (!has_im && !has_re) {
                boost_exp[j] = 0;
            } else {
                long e_im_half = has_im ? ((max_exp_im >= 0) ? (max_exp_im / 2) : ((max_exp_im - 1) / 2)) : -1000000000L;
                long e_re = has_re ? max_exp_re : -1000000000L;
                long exp2 = std::max(e_im_half, e_re);
                if (exp2 >= 0) {
                    boost_exp[j] = 0;
                } else {
                    if (exp2 < min_exp) exp2 = min_exp;
                    boost_exp[j] = static_cast<int>(exp2);
                }
            }
        }
    }

    const uint64_t m_rows = 3ULL * static_cast<uint64_t>(n_disc);
    const uint64_t nnz_per_col = use_boost ? (3ULL * static_cast<uint64_t>(n_disc)) : (2ULL * static_cast<uint64_t>(n_disc));
    const uint64_t nnz = nnz_per_col * static_cast<uint64_t>(n_var);
    const int n_limbs = precision / 64;
    const size_t wire_stride = 12 + 8 * static_cast<size_t>(n_limbs);

    std::vector<uint64_t> colptr(n_var + 1);
    for (int v = 0; v <= n_var; ++v) colptr[v] = static_cast<uint64_t>(v) * nnz_per_col;
    std::vector<uint64_t> rowval(nnz);
    std::vector<uint8_t> a_wire(static_cast<size_t>(nnz) * wire_stride);
    std::vector<uint8_t> q_wire(static_cast<size_t>(n_var) * wire_stride);
    std::vector<uint8_t> b_wire(static_cast<size_t>(m_rows) * wire_stride);

    #pragma omp parallel for schedule(static)
    for (int v = 0; v < n_var; ++v) {
        Mp tmp(precision), inv_g2(precision), c0(precision), c1(precision);
        mpfr_neg(tmp.v, b_obj[v].v, MPFR_RNDN);
        encode_mpfr_wire(tmp.v, n_limbs, q_wire.data() + static_cast<size_t>(v) * wire_stride);

        uint64_t pos = colptr[v];
        for (int j = 0; j < n_disc; ++j) {
            size_t gidx = static_cast<size_t>(j) * n_var + v;
            if (!use_boost) {
                rowval[pos] = 3ULL * j + 1;
                mpfr_set(tmp.v, G_im[gidx].v, MPFR_RNDN);
                encode_mpfr_wire(tmp.v, n_limbs, a_wire.data() + static_cast<size_t>(pos) * wire_stride);
                ++pos;

                rowval[pos] = 3ULL * j + 2;
                mpfr_neg(tmp.v, G_re[gidx].v, MPFR_RNDN);
                encode_mpfr_wire(tmp.v, n_limbs, a_wire.data() + static_cast<size_t>(pos) * wire_stride);
                ++pos;
            } else {
                // Exact MPFR boost: gamma_j = 2^(e), inv_g = 2^(-e), inv_g2 = 2^(-2e)
                // c0 = -(inv_g2 - 1) / 2,  c1 = (inv_g2 + 1) / 2  (exact in MPFR!)
                int neg_e = -boost_exp[j];
                mpfr_set_ui_2exp(inv_g2.v, 1, static_cast<mpfr_exp_t>(2 * neg_e), MPFR_RNDN);
                mpfr_sub_ui(c0.v, inv_g2.v, 1, MPFR_RNDN);
                mpfr_div_2ui(c0.v, c0.v, 1, MPFR_RNDN);
                mpfr_neg(c0.v, c0.v, MPFR_RNDN);
                mpfr_add_ui(c1.v, inv_g2.v, 1, MPFR_RNDN);
                mpfr_div_2ui(c1.v, c1.v, 1, MPFR_RNDN);

                rowval[pos] = 3ULL * j;
                mpfr_mul(tmp.v, G_im[gidx].v, c0.v, MPFR_RNDN);
                encode_mpfr_wire(tmp.v, n_limbs, a_wire.data() + static_cast<size_t>(pos) * wire_stride);
                ++pos;

                rowval[pos] = 3ULL * j + 1;
                mpfr_mul(tmp.v, G_im[gidx].v, c1.v, MPFR_RNDN);
                encode_mpfr_wire(tmp.v, n_limbs, a_wire.data() + static_cast<size_t>(pos) * wire_stride);
                ++pos;

                rowval[pos] = 3ULL * j + 2;
                mpfr_mul_2ui(tmp.v, G_re[gidx].v, static_cast<unsigned long>(neg_e), MPFR_RNDN);
                mpfr_neg(tmp.v, tmp.v, MPFR_RNDN);
                encode_mpfr_wire(tmp.v, n_limbs, a_wire.data() + static_cast<size_t>(pos) * wire_stride);
                ++pos;
            }
        }
    }
    {
        Mp one_mp(precision), zero_mp(precision);
        mpfr_set_ui(one_mp.v, 1, MPFR_RNDN);
        mpfr_set_ui(zero_mp.v, 0, MPFR_RNDN);
        std::vector<uint8_t> b_one(wire_stride), b_zero(wire_stride);
        encode_mpfr_wire(one_mp.v, n_limbs, b_one.data());
        encode_mpfr_wire(zero_mp.v, n_limbs, b_zero.data());
        for (int j = 0; j < n_disc; ++j) {
            std::memcpy(b_wire.data() + static_cast<size_t>(3 * j) * wire_stride, b_one.data(), wire_stride);
            std::memcpy(b_wire.data() + static_cast<size_t>(3 * j + 1) * wire_stride, b_one.data(), wire_stride);
            std::memcpy(b_wire.data() + static_cast<size_t>(3 * j + 2) * wire_stride, b_zero.data(), wire_stride);
        }
    }
    // Free MPFR host tables before solver prepare
    b_obj.clear(); G_re.clear(); G_im.clear();

    // Disable OpenMP threads before handing control to SDPX Rayon pool
    omp_set_num_threads(1);

    sdpx_settings st;
    sdpx_default_settings(&st);
    st.precision_bits = static_cast<uint32_t>(precision);
    st.max_threads = static_cast<uint32_t>(threads);
    st.kkt_form = static_cast<uint32_t>(kkt_form);
    st.max_iter = static_cast<uint32_t>(max_iter);
    if (preproc >= 0) st.preprocessing_flags = static_cast<uint32_t>(preproc);
    st.tol_gap_rel = gap_str.c_str();
    st.tol_gap_abs = gap_str.c_str();
    st.tol_feas = feas_str.empty() ? nullptr : feas_str.c_str();
    st.verbose = verbose ? 1 : 0;

    auto make_wire = [&](uint64_t count, const uint8_t *wp) -> sdpx_scalars {
        sdpx_scalars s{};
        s.kind = 2; s.reserved = static_cast<uint32_t>(wire_stride);
        s.count = count; s.f64 = nullptr;
        s.decimal = reinterpret_cast<const char *const *>(wp);
        return s;
    };

    std::vector<uint64_t> p_colptr(n_var + 1, 0);
    sdpx_csc P{static_cast<uint64_t>(n_var), static_cast<uint64_t>(n_var), 0, p_colptr.data(), nullptr, make_wire(0, nullptr)};
    sdpx_csc A{m_rows, static_cast<uint64_t>(n_var), nnz, colptr.data(), rowval.data(), make_wire(nnz, a_wire.data())};
    sdpx_scalars q = make_wire(n_var, q_wire.data());
    sdpx_scalars b = make_wire(m_rows, b_wire.data());

    std::vector<sdpx_cone> cones(n_disc);
    for (int j = 0; j < n_disc; ++j) {
        cones[j].kind = 2; // SecondOrderConeT
        cones[j].reserved = 0;
        cones[j].dim = 3;
        cones[j].alpha = make_wire(0, nullptr);
    }

    auto t_prep0 = Clock::now();
    sdpx_handle *handle = nullptr;
    int32_t rc = sdpx_prepare(&P, &q, &A, &b, cones.data(), n_disc, &st, &handle);
    auto t_prep1 = Clock::now();
    if (rc != 0 || !handle) {
        char err[1024] = {};
        sdpx_last_error(err, sizeof(err));
        std::fprintf(stderr, "sdpx_prepare failed rc=%d: %s\n", rc, err);
        return 1;
    }
    // Free caller buffers
    {
        // keep buffers for cold/warm scan
    }
    char backend[128] = {}; uint64_t req = 0;
    sdpx_get_solver_name(handle, backend, sizeof(backend), &req);

    // 6-angle 2D boundary scan in (alpha_0, alpha_1) plane: theta_k = k * (pi / 12), k = 0..5
    // Compare Cold Start (fresh sdpx_prepare every angle) vs Warm Start (sdpx_update + sdpx_warm_start_from)
    const int n_angles = 6;
    const double dtheta = 2.0 * 3.14159265358979323846 / 180.0; // 2 degrees per step
    Mp q0_mp(precision), q1_mp(precision), pi_mp(precision), inv32pi(precision);
    mpfr_const_pi(pi_mp.v, MPFR_RNDN);
    mpfr_mul_ui(inv32pi.v, pi_mp.v, 32, MPFR_RNDN);
    mpfr_ui_div(inv32pi.v, 1, inv32pi.v, MPFR_RNDN);

    auto build_q_angle = [&](double theta, std::vector<uint8_t> &qw) {
        qw.assign(static_cast<size_t>(n_var) * wire_stride, 0);
        Mp zero_mp(precision);
        std::vector<uint8_t> zbuf(wire_stride);
        encode_mpfr_wire(zero_mp.v, n_limbs, zbuf.data());
        for (int v = 0; v < n_var; ++v)
            std::memcpy(qw.data() + static_cast<size_t>(v) * wire_stride, zbuf.data(), wire_stride);
        // minimize (cos(theta)*alpha_0 + sin(theta)*alpha_1) / (32*pi)
        mpfr_set_d(q0_mp.v, std::cos(theta), MPFR_RNDN);
        mpfr_mul(q0_mp.v, q0_mp.v, inv32pi.v, MPFR_RNDN);
        mpfr_set_d(q1_mp.v, 0.05 * std::sin(theta), MPFR_RNDN);
        mpfr_mul(q1_mp.v, q1_mp.v, inv32pi.v, MPFR_RNDN);
        encode_mpfr_wire(q0_mp.v, n_limbs, qw.data() + 0 * wire_stride);
        encode_mpfr_wire(q1_mp.v, n_limbs, qw.data() + 1 * wire_stride);
    };

    // 1. Warm-start chain (single handle, Ruiz enabled, presolve cleared for sdpx_update)
    std::printf("=== WARM_SCAN_START (n_angles=%d, step=2deg) ===\n", n_angles);
    double warm_total_s = 0.0;
    int warm_total_it = 0;
    for (int k = 0; k < n_angles; ++k) {
        double theta = k * dtheta;
        std::vector<uint8_t> qw;
        build_q_angle(theta, qw);
        sdpx_scalars qk = make_wire(n_var, qw.data());
        if (k > 0) {
            int32_t urc = sdpx_update(handle, &qk, &b);
            if (urc != 0) { char err[512]={}; sdpx_last_error(err, sizeof(err)); std::fprintf(stderr, "sdpx_update fail: %s\n", err); return 1; }
            int32_t wrc = sdpx_warm_start_from(handle, handle);
            if (wrc != 0) { char err[512]={}; sdpx_last_error(err, sizeof(err)); std::fprintf(stderr, "sdpx_warm_start_from fail: %s\n", err); return 1; }
        }
        auto ts0 = Clock::now();
        rc = sdpx_solve(handle);
        auto ts1 = Clock::now();
        sdpx_info inf{};
        sdpx_get_info(handle, &inf);
        double dt = elapsed_sec(ts0, ts1);
        warm_total_s += dt;
        warm_total_it += static_cast<int>(inf.iterations);
        std::printf("WARM k=%d deg=%.1f status=%u iters=%u solve_s=%.4f obj=%.12f gap_rel=%.3e\n",
                    k, theta * 180.0 / 3.14159265358979323846, inf.status, inf.iterations, dt, -inf.objective, inf.gap_rel);
        std::fflush(stdout);
    }
    std::printf("WARM_TOTAL iters=%d solve_s=%.4f\n", warm_total_it, warm_total_s);

    // 2. Cold-start every angle (fresh handle each angle)
    std::printf("=== COLD_SCAN_START (n_angles=%d, step=2deg) ===\n", n_angles);
    double cold_total_s = 0.0;
    int cold_total_it = 0;
    for (int k = 0; k < n_angles; ++k) {
        double theta = k * dtheta;
        std::vector<uint8_t> qw;
        build_q_angle(theta, qw);
        sdpx_scalars qk = make_wire(n_var, qw.data());
        sdpx_handle *ch = nullptr;
        int32_t prc = sdpx_prepare(&P, &qk, &A, &b, cones.data(), n_disc, &st, &ch);
        if (prc != 0 || !ch) { std::fprintf(stderr, "cold prepare fail\n"); return 1; }
        auto ts0 = Clock::now();
        sdpx_solve(ch);
        auto ts1 = Clock::now();
        sdpx_info inf{};
        sdpx_get_info(ch, &inf);
        double dt = elapsed_sec(ts0, ts1);
        cold_total_s += dt;
        cold_total_it += static_cast<int>(inf.iterations);
        std::printf("COLD k=%d deg=%.1f status=%u iters=%u solve_s=%.4f obj=%.12f gap_rel=%.3e\n",
                    k, theta * 180.0 / 3.14159265358979323846, inf.status, inf.iterations, dt, -inf.objective, inf.gap_rel);
        std::fflush(stdout);
        sdpx_destroy(ch);
    }
    std::printf("COLD_TOTAL iters=%d solve_s=%.4f speedup_time=%.2fx speedup_iter=%.2fx\n",
                cold_total_it, cold_total_s, cold_total_s / warm_total_s, static_cast<double>(cold_total_it) / warm_total_it);
    sdpx_destroy(handle);
    return 0;

    auto t_solve0 = Clock::now();
    auto t_solve1 = Clock::now();
    sdpx_info info{};
    double rss_after = 0, hwm_after = 0;

    std::printf("RESULT mode=%s prec=%d n_var=%d n_disc=%d backend=%s status=%u iters=%u "
                "read_s=%.4f qr_s=%.4f prep_s=%.4f solve_s=%.4f total_s=%.4f "
                "neg_c0=%.12f neg_c0_dual=%.12f pres=%.3e dres=%.3e gap_rel=%.3e "
                "rss_post_mib=%.1f peak_rss_mib=%.1f\n",
                use_qr ? "sdpx_qr_q3" : "sdpx_raw_q3", precision, n_var, n_disc, backend,
                info.status, info.iterations,
                elapsed_sec(t0, t_read), qr_s,
                elapsed_sec(t_prep0, t_prep1), elapsed_sec(t_solve0, t_solve1),
                qr_s + elapsed_sec(t_prep0, t_prep1) + elapsed_sec(t_solve0, t_solve1),
                -info.objective, -info.dual_objective,
                info.primal_residual, info.dual_residual, info.gap_rel,
                rss_after, hwm_after);

    // Streaming O(n_var) independent 512-bit MPFR audit against original unboosted problem.bin
    if (!use_qr) {
        uint64_t req_bytes = 0;
        if (sdpx_result_wire(handle, nullptr, 0, &req_bytes) == 0 && req_bytes >= static_cast<uint64_t>(n_var) * wire_stride) {
            std::vector<uint8_t> res_wire(req_bytes);
            if (sdpx_result_wire(handle, res_wire.data(), req_bytes, &req_bytes) == 0) {
                std::vector<Mp> alpha_sol(n_var, Mp(precision));
                for (int v = 0; v < n_var; ++v)
                    decode_mpfr_wire(res_wire.data() + static_cast<size_t>(v) * wire_stride, n_limbs, alpha_sol[v].v);
                std::ifstream fb2(indir + "/problem.bin", std::ios::binary);
                uint64_t hdr2[4];
                fb2.read(reinterpret_cast<char *>(hdr2), sizeof(hdr2));
                const size_t row_bytes = static_cast<size_t>(n_var) * in_stride;
                std::vector<uint8_t> rbuf(row_bytes), ibuf(row_bytes);
                fb2.read(reinterpret_cast<char *>(rbuf.data()), row_bytes); // b_obj
                Mp b0_chk(in_prec), obj_chk(in_prec);
                decode_mpfr_wire(rbuf.data(), in_limbs, b0_chk.v);
                mpfr_mul(obj_chk.v, b0_chk.v, alpha_sol[0].v, MPFR_RNDN);
                const std::streamoff re_base = static_cast<std::streamoff>(sizeof(hdr2) + row_bytes);
                const std::streamoff im_base = re_base + static_cast<std::streamoff>(n_disc) * static_cast<std::streamoff>(row_bytes);
                double max_viol = -1e300;
                int worst_j = -1;
                Mp gval(in_prec), re(in_prec), im(in_prec), t1(in_prec), t2(in_prec), viol(in_prec);
                for (int j = 0; j < n_disc; ++j) {
                    fb2.seekg(re_base + static_cast<std::streamoff>(j) * static_cast<std::streamoff>(row_bytes));
                    fb2.read(reinterpret_cast<char *>(rbuf.data()), row_bytes);
                    fb2.seekg(im_base + static_cast<std::streamoff>(j) * static_cast<std::streamoff>(row_bytes));
                    fb2.read(reinterpret_cast<char *>(ibuf.data()), row_bytes);
                    mpfr_set_ui(re.v, 0, MPFR_RNDN);
                    mpfr_set_ui(im.v, 0, MPFR_RNDN);
                    for (int v = 0; v < n_var; ++v) {
                        decode_mpfr_wire(rbuf.data() + v * in_stride, in_limbs, gval.v);
                        mpfr_fma(re.v, gval.v, alpha_sol[v].v, re.v, MPFR_RNDN);
                        decode_mpfr_wire(ibuf.data() + v * in_stride, in_limbs, gval.v);
                        mpfr_fma(im.v, gval.v, alpha_sol[v].v, im.v, MPFR_RNDN);
                    }
                    mpfr_mul(t1.v, im.v, im.v, MPFR_RNDN);
                    mpfr_mul_2ui(t2.v, im.v, 1, MPFR_RNDN);
                    mpfr_sub(viol.v, t1.v, t2.v, MPFR_RNDN);
                    mpfr_fma(viol.v, re.v, re.v, viol.v, MPFR_RNDN);
                    double vd = mpfr_get_d(viol.v, MPFR_RNDN);
                    if (vd > max_viol) { max_viol = vd; worst_j = j; }
                }
                std::printf("AUDIT_512 b0_a0=%.12f max_disc_viol=%.3e worst_j=%d\n",
                            mpfr_get_d(obj_chk.v, MPFR_RNDN), max_viol, worst_j);
                std::fflush(stdout);
            }
        }
    }
    sdpx_destroy(handle);
    return 0;
}

} // namespace

int main(int argc, char **argv) {
    std::string mode = "generate";
    std::string dir = ".";
    std::string gap = "1e-12";
    std::string feas = "1e-15";
    int N = 10, Lmax = 20, Ngrid = 80, prec = 512, threads = 16, max_iter = 200, kkt = 0, preproc = -1, boost = 0, verbose = 0;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nxt = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "Missing value for %s\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        if (a == "--mode") mode = nxt();
        else if (a == "--dir") dir = nxt();
        else if (a == "--N") N = std::stoi(nxt());
        else if (a == "--Lmax") Lmax = std::stoi(nxt());
        else if (a == "--Ngrid") Ngrid = std::stoi(nxt());
        else if (a == "--prec") prec = std::stoi(nxt());
        else if (a == "--threads") threads = std::stoi(nxt());
        else if (a == "--gap") gap = nxt();
        else if (a == "--feas") feas = nxt();
        else if (a == "--max-iter") max_iter = std::stoi(nxt());
        else if (a == "--kkt") kkt = std::stoi(nxt());
        else if (a == "--preproc") preproc = std::stoi(nxt());
        else if (a == "--boost") boost = std::stoi(nxt());
        else if (a == "--verbose") verbose = std::stoi(nxt());
        else { std::fprintf(stderr, "Unknown arg %s\n", a.c_str()); return 2; }
    }

    if (mode == "generate") return run_generate(N, Lmax, Ngrid, prec, threads, dir);
    if (mode == "sdpx-raw") return run_sdpx(dir, false, prec, threads, gap, feas, max_iter, kkt, preproc, boost != 0, verbose != 0);
    if (mode == "sdpx-qr")  return run_sdpx(dir, true,  prec, threads, gap, feas, max_iter, kkt, preproc, boost != 0, verbose != 0);
    std::fprintf(stderr, "Unknown mode %s\n", mode.c_str());
    return 2;
}
