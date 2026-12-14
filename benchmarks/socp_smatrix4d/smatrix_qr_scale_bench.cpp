// High-Precision Scaling & QR Ablation Benchmark for 4D Massive Scalar S-Matrix Bootstrap
// Fixes both numerical generation issues:
//   - 1024-bit MPFR guard precision (eliminates near-threshold cancellation up to N=32, L=42)
//   - Analytic elimination of z-independent terms for l > 0
//   - w = sqrt(4 - t) substitution on z in [0, 1] with high-order Gauss-Legendre (eliminates
//     the high-energy square-root branch-point error to > 50 digits)
//
// Benchmarks:
//   1. QR-preconditioned scone (default dd 106-bit) vs SDPX.rs (128-bit MPFR)
//   2. High-precision escalation: 128-bit vs 256-bit vs 512-bit across N = 14, 20, 24, 28, 32
//   3. Controlled ablation at N = 20 (512-bit):
//        - boost=0 vs boost=1
//        - native Q_3 (with 2-row compression) vs 2x2 PSD embedding inside SDPX.rs
//   4. Independent 1024-bit post-solve feasibility & objective audit on the original unboosted rows.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <fstream>
#include <limits>
#include <string>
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
    explicit Mp(mpfr_prec_t prec = 1024) { mpfr_init2(v, prec); mpfr_set_ui(v, 0, MPFR_RNDN); }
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

void encode_mpfr_wire(const mpfr_t x_in, mpfr_prec_t target_prec, int n_limbs, uint8_t *out) {
    mpfr_t x;
    mpfr_init2(x, target_prec);
    mpfr_set(x, x_in, MPFR_RNDN);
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
    mpfr_clear(x);
}

bool decode_mpfr_wire(const uint8_t *in, mpfr_prec_t src_prec, int n_limbs, mpfr_t out) {
    auto read_le_i32 = [](const uint8_t *p) -> int32_t {
        uint32_t u = 0;
        for (int i = 0; i < 4; ++i) u |= static_cast<uint32_t>(p[i]) << (8 * i);
        return static_cast<int32_t>(u);
    };
    auto read_le_i64 = [](const uint8_t *p) -> int64_t {
        uint64_t u = 0;
        for (int i = 0; i < 8; ++i) u |= static_cast<uint64_t>(p[i]) << (8 * i);
        return static_cast<int64_t>(u);
    };
    auto read_le_u64 = [](const uint8_t *p) -> uint64_t {
        uint64_t u = 0;
        for (int i = 0; i < 8; ++i) u |= static_cast<uint64_t>(p[i]) << (8 * i);
        return u;
    };
    int32_t kind = read_le_i32(in);
    int32_t abs_kind = kind < 0 ? -kind : kind;
    if (abs_kind == MPFR_ZERO_KIND) {
        mpfr_set_ui(out, 0, MPFR_RNDN);
        return true;
    }
    if (abs_kind != MPFR_REGULAR_KIND) {
        mpfr_set_nan(out);
        return false;
    }
    int64_t exp = read_le_i64(in + 4);
    std::vector<mp_limb_t> limbs(n_limbs);
    for (int i = 0; i < n_limbs; ++i) limbs[i] = static_cast<mp_limb_t>(read_le_u64(in + 12 + 8 * i));
    mpfr_t tmp;
    mpfr_custom_init_set(tmp, kind, static_cast<mpfr_exp_t>(exp), src_prec, limbs.data());
    mpfr_set(out, tmp, MPFR_RNDN);
    return mpfr_number_p(out) != 0;
}

std::string mpfr_to_dec(const mpfr_t x, int digits = 160) {
    if (mpfr_zero_p(x)) return "0";
    mpfr_exp_t exp = 0;
    char *s = mpfr_get_str(nullptr, &exp, 10, static_cast<size_t>(digits), x, MPFR_RNDN);
    std::string out;
    const char *p = s;
    if (*p == '-') { out.push_back('-'); ++p; }
    out.push_back(*p++);
    out.push_back('.');
    out.append(p);
    out.push_back('e');
    out.append(std::to_string(exp - 1));
    mpfr_free_str(s);
    return out;
}

void gauss_legendre(int n, mpfr_prec_t prec, std::vector<Mp> &nodes, std::vector<Mp> &weights) {
    nodes.assign(n, Mp(prec));
    weights.assign(n, Mp(prec));
    mpfr_t pi, x, p0, p1, p2, dp, dx, tmp, tol;
    mpfr_inits2(prec, pi, x, p0, p1, p2, dp, dx, tmp, tol, (mpfr_ptr)0);
    mpfr_const_pi(pi, MPFR_RNDN);
    mpfr_set_ui_2exp(tol, 1, -(prec - 16), MPFR_RNDN);
    int m = (n + 1) / 2;
    for (int i = 0; i < m; ++i) {
        double x0 = std::cos(M_PI * (i + 0.75) / (n + 0.5));
        mpfr_set_d(x, x0, MPFR_RNDN);
        for (int it = 0; it < 50; ++it) {
            mpfr_set_ui(p0, 1, MPFR_RNDN);
            mpfr_set(p1, x, MPFR_RNDN);
            for (int k = 2; k <= n; ++k) {
                mpfr_mul_ui(tmp, x, 2 * k - 1, MPFR_RNDN);
                mpfr_mul(tmp, tmp, p1, MPFR_RNDN);
                mpfr_mul_ui(p2, p0, k - 1, MPFR_RNDN);
                mpfr_sub(p2, tmp, p2, MPFR_RNDN);
                mpfr_div_ui(p2, p2, k, MPFR_RNDN);
                mpfr_set(p0, p1, MPFR_RNDN);
                mpfr_set(p1, p2, MPFR_RNDN);
            }
            mpfr_mul(dp, x, p1, MPFR_RNDN);
            mpfr_sub(dp, dp, p0, MPFR_RNDN);
            mpfr_mul_ui(dp, dp, n, MPFR_RNDN);
            mpfr_mul(tmp, x, x, MPFR_RNDN);
            mpfr_sub_ui(tmp, tmp, 1, MPFR_RNDN);
            mpfr_div(dp, dp, tmp, MPFR_RNDN);
            mpfr_div(dx, p1, dp, MPFR_RNDN);
            mpfr_sub(x, x, dx, MPFR_RNDN);
            if (mpfr_cmpabs(dx, tol) < 0) break;
        }
        mpfr_neg(nodes[i].v, x, MPFR_RNDN);
        mpfr_set(nodes[n - 1 - i].v, x, MPFR_RNDN);
        mpfr_mul(tmp, x, x, MPFR_RNDN);
        mpfr_ui_sub(tmp, 1, tmp, MPFR_RNDN);
        mpfr_mul(dp, dp, dp, MPFR_RNDN);
        mpfr_mul(tmp, tmp, dp, MPFR_RNDN);
        mpfr_ui_div(weights[i].v, 2, tmp, MPFR_RNDN);
        mpfr_set(weights[n - 1 - i].v, weights[i].v, MPFR_RNDN);
    }
    mpfr_clears(pi, x, p0, p1, p2, dp, dx, tmp, tol, (mpfr_ptr)0);
}

struct DiscProblem {
    int n_var = 0;
    int n_disc = 0;
    mpfr_prec_t prec = 1024;
    std::vector<Mp> c_obj;   // maximize c_obj^T x
    std::vector<Mp> disc_re; // [n_disc * n_var]
    std::vector<Mp> disc_im; // [n_disc * n_var]
};

// Single-center (s0 = 4/3, sigma = 20/3) crossing-symmetric pairwise rho-ansatz
// up to degree N (even), n_var = (N/2 + 1)^2, generated at guard_prec (1024-bit)
// with analytic constant elimination and w = sqrt(4-t) quadrature.
DiscProblem build_single_center(int N, int Lmax, int Ngrid, int Nq, mpfr_prec_t guard_prec) {
    std::vector<std::pair<int, int>> pairs;
    for (int b = 0; b <= N; ++b) {
        for (int c = b; b + c <= N; ++c) {
            pairs.push_back({b, c});
        }
    }
    const int n_var = static_cast<int>(pairs.size());
    const int n_spins = Lmax / 2 + 1;

    DiscProblem prob;
    prob.n_var = n_var;
    prob.n_disc = Ngrid * n_spins;
    prob.prec = guard_prec;
    prob.c_obj.assign(n_var, Mp(guard_prec));
    prob.disc_re.assign(static_cast<size_t>(prob.n_disc) * n_var, Mp(guard_prec));
    prob.disc_im.assign(static_cast<size_t>(prob.n_disc) * n_var, Mp(guard_prec));

    mpfr_t pi_g, sq_8_3;
    mpfr_inits2(guard_prec, pi_g, sq_8_3, (mpfr_ptr)0);
    mpfr_const_pi(pi_g, MPFR_RNDN);
    mpfr_set_ui(sq_8_3, 8, MPFR_RNDN);
    mpfr_div_ui(sq_8_3, sq_8_3, 3, MPFR_RNDN);
    mpfr_sqrt(sq_8_3, sq_8_3, MPFR_RNDN); // sqrt(4 - 4/3) = sqrt(8/3)

    // Objective: maximize -c0 = -alpha_{0,0} / (32*pi) (since rho(4/3) = 0!)
    mpfr_mul_ui(prob.c_obj[0].v, pi_g, 32, MPFR_RNDN);
    mpfr_ui_div(prob.c_obj[0].v, 1, prob.c_obj[0].v, MPFR_RNDN);
    mpfr_neg(prob.c_obj[0].v, prob.c_obj[0].v, MPFR_RNDN);

    std::vector<Mp> gl_x, gl_w;
    gauss_legendre(Nq, guard_prec, gl_x, gl_w);

    #pragma omp parallel for schedule(dynamic, 1)
    for (int k = 0; k < Ngrid; ++k) {
        mpfr_t phi, tan_half, s, sm4, sq_sm4, sq_s, rho2_s, inv32pi, prefac;
        mpfr_t w_lo, w_hi, w_mid, w_half, w, w2, z, sq_4mu, dz_dw, wt;
        mpfr_t tmp, tmp2, re_s, im_s, num, den;
        mpfr_inits2(guard_prec, phi, tan_half, s, sm4, sq_sm4, sq_s, rho2_s, inv32pi, prefac,
                    w_lo, w_hi, w_mid, w_half, w, w2, z, sq_4mu, dz_dw, wt,
                    tmp, tmp2, re_s, im_s, num, den, (mpfr_ptr)0);

        mpfr_mul_ui(phi, pi_g, 2 * k + 1, MPFR_RNDN);
        mpfr_div_ui(phi, phi, 2 * Ngrid, MPFR_RNDN);
        mpfr_div_ui(tmp, phi, 2, MPFR_RNDN);
        mpfr_tan(tan_half, tmp, MPFR_RNDN);
        mpfr_mul(sm4, tan_half, tan_half, MPFR_RNDN);
        mpfr_mul_ui(sm4, sm4, 8, MPFR_RNDN);
        mpfr_div_ui(sm4, sm4, 3, MPFR_RNDN);
        mpfr_add_ui(s, sm4, 4, MPFR_RNDN);
        mpfr_sqrt(sq_sm4, sm4, MPFR_RNDN);
        mpfr_sqrt(sq_s, s, MPFR_RNDN);
        mpfr_div(rho2_s, sq_sm4, sq_s, MPFR_RNDN);
        mpfr_mul_ui(inv32pi, pi_g, 32, MPFR_RNDN);
        mpfr_ui_div(inv32pi, 1, inv32pi, MPFR_RNDN);
        mpfr_mul(prefac, rho2_s, inv32pi, MPFR_RNDN);

        // rho(s) = e^{i phi}
        std::vector<Mp> rhos_re(N + 1, Mp(guard_prec)), rhos_im(N + 1, Mp(guard_prec));
        mpfr_set_ui(rhos_re[0].v, 1, MPFR_RNDN);
        mpfr_cos(re_s, phi, MPFR_RNDN);
        mpfr_sin(im_s, phi, MPFR_RNDN);
        for (int a = 1; a <= N; ++a) {
            mpfr_mul(tmp, rhos_re[a - 1].v, re_s, MPFR_RNDN);
            mpfr_mul(tmp2, rhos_im[a - 1].v, im_s, MPFR_RNDN);
            mpfr_sub(rhos_re[a].v, tmp, tmp2, MPFR_RNDN);
            mpfr_mul(tmp, rhos_re[a - 1].v, im_s, MPFR_RNDN);
            mpfr_mul(tmp2, rhos_im[a - 1].v, re_s, MPFR_RNDN);
            mpfr_add(rhos_im[a].v, tmp, tmp2, MPFR_RNDN);
        }

        mpfr_set_ui(w_lo, 2, MPFR_RNDN);
        mpfr_add_ui(w_hi, s, 4, MPFR_RNDN);
        mpfr_div_ui(w_hi, w_hi, 2, MPFR_RNDN);
        mpfr_sqrt(w_hi, w_hi, MPFR_RNDN);
        mpfr_add(w_mid, w_lo, w_hi, MPFR_RNDN); mpfr_div_ui(w_mid, w_mid, 2, MPFR_RNDN);
        mpfr_sub(w_half, w_hi, w_lo, MPFR_RNDN); mpfr_div_ui(w_half, w_half, 2, MPFR_RNDN);

        std::vector<Mp> I1(n_spins * (N + 1), Mp(guard_prec));
        std::vector<Mp> I2(n_spins * (N + 1) * (N + 1), Mp(guard_prec));
        std::vector<Mp> Pl(Lmax + 1, Mp(guard_prec));
        std::vector<Mp> rhot(N + 1, Mp(guard_prec)), rhou(N + 1, Mp(guard_prec));

        for (int q = 0; q < Nq; ++q) {
            mpfr_fma(w, w_half, gl_x[q].v, w_mid, MPFR_RNDN);
            mpfr_mul(w2, w, w, MPFR_RNDN);
            mpfr_sub_ui(tmp, w2, 4, MPFR_RNDN);
            mpfr_mul_ui(tmp, tmp, 2, MPFR_RNDN);
            mpfr_div(tmp, tmp, sm4, MPFR_RNDN);
            mpfr_ui_sub(z, 1, tmp, MPFR_RNDN);
            mpfr_mul_ui(dz_dw, w, 4, MPFR_RNDN);
            mpfr_div(dz_dw, dz_dw, sm4, MPFR_RNDN);
            mpfr_mul(wt, gl_w[q].v, w_half, MPFR_RNDN);
            mpfr_mul(wt, wt, dz_dw, MPFR_RNDN);

            mpfr_set_ui(Pl[0].v, 1, MPFR_RNDN);
            if (Lmax >= 1) mpfr_set(Pl[1].v, z, MPFR_RNDN);
            for (int l = 2; l <= Lmax; ++l) {
                mpfr_mul_ui(tmp, z, 2 * l - 1, MPFR_RNDN);
                mpfr_mul(tmp, tmp, Pl[l - 1].v, MPFR_RNDN);
                mpfr_mul_ui(tmp2, Pl[l - 2].v, l - 1, MPFR_RNDN);
                mpfr_sub(tmp, tmp, tmp2, MPFR_RNDN);
                mpfr_div_ui(Pl[l].v, tmp, l, MPFR_RNDN);
            }

            mpfr_add_ui(tmp, s, 4, MPFR_RNDN);
            mpfr_sub(tmp, tmp, w2, MPFR_RNDN);
            mpfr_sqrt(sq_4mu, tmp, MPFR_RNDN);

            mpfr_set_ui(rhot[0].v, 1, MPFR_RNDN);
            mpfr_set_ui(rhou[0].v, 1, MPFR_RNDN);
            mpfr_sub(num, sq_8_3, w, MPFR_RNDN); mpfr_add(den, sq_8_3, w, MPFR_RNDN);
            mpfr_div(rhot[1].v, num, den, MPFR_RNDN);
            mpfr_sub(num, sq_8_3, sq_4mu, MPFR_RNDN); mpfr_add(den, sq_8_3, sq_4mu, MPFR_RNDN);
            mpfr_div(rhou[1].v, num, den, MPFR_RNDN);
            for (int a = 2; a <= N; ++a) {
                mpfr_mul(rhot[a].v, rhot[a - 1].v, rhot[1].v, MPFR_RNDN);
                mpfr_mul(rhou[a].v, rhou[a - 1].v, rhou[1].v, MPFR_RNDN);
            }

            for (int li = 0; li < n_spins; ++li) {
                int l = 2 * li;
                mpfr_mul(tmp, wt, Pl[l].v, MPFR_RNDN);
                int b1 = li * (N + 1);
                int b2 = li * (N + 1) * (N + 1);
                for (int a = 1; a <= N; ++a) {
                    mpfr_add(tmp2, rhot[a].v, rhou[a].v, MPFR_RNDN);
                    mpfr_mul_ui(tmp2, tmp2, 2, MPFR_RNDN);
                    mpfr_fma(I1[b1 + a].v, tmp, tmp2, I1[b1 + a].v, MPFR_RNDN);
                    for (int b = a; a + b <= N; ++b) {
                        mpfr_mul(tmp2, rhot[a].v, rhou[b].v, MPFR_RNDN);
                        if (a != b) mpfr_fma(tmp2, rhot[b].v, rhou[a].v, tmp2, MPFR_RNDN);
                        mpfr_mul_ui(tmp2, tmp2, 2, MPFR_RNDN);
                        mpfr_fma(I2[b2 + a * (N + 1) + b].v, tmp, tmp2, I2[b2 + a * (N + 1) + b].v, MPFR_RNDN);
                    }
                }
            }
        }

        for (int li = 0; li < n_spins; ++li) {
            size_t row_off = static_cast<size_t>(k * n_spins + li) * n_var;
            for (int j = 0; j < n_var; ++j) {
                int b = pairs[j].first, c = pairs[j].second;
                mpfr_set_ui(re_s, 0, MPFR_RNDN);
                mpfr_set_ui(im_s, 0, MPFR_RNDN);
                if (b == 0 && c == 0) {
                    if (li == 0) mpfr_set_ui(re_s, 2, MPFR_RNDN);
                } else if (b == 0) {
                    mpfr_set(re_s, I1[li * (N + 1) + c].v, MPFR_RNDN);
                    if (li == 0) {
                        mpfr_mul_ui(tmp, rhos_re[c].v, 2, MPFR_RNDN);
                        mpfr_add(re_s, re_s, tmp, MPFR_RNDN);
                        mpfr_mul_ui(im_s, rhos_im[c].v, 2, MPFR_RNDN);
                    }
                } else {
                    const auto &I1_c = I1[li * (N + 1) + c].v;
                    mpfr_mul(re_s, rhos_re[b].v, I1_c, MPFR_RNDN);
                    mpfr_mul(im_s, rhos_im[b].v, I1_c, MPFR_RNDN);
                    if (b != c) {
                        const auto &I1_b = I1[li * (N + 1) + b].v;
                        mpfr_fma(re_s, rhos_re[c].v, I1_b, re_s, MPFR_RNDN);
                        mpfr_fma(im_s, rhos_im[c].v, I1_b, im_s, MPFR_RNDN);
                    }
                    mpfr_add(re_s, re_s, I2[li * (N + 1) * (N + 1) + b * (N + 1) + c].v, MPFR_RNDN);
                }
                mpfr_mul(prob.disc_re[row_off + j].v, re_s, prefac, MPFR_RNDN);
                mpfr_mul(prob.disc_im[row_off + j].v, im_s, prefac, MPFR_RNDN);
            }
        }
        mpfr_clears(phi, tan_half, s, sm4, sq_sm4, sq_s, rho2_s, inv32pi, prefac,
                    w_lo, w_hi, w_mid, w_half, w, w2, z, sq_4mu, dz_dw, wt,
                    tmp, tmp2, re_s, im_s, num, den, (mpfr_ptr)0);
    }
    mpfr_clears(pi_g, sq_8_3, (mpfr_ptr)0);
    return prob;
}

// High-precision Modified Gram-Schmidt QR (2-pass reorthogonalization) on the
// 2*n_disc x n_var matrix M = [disc_re; disc_im]: M = Q * R, replacing M -> Q
// and c_obj -> R^{-T} c_obj so the optimization problem is mathematically identical
// with orthonormal columns (condition number ~ 1).
DiscProblem qr_precondition(const DiscProblem &src) {
    const int n = src.n_var;
    const int m = src.n_disc;
    const int rows = 2 * m;
    const mpfr_prec_t prec = src.prec;

    // Column-major storage Q[j * rows + i]
    std::vector<Mp> Q(static_cast<size_t>(n) * rows, Mp(prec));
    for (int d = 0; d < m; ++d) {
        for (int j = 0; j < n; ++j) {
            mpfr_set(Q[static_cast<size_t>(j) * rows + 2 * d].v, src.disc_re[static_cast<size_t>(d) * n + j].v, MPFR_RNDN);
            mpfr_set(Q[static_cast<size_t>(j) * rows + 2 * d + 1].v, src.disc_im[static_cast<size_t>(d) * n + j].v, MPFR_RNDN);
        }
    }
    // Upper-triangular R[i * n + j] (i <= j)
    std::vector<Mp> R(static_cast<size_t>(n) * n, Mp(prec));

    mpfr_t dot, norm, inv_n;
    mpfr_inits2(prec, dot, norm, inv_n, (mpfr_ptr)0);
    const int nthreads = omp_get_max_threads();
    std::vector<Mp> partial_dots(nthreads, Mp(prec));

    for (int j = 0; j < n; ++j) {
        size_t col_j = static_cast<size_t>(j) * rows;
        for (int pass = 0; pass < 2; ++pass) {
            for (int i = 0; i < j; ++i) {
                size_t col_i = static_cast<size_t>(i) * rows;
                #pragma omp parallel if(rows >= 2048)
                {
                    int tid = omp_get_thread_num();
                    mpfr_set_ui(partial_dots[tid].v, 0, MPFR_RNDN);
                    #pragma omp for schedule(static)
                    for (int r = 0; r < rows; ++r) {
                        mpfr_fma(partial_dots[tid].v, Q[col_i + r].v, Q[col_j + r].v, partial_dots[tid].v, MPFR_RNDN);
                    }
                }
                mpfr_set_ui(dot, 0, MPFR_RNDN);
                for (int t = 0; t < nthreads; ++t) mpfr_add(dot, dot, partial_dots[t].v, MPFR_RNDN);
                mpfr_add(R[static_cast<size_t>(i) * n + j].v, R[static_cast<size_t>(i) * n + j].v, dot, MPFR_RNDN);
                mpfr_neg(dot, dot, MPFR_RNDN);
                #pragma omp parallel for schedule(static) if(rows >= 2048)
                for (int r = 0; r < rows; ++r) {
                    mpfr_fma(Q[col_j + r].v, dot, Q[col_i + r].v, Q[col_j + r].v, MPFR_RNDN);
                }
            }
        }
        #pragma omp parallel if(rows >= 2048)
        {
            int tid = omp_get_thread_num();
            mpfr_set_ui(partial_dots[tid].v, 0, MPFR_RNDN);
            #pragma omp for schedule(static)
            for (int r = 0; r < rows; ++r) {
                mpfr_fma(partial_dots[tid].v, Q[col_j + r].v, Q[col_j + r].v, partial_dots[tid].v, MPFR_RNDN);
            }
        }
        mpfr_set_ui(norm, 0, MPFR_RNDN);
        for (int t = 0; t < nthreads; ++t) mpfr_add(norm, norm, partial_dots[t].v, MPFR_RNDN);
        mpfr_sqrt(norm, norm, MPFR_RNDN);
        mpfr_set(R[static_cast<size_t>(j) * n + j].v, norm, MPFR_RNDN);
        mpfr_ui_div(inv_n, 1, norm, MPFR_RNDN);
        #pragma omp parallel for schedule(static) if(rows >= 2048)
        for (int r = 0; r < rows; ++r) mpfr_mul(Q[col_j + r].v, Q[col_j + r].v, inv_n, MPFR_RNDN);
    }

    // Solve R^T c_new = c_obj (forward substitution)
    DiscProblem dst;
    dst.n_var = n; dst.n_disc = m; dst.prec = prec;
    dst.c_obj.assign(n, Mp(prec));
    dst.disc_re.assign(static_cast<size_t>(m) * n, Mp(prec));
    dst.disc_im.assign(static_cast<size_t>(m) * n, Mp(prec));
    for (int i = 0; i < n; ++i) {
        mpfr_set(dot, src.c_obj[i].v, MPFR_RNDN);
        for (int k = 0; k < i; ++k) {
            mpfr_t neg_r; mpfr_init2(neg_r, prec);
            mpfr_neg(neg_r, R[static_cast<size_t>(k) * n + i].v, MPFR_RNDN);
            mpfr_fma(dot, neg_r, dst.c_obj[k].v, dot, MPFR_RNDN);
            mpfr_clear(neg_r);
        }
        mpfr_div(dst.c_obj[i].v, dot, R[static_cast<size_t>(i) * n + i].v, MPFR_RNDN);
    }
    for (int d = 0; d < m; ++d) {
        for (int j = 0; j < n; ++j) {
            mpfr_set(dst.disc_re[static_cast<size_t>(d) * n + j].v, Q[static_cast<size_t>(j) * rows + 2 * d].v, MPFR_RNDN);
            mpfr_set(dst.disc_im[static_cast<size_t>(d) * n + j].v, Q[static_cast<size_t>(j) * rows + 2 * d + 1].v, MPFR_RNDN);
        }
    }
    mpfr_clears(dot, norm, inv_n, (mpfr_ptr)0);
    return dst;
}

void write_scone_file(const DiscProblem &prob, const std::string &path) {
    std::ofstream out(path);
    out << "scone-cone-problem 3\n";
    out << "n " << prob.n_var << "\n";
    out << "objective 0";
    for (int j = 0; j < prob.n_var; ++j) out << " " << mpfr_to_dec(prob.c_obj[j].v, 160);
    out << "\n";
    for (int d = 0; d < prob.n_disc; ++d) {
        out << "U";
        size_t off = static_cast<size_t>(d) * prob.n_var;
        for (int j = 0; j < prob.n_var; ++j) {
            out << " " << mpfr_to_dec(prob.disc_re[off + j].v, 160)
                << " " << mpfr_to_dec(prob.disc_im[off + j].v, 160);
        }
        out << "\n";
    }
}

int solve_sdpx(const DiscProblem &prob, int prec_bits, int threads, int use_boost,
               int use_psd2, double gap_tol, double feas_tol, int max_iter, const std::string &tag) {
    if (prec_bits < 128 || prec_bits % 64 != 0) {
        std::fprintf(stderr, "solve_sdpx: unsupported MPFR wire precision %d (require multiple of 64 >= 128)\n", prec_bits);
        return 2;
    }
    auto t0 = Clock::now();
    (void)t0;
    const int n_limbs = prec_bits / 64;
    const size_t elem_bytes = 12 + static_cast<size_t>(n_limbs) * 8;
    const int n = prob.n_var;
    const int m = 3 * prob.n_disc;

    std::vector<int> boost_exp(prob.n_disc, 0);
    int relaxed_discs = 0;
    if (use_boost && !use_psd2) {
        for (int d = 0; d < prob.n_disc; ++d) {
            size_t off = static_cast<size_t>(d) * n;
            mpfr_exp_t max_e = -1000000;
            for (int j = 0; j < n; ++j) {
                if (!mpfr_zero_p(prob.disc_re[off + j].v))
                    max_e = std::max(max_e, mpfr_get_exp(prob.disc_re[off + j].v));
                if (!mpfr_zero_p(prob.disc_im[off + j].v))
                    max_e = std::max(max_e, mpfr_get_exp(prob.disc_im[off + j].v));
            }
            int e = 0;
            if (max_e < -2) e = static_cast<int>(max_e / 2);
            if (use_boost == 1) {
                int e_cap = -(prec_bits / 2 - 32);
                if (e_cap > 0) e_cap = 0;
                if (e < e_cap) e = e_cap;
            }
            if (e > 0) e = 0;
            boost_exp[d] = e;
            if (use_boost == 2 && -2 * e >= prec_bits - 24) relaxed_discs += 1;
        }
    }

    std::vector<uint8_t> q_buf(static_cast<size_t>(n) * elem_bytes);
    mpfr_t neg_v, one, two, zero, sq2;
    mpfr_inits2(prec_bits, neg_v, one, two, zero, sq2, (mpfr_ptr)0);
    mpfr_set_ui(one, 1, MPFR_RNDN); mpfr_set_ui(two, 2, MPFR_RNDN); mpfr_set_ui(zero, 0, MPFR_RNDN);
    mpfr_sqrt(sq2, two, MPFR_RNDN);

    for (int j = 0; j < n; ++j) {
        mpfr_neg(neg_v, prob.c_obj[j].v, MPFR_RNDN);
        encode_mpfr_wire(neg_v, prec_bits, n_limbs, q_buf.data() + static_cast<size_t>(j) * elem_bytes);
    }

    std::vector<uint8_t> b_buf(static_cast<size_t>(m) * elem_bytes);
    for (int d = 0; d < prob.n_disc; ++d) {
        if (use_psd2) {
            // 2x2 PSD svec: (2 - Im, sqrt(2)*Re, Im) >= 0 => b = (2, 0, 0), A = (Im, -sqrt(2)*Re, -Im)
            encode_mpfr_wire(two,  prec_bits, n_limbs, b_buf.data() + static_cast<size_t>(3 * d + 0) * elem_bytes);
            encode_mpfr_wire(zero, prec_bits, n_limbs, b_buf.data() + static_cast<size_t>(3 * d + 1) * elem_bytes);
            encode_mpfr_wire(zero, prec_bits, n_limbs, b_buf.data() + static_cast<size_t>(3 * d + 2) * elem_bytes);
        } else {
            encode_mpfr_wire(one,  prec_bits, n_limbs, b_buf.data() + static_cast<size_t>(3 * d + 0) * elem_bytes);
            encode_mpfr_wire(one,  prec_bits, n_limbs, b_buf.data() + static_cast<size_t>(3 * d + 1) * elem_bytes);
            encode_mpfr_wire(zero, prec_bits, n_limbs, b_buf.data() + static_cast<size_t>(3 * d + 2) * elem_bytes);
        }
    }

    std::vector<uint64_t> a_colptr(n + 1, 0);
    std::vector<uint64_t> a_rowval;
    a_rowval.reserve(static_cast<size_t>(n) * m);
    std::vector<uint8_t> a_nzval;
    a_nzval.reserve(static_cast<size_t>(n) * m * elem_bytes);

    mpfr_t c0, c1, c2, val;
    mpfr_inits2(prec_bits, c0, c1, c2, val, (mpfr_ptr)0);
    std::vector<uint8_t> enc(elem_bytes);

    for (int j = 0; j < n; ++j) {
        a_colptr[j] = a_rowval.size();
        for (int d = 0; d < prob.n_disc; ++d) {
            size_t off = static_cast<size_t>(d) * n + j;
            if (use_psd2) {
                mpfr_set(val, prob.disc_im[off].v, MPFR_RNDN);
                if (!mpfr_zero_p(val)) {
                    a_rowval.push_back(3 * d + 0);
                    encode_mpfr_wire(val, prec_bits, n_limbs, enc.data());
                    a_nzval.insert(a_nzval.end(), enc.begin(), enc.end());
                }
                mpfr_mul(val, sq2, prob.disc_re[off].v, MPFR_RNDN);
                mpfr_neg(val, val, MPFR_RNDN);
                if (!mpfr_zero_p(val)) {
                    a_rowval.push_back(3 * d + 1);
                    encode_mpfr_wire(val, prec_bits, n_limbs, enc.data());
                    a_nzval.insert(a_nzval.end(), enc.begin(), enc.end());
                }
                mpfr_neg(val, prob.disc_im[off].v, MPFR_RNDN);
                if (!mpfr_zero_p(val)) {
                    a_rowval.push_back(3 * d + 2);
                    encode_mpfr_wire(val, prec_bits, n_limbs, enc.data());
                    a_nzval.insert(a_nzval.end(), enc.begin(), enc.end());
                }
            } else {
                int e = boost_exp[d];
                if (use_boost == 2 && -2 * e >= prec_bits - 24) {
                    // Paraboloid limit: 2^{-2e} >> 1, so (2^{-2e} - 1)/(-2) and (2^{-2e} + 1)/2
                    // saturate cleanly to -2^{-2e-1} and +2^{-2e-1} (exact rho = -1, c = 0).
                    mpfr_set_si_2exp(c0, -1, -2 * e - 1, MPFR_RNDN);
                    mpfr_set_ui_2exp(c1, 1, -2 * e - 1, MPFR_RNDN);
                } else {
                    mpfr_set_ui_2exp(c0, 1, -2 * e, MPFR_RNDN);
                    mpfr_sub_ui(c0, c0, 1, MPFR_RNDN);
                    mpfr_div_si(c0, c0, -2, MPFR_RNDN);
                    mpfr_set_ui_2exp(c1, 1, -2 * e, MPFR_RNDN);
                    mpfr_add_ui(c1, c1, 1, MPFR_RNDN);
                    mpfr_div_ui(c1, c1, 2, MPFR_RNDN);
                }
                mpfr_set_si_2exp(c2, -1, -e, MPFR_RNDN);

                mpfr_mul(val, c0, prob.disc_im[off].v, MPFR_RNDN);
                if (!mpfr_zero_p(val)) {
                    a_rowval.push_back(3 * d + 0);
                    encode_mpfr_wire(val, prec_bits, n_limbs, enc.data());
                    a_nzval.insert(a_nzval.end(), enc.begin(), enc.end());
                }
                mpfr_mul(val, c1, prob.disc_im[off].v, MPFR_RNDN);
                if (!mpfr_zero_p(val)) {
                    a_rowval.push_back(3 * d + 1);
                    encode_mpfr_wire(val, prec_bits, n_limbs, enc.data());
                    a_nzval.insert(a_nzval.end(), enc.begin(), enc.end());
                }
                mpfr_mul(val, c2, prob.disc_re[off].v, MPFR_RNDN);
                if (!mpfr_zero_p(val)) {
                    a_rowval.push_back(3 * d + 2);
                    encode_mpfr_wire(val, prec_bits, n_limbs, enc.data());
                    a_nzval.insert(a_nzval.end(), enc.begin(), enc.end());
                }
            }
        }
    }
    a_colptr[n] = a_rowval.size();

    std::vector<uint64_t> p_colptr(n + 1, 0);
    sdpx_scalars empty_sc{}; empty_sc.kind = 2; empty_sc.reserved = static_cast<uint32_t>(elem_bytes);
    sdpx_csc P_csc{static_cast<uint64_t>(n), static_cast<uint64_t>(n), 0, p_colptr.data(), nullptr, empty_sc};
    sdpx_scalars q_sc{2, static_cast<uint32_t>(elem_bytes), static_cast<uint64_t>(n), nullptr, reinterpret_cast<const char *const *>(q_buf.data())};
    sdpx_scalars b_sc{2, static_cast<uint32_t>(elem_bytes), static_cast<uint64_t>(m), nullptr, reinterpret_cast<const char *const *>(b_buf.data())};
    sdpx_scalars a_sc{2, static_cast<uint32_t>(elem_bytes), static_cast<uint64_t>(a_rowval.size()), nullptr, reinterpret_cast<const char *const *>(a_nzval.data())};
    sdpx_csc A_csc{static_cast<uint64_t>(m), static_cast<uint64_t>(n), static_cast<uint64_t>(a_rowval.size()), a_colptr.data(), a_rowval.data(), a_sc};

    std::vector<sdpx_cone> cones;
    cones.reserve(prob.n_disc);
    for (int d = 0; d < prob.n_disc; ++d) {
        sdpx_cone c{};
        if (use_psd2) { c.kind = 3; c.dim = 2; } else { c.kind = 2; c.dim = 3; }
        cones.push_back(c);
    }

    char gap_str[32], feas_str[32];
    std::snprintf(gap_str, sizeof(gap_str), "%.3e", gap_tol);
    std::snprintf(feas_str, sizeof(feas_str), "%.3e", feas_tol);

    sdpx_settings settings{};
    sdpx_default_settings(&settings);
    settings.precision_bits = static_cast<uint32_t>(prec_bits);
    settings.max_threads = static_cast<uint32_t>(threads);
    settings.max_iter = static_cast<uint32_t>(max_iter);
    settings.tol_gap_abs = gap_str;
    settings.tol_gap_rel = gap_str;
    settings.tol_feas = feas_str;
    settings.verbose = 0;

    auto t1 = Clock::now();
    sdpx_handle *solver = nullptr;
    int32_t prep_err = sdpx_prepare(&P_csc, &q_sc, &A_csc, &b_sc, cones.data(), cones.size(), &settings, &solver);
    if (prep_err != 0 || !solver) {
        std::fprintf(stderr, "sdpx_prepare failed: tag=%s prec=%d err=%d\n", tag.c_str(), prec_bits, prep_err);
        mpfr_clears(neg_v, one, two, zero, sq2, c0, c1, c2, val, (mpfr_ptr)0);
        return 1;
    }
    auto t2 = Clock::now();
    int32_t solve_err = sdpx_solve(solver);
    auto t3 = Clock::now();

    sdpx_info res{};
    int32_t info_err = sdpx_get_info(solver, &res);

    // Independent 1024-bit unboosted disc feasibility & objective audit on prob
    double audit_max_viol = std::numeric_limits<double>::quiet_NaN();
    double audit_obj = std::numeric_limits<double>::quiet_NaN();
    bool wire_ok = false;
    std::string err_reason = "ok";
    if (solve_err != 0) err_reason = "solve_failed";
    else if (info_err != 0) err_reason = "info_failed";

    uint64_t wire_req = 0;
    if (solve_err == 0 && info_err == 0 &&
        sdpx_result_wire(solver, nullptr, 0, &wire_req) == 0 &&
        wire_req >= static_cast<uint64_t>(n) * elem_bytes) {
        std::vector<uint8_t> wout(wire_req);
        if (sdpx_result_wire(solver, wout.data(), wire_req, &wire_req) == 0) {
            std::vector<Mp> x_sol(n, Mp(prob.prec));
            bool all_finite = true;
            for (int j = 0; j < n; ++j) {
                if (!decode_mpfr_wire(wout.data() + static_cast<size_t>(j) * elem_bytes, prec_bits, n_limbs, x_sol[j].v)) {
                    all_finite = false;
                }
            }
            if (all_finite) {
                wire_ok = true;
                mpfr_t obj_m; mpfr_init2(obj_m, prob.prec); mpfr_set_ui(obj_m, 0, MPFR_RNDN);
                for (int j = 0; j < n; ++j) mpfr_fma(obj_m, prob.c_obj[j].v, x_sol[j].v, obj_m, MPFR_RNDN);
                audit_obj = mpfr_get_d(obj_m, MPFR_RNDN);
                mpfr_clear(obj_m);

                double max_v = -1e300;
                int nonfinite = 0;
                #pragma omp parallel for reduction(max:max_v) reduction(+:nonfinite)
                for (int d = 0; d < prob.n_disc; ++d) {
                    mpfr_t re, im, t1, t2, viol;
                    mpfr_inits2(prob.prec, re, im, t1, t2, viol, (mpfr_ptr)0);
                    mpfr_set_ui(re, 0, MPFR_RNDN);
                    mpfr_set_ui(im, 0, MPFR_RNDN);
                    size_t off = static_cast<size_t>(d) * n;
                    for (int j = 0; j < n; ++j) {
                        mpfr_fma(re, prob.disc_re[off + j].v, x_sol[j].v, re, MPFR_RNDN);
                        mpfr_fma(im, prob.disc_im[off + j].v, x_sol[j].v, im, MPFR_RNDN);
                    }
                    mpfr_mul(t1, re, re, MPFR_RNDN);
                    mpfr_fma(t1, im, im, t1, MPFR_RNDN);
                    mpfr_mul_ui(t2, im, 2, MPFR_RNDN);
                    mpfr_sub(viol, t1, t2, MPFR_RNDN);
                    if (!mpfr_number_p(viol)) {
                        nonfinite += 1;
                    } else {
                        double vd = mpfr_get_d(viol, MPFR_RNDN);
                        if (vd > max_v) max_v = vd;
                    }
                    mpfr_clears(re, im, t1, t2, viol, (mpfr_ptr)0);
                }
                if (nonfinite == 0 && std::isfinite(audit_obj) && std::isfinite(max_v)) {
                    audit_max_viol = max_v;
                }
            } else {
                err_reason = "nonfinite_wire";
            }
        } else {
            err_reason = "wire_read_failed";
        }
    } else if (err_reason == "ok") {
        err_reason = "wire_size_failed";
    }

    const bool status_ok = (res.status == 1 || res.status == 4);
    const double audit_tol = std::max(1e-8, 1e4 * feas_tol);
    const bool audit_ok = wire_ok && std::isfinite(audit_obj) && std::isfinite(audit_max_viol) &&
                          audit_max_viol <= audit_tol;
    if (err_reason == "ok" && !status_ok) err_reason = "status_not_solved";
    else if (err_reason == "ok" && !audit_ok) err_reason = "audit_failed";

    double rss = 0, hwm = 0;
    read_proc_mem_mib(rss, hwm);
    std::printf("SDPX_QR tag=%s prec=%d n_var=%d n_disc=%d boost=%d relaxed_discs=%d psd2=%d "
                "status=%u iters=%u ffi_err=%d audit_ok=%d err_reason=%s "
                "prep_s=%.4f solve_s=%.4f neg_c0=%.12f neg_c0_dual=%.12f audit_obj=%.12f "
                "pres=%.3e dres=%.3e gap_rel=%.3e audit_viol=%.3e peak_rss_mib=%.1f\n",
                tag.c_str(), prec_bits, n, prob.n_disc, use_boost, relaxed_discs, use_psd2,
                res.status, res.iterations, (solve_err != 0 ? solve_err : info_err),
                audit_ok ? 1 : 0, err_reason.c_str(),
                elapsed_sec(t1, t2), elapsed_sec(t2, t3),
                -res.objective, -res.dual_objective, audit_obj,
                res.primal_residual, res.dual_residual, res.gap_rel, audit_max_viol, hwm);
    std::fflush(stdout);
    sdpx_destroy(solver);
    mpfr_clears(neg_v, one, two, zero, sq2, c0, c1, c2, val, (mpfr_ptr)0);
    return (solve_err == 0 && info_err == 0 && status_ok && audit_ok) ? 0 : 1;
}

} // namespace

int main(int argc, char **argv) {
    int N = 20, Lmax = 30, Ngrid = 120, Nq = 96;
    int prec = 128, threads = 16, use_qr = 1, use_boost = 1, use_psd2 = 0, max_iter = 250;
    double gap_tol = 1e-12, feas_tol = -1.0;
    std::string tag = "run", dump_raw_scone = "", dump_qr_scone = "", precs_csv = "";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--n" && i + 1 < argc) N = std::atoi(argv[++i]);
        else if (a == "--lmax" && i + 1 < argc) Lmax = std::atoi(argv[++i]);
        else if (a == "--ngrid" && i + 1 < argc) Ngrid = std::atoi(argv[++i]);
        else if (a == "--nq" && i + 1 < argc) Nq = std::atoi(argv[++i]);
        else if (a == "--prec" && i + 1 < argc) prec = std::atoi(argv[++i]);
        else if (a == "--precs" && i + 1 < argc) precs_csv = argv[++i];
        else if (a == "--threads" && i + 1 < argc) threads = std::atoi(argv[++i]);
        else if (a == "--qr" && i + 1 < argc) use_qr = std::atoi(argv[++i]);
        else if (a == "--boost" && i + 1 < argc) use_boost = std::atoi(argv[++i]);
        else if (a == "--psd2" && i + 1 < argc) use_psd2 = std::atoi(argv[++i]);
        else if (a == "--max-iter" && i + 1 < argc) max_iter = std::atoi(argv[++i]);
        else if (a == "--gap" && i + 1 < argc) gap_tol = std::atof(argv[++i]);
        else if (a == "--feas" && i + 1 < argc) feas_tol = std::atof(argv[++i]);
        else if (a == "--tag" && i + 1 < argc) tag = argv[++i];
        else if (a == "--dump-raw" && i + 1 < argc) dump_raw_scone = argv[++i];
        else if (a == "--dump-qr" && i + 1 < argc) dump_qr_scone = argv[++i];
    }
    std::vector<int> prec_list;
    if (!precs_csv.empty()) {
        size_t pos = 0;
        while (pos < precs_csv.size()) {
            size_t comma = precs_csv.find(',', pos);
            std::string tok = (comma == std::string::npos) ? precs_csv.substr(pos) : precs_csv.substr(pos, comma - pos);
            if (!tok.empty()) prec_list.push_back(std::atoi(tok.c_str()));
            if (comma == std::string::npos) break;
            pos = comma + 1;
        }
    } else {
        prec_list.push_back(prec);
    }

    auto default_feas = [](int p) -> double {
        if (p <= 128) return 1e-16;
        if (p <= 256) return 1e-35;
        if (p <= 512) return 1e-50;
        return 1e-80;
    };

    for (int p : prec_list) {
        if (p < 128 || p % 64 != 0) {
            std::fprintf(stderr, "invalid --prec/--precs entry %d (require multiple of 64 >= 128)\n", p);
            return 2;
        }
    }

    omp_set_num_threads(threads);
    auto tg0 = Clock::now();
    DiscProblem raw = build_single_center(N, Lmax, Ngrid, Nq, 1024);
    auto tg1 = Clock::now();
    std::printf("GEN_QR tag=%s N=%d Lmax=%d Ngrid=%d Nq=%d n_var=%d n_disc=%d gen_s=%.3f\n",
                tag.c_str(), N, Lmax, Ngrid, Nq, raw.n_var, raw.n_disc, elapsed_sec(tg0, tg1));
    std::fflush(stdout);
    if (!dump_raw_scone.empty()) write_scone_file(raw, dump_raw_scone);
    int any_fail = 0;
    if (use_qr) {
        auto tq0 = Clock::now();
        DiscProblem qr = qr_precondition(raw);
        auto tq1 = Clock::now();
        std::printf("QR_DONE tag=%s qr_s=%.3f\n", tag.c_str(), elapsed_sec(tq0, tq1));
        std::fflush(stdout);
        if (!dump_qr_scone.empty()) write_scone_file(qr, dump_qr_scone);
        for (int p : prec_list) {
            double ft = (feas_tol > 0.0) ? feas_tol : default_feas(p);
            std::string t = (prec_list.size() > 1) ? (tag + "_p" + std::to_string(p)) : tag;
            if (solve_sdpx(qr, p, threads, use_boost, use_psd2, gap_tol, ft, max_iter, t) != 0) {
                any_fail = 1;
            }
        }
    } else {
        for (int p : prec_list) {
            double ft = (feas_tol > 0.0) ? feas_tol : default_feas(p);
            std::string t = (prec_list.size() > 1) ? (tag + "_p" + std::to_string(p)) : tag;
            if (solve_sdpx(raw, p, threads, use_boost, use_psd2, gap_tol, ft, max_iter, t) != 0) {
                any_fail = 1;
            }
        }
    }
    return any_fail;
}
