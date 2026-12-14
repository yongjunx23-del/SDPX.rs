// Multi-Wavelet Primal 4D Massive Scalar S-Matrix Bootstrap Benchmark
// Implements the regular (alpha_th = 0) branch of Eq. (A2) and Appendix A.1 of
// Elias Miro, Guerrieri, Gumus, arXiv:2605.06613:
//   - 8 wavelet centers Sigma = {20/3, 10, 20, 30, 40, 50, 60, 86}
//   - N_sigma = N_max (sigma = 20/3), N_max - 2 (other centers)
//   - Even-spin partial-wave unitarity discs (l = 0, 2, ..., L_max, N_grid = 300)
//   - Subtracted positivity linear constraints (Eq. A7, 10 exact decimal t values)
//   - Multi-panel geometric w = sqrt(4-t) Gauss-Legendre quadrature so every
//     subpanel maintains Bernstein ellipse rho > 5.8 uniformly across all energies
//
// Outputs identical problem to:
//   - SDPX.rs (native Q_3 + NonnegativeCone via C-ABI v4, with exact QR/raw audit)
//   - scone   (.cone file with U unitarity discs + L linear inequalities)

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
    explicit Mp(mpfr_prec_t prec = 768) { mpfr_init2(v, prec); mpfr_set_ui(v, 0, MPFR_RNDN); }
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
        // Reject NaN, Inf, or unknown wire kinds explicitly.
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

// Compute Gauss-Legendre nodes/weights on [-1, 1] at prec bits.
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
        for (int it = 0; it < 40; ++it) {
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
            // dp = n * (x*p1 - p0) / (x^2 - 1)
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
        // w = 2 / ((1 - x^2) * dp^2)
        mpfr_mul(tmp, x, x, MPFR_RNDN);
        mpfr_ui_sub(tmp, 1, tmp, MPFR_RNDN);
        mpfr_mul(dp, dp, dp, MPFR_RNDN);
        mpfr_mul(tmp, tmp, dp, MPFR_RNDN);
        mpfr_ui_div(weights[i].v, 2, tmp, MPFR_RNDN);
        mpfr_set(weights[n - 1 - i].v, weights[i].v, MPFR_RNDN);
    }
    mpfr_clears(pi, x, p0, p1, p2, dp, dx, tmp, tol, (mpfr_ptr)0);
}

struct BasisTerm {
    int kind;   // 0 = const 1, 1 = single rho_sigma^a(s)+t+u, 2 = pair rho_sigma^a(s)rho_sigma^b(t)+cyc
    int sig_idx;
    int a, b;
};

struct Problem {
    int n_var = 0;
    int n_disc = 0;
    int n_lin = 0;
    mpfr_prec_t prec = 1024;
    std::vector<Mp> c_obj;     // maximize c_obj^T alpha (= -c_{0,0})
    std::vector<Mp> disc_re;   // [n_disc * n_var]: Re(rho_2(s) * f_l(s))
    std::vector<Mp> disc_im;   // [n_disc * n_var]: Im(rho_2(s) * f_l(s))
    std::vector<Mp> lin_row;   // [n_lin * n_var]: subtracted positivity row >= 0
};

// Build Appendix A1 of arXiv:2605.06613 at guard_prec bits.
Problem build_2605_problem(int Nmax, int Lmax, int Ngrid, int Nq, mpfr_prec_t guard_prec) {
    // 8 centers Sigma = {20/3, 10, 20, 30, 40, 50, 60, 86}
    const int n_sig = 8;
    std::vector<Mp> sigma(n_sig, Mp(guard_prec));
    std::vector<Mp> sqrt_sig_m4(n_sig, Mp(guard_prec));
    mpfr_set_ui(sigma[0].v, 20, MPFR_RNDN);
    mpfr_div_ui(sigma[0].v, sigma[0].v, 3, MPFR_RNDN);
    const unsigned long sig_ints[7] = {10, 20, 30, 40, 50, 60, 86};
    for (int i = 0; i < 7; ++i) mpfr_set_ui(sigma[i + 1].v, sig_ints[i], MPFR_RNDN);
    for (int i = 0; i < n_sig; ++i) {
        mpfr_sub_ui(sqrt_sig_m4[i].v, sigma[i].v, 4, MPFR_RNDN);
        mpfr_sqrt(sqrt_sig_m4[i].v, sqrt_sig_m4[i].v, MPFR_RNDN);
    }

    std::vector<BasisTerm> basis;
    basis.push_back({0, 0, 0, 0}); // constant 1
    for (int si = 0; si < n_sig; ++si) {
        int Ns = (si == 0) ? Nmax : std::max(0, Nmax - 2);
        for (int a = 1; a <= Ns; ++a) {
            basis.push_back({1, si, a, 0});
        }
        for (int a = 1; a <= Ns; ++a) {
            for (int b = a; a + b <= Ns; ++b) {
                basis.push_back({2, si, a, b});
            }
        }
    }

    const int n_var = static_cast<int>(basis.size());
    const int n_spins = Lmax / 2 + 1;
    const int n_tpos = 10;
    const char *t_pos_strs[10] = {
        "0.27", "1", "2", "3", "3.73",
        "3.99994", "3.99996", "3.99998", "3.99999", "4"
    };

    Problem prob;
    prob.n_var = n_var;
    prob.n_disc = Ngrid * n_spins;
    prob.n_lin = Ngrid * n_tpos;
    prob.prec = guard_prec;
    prob.c_obj.assign(n_var, Mp(guard_prec));
    prob.disc_re.assign(static_cast<size_t>(prob.n_disc) * n_var, Mp(guard_prec));
    prob.disc_im.assign(static_cast<size_t>(prob.n_disc) * n_var, Mp(guard_prec));
    prob.lin_row.assign(static_cast<size_t>(prob.n_lin) * n_var, Mp(guard_prec));

    // Objective: maximize -c_{0,0} = -T(4/3, 4/3, 4/3) / (32*pi)
    {
        mpfr_t pi, inv32pi, s0, sq4ms0, num, den, r, ra, rb, val;
        mpfr_inits2(guard_prec, pi, inv32pi, s0, sq4ms0, num, den, r, ra, rb, val, (mpfr_ptr)0);
        mpfr_const_pi(pi, MPFR_RNDN);
        mpfr_mul_ui(inv32pi, pi, 32, MPFR_RNDN);
        mpfr_ui_div(inv32pi, 1, inv32pi, MPFR_RNDN);
        mpfr_set_ui(s0, 4, MPFR_RNDN); mpfr_div_ui(s0, s0, 3, MPFR_RNDN);
        mpfr_ui_sub(sq4ms0, 4, s0, MPFR_RNDN); mpfr_sqrt(sq4ms0, sq4ms0, MPFR_RNDN);

        std::vector<Mp> rho_s0(n_sig, Mp(guard_prec));
        for (int si = 0; si < n_sig; ++si) {
            mpfr_sub(num, sqrt_sig_m4[si].v, sq4ms0, MPFR_RNDN);
            mpfr_add(den, sqrt_sig_m4[si].v, sq4ms0, MPFR_RNDN);
            mpfr_div(rho_s0[si].v, num, den, MPFR_RNDN);
        }
        for (int j = 0; j < n_var; ++j) {
            const auto &bt = basis[j];
            if (bt.kind == 0) {
                mpfr_set_ui(val, 1, MPFR_RNDN);
            } else if (bt.kind == 1) {
                mpfr_pow_ui(ra, rho_s0[bt.sig_idx].v, bt.a, MPFR_RNDN);
                mpfr_mul_ui(val, ra, 3, MPFR_RNDN);
            } else {
                mpfr_pow_ui(ra, rho_s0[bt.sig_idx].v, bt.a + bt.b, MPFR_RNDN);
                mpfr_mul_ui(val, ra, (bt.a == bt.b) ? 3 : 6, MPFR_RNDN);
            }
            mpfr_mul(val, val, inv32pi, MPFR_RNDN);
            mpfr_neg(prob.c_obj[j].v, val, MPFR_RNDN);
        }
        mpfr_clears(pi, inv32pi, s0, sq4ms0, num, den, r, ra, rb, val, (mpfr_ptr)0);
    }

    // Gauss-Legendre on [-1, 1] mapped to w in [2, sqrt((s+4)/2)] for z in [0, 1].
    std::vector<Mp> gl_x, gl_w;
    gauss_legendre(Nq, guard_prec, gl_x, gl_w);

    mpfr_t pi_g;
    mpfr_init2(pi_g, guard_prec);
    mpfr_const_pi(pi_g, MPFR_RNDN);

    // Parallel over energy grid points k = 0..Ngrid-1
    #pragma omp parallel for schedule(dynamic, 1)
    for (int k = 0; k < Ngrid; ++k) {
        mpfr_t phi, tan_half, s, sm4, sq_sm4, sq_s, rho2_s, inv32pi, prefac;
        mpfr_t w_lo, w_hi, w_mid, w_half, w, w2, z, u_val, sq_4mu, dz_dw, wt;
        mpfr_t tmp, tmp2, re_s, im_s, num, den;
        mpfr_inits2(guard_prec, phi, tan_half, s, sm4, sq_sm4, sq_s, rho2_s, inv32pi, prefac,
                    w_lo, w_hi, w_mid, w_half, w, w2, z, u_val, sq_4mu, dz_dw, wt,
                    tmp, tmp2, re_s, im_s, num, den, (mpfr_ptr)0);

        // s(phi_k) = 4 + (8/3) * tan^2(phi_k / 2), phi_k = (2k+1)*pi / (2*Ngrid)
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
        mpfr_div(rho2_s, sq_sm4, sq_s, MPFR_RNDN); // sqrt((s-4)/s)

        mpfr_mul_ui(inv32pi, pi_g, 32, MPFR_RNDN);
        mpfr_ui_div(inv32pi, 1, inv32pi, MPFR_RNDN);
        // prefac = rho2_s / (32*pi) (since f_l = (1/(32*pi)) int_{-1}^1 P_l(z) T dz, and disc uses rho2_s * f_l)
        mpfr_mul(prefac, rho2_s, inv32pi, MPFR_RNDN);

        // Precompute rho_sigma^a(s) = (cos(a*theta), sin(a*theta)) for each center
        std::vector<std::vector<Mp>> rhos_re(n_sig), rhos_im(n_sig);
        for (int si = 0; si < n_sig; ++si) {
            int Ns = (si == 0) ? Nmax : std::max(0, Nmax - 2);
            rhos_re[si].assign(Ns + 1, Mp(guard_prec));
            rhos_im[si].assign(Ns + 1, Mp(guard_prec));
            mpfr_set_ui(rhos_re[si][0].v, 1, MPFR_RNDN);
            mpfr_set_ui(rhos_im[si][0].v, 0, MPFR_RNDN);
            // rho_sigma(s) = (a + i b)/(a - i b) = (a^2 - b^2 + 2 i a b)/(a^2 + b^2)
            mpfr_mul(tmp, sqrt_sig_m4[si].v, sqrt_sig_m4[si].v, MPFR_RNDN); // a^2 = sigma - 4
            mpfr_add(den, tmp, sm4, MPFR_RNDN); // a^2 + b^2
            mpfr_sub(num, tmp, sm4, MPFR_RNDN); // a^2 - b^2
            mpfr_div(re_s, num, den, MPFR_RNDN);
            mpfr_mul(num, sqrt_sig_m4[si].v, sq_sm4, MPFR_RNDN);
            mpfr_mul_ui(num, num, 2, MPFR_RNDN);
            mpfr_div(im_s, num, den, MPFR_RNDN);
            for (int a = 1; a <= Ns; ++a) {
                mpfr_mul(tmp, rhos_re[si][a - 1].v, re_s, MPFR_RNDN);
                mpfr_mul(tmp2, rhos_im[si][a - 1].v, im_s, MPFR_RNDN);
                mpfr_sub(rhos_re[si][a].v, tmp, tmp2, MPFR_RNDN);
                mpfr_mul(tmp, rhos_re[si][a - 1].v, im_s, MPFR_RNDN);
                mpfr_mul(tmp2, rhos_im[si][a - 1].v, re_s, MPFR_RNDN);
                mpfr_add(rhos_im[si][a].v, tmp, tmp2, MPFR_RNDN);
            }
        }

        // Quadrature on z in [0, 1] via w = sqrt(4 - t) in [2, sqrt((s+4)/2)].
        // To keep the Bernstein ellipse parameter rho > 5.8 uniformly even at
        // extreme energies s >> 4 (where the pole at w = -sqrt(sigma-4) sits
        // close to w_lo = 2 relative to w_hi = sqrt((s+4)/2)), partition
        // [w_lo, w_hi] into geometric doubling panels [w_a, min(2*w_a, w_hi)].
        mpfr_set_ui(w_lo, 2, MPFR_RNDN);
        mpfr_add_ui(w_hi, s, 4, MPFR_RNDN);
        mpfr_div_ui(w_hi, w_hi, 2, MPFR_RNDN);
        mpfr_sqrt(w_hi, w_hi, MPFR_RNDN);
        std::vector<Mp> panel_edges;
        {
            Mp edge(guard_prec);
            mpfr_set(edge.v, w_lo, MPFR_RNDN);
            panel_edges.push_back(edge);
            while (mpfr_cmp(edge.v, w_hi) < 0) {
                mpfr_mul_ui(edge.v, edge.v, 2, MPFR_RNDN);
                if (mpfr_cmp(edge.v, w_hi) > 0) mpfr_set(edge.v, w_hi, MPFR_RNDN);
                panel_edges.push_back(edge);
            }
        }

        // Accumulate:
        //   I1[si][l_idx][a] = int_{-1}^1 P_l(z) (rho_s(t)^a + rho_s(u)^a) dz
        //   I2[si][l_idx][a][b] = int_{-1}^1 P_l(z) rho_s(t)^a rho_s(u)^b dz (symmetrized over t<->u)
        std::vector<std::vector<Mp>> I1(n_sig);
        std::vector<std::vector<Mp>> I2(n_sig);
        std::vector<int> Ns_arr(n_sig);
        for (int si = 0; si < n_sig; ++si) {
            Ns_arr[si] = (si == 0) ? Nmax : std::max(0, Nmax - 2);
            I1[si].assign(n_spins * (Ns_arr[si] + 1), Mp(guard_prec));
            I2[si].assign(n_spins * (Ns_arr[si] + 1) * (Ns_arr[si] + 1), Mp(guard_prec));
        }

        std::vector<Mp> Pl(Lmax + 1, Mp(guard_prec));
        std::vector<Mp> rhot_pow(Nmax + 1, Mp(guard_prec));
        std::vector<Mp> rhou_pow(Nmax + 1, Mp(guard_prec));

        for (size_t pi = 0; pi + 1 < panel_edges.size(); ++pi) {
            mpfr_add(w_mid, panel_edges[pi].v, panel_edges[pi + 1].v, MPFR_RNDN);
            mpfr_div_ui(w_mid, w_mid, 2, MPFR_RNDN);
            mpfr_sub(w_half, panel_edges[pi + 1].v, panel_edges[pi].v, MPFR_RNDN);
            mpfr_div_ui(w_half, w_half, 2, MPFR_RNDN);
            for (int q = 0; q < Nq; ++q) {
                mpfr_fma(w, w_half, gl_x[q].v, w_mid, MPFR_RNDN);
            mpfr_mul(w2, w, w, MPFR_RNDN);
            // z = 1 - 2*(w^2 - 4)/(s - 4)
            mpfr_sub_ui(tmp, w2, 4, MPFR_RNDN);
            mpfr_mul_ui(tmp, tmp, 2, MPFR_RNDN);
            mpfr_div(tmp, tmp, sm4, MPFR_RNDN);
            mpfr_ui_sub(z, 1, tmp, MPFR_RNDN);
            // wt = gl_w[q] * w_half * (4*w / (s - 4))
            mpfr_mul_ui(dz_dw, w, 4, MPFR_RNDN);
            mpfr_div(dz_dw, dz_dw, sm4, MPFR_RNDN);
            mpfr_mul(wt, gl_w[q].v, w_half, MPFR_RNDN);
            mpfr_mul(wt, wt, dz_dw, MPFR_RNDN);

            // Legendre P_0..P_{Lmax}(z)
            mpfr_set_ui(Pl[0].v, 1, MPFR_RNDN);
            if (Lmax >= 1) mpfr_set(Pl[1].v, z, MPFR_RNDN);
            for (int l = 2; l <= Lmax; ++l) {
                mpfr_mul_ui(tmp, z, 2 * l - 1, MPFR_RNDN);
                mpfr_mul(tmp, tmp, Pl[l - 1].v, MPFR_RNDN);
                mpfr_mul_ui(tmp2, Pl[l - 2].v, l - 1, MPFR_RNDN);
                mpfr_sub(tmp, tmp, tmp2, MPFR_RNDN);
                mpfr_div_ui(Pl[l].v, tmp, l, MPFR_RNDN);
            }

            // sqrt(4 - u) = sqrt(4 + s - w^2)
            mpfr_add_ui(tmp, s, 4, MPFR_RNDN);
            mpfr_sub(tmp, tmp, w2, MPFR_RNDN);
            mpfr_sqrt(sq_4mu, tmp, MPFR_RNDN);

            for (int si = 0; si < n_sig; ++si) {
                int Ns = Ns_arr[si];
                if (Ns == 0) continue;
                // rho_sigma(t) = (a - w)/(a + w), rho_sigma(u) = (a - sq_4mu)/(a + sq_4mu)
                mpfr_set_ui(rhot_pow[0].v, 1, MPFR_RNDN);
                mpfr_set_ui(rhou_pow[0].v, 1, MPFR_RNDN);
                mpfr_sub(num, sqrt_sig_m4[si].v, w, MPFR_RNDN);
                mpfr_add(den, sqrt_sig_m4[si].v, w, MPFR_RNDN);
                mpfr_div(rhot_pow[1].v, num, den, MPFR_RNDN);
                mpfr_sub(num, sqrt_sig_m4[si].v, sq_4mu, MPFR_RNDN);
                mpfr_add(den, sqrt_sig_m4[si].v, sq_4mu, MPFR_RNDN);
                mpfr_div(rhou_pow[1].v, num, den, MPFR_RNDN);
                for (int a = 2; a <= Ns; ++a) {
                    mpfr_mul(rhot_pow[a].v, rhot_pow[a - 1].v, rhot_pow[1].v, MPFR_RNDN);
                    mpfr_mul(rhou_pow[a].v, rhou_pow[a - 1].v, rhou_pow[1].v, MPFR_RNDN);
                }

                for (int li = 0; li < n_spins; ++li) {
                    int l = 2 * li;
                    mpfr_mul(tmp, wt, Pl[l].v, MPFR_RNDN); // w_q * P_l(z)
                    int base1 = li * (Ns + 1);
                    int base2 = li * (Ns + 1) * (Ns + 1);
                    for (int a = 1; a <= Ns; ++a) {
                        // int_{-1}^1 (rhot^a + rhou^a) = 2 * int_0^1 (rhot^a + rhou^a)
                        mpfr_add(tmp2, rhot_pow[a].v, rhou_pow[a].v, MPFR_RNDN);
                        mpfr_mul_ui(tmp2, tmp2, 2, MPFR_RNDN);
                        mpfr_fma(I1[si][base1 + a].v, tmp, tmp2, I1[si][base1 + a].v, MPFR_RNDN);
                        for (int b = a; a + b <= Ns; ++b) {
                            // int_{-1}^1 (rhot^a rhou^b + rhot^b rhou^a) = 2 * int_0^1 (rhot^a rhou^b + rhot^b rhou^a)
                            mpfr_mul(tmp2, rhot_pow[a].v, rhou_pow[b].v, MPFR_RNDN);
                            if (a != b) {
                                mpfr_fma(tmp2, rhot_pow[b].v, rhou_pow[a].v, tmp2, MPFR_RNDN);
                            }
                            mpfr_mul_ui(tmp2, tmp2, 2, MPFR_RNDN);
                            mpfr_fma(I2[si][base2 + a * (Ns + 1) + b].v, tmp, tmp2,
                                     I2[si][base2 + a * (Ns + 1) + b].v, MPFR_RNDN);
                        }
                    }
                }
            }
        }
        } // end geometric panel loop

        // Fill disc_re and disc_im for all spins l = 0, 2, ..., Lmax
        for (int li = 0; li < n_spins; ++li) {
            int d_idx = k * n_spins + li;
            size_t row_off = static_cast<size_t>(d_idx) * n_var;
            for (int j = 0; j < n_var; ++j) {
                const auto &bt = basis[j];
                mpfr_set_ui(re_s, 0, MPFR_RNDN);
                mpfr_set_ui(im_s, 0, MPFR_RNDN);
                if (bt.kind == 0) {
                    if (li == 0) mpfr_set_ui(re_s, 2, MPFR_RNDN); // int_{-1}^1 1 dz = 2; 0 for l>0!
                } else if (bt.kind == 1) {
                    int Ns = Ns_arr[bt.sig_idx];
                    // rho(s)^a (only l=0!) + int (rho(t)^a + rho(u)^a)
                    mpfr_set(re_s, I1[bt.sig_idx][li * (Ns + 1) + bt.a].v, MPFR_RNDN);
                    if (li == 0) {
                        mpfr_mul_ui(tmp, rhos_re[bt.sig_idx][bt.a].v, 2, MPFR_RNDN);
                        mpfr_add(re_s, re_s, tmp, MPFR_RNDN);
                        mpfr_mul_ui(im_s, rhos_im[bt.sig_idx][bt.a].v, 2, MPFR_RNDN);
                    }
                } else {
                    int Ns = Ns_arr[bt.sig_idx];
                    int a = bt.a, b = bt.b;
                    // rho(s)^a * (rho(t)^b + rho(u)^b) + [if a!=b: rho(s)^b*(rho(t)^a+rho(u)^a)] + (rho(t)^a rho(u)^b + [a!=b])
                    const auto &I1_b = I1[bt.sig_idx][li * (Ns + 1) + b].v;
                    mpfr_mul(re_s, rhos_re[bt.sig_idx][a].v, I1_b, MPFR_RNDN);
                    mpfr_mul(im_s, rhos_im[bt.sig_idx][a].v, I1_b, MPFR_RNDN);
                    if (a != b) {
                        const auto &I1_a = I1[bt.sig_idx][li * (Ns + 1) + a].v;
                        mpfr_fma(re_s, rhos_re[bt.sig_idx][b].v, I1_a, re_s, MPFR_RNDN);
                        mpfr_fma(im_s, rhos_im[bt.sig_idx][b].v, I1_a, im_s, MPFR_RNDN);
                    }
                    mpfr_add(re_s, re_s, I2[bt.sig_idx][li * (Ns + 1) * (Ns + 1) + a * (Ns + 1) + b].v, MPFR_RNDN);
                }
                mpfr_mul(prob.disc_re[row_off + j].v, re_s, prefac, MPFR_RNDN);
                mpfr_mul(prob.disc_im[row_off + j].v, im_s, prefac, MPFR_RNDN);
            }
        }

        // Subtracted positivity (Eq. A7):
        // Im T(s, t_m) - sum_{l=0}^{Lmax} 16*pi*(2l+1) Im f_l(s) >= 0
        // Note: Im f_l(s) = disc_im / rho2_s, so 16*pi*(2l+1) Im f_l(s) = (16*pi*(2l+1)/rho2_s) * disc_im.
        std::vector<Mp> sub_im(n_var, Mp(guard_prec));
        for (int li = 0; li < n_spins; ++li) {
            int l = 2 * li;
            mpfr_mul_ui(tmp, pi_g, 16 * (2 * l + 1), MPFR_RNDN);
            mpfr_div(tmp, tmp, rho2_s, MPFR_RNDN);
            size_t row_off = static_cast<size_t>(k * n_spins + li) * n_var;
            for (int j = 0; j < n_var; ++j) {
                mpfr_fma(sub_im[j].v, tmp, prob.disc_im[row_off + j].v, sub_im[j].v, MPFR_RNDN);
            }
        }
        for (int tm = 0; tm < n_tpos; ++tm) {
            mpfr_t tv, sq_4mt, sq_4mu_t;
            mpfr_inits2(guard_prec, tv, sq_4mt, sq_4mu_t, (mpfr_ptr)0);
            mpfr_set_str(tv, t_pos_strs[tm], 10, MPFR_RNDN);
            mpfr_ui_sub(tmp, 4, tv, MPFR_RNDN);
            if (mpfr_sgn(tmp) < 0) mpfr_set_ui(tmp, 0, MPFR_RNDN);
            mpfr_sqrt(sq_4mt, tmp, MPFR_RNDN);
            // u = 4 - s - t => 4 - u = s + t
            mpfr_add(tmp, s, tv, MPFR_RNDN);
            mpfr_sqrt(sq_4mu_t, tmp, MPFR_RNDN);

            std::vector<std::vector<Mp>> rt_p(n_sig), ru_p(n_sig);
            for (int si = 0; si < n_sig; ++si) {
                int Ns = Ns_arr[si];
                rt_p[si].assign(Ns + 1, Mp(guard_prec));
                ru_p[si].assign(Ns + 1, Mp(guard_prec));
                mpfr_set_ui(rt_p[si][0].v, 1, MPFR_RNDN);
                mpfr_set_ui(ru_p[si][0].v, 1, MPFR_RNDN);
                if (Ns >= 1) {
                    mpfr_sub(num, sqrt_sig_m4[si].v, sq_4mt, MPFR_RNDN);
                    mpfr_add(den, sqrt_sig_m4[si].v, sq_4mt, MPFR_RNDN);
                    mpfr_div(rt_p[si][1].v, num, den, MPFR_RNDN);
                    mpfr_sub(num, sqrt_sig_m4[si].v, sq_4mu_t, MPFR_RNDN);
                    mpfr_add(den, sqrt_sig_m4[si].v, sq_4mu_t, MPFR_RNDN);
                    mpfr_div(ru_p[si][1].v, num, den, MPFR_RNDN);
                    for (int a = 2; a <= Ns; ++a) {
                        mpfr_mul(rt_p[si][a].v, rt_p[si][a - 1].v, rt_p[si][1].v, MPFR_RNDN);
                        mpfr_mul(ru_p[si][a].v, ru_p[si][a - 1].v, ru_p[si][1].v, MPFR_RNDN);
                    }
                }
            }
            size_t l_off = static_cast<size_t>(k * n_tpos + tm) * n_var;
            for (int j = 0; j < n_var; ++j) {
                const auto &bt = basis[j];
                mpfr_set_ui(im_s, 0, MPFR_RNDN);
                if (bt.kind == 1) {
                    mpfr_set(im_s, rhos_im[bt.sig_idx][bt.a].v, MPFR_RNDN);
                } else if (bt.kind == 2) {
                    // Im(rho(s)^a) * (rho(t)^b + rho(u)^b) + [a!=b]
                    mpfr_add(tmp, rt_p[bt.sig_idx][bt.b].v, ru_p[bt.sig_idx][bt.b].v, MPFR_RNDN);
                    mpfr_mul(im_s, rhos_im[bt.sig_idx][bt.a].v, tmp, MPFR_RNDN);
                    if (bt.a != bt.b) {
                        mpfr_add(tmp, rt_p[bt.sig_idx][bt.a].v, ru_p[bt.sig_idx][bt.a].v, MPFR_RNDN);
                        mpfr_fma(im_s, rhos_im[bt.sig_idx][bt.b].v, tmp, im_s, MPFR_RNDN);
                    }
                }
                mpfr_sub(prob.lin_row[l_off + j].v, im_s, sub_im[j].v, MPFR_RNDN);
            }
            mpfr_clears(tv, sq_4mt, sq_4mu_t, (mpfr_ptr)0);
        }

        mpfr_clears(phi, tan_half, s, sm4, sq_sm4, sq_s, rho2_s, inv32pi, prefac,
                    w_lo, w_hi, w_mid, w_half, w, w2, z, u_val, sq_4mu, dz_dw, wt,
                    tmp, tmp2, re_s, im_s, num, den, (mpfr_ptr)0);
    }
    mpfr_clear(pi_g);
    return prob;
}

struct QrResult {
    Problem qr;
    std::vector<Mp> R;
    bool full_rank = false;
    double min_r_diag = 0.0;
    double max_orth_err = 0.0;
};

QrResult qr_precondition(const Problem &src) {
    const int n = src.n_var;
    const int md = src.n_disc;
    const int ml = src.n_lin;
    const int rows = 2 * md + ml;
    const mpfr_prec_t prec = src.prec;

    QrResult out;
    out.full_rank = (rows >= n && n > 0);
    if (!out.full_rank) {
        std::fprintf(stderr, "qr_precondition: rank-deficient design (rows=%d < n=%d)\n", rows, n);
        return out;
    }

    std::vector<Mp> Q(static_cast<size_t>(n) * rows, Mp(prec));
    for (int d = 0; d < md; ++d) {
        for (int j = 0; j < n; ++j) {
            mpfr_set(Q[static_cast<size_t>(j) * rows + 2 * d].v, src.disc_re[static_cast<size_t>(d) * n + j].v, MPFR_RNDN);
            mpfr_set(Q[static_cast<size_t>(j) * rows + 2 * d + 1].v, src.disc_im[static_cast<size_t>(d) * n + j].v, MPFR_RNDN);
        }
    }
    for (int r = 0; r < ml; ++r) {
        for (int j = 0; j < n; ++j) {
            mpfr_set(Q[static_cast<size_t>(j) * rows + 2 * md + r].v, src.lin_row[static_cast<size_t>(r) * n + j].v, MPFR_RNDN);
        }
    }
    std::vector<Mp> R(static_cast<size_t>(n) * n, Mp(prec));
    mpfr_t dot, norm, inv_n, tmp_s;
    mpfr_inits2(prec, dot, norm, inv_n, tmp_s, (mpfr_ptr)0);

    double min_diag = std::numeric_limits<double>::infinity();
    // Right-looking 2-pass Modified Gram-Schmidt parallelized across remaining
    // columns k = j+1..n. Uses mpfr_mul + mpfr_add instead of mpfr_fma to avoid
    // MPFR's exact-product temporary heap allocations (~10x faster at 512-1024b).
    for (int j = 0; j < n; ++j) {
        size_t col_j = static_cast<size_t>(j) * rows;
        mpfr_set_ui(norm, 0, MPFR_RNDN);
        for (int r = 0; r < rows; ++r) {
            mpfr_mul(tmp_s, Q[col_j + r].v, Q[col_j + r].v, MPFR_RNDN);
            mpfr_add(norm, norm, tmp_s, MPFR_RNDN);
        }
        mpfr_sqrt(norm, norm, MPFR_RNDN);
        if (!mpfr_number_p(norm) || mpfr_sgn(norm) <= 0) {
            std::fprintf(stderr, "qr_precondition: zero or non-finite column norm at j=%d\n", j);
            out.full_rank = false;
            mpfr_clears(dot, norm, inv_n, tmp_s, (mpfr_ptr)0);
            return out;
        }
        double nd = mpfr_get_d(norm, MPFR_RNDN);
        if (nd < min_diag) min_diag = nd;
        mpfr_set(R[static_cast<size_t>(j) * n + j].v, norm, MPFR_RNDN);
        mpfr_ui_div(inv_n, 1, norm, MPFR_RNDN);
        for (int r = 0; r < rows; ++r) {
            mpfr_mul(Q[col_j + r].v, Q[col_j + r].v, inv_n, MPFR_RNDN);
        }

        if (j + 1 < n) {
            #pragma omp parallel for schedule(static)
            for (int k = j + 1; k < n; ++k) {
                mpfr_t d_loc, neg_d, tmp_loc;
                mpfr_inits2(prec, d_loc, neg_d, tmp_loc, (mpfr_ptr)0);
                size_t col_k = static_cast<size_t>(k) * rows;
                for (int pass = 0; pass < 2; ++pass) {
                    mpfr_set_ui(d_loc, 0, MPFR_RNDN);
                    for (int r = 0; r < rows; ++r) {
                        mpfr_mul(tmp_loc, Q[col_j + r].v, Q[col_k + r].v, MPFR_RNDN);
                        mpfr_add(d_loc, d_loc, tmp_loc, MPFR_RNDN);
                    }
                    mpfr_add(R[static_cast<size_t>(j) * n + k].v, R[static_cast<size_t>(j) * n + k].v, d_loc, MPFR_RNDN);
                    mpfr_neg(neg_d, d_loc, MPFR_RNDN);
                    for (int r = 0; r < rows; ++r) {
                        mpfr_mul(tmp_loc, neg_d, Q[col_j + r].v, MPFR_RNDN);
                        mpfr_add(Q[col_k + r].v, Q[col_k + r].v, tmp_loc, MPFR_RNDN);
                    }
                }
                mpfr_clears(d_loc, neg_d, tmp_loc, (mpfr_ptr)0);
            }
        }
    }

    // Spot-check orthogonality of Q across boundary and strided column pairs.
    double max_orth = 0.0;
    std::vector<int> probe_cols;
    for (int p = 0; p < n; p += std::max(1, n / 16)) probe_cols.push_back(p);
    if (probe_cols.back() != n - 1) probe_cols.push_back(n - 1);
    for (size_t a = 0; a < probe_cols.size(); ++a) {
        for (size_t b = a; b < probe_cols.size(); ++b) {
            int ci = probe_cols[a], cj = probe_cols[b];
            mpfr_set_ui(dot, 0, MPFR_RNDN);
            size_t oi = static_cast<size_t>(ci) * rows;
            size_t oj = static_cast<size_t>(cj) * rows;
            for (int r = 0; r < rows; ++r) {
                mpfr_mul(tmp_s, Q[oi + r].v, Q[oj + r].v, MPFR_RNDN);
                mpfr_add(dot, dot, tmp_s, MPFR_RNDN);
            }
            if (ci == cj) mpfr_sub_ui(dot, dot, 1, MPFR_RNDN);
            double err = std::fabs(mpfr_get_d(dot, MPFR_RNDN));
            if (err > max_orth) max_orth = err;
        }
    }

    Problem dst;
    dst.n_var = n; dst.n_disc = md; dst.n_lin = ml; dst.prec = prec;
    dst.c_obj.assign(n, Mp(prec));
    dst.disc_re.assign(static_cast<size_t>(md) * n, Mp(prec));
    dst.disc_im.assign(static_cast<size_t>(md) * n, Mp(prec));
    dst.lin_row.assign(static_cast<size_t>(ml) * n, Mp(prec));
    for (int i = 0; i < n; ++i) {
        mpfr_set(dot, src.c_obj[i].v, MPFR_RNDN);
        for (int k = 0; k < i; ++k) {
            mpfr_mul(tmp_s, R[static_cast<size_t>(k) * n + i].v, dst.c_obj[k].v, MPFR_RNDN);
            mpfr_sub(dot, dot, tmp_s, MPFR_RNDN);
        }
        mpfr_div(dst.c_obj[i].v, dot, R[static_cast<size_t>(i) * n + i].v, MPFR_RNDN);
    }
    for (int d = 0; d < md; ++d) {
        for (int j = 0; j < n; ++j) {
            mpfr_set(dst.disc_re[static_cast<size_t>(d) * n + j].v, Q[static_cast<size_t>(j) * rows + 2 * d].v, MPFR_RNDN);
            mpfr_set(dst.disc_im[static_cast<size_t>(d) * n + j].v, Q[static_cast<size_t>(j) * rows + 2 * d + 1].v, MPFR_RNDN);
        }
    }
    for (int r = 0; r < ml; ++r) {
        for (int j = 0; j < n; ++j) {
            mpfr_set(dst.lin_row[static_cast<size_t>(r) * n + j].v, Q[static_cast<size_t>(j) * rows + 2 * md + r].v, MPFR_RNDN);
        }
    }
    mpfr_clears(dot, norm, inv_n, tmp_s, (mpfr_ptr)0);
    out.qr = std::move(dst);
    out.R = std::move(R);
    out.min_r_diag = min_diag;
    out.max_orth_err = max_orth;
    return out;
}

void write_scone_file(const Problem &prob, const std::string &path) {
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
    for (int r = 0; r < prob.n_lin; ++r) {
        out << "L 0";
        size_t off = static_cast<size_t>(r) * prob.n_var;
        for (int j = 0; j < prob.n_var; ++j) {
            out << " " << mpfr_to_dec(prob.lin_row[off + j].v, 160);
        }
        out << "\n";
    }
}

struct AuditMetrics {
    bool ok = false;
    double obj = std::numeric_limits<double>::quiet_NaN();
    double disc_viol = std::numeric_limits<double>::quiet_NaN();
    double lin_viol = std::numeric_limits<double>::quiet_NaN();
};

AuditMetrics audit_problem(const Problem &p, const std::vector<Mp> &x_sol) {
    AuditMetrics m;
    const int n = p.n_var;
    if (static_cast<int>(x_sol.size()) != n) return m;
    for (int j = 0; j < n; ++j) {
        if (!mpfr_number_p(x_sol[j].v)) return m;
    }

    mpfr_t obj_m;
    mpfr_init2(obj_m, p.prec);
    mpfr_set_ui(obj_m, 0, MPFR_RNDN);
    for (int j = 0; j < n; ++j) mpfr_fma(obj_m, p.c_obj[j].v, x_sol[j].v, obj_m, MPFR_RNDN);
    m.obj = mpfr_get_d(obj_m, MPFR_RNDN);
    mpfr_clear(obj_m);

    double max_dv = -1e300;
    int nonfinite = 0;
    #pragma omp parallel for reduction(max:max_dv) reduction(+:nonfinite)
    for (int d = 0; d < p.n_disc; ++d) {
        mpfr_t re, im, t1, t2, viol;
        mpfr_inits2(p.prec, re, im, t1, t2, viol, (mpfr_ptr)0);
        mpfr_set_ui(re, 0, MPFR_RNDN); mpfr_set_ui(im, 0, MPFR_RNDN);
        size_t off = static_cast<size_t>(d) * n;
        for (int j = 0; j < n; ++j) {
            mpfr_fma(re, p.disc_re[off + j].v, x_sol[j].v, re, MPFR_RNDN);
            mpfr_fma(im, p.disc_im[off + j].v, x_sol[j].v, im, MPFR_RNDN);
        }
        mpfr_mul(t1, re, re, MPFR_RNDN);
        mpfr_fma(t1, im, im, t1, MPFR_RNDN);
        mpfr_mul_ui(t2, im, 2, MPFR_RNDN);
        mpfr_sub(viol, t1, t2, MPFR_RNDN);
        if (!mpfr_number_p(viol)) {
            nonfinite += 1;
        } else {
            double vd = mpfr_get_d(viol, MPFR_RNDN);
            if (vd > max_dv) max_dv = vd;
        }
        mpfr_clears(re, im, t1, t2, viol, (mpfr_ptr)0);
    }

    double max_lv = -1e300;
    #pragma omp parallel for reduction(max:max_lv) reduction(+:nonfinite)
    for (int r = 0; r < p.n_lin; ++r) {
        mpfr_t acc;
        mpfr_init2(acc, p.prec);
        mpfr_set_ui(acc, 0, MPFR_RNDN);
        size_t off = static_cast<size_t>(r) * n;
        for (int j = 0; j < n; ++j) mpfr_fma(acc, p.lin_row[off + j].v, x_sol[j].v, acc, MPFR_RNDN);
        if (!mpfr_number_p(acc)) {
            nonfinite += 1;
        } else {
            double lv = -mpfr_get_d(acc, MPFR_RNDN);
            if (lv > max_lv) max_lv = lv;
        }
        mpfr_clear(acc);
    }

    if (nonfinite == 0 && std::isfinite(m.obj) && std::isfinite(max_dv) && std::isfinite(max_lv)) {
        m.disc_viol = max_dv;
        m.lin_viol = max_lv;
        m.ok = true;
    }
    return m;
}

int solve_sdpx(const Problem &prob, int prec_bits, int threads, int use_boost,
               double gap_tol, double feas_tol, int max_iter, const std::string &tag,
               const Problem *raw_prob = nullptr, const std::vector<Mp> *qr_R = nullptr) {
    if (prec_bits < 128 || prec_bits % 64 != 0) {
        std::fprintf(stderr, "solve_sdpx: unsupported MPFR wire precision %d (require multiple of 64 >= 128)\n", prec_bits);
        return 2;
    }
    auto t0 = Clock::now();
    const int n_limbs = prec_bits / 64;
    const size_t elem_bytes = 12 + static_cast<size_t>(n_limbs) * 8;
    const int n = prob.n_var;
    const int m_soc = 3 * prob.n_disc;
    const int m = m_soc + prob.n_lin;

    // Exact power-of-two Lorentz boost (--boost 1, default):
    //   s_0 = 1 + ((g - 1)/2) * Im,  s_1 = 1 - ((g + 1)/2) * Im,  s_2 = sqrt(g) * Re
    //   g = 2^{-2e} capped at -2e <= prec_bits - 64 so (g +/- 1) is exact in prec_bits.
    //   Also applies exact positive power-of-two scaling 2^{lin_exp[r]} to linear rows.
    // Experimental relaxation (--boost 2): uncapped boost replacing g +/- 1 -> g when
    //   -2e >= prec_bits - 24 (relaxes disc to paraboloid on those rows); affected rows
    //   are counted in `relaxed_discs` and strictly audited against original discs.
    std::vector<int> boost_exp(prob.n_disc, 0);
    std::vector<int> lin_exp(prob.n_lin, 0);
    int relaxed_discs = 0;
    if (use_boost) {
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
        // Exact positive power-of-two scaling of linear inequalities (preserves feasible set).
        for (int r = 0; r < prob.n_lin; ++r) {
            size_t off = static_cast<size_t>(r) * n;
            mpfr_exp_t max_e = -1000000;
            for (int j = 0; j < n; ++j) {
                if (!mpfr_zero_p(prob.lin_row[off + j].v))
                    max_e = std::max(max_e, mpfr_get_exp(prob.lin_row[off + j].v));
            }
            if (max_e > -1000000) lin_exp[r] = -static_cast<int>(max_e);
        }
    }

    // Encode q (minimize -c_obj^T alpha)
    std::vector<uint8_t> q_buf(static_cast<size_t>(n) * elem_bytes);
    mpfr_t neg_v; mpfr_init2(neg_v, prec_bits);
    for (int j = 0; j < n; ++j) {
        mpfr_neg(neg_v, prob.c_obj[j].v, MPFR_RNDN);
        encode_mpfr_wire(neg_v, prec_bits, n_limbs, q_buf.data() + static_cast<size_t>(j) * elem_bytes);
    }

    std::vector<uint8_t> b_buf(static_cast<size_t>(m) * elem_bytes);
    mpfr_t one, zero; mpfr_inits2(prec_bits, one, zero, (mpfr_ptr)0);
    mpfr_set_ui(one, 1, MPFR_RNDN); mpfr_set_ui(zero, 0, MPFR_RNDN);
    for (int d = 0; d < prob.n_disc; ++d) {
        encode_mpfr_wire(one,  prec_bits, n_limbs, b_buf.data() + static_cast<size_t>(3 * d + 0) * elem_bytes);
        encode_mpfr_wire(one,  prec_bits, n_limbs, b_buf.data() + static_cast<size_t>(3 * d + 1) * elem_bytes);
        encode_mpfr_wire(zero, prec_bits, n_limbs, b_buf.data() + static_cast<size_t>(3 * d + 2) * elem_bytes);
    }
    for (int r = 0; r < prob.n_lin; ++r) {
        encode_mpfr_wire(zero, prec_bits, n_limbs, b_buf.data() + static_cast<size_t>(m_soc + r) * elem_bytes);
    }

    // Dense CSC column-major A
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
            int e = boost_exp[d];
            size_t off = static_cast<size_t>(d) * n + j;
            if (use_boost == 2 && -2 * e >= prec_bits - 24) {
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
        for (int r = 0; r < prob.n_lin; ++r) {
            size_t off = static_cast<size_t>(r) * n + j;
            mpfr_neg(val, prob.lin_row[off].v, MPFR_RNDN);
            if (!mpfr_zero_p(val)) {
                if (lin_exp[r] != 0) mpfr_mul_2si(val, val, lin_exp[r], MPFR_RNDN);
                a_rowval.push_back(m_soc + r);
                encode_mpfr_wire(val, prec_bits, n_limbs, enc.data());
                a_nzval.insert(a_nzval.end(), enc.begin(), enc.end());
            }
        }
    }
    a_colptr[n] = a_rowval.size();

    std::vector<uint64_t> p_colptr(n + 1, 0);
    sdpx_scalars empty_sc{}; empty_sc.kind = 2; empty_sc.reserved = static_cast<uint32_t>(elem_bytes); empty_sc.count = 0;
    sdpx_csc P_csc{static_cast<uint64_t>(n), static_cast<uint64_t>(n), 0, p_colptr.data(), nullptr, empty_sc};
    sdpx_scalars q_sc{2, static_cast<uint32_t>(elem_bytes), static_cast<uint64_t>(n), nullptr, reinterpret_cast<const char *const *>(q_buf.data())};
    sdpx_scalars b_sc{2, static_cast<uint32_t>(elem_bytes), static_cast<uint64_t>(m), nullptr, reinterpret_cast<const char *const *>(b_buf.data())};
    sdpx_scalars a_sc{2, static_cast<uint32_t>(elem_bytes), static_cast<uint64_t>(a_rowval.size()), nullptr, reinterpret_cast<const char *const *>(a_nzval.data())};
    sdpx_csc A_csc{static_cast<uint64_t>(m), static_cast<uint64_t>(n), static_cast<uint64_t>(a_rowval.size()), a_colptr.data(), a_rowval.data(), a_sc};

    std::vector<sdpx_cone> cones;
    cones.reserve(prob.n_disc + (prob.n_lin > 0 ? 1 : 0));
    for (int d = 0; d < prob.n_disc; ++d) {
        sdpx_cone c{}; c.kind = 2; c.dim = 3; cones.push_back(c);
    }
    if (prob.n_lin > 0) {
        sdpx_cone c{}; c.kind = 1; c.dim = static_cast<uint64_t>(prob.n_lin); cones.push_back(c);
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
        mpfr_clears(neg_v, one, zero, c0, c1, c2, val, (mpfr_ptr)0);
        return 1;
    }
    auto t2 = Clock::now();
    int32_t solve_err = sdpx_solve(solver);
    auto t3 = Clock::now();

    sdpx_info res{};
    int32_t info_err = sdpx_get_info(solver, &res);

    AuditMetrics qr_audit;
    AuditMetrics raw_audit;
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
                qr_audit = audit_problem(prob, x_sol);
                if (raw_prob && qr_R && qr_R->size() == static_cast<size_t>(n) * n) {
                    // Recover original basis coefficients alpha = R^{-1} u by back-substitution.
                    std::vector<Mp> alpha(n, Mp(raw_prob->prec));
                    mpfr_t acc, tmp_r;
                    mpfr_inits2(raw_prob->prec, acc, tmp_r, (mpfr_ptr)0);
                    bool back_ok = true;
                    for (int i = n - 1; i >= 0; --i) {
                        mpfr_set(acc, x_sol[i].v, MPFR_RNDN);
                        for (int k = i + 1; k < n; ++k) {
                            mpfr_mul(tmp_r, (*qr_R)[static_cast<size_t>(i) * n + k].v, alpha[k].v, MPFR_RNDN);
                            mpfr_sub(acc, acc, tmp_r, MPFR_RNDN);
                        }
                        mpfr_div(alpha[i].v, acc, (*qr_R)[static_cast<size_t>(i) * n + i].v, MPFR_RNDN);
                        if (!mpfr_number_p(alpha[i].v)) back_ok = false;
                    }
                    mpfr_clears(acc, tmp_r, (mpfr_ptr)0);
                    if (back_ok) raw_audit = audit_problem(*raw_prob, alpha);
                } else {
                    raw_audit = qr_audit;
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

    const bool status_ok = (res.status == 1 || res.status == 4); // Solved or AlmostSolved
    const double audit_tol = std::max(1e-8, 1e4 * feas_tol);
    const bool audit_ok = wire_ok && qr_audit.ok && raw_audit.ok &&
                          raw_audit.disc_viol <= audit_tol &&
                          raw_audit.lin_viol <= audit_tol;
    if (err_reason == "ok" && !status_ok) err_reason = "status_not_solved";
    else if (err_reason == "ok" && !audit_ok) err_reason = "audit_failed";

    double rss = 0, hwm = 0;
    read_proc_mem_mib(rss, hwm);
    std::printf("SDPX_2605 tag=%s prec=%d n_var=%d n_disc=%d n_lin=%d boost=%d relaxed_discs=%d "
                "status=%u iters=%u ffi_err=%d audit_ok=%d err_reason=%s "
                "pack_s=%.4f prep_s=%.4f solve_s=%.4f neg_c0=%.12f neg_c0_dual=%.12f "
                "audit_obj=%.12f raw_obj=%.12f pres=%.3e dres=%.3e gap_rel=%.3e "
                "audit_dv=%.3e audit_lv=%.3e raw_dv=%.3e raw_lv=%.3e peak_rss_mib=%.1f\n",
                tag.c_str(), prec_bits, n, prob.n_disc, prob.n_lin, use_boost, relaxed_discs,
                res.status, res.iterations, (solve_err != 0 ? solve_err : info_err),
                audit_ok ? 1 : 0, err_reason.c_str(),
                elapsed_sec(t0, t1), elapsed_sec(t1, t2), elapsed_sec(t2, t3),
                -res.objective, -res.dual_objective,
                qr_audit.obj, raw_audit.obj,
                res.primal_residual, res.dual_residual, res.gap_rel,
                qr_audit.disc_viol, qr_audit.lin_viol,
                raw_audit.disc_viol, raw_audit.lin_viol, hwm);
    std::fflush(stdout);
    sdpx_destroy(solver);
    mpfr_clears(neg_v, one, zero, c0, c1, c2, val, (mpfr_ptr)0);
    return (solve_err == 0 && info_err == 0 && status_ok && audit_ok) ? 0 : 1;
}

} // namespace

int main(int argc, char **argv) {
    int Nmax = 14, Lmax = 18, Ngrid = 300, Nq = 96;
    int prec = 512, guard_prec = 768, threads = 16, use_qr = 0, use_boost = 1, max_iter = 250;
    double gap_tol = 1e-12, feas_tol = -1.0;
    std::string tag = "run", dump_scone = "", dump_raw = "", dump_qr = "", precs_csv = "";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--nmax" && i + 1 < argc) Nmax = std::atoi(argv[++i]);
        else if (a == "--lmax" && i + 1 < argc) Lmax = std::atoi(argv[++i]);
        else if (a == "--ngrid" && i + 1 < argc) Ngrid = std::atoi(argv[++i]);
        else if (a == "--nq" && i + 1 < argc) Nq = std::atoi(argv[++i]);
        else if (a == "--prec" && i + 1 < argc) prec = std::atoi(argv[++i]);
        else if (a == "--guard-prec" && i + 1 < argc) guard_prec = std::atoi(argv[++i]);
        else if (a == "--precs" && i + 1 < argc) precs_csv = argv[++i];
        else if (a == "--threads" && i + 1 < argc) threads = std::atoi(argv[++i]);
        else if (a == "--qr" && i + 1 < argc) use_qr = std::atoi(argv[++i]);
        else if (a == "--boost" && i + 1 < argc) use_boost = std::atoi(argv[++i]);
        else if (a == "--max-iter" && i + 1 < argc) max_iter = std::atoi(argv[++i]);
        else if (a == "--gap" && i + 1 < argc) gap_tol = std::atof(argv[++i]);
        else if (a == "--feas" && i + 1 < argc) feas_tol = std::atof(argv[++i]);
        else if (a == "--tag" && i + 1 < argc) tag = argv[++i];
        else if (a == "--dump-scone" && i + 1 < argc) dump_scone = argv[++i];
        else if (a == "--dump-raw" && i + 1 < argc) dump_raw = argv[++i];
        else if (a == "--dump-qr" && i + 1 < argc) dump_qr = argv[++i];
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
    } else if (prec > 0) {
        prec_list.push_back(prec);
    }
    auto default_feas = [](int p) -> double {
        if (p <= 128) return 1e-16;
        if (p <= 256) return 1e-35;
        if (p <= 512) return 1e-45;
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
    Problem prob = build_2605_problem(Nmax, Lmax, Ngrid, Nq, guard_prec);
    auto tg1 = Clock::now();
    std::printf("GEN_2605 tag=%s Nmax=%d Lmax=%d Ngrid=%d Nq=%d n_var=%d n_disc=%d n_lin=%d gen_s=%.3f\n",
                tag.c_str(), Nmax, Lmax, Ngrid, Nq, prob.n_var, prob.n_disc, prob.n_lin, elapsed_sec(tg0, tg1));
    std::fflush(stdout);
    if (!dump_raw.empty()) write_scone_file(prob, dump_raw);
    if (!dump_scone.empty() && !use_qr) write_scone_file(prob, dump_scone);
    int any_fail = 0;
    if (use_qr) {
        auto tq0 = Clock::now();
        QrResult qres = qr_precondition(prob);
        auto tq1 = Clock::now();
        std::printf("QR_2605 tag=%s qr_s=%.3f full_rank=%d min_r_diag=%.3e max_orth_err=%.3e\n",
                    tag.c_str(), elapsed_sec(tq0, tq1), qres.full_rank ? 1 : 0,
                    qres.min_r_diag, qres.max_orth_err);
        std::fflush(stdout);
        if (!qres.full_rank) return 1;
        if (!dump_qr.empty()) write_scone_file(qres.qr, dump_qr);
        if (!dump_scone.empty()) write_scone_file(qres.qr, dump_scone);
        for (int p : prec_list) {
            double ft = (feas_tol > 0.0) ? feas_tol : default_feas(p);
            std::string t = (prec_list.size() > 1) ? (tag + "_p" + std::to_string(p)) : tag;
            if (solve_sdpx(qres.qr, p, threads, use_boost, gap_tol, ft, max_iter, t, &prob, &qres.R) != 0) {
                any_fail = 1;
            }
        }
        return any_fail;
    }
    for (int p : prec_list) {
        double ft = (feas_tol > 0.0) ? feas_tol : default_feas(p);
        std::string t = (prec_list.size() > 1) ? (tag + "_p" + std::to_string(p)) : tag;
        if (solve_sdpx(prob, p, threads, use_boost, gap_tol, ft, max_iter, t) != 0) {
            any_fail = 1;
        }
    }
    return any_fail;
}
