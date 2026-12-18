// Classic Single-Center Primal 4D Massive Scalar S-Matrix Bootstrap Benchmark
//
// Physics (Paulos et al., arXiv:1708.06765; Guerrieri et al.):
//   - Identical real massive scalars (m = 1, s + t + u = 4, no bound states)
//   - Single crossing-symmetric conformal map centered at s_0 = 4/3 (sigma = 20/3):
//       rho(z) = (sqrt(8/3) - sqrt(4 - z)) / (sqrt(8/3) + sqrt(4 - z))
//   - Crossing-symmetric polynomial ansatz of total degree <= N_max + threshold singular term:
//       T(s,t,u) = a_0 + a_th (1/sqrt(4-s) + 1/sqrt(4-t) + 1/sqrt(4-u))
//                + sum_{a=1}^{N_max} a_a (rho(s)^a + rho(t)^a + rho(u)^a)
//                + sum_{1<=a<=b, a+b<=N_max} a_{ab} (rho(s)^a rho(t)^b + perms.)
//     with n_var = (N_max/2 + 1)^2 + 1 independent real parameters (for even N_max).
//   - Pure partial-wave unitarity discs |1 + i rho_2(s) f_l(s)| <= 1 on N_grid = 300
//     Chebyshev-angle energies s(phi_k) = 4 + (8/3) tan^2(phi_k / 2), and sparse
//     high-spin tail:
//       l in {0, 2, 4, ..., L_cut} U {L_cut + 4, L_cut + 8, ..., 3 * L_cut}
//     (|L| = L_cut + 1 spins, N_disc = N_grid * (L_cut + 1) Q_3 cones, 0 linear rows).
//   - Geometric-panel w = sqrt(4 - t) Gauss-Legendre quadrature in high guard precision.
//   - Original coordinates by default, with SDPX's internal Q_3 Lorentz boosts.
//     --qr 1 enables the optional blocked Householder QR comparison.
//   - Optional 2D (-c_0, c_2) warm-start boundary scan (--warm-scan 1).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#if defined(__APPLE__)
#include <sys/resource.h>
#endif

#include <gmp.h>
#include <mpfr.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "sdpx.h"

namespace {

using Clock = std::chrono::steady_clock;
double elapsed_sec(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double>(t1 - t0).count();
}

void read_proc_mem_mib(double &rss_mib, double &hwm_mib) {
    rss_mib = -1.0; hwm_mib = -1.0;
#if defined(__APPLE__)
    struct rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage) == 0) hwm_mib = usage.ru_maxrss / (1024.0 * 1024.0);
#else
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
#endif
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
    if (target_prec == 53) {
        const double x = mpfr_get_d(x_in, MPFR_RNDN);
        uint64_t raw;
        std::memcpy(&raw, &x, sizeof(raw));
        write_le_u64(out, raw);
        return;
    }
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
    mpfr_t x, p0, p1, p2, dp, dx, tmp, tol;
    mpfr_inits2(prec, x, p0, p1, p2, dp, dx, tmp, tol, (mpfr_ptr)0);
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
    mpfr_clears(x, p0, p1, p2, dp, dx, tmp, tol, (mpfr_ptr)0);
}

struct BasisTerm {
    int kind; // 0 = const 1, 1 = rho(s)^a + t + u, 2 = rho(s)^a rho(t)^b + perms, 3 = threshold 1/sqrt(4-s)+t+u
    int a, b;
};

struct PackedProblem {
    int n = 0;
    int m = 0;
    int n_limbs = 0;
    size_t elem_bytes = 0;
    std::vector<uint64_t> p_colptr;
    std::vector<uint64_t> a_colptr;
    std::vector<uint64_t> a_rowval;
    std::vector<uint8_t> a_nzval;
    std::vector<uint8_t> b_buf;
    std::vector<uint8_t> q_buf;
    std::vector<sdpx_cone> cones;
};

// A streamed solve needs target-precision CSC values only. Encode the two
// variable coefficients of each disc as they are computed. Compress this
// single buffer in place, without ever keeping an MPFR copy of the grid.
struct WireRows {
    int bits = 0, head = 0;
    size_t width = 0, stride = 0;
    std::vector<uint8_t> active, bytes;
    void prepare(int prec, int n, int m, int discs) {
        bits = prec; head = m;
        width = bits == 53 ? 8 : 12 + bits / 8;
        stride = head + 2ull * discs;
        if (stride > bytes.max_size() / width / n)
            throw std::length_error("rho grid is too large");
        active.resize(n * stride);
        bytes.resize(n * stride * width);
    }
    void put(int j, size_t i, mpfr_srcptr x) {
        if (mpfr_zero_p(x)) return;
        const size_t k = j * stride + i;
        active[k] = 1;
        encode_mpfr_wire(x, bits, bits / 64, bytes.data() + k * width);
    }
    void compact(PackedProblem &pk) {
        pk.a_rowval.reserve(std::count(active.begin(), active.end(), uint8_t{1}));
        for (int j = 0; j < pk.n; ++j) {
            pk.a_colptr[j] = pk.a_rowval.size();
            for (size_t i = 0; i < stride; ++i) {
                const size_t k = j * stride + i;
                if (!active[k]) continue;
                const size_t d = i < size_t(head) ? 0 : i - head;
                const size_t row = i < size_t(head) ? i : head + 3*(d/2) + 1 + d%2;
                const size_t w = pk.a_rowval.size();
                if (k != w) std::memmove(bytes.data()+w*width, bytes.data()+k*width, width);
                pk.a_rowval.push_back(row);
            }
        }
        pk.a_colptr[pk.n] = pk.a_rowval.size();
        bytes.resize(pk.a_rowval.size() * width);
        pk.a_nzval = std::move(bytes);
    }
};

// At s -> infinity the S wave of a finite rho ansatz tends to a real
// constant. Its unitarity disc forces that constant to vanish. The return
// value is the coefficient of this term in the eliminated variable a_0.
int subtraction(const BasisTerm &term) {
    if (term.kind == 3) return 0;
    const int count = (term.kind == 1 || term.a == term.b) ? 3 : 6;
    return (term.a + term.b) % 2 ? count : -count;
}

struct Problem {
    WireRows wire;
    int n_var = 0;
    int n_disc = 0;
    mpfr_prec_t prec = 768;
    std::vector<int> spins;
    std::vector<Mp> c_obj;    // -c_0 = -T(4/3,4/3,4/3)/(32*pi)
    std::vector<Mp> c2_obj;   // c_2 in T/(32*pi) = c_0 + c_2*(s~^2 + t~^2 + u~^2) + ...
    std::vector<Mp> disc_re;  // [n_disc * n_var]: Re(rho_2(s) * f_l(s))
    std::vector<Mp> disc_im;  // [n_disc * n_var]: Im(rho_2(s) * f_l(s))
};

void legendre(std::vector<Mp> &p, int last, mpfr_srcptr z, mpfr_ptr t, mpfr_ptr u) {
    mpfr_set_ui(p[0].v, 1, MPFR_RNDN);
    if (last > 0) mpfr_set(p[1].v, z, MPFR_RNDN);
    for (int l = 2; l <= last; ++l) {
        mpfr_mul_ui(t, z, 2*l-1, MPFR_RNDN);
        mpfr_mul(t, t, p[l-1].v, MPFR_RNDN);
        mpfr_mul_ui(u, p[l-2].v, l-1, MPFR_RNDN);
        mpfr_sub(t, t, u, MPFR_RNDN);
        mpfr_div_ui(p[l].v, t, l, MPFR_RNDN);
    }
}

void rho_powers(std::vector<Mp> &p, mpfr_srcptr root, mpfr_srcptr scale, mpfr_ptr num, mpfr_ptr den) {
    mpfr_set_ui(p[0].v, 1, MPFR_RNDN);
    mpfr_sub(num, scale, root, MPFR_RNDN);
    mpfr_add(den, scale, root, MPFR_RNDN);
    mpfr_div(p[1].v, num, den, MPFR_RNDN);
    for (size_t i = 2; i < p.size(); ++i)
        mpfr_mul(p[i].v, p[i-1].v, p[1].v, MPFR_RNDN);
}

std::vector<int> build_spin_schedule(int Lcut, bool complete) {
    // The high-spin series starts at Lcut + 4. An odd cut would add
    // odd partial waves to an identical-scalar amplitude.
    if (Lcut < 0 || Lcut % 2 != 0) {
        throw std::invalid_argument("--lcut must be a nonnegative even integer");
    }
    std::vector<int> spins;
    for (int l = 0; l <= Lcut; l += 2) spins.push_back(l);
    const int step=complete ? 2 : 4;
    for (int l = Lcut + step; l <= 3*Lcut+(complete ? 4 : 0); l+=step) spins.push_back(l);
    return spins;
}

Problem build_rho_problem(int Nmax, int Lcut, int Ngrid, int Nq_req, mpfr_prec_t store_prec,
                          int wire_bits, bool complete) {
    const double transfer[] = {0.,2.,3.75};
    constexpr int nt = sizeof(transfer)/sizeof(transfer[0]);
    std::vector<int> spins = build_spin_schedule(Lcut,complete);
    const int n_spins = static_cast<int>(spins.size());
    const int Lmax = spins.back();

    // Near-threshold cancellation is (s_0 - 4)^Lmax ~ (1.83e-5)^Lmax ~ 2^{-15.74 * Lmax}.
    // Use generous internal quadrature precision so every partial wave has > 150 accurate digits.
    mpfr_prec_t quad_prec = std::max<mpfr_prec_t>(store_prec, static_cast<mpfr_prec_t>(16 * Lmax + 768));
    quad_prec = ((quad_prec + 63) / 64) * 64;
    const int Nq = std::max(Nq_req, Lmax + 64);

    std::vector<BasisTerm> basis;
    if (!complete) basis.push_back({0, 0, 0}); // a_0
    basis.push_back({3, 0, 0}); // a_th: 1/sqrt(4-s) + 1/sqrt(4-t) + 1/sqrt(4-u)
    for (int a = 1; a <= Nmax; ++a) basis.push_back({1, a, 0});
    for (int a = 1; a <= Nmax; ++a) {
        for (int b = a; a + b <= Nmax; ++b) basis.push_back({2, a, b});
    }
    const int n_var = static_cast<int>(basis.size());

    Problem prob;
    prob.n_var = n_var;
    prob.n_disc = Ngrid * n_spins + int(complete);
    prob.prec = store_prec;
    prob.spins = spins;
    prob.c_obj.assign(n_var, Mp(store_prec));
    prob.c2_obj.assign(n_var, Mp(store_prec));
    if (wire_bits) {
        prob.wire.prepare(wire_bits,n_var,complete ? nt*Ngrid : 0,prob.n_disc);
    } else {
        prob.disc_re.assign(static_cast<size_t>(prob.n_disc) * n_var, Mp(store_prec));
        prob.disc_im.assign(static_cast<size_t>(prob.n_disc) * n_var, Mp(store_prec));
    }

    // Exact low-energy Taylor functionals around s = t = u = 4/3 (where rho(4/3) = 0):
    //   -c_0 = -(a_0 + 3*sqrt(3/8)*a_th) / (32*pi)
    //    c_2 = (1 / (32*pi)) * ( (27/512)*sqrt(3/8)*a_th + (9/512)*a_1 + (9/1024)*a_2 - (9/2048)*a_{1,1} )
    {
        mpfr_t pi, inv32pi, sq38, tmp;
        mpfr_inits2(store_prec, pi, inv32pi, sq38, tmp, (mpfr_ptr)0);
        mpfr_const_pi(pi, MPFR_RNDN);
        mpfr_mul_ui(inv32pi, pi, 32, MPFR_RNDN);
        mpfr_ui_div(inv32pi, 1, inv32pi, MPFR_RNDN);
        mpfr_set_ui(sq38, 3, MPFR_RNDN);
        mpfr_div_ui(sq38, sq38, 8, MPFR_RNDN);
        mpfr_sqrt(sq38, sq38, MPFR_RNDN);

        for (int j = 0; j < n_var; ++j) {
            const auto &bt = basis[j];
            if (bt.kind == 0) {
                mpfr_neg(prob.c_obj[j].v, inv32pi, MPFR_RNDN);
            } else if (bt.kind == 3) {
                mpfr_mul_ui(tmp, sq38, 3, MPFR_RNDN);
                mpfr_mul(tmp, tmp, inv32pi, MPFR_RNDN);
                mpfr_neg(prob.c_obj[j].v, tmp, MPFR_RNDN);

                mpfr_mul_ui(tmp, sq38, 27, MPFR_RNDN);
                mpfr_div_ui(tmp, tmp, 512, MPFR_RNDN);
                mpfr_mul(prob.c2_obj[j].v, tmp, inv32pi, MPFR_RNDN);
            } else if (bt.kind == 1 && bt.a == 1) {
                mpfr_mul_ui(tmp, inv32pi, 9, MPFR_RNDN);
                mpfr_div_ui(prob.c2_obj[j].v, tmp, 512, MPFR_RNDN);
            } else if (bt.kind == 1 && bt.a == 2) {
                mpfr_mul_ui(tmp, inv32pi, 9, MPFR_RNDN);
                mpfr_div_ui(prob.c2_obj[j].v, tmp, 1024, MPFR_RNDN);
            } else if (bt.kind == 2 && bt.a == 1 && bt.b == 1) {
                mpfr_mul_ui(tmp, inv32pi, 9, MPFR_RNDN);
                mpfr_div_ui(tmp, tmp, 2048, MPFR_RNDN);
                mpfr_neg(prob.c2_obj[j].v, tmp, MPFR_RNDN);
            }
            if (complete && bt.kind != 3)
                mpfr_mul_si(prob.c_obj[j].v, inv32pi, -subtraction(bt), MPFR_RNDN);
        }
        if (complete) {
            // At threshold only a_th survives: Im(rho_2 f_0)=a_th/(32 pi).
            prob.wire.put(0,prob.wire.head + 2ull*(prob.n_disc-1),inv32pi);
        }
        mpfr_clears(pi, inv32pi, sq38, tmp, (mpfr_ptr)0);
    }

    // sqrt(8/3) at quad_prec
    Mp sq_8_3(quad_prec);
    mpfr_set_ui(sq_8_3.v, 8, MPFR_RNDN);
    mpfr_div_ui(sq_8_3.v, sq_8_3.v, 3, MPFR_RNDN);
    mpfr_sqrt(sq_8_3.v, sq_8_3.v, MPFR_RNDN);

    std::vector<Mp> gl_x, gl_w;
    gauss_legendre(Nq, quad_prec, gl_x, gl_w);

    Mp pi_q(quad_prec);
    mpfr_const_pi(pi_q.v, MPFR_RNDN);

    #pragma omp parallel for schedule(dynamic, 1)
    for (int k = 0; k < Ngrid; ++k) {
        mpfr_t phi, tan_half, s, sm4, sq_sm4, sq_s, rho2_s, inv32pi, prefac;
        mpfr_t w_lo, w_hi, w_mid, w_half, w, w2, z, sq_4mu, dz_dw, wt;
        mpfr_t tmp, tmp2, re_s, im_s, num, den;
        mpfr_inits2(quad_prec, phi, tan_half, s, sm4, sq_sm4, sq_s, rho2_s, inv32pi, prefac,
                    w_lo, w_hi, w_mid, w_half, w, w2, z, sq_4mu, dz_dw, wt,
                    tmp, tmp2, re_s, im_s, num, den, (mpfr_ptr)0);

        // s(phi_k) = 4 + (8/3) * tan^2(phi_k / 2), phi_k = (2k + 1) * pi / (2 * Ngrid)
        mpfr_mul_ui(phi, pi_q.v, 2 * k + 1, MPFR_RNDN);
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

        mpfr_mul_ui(inv32pi, pi_q.v, 32, MPFR_RNDN);
        mpfr_ui_div(inv32pi, 1, inv32pi, MPFR_RNDN);
        mpfr_mul(prefac, rho2_s, inv32pi, MPFR_RNDN);

        // Precompute rho(s)^a = (cos(a*phi), sin(a*phi)) on the unit circle.
        std::vector<Mp> rhos_re(Nmax + 1, Mp(quad_prec));
        std::vector<Mp> rhos_im(Nmax + 1, Mp(quad_prec));
        mpfr_set_ui(rhos_re[0].v, 1, MPFR_RNDN);
        mpfr_set_ui(rhos_im[0].v, 0, MPFR_RNDN);
        mpfr_mul(tmp, sq_8_3.v, sq_8_3.v, MPFR_RNDN); // 8/3
        mpfr_add(den, tmp, sm4, MPFR_RNDN);
        mpfr_sub(num, tmp, sm4, MPFR_RNDN);
        mpfr_div(re_s, num, den, MPFR_RNDN);
        mpfr_mul(num, sq_8_3.v, sq_sm4, MPFR_RNDN);
        mpfr_mul_ui(num, num, 2, MPFR_RNDN);
        mpfr_div(im_s, num, den, MPFR_RNDN);
        for (int a = 1; a <= Nmax; ++a) {
            mpfr_mul(tmp, rhos_re[a - 1].v, re_s, MPFR_RNDN);
            mpfr_mul(tmp2, rhos_im[a - 1].v, im_s, MPFR_RNDN);
            mpfr_sub(rhos_re[a].v, tmp, tmp2, MPFR_RNDN);
            mpfr_mul(tmp, rhos_re[a - 1].v, im_s, MPFR_RNDN);
            mpfr_mul(tmp2, rhos_im[a - 1].v, re_s, MPFR_RNDN);
            mpfr_add(rhos_im[a].v, tmp, tmp2, MPFR_RNDN);
        }

        // Geometric doubling panels in w = sqrt(4 - t) in [2, sqrt((s+4)/2)].
        mpfr_set_ui(w_lo, 2, MPFR_RNDN);
        mpfr_add_ui(w_hi, s, 4, MPFR_RNDN);
        mpfr_div_ui(w_hi, w_hi, 2, MPFR_RNDN);
        mpfr_sqrt(w_hi, w_hi, MPFR_RNDN);
        std::vector<Mp> panel_edges;
        {
            Mp edge(quad_prec);
            mpfr_set(edge.v, w_lo, MPFR_RNDN);
            panel_edges.push_back(edge);
            while (mpfr_cmp(edge.v, w_hi) < 0) {
                mpfr_mul_ui(edge.v, edge.v, 2, MPFR_RNDN);
                if (mpfr_cmp(edge.v, w_hi) > 0) mpfr_set(edge.v, w_hi, MPFR_RNDN);
                panel_edges.push_back(edge);
            }
        }

        // All spins share the same angular basis. Form each t,u product
        // once per node, then take a weighted outer product. The packed
        // columns have exactly the same order as the physical variables.
        const int first = complete ? 0 : 1; // skip the analytic constant
        std::vector<Mp> values(n_var, Mp(quad_prec));
        std::vector<Mp> integrals(size_t(n_spins) * n_var, Mp(quad_prec));
        auto integral = [&](int li, int j) -> mpfr_srcptr {
            return integrals[size_t(li) * n_var + j].v;
        };
        std::vector<Mp> Pl(Lmax + 1, Mp(quad_prec));
        std::vector<Mp> rhot_pow(Nmax + 1, Mp(quad_prec));
        std::vector<Mp> rhou_pow(Nmax + 1, Mp(quad_prec));

        for (size_t pi = 0; pi + 1 < panel_edges.size(); ++pi) {
            mpfr_add(w_mid, panel_edges[pi].v, panel_edges[pi + 1].v, MPFR_RNDN);
            mpfr_div_ui(w_mid, w_mid, 2, MPFR_RNDN);
            mpfr_sub(w_half, panel_edges[pi + 1].v, panel_edges[pi].v, MPFR_RNDN);
            mpfr_div_ui(w_half, w_half, 2, MPFR_RNDN);
            for (int q = 0; q < Nq; ++q) {
                mpfr_mul(tmp, w_half, gl_x[q].v, MPFR_RNDN);
                mpfr_add(w, tmp, w_mid, MPFR_RNDN);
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
                legendre(Pl, Lmax, z, tmp, tmp2);
                mpfr_add_ui(tmp, s, 4, MPFR_RNDN);
                mpfr_sub(tmp, tmp, w2, MPFR_RNDN);
                mpfr_sqrt(sq_4mu, tmp, MPFR_RNDN);
                rho_powers(rhot_pow, w, sq_8_3.v, num, den);
                rho_powers(rhou_pow, sq_4mu, sq_8_3.v, num, den);

                mpfr_ui_div(num, 1, w, MPFR_RNDN);
                mpfr_ui_div(den, 1, sq_4mu, MPFR_RNDN);
                mpfr_add(values[first].v, num, den, MPFR_RNDN);
                for (int a = 1; a <= Nmax; ++a)
                    mpfr_add(values[first+a].v, rhot_pow[a].v, rhou_pow[a].v, MPFR_RNDN);
                for (int j = first + Nmax + 1; j < n_var; ++j) {
                    const int a = basis[j].a, b = basis[j].b;
                    mpfr_mul(values[j].v, rhot_pow[a].v, rhou_pow[b].v, MPFR_RNDN);
                    if (a != b) {
                        mpfr_mul(num, rhot_pow[b].v, rhou_pow[a].v, MPFR_RNDN);
                        mpfr_add(values[j].v, values[j].v, num, MPFR_RNDN);
                    }
                }
                // P_l is even. The common factor two restores [-1,1].
                for (int li = 0; li < n_spins; ++li) {
                    mpfr_mul(tmp, wt, Pl[spins[li]].v, MPFR_RNDN);
                    mpfr_mul_2ui(tmp, tmp, 1, MPFR_RNDN);
                    Mp *row = integrals.data() + size_t(li) * n_var;
                    for (int j = first; j < n_var; ++j) {
                        mpfr_mul(num, tmp, values[j].v, MPFR_RNDN);
                        mpfr_add(row[j].v, row[j].v, num, MPFR_RNDN);
                    }
                }
            }
        }

        if (complete && prob.wire.head) {
            // Subtracted positivity, arXiv:2210.01502 (A.11). Only the
            // two-variable terms have imaginary partial waves above Lcut.
            // Reuse the unrounded quadrature. Normalizing a positive row by
            // its largest entry keeps the suppressed forward tail visible.
            std::vector<Mp> tail(Nmax+1, Mp(quad_prec)), row(n_var, Mp(quad_prec));
            for (int h=0; h<nt; ++h) {
                mpfr_set_d(tmp, transfer[h], MPFR_RNDN);
                mpfr_ui_sub(w, 4, tmp, MPFR_RNDN);
                mpfr_sqrt(w, w, MPFR_RNDN);
                mpfr_add(sq_4mu, s, tmp, MPFR_RNDN);
                mpfr_sqrt(sq_4mu, sq_4mu, MPFR_RNDN);
                rho_powers(rhot_pow, w, sq_8_3.v, num, den);
                rho_powers(rhou_pow, sq_4mu, sq_8_3.v, num, den);
                mpfr_mul_ui(z, tmp, 2, MPFR_RNDN);
                mpfr_div(z, z, sm4, MPFR_RNDN);
                mpfr_add_ui(z, z, 1, MPFR_RNDN);
                legendre(Pl, Lcut, z, tmp, tmp2);
                for (int a=1; a<=Nmax; ++a) {
                    mpfr_add(tail[a].v, rhot_pow[a].v, rhou_pow[a].v, MPFR_RNDN);
                    for (int l=0; l<=Lcut; l+=2) {
                        mpfr_mul_ui(tmp, Pl[l].v, 2*l+1, MPFR_RNDN);
                        mpfr_div_2ui(tmp, tmp, 1, MPFR_RNDN);
                        mpfr_fms(tmp2, tmp, integral(l/2,first+a), tail[a].v, MPFR_RNDN);
                        mpfr_neg(tail[a].v, tmp2, MPFR_RNDN);
                    }
                }
                mpfr_set_zero(den, 1);
                for (int j=0; j<n_var; ++j) {
                    if (basis[j].kind != 2) continue;
                    const int a=basis[j].a, b=basis[j].b;
                    mpfr_mul(row[j].v, rhos_im[a].v, tail[b].v, MPFR_RNDN);
                    if (a!=b) mpfr_fma(row[j].v, rhos_im[b].v, tail[a].v, row[j].v, MPFR_RNDN);
                    mpfr_abs(tmp, row[j].v, MPFR_RNDN);
                    mpfr_max(den, den, tmp, MPFR_RNDN);
                }
                if (mpfr_zero_p(den)) continue;
                for (int j=0; j<n_var; ++j) {
                    if (basis[j].kind != 2) continue;
                    mpfr_div(tmp, row[j].v, den, MPFR_RNDN);
                    mpfr_neg(tmp, tmp, MPFR_RNDN);
                    prob.wire.put(j, nt*k+h, tmp);
                }
            }
        }

        // Fill disc_re and disc_im (rounded cleanly to store_prec)
        for (int li = 0; li < n_spins; ++li) {
            const int d_idx = k * n_spins + li;
            const size_t row_off = static_cast<size_t>(d_idx) * n_var;
            const bool is_l0 = (spins[li] == 0);
            for (int j = 0; j < n_var; ++j) {
                const auto &bt = basis[j];
                mpfr_set_ui(re_s, 0, MPFR_RNDN);
                mpfr_set_ui(im_s, 0, MPFR_RNDN);
                if (bt.kind == 0) {
                    if (is_l0) mpfr_set_ui(re_s, 2, MPFR_RNDN);
                } else if (bt.kind == 3) {
                    // 1/sqrt(4 - (s+i0)) = i/sqrt(s-4) (l=0 only) + int_{-1}^1 P_l (1/sqrt(4-t)+1/sqrt(4-u)) dz
                    mpfr_set(re_s, integral(li, first), MPFR_RNDN);
                    if (is_l0) {
                        // prefac * (2 / sqrt(s-4)) = (rho2_s / (32*pi)) * (2 / sqrt(s-4)) = 1 / (16*pi*sqrt(s))
                        // Store im_s = 2 / sqrt(s-4); multiplying by prefac below cancels sqrt(s-4) exactly.
                        mpfr_ui_div(im_s, 2, sq_sm4, MPFR_RNDN);
                    }
                } else if (bt.kind == 1) {
                    mpfr_set(re_s, integral(li, j), MPFR_RNDN);
                    if (is_l0) {
                        mpfr_mul_ui(tmp, rhos_re[bt.a].v, 2, MPFR_RNDN);
                        mpfr_add(re_s, re_s, tmp, MPFR_RNDN);
                        mpfr_mul_ui(im_s, rhos_im[bt.a].v, 2, MPFR_RNDN);
                    }
                } else {
                    const int a = bt.a, b = bt.b;
                    const auto I1_b = integral(li, first+b);
                    mpfr_mul(re_s, rhos_re[a].v, I1_b, MPFR_RNDN);
                    mpfr_mul(im_s, rhos_im[a].v, I1_b, MPFR_RNDN);
                    if (a != b) {
                        const auto I1_a = integral(li, first+a);
                        mpfr_mul(tmp, rhos_re[b].v, I1_a, MPFR_RNDN);
                        mpfr_add(re_s, re_s, tmp, MPFR_RNDN);
                        mpfr_mul(tmp, rhos_im[b].v, I1_a, MPFR_RNDN);
                        mpfr_add(im_s, im_s, tmp, MPFR_RNDN);
                    }
                    mpfr_add(re_s, re_s, integral(li, j), MPFR_RNDN);
                }
                if (complete && is_l0)
                    mpfr_add_si(re_s, re_s, 2*subtraction(bt), MPFR_RNDN);
                if (wire_bits) {
                    size_t place = prob.wire.head + 2ull*d_idx;
                    mpfr_mul(tmp, im_s, prefac, MPFR_RNDN);
                    prob.wire.put(j, place, tmp);
                    mpfr_mul(tmp, re_s, prefac, MPFR_RNDN);
                    mpfr_neg(tmp,tmp,MPFR_RNDN);
                    prob.wire.put(j, place+1, tmp);
                    continue;
                }
                mpfr_mul(tmp, re_s, prefac, MPFR_RNDN);
                mpfr_set(prob.disc_re[row_off + j].v, tmp, MPFR_RNDN);
                mpfr_mul(tmp, im_s, prefac, MPFR_RNDN);
                mpfr_set(prob.disc_im[row_off + j].v, tmp, MPFR_RNDN);
            }
        }

        mpfr_clears(phi, tan_half, s, sm4, sq_sm4, sq_s, rho2_s, inv32pi, prefac,
                    w_lo, w_hi, w_mid, w_half, w, w2, z, sq_4mu, dz_dw, wt,
                    tmp, tmp2, re_s, im_s, num, den, (mpfr_ptr)0);
    }
    return prob;
}

struct QrResult {
    Problem qr;
    std::vector<Mp> R;
    bool full_rank = false;
    double min_r_diag = 0.0;
    double max_orth_err = 0.0;
};

void solve_rt_rhs(int n, mpfr_prec_t prec, const std::vector<Mp> &R,
                  const Mp *src, Mp *dst) {
    mpfr_t acc, tmp;
    mpfr_inits2(prec, acc, tmp, (mpfr_ptr)0);
    for (int i = 0; i < n; ++i) {
        mpfr_set(acc, src[i].v, MPFR_RNDN);
        for (int k = 0; k < i; ++k) {
            mpfr_mul(tmp, R[static_cast<size_t>(k) * n + i].v, dst[k].v, MPFR_RNDN);
            mpfr_sub(acc, acc, tmp, MPFR_RNDN);
        }
        mpfr_div(dst[i].v, acc, R[static_cast<size_t>(i) * n + i].v, MPFR_RNDN);
    }
    mpfr_clears(acc, tmp, (mpfr_ptr)0);
}

QrResult qr_precondition(const Problem &src, int threads = 0) {
    const int n = src.n_var;
    const int md = src.n_disc;
    const int rows = 2 * md;
    const mpfr_prec_t prec = src.prec;

    QrResult out;
    out.full_rank = (rows >= n && n > 0);
    if (!out.full_rank) return out;

    std::vector<Mp> R(static_cast<size_t>(n) * n, Mp(prec));
    mpfr_t dot, tmp_s;
    mpfr_inits2(prec, dot, tmp_s, (mpfr_ptr)0);

    double min_diag = std::numeric_limits<double>::infinity();
    const int n_limbs = static_cast<int>(prec / 64);
    const size_t elem_bytes = 12 + static_cast<size_t>(n_limbs) * 8;
    const size_t mn = static_cast<size_t>(rows) * n;
    const size_t nn = static_cast<size_t>(n) * n;
    std::vector<uint8_t> q_wire(mn * elem_bytes, 0);
    std::vector<uint8_t> r_wire(nn * elem_bytes, 0);

    #pragma omp parallel for schedule(static)
    for (int j = 0; j < n; ++j) {
        size_t col_off = static_cast<size_t>(j) * rows;
        for (int d = 0; d < md; ++d) {
            encode_mpfr_wire(src.disc_re[static_cast<size_t>(d) * n + j].v, prec, n_limbs,
                             q_wire.data() + (col_off + 2 * d) * elem_bytes);
            encode_mpfr_wire(src.disc_im[static_cast<size_t>(d) * n + j].v, prec, n_limbs,
                             q_wire.data() + (col_off + 2 * d + 1) * elem_bytes);
        }
    }

    int qr_rc = sdpx_qr_factor_wire(
        static_cast<uint32_t>(prec),
        static_cast<uint32_t>(threads > 0 ? threads : 0),
        static_cast<uint64_t>(rows),
        static_cast<uint64_t>(n),
        q_wire.data(),
        r_wire.data());
    if (qr_rc != 0) {
        char err[512] = {};
        sdpx_last_error(err, sizeof(err));
        std::fprintf(stderr, "sdpx_qr_factor_wire failed rc=%d: %s\n", qr_rc, err);
        out.full_rank = false;
        mpfr_clears(dot, tmp_s, (mpfr_ptr)0);
        return out;
    }

    // Decode Q directly into its final layout. A second full guard-precision
    // matrix would overlap the QR workspace as well as the input and output.
    Problem dst;
    dst.n_var = n; dst.n_disc = md; dst.prec = prec; dst.spins = src.spins;
    dst.disc_re.assign(static_cast<size_t>(md) * n, Mp(prec));
    dst.disc_im.assign(static_cast<size_t>(md) * n, Mp(prec));
    auto entry = [&](int j, int r) -> Mp & {
        return (r % 2 ? dst.disc_im : dst.disc_re)[static_cast<size_t>(r / 2) * n + j];
    };
    int invalid = 0;
    #pragma omp parallel for schedule(static) reduction(|:invalid)
    for (int j = 0; j < n; ++j) {
        const size_t col_off = static_cast<size_t>(j) * rows;
        for (int r = 0; r < rows; ++r) {
            invalid |= !decode_mpfr_wire(q_wire.data() + (col_off + r) * elem_bytes, prec, n_limbs, entry(j, r).v);
        }
        for (int i = 0; i <= j; ++i) {
            invalid |= !decode_mpfr_wire(r_wire.data() + (static_cast<size_t>(j) * n + i) * elem_bytes,
                                        prec, n_limbs, R[static_cast<size_t>(i) * n + j].v);
        }
    }
    std::vector<uint8_t>().swap(q_wire);
    std::vector<uint8_t>().swap(r_wire);
    if (invalid) {
        out.full_rank = false;
        mpfr_clears(dot, tmp_s, (mpfr_ptr)0);
        return out;
    }
    for (int j = 0; j < n; ++j) {
        const Mp &diag = R[static_cast<size_t>(j) * n + j];
        if (!mpfr_number_p(diag.v) || mpfr_sgn(diag.v) <= 0) {
            out.full_rank = false;
            mpfr_clears(dot, tmp_s, (mpfr_ptr)0);
            return out;
        }
        min_diag = std::min(min_diag, mpfr_get_d(diag.v, MPFR_RNDN));
    }

    // Forming Q from I - V T Vᵀ is backward stable in matrix norm, but
    // absolute roundoff can replace a near-threshold row entirely. A later
    // Lorentz boost magnifies that error. Restore such rows from the original
    // amplitudes in the same basis, by solving Rᵀ qᵢ = aᵢ at guard precision.
    int restored = 0;
    #pragma omp parallel for schedule(dynamic, 1) reduction(+:restored)
    for (int r = 0; r < rows; ++r) {
        const size_t off = static_cast<size_t>(r / 2) * n;
        const Mp *raw = (r % 2 ? src.disc_im : src.disc_re).data() + off;
        Mp *q = &entry(0, r);
        bool small = true;
        for (int j = 0; j < n; ++j) {
            if (!mpfr_zero_p(q[j].v) && mpfr_get_exp(q[j].v) > -(prec / 3)) {
                small = false;
                break;
            }
        }
        if (small) {
            solve_rt_rhs(n, prec, R, raw, q);
            ++restored;
        }
    }
    std::printf("QR_ROWS restored=%d\n", restored);

    // Spot-check orthogonality
    double max_orth = 0.0;
    std::vector<int> probe_cols;
    for (int p = 0; p < n; p += std::max(1, n / 16)) probe_cols.push_back(p);
    if (probe_cols.back() != n - 1) probe_cols.push_back(n - 1);
    for (size_t a = 0; a < probe_cols.size(); ++a) {
        for (size_t b = a; b < probe_cols.size(); ++b) {
            int ci = probe_cols[a], cj = probe_cols[b];
            mpfr_set_ui(dot, 0, MPFR_RNDN);
            for (int r = 0; r < rows; ++r) {
                mpfr_mul(tmp_s, entry(ci, r).v, entry(cj, r).v, MPFR_RNDN);
                mpfr_add(dot, dot, tmp_s, MPFR_RNDN);
            }
            if (ci == cj) mpfr_sub_ui(dot, dot, 1, MPFR_RNDN);
            double err = std::fabs(mpfr_get_d(dot, MPFR_RNDN));
            if (err > max_orth) max_orth = err;
        }
    }

    dst.c_obj.assign(n, Mp(prec));
    dst.c2_obj.assign(n, Mp(prec));
    solve_rt_rhs(n, prec, R, src.c_obj.data(), dst.c_obj.data());
    solve_rt_rhs(n, prec, R, src.c2_obj.data(), dst.c2_obj.data());
    mpfr_clears(dot, tmp_s, (mpfr_ptr)0);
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
}

struct AuditMetrics {
    bool ok = false;
    Mp neg_c0, c2, disc_viol, rp, rd, gap, comp;
    explicit AuditMetrics(mpfr_prec_t prec = 768)
        : neg_c0(prec), c2(prec), disc_viol(prec), rp(prec), rd(prec), gap(prec), comp(prec) {
        for (auto *p : {&neg_c0, &c2, &disc_viol, &rp, &rd, &gap, &comp}) mpfr_set_nan(p->v);
    }

    bool passes(const char *feas_tol, const char *gap_tol) const {
        if (!ok) return false;
        Mp feas(mpfr_get_prec(rd.v)), limit(mpfr_get_prec(rd.v));
        mpfr_set_str(feas.v, feas_tol, 10, MPFR_RNDN);
        mpfr_set_str(limit.v, gap_tol, 10, MPFR_RNDN);
        return mpfr_lessequal_p(disc_viol.v, feas.v) && mpfr_lessequal_p(rp.v, feas.v)
            && mpfr_lessequal_p(rd.v, feas.v) && mpfr_lessequal_p(gap.v, limit.v)
            && mpfr_lessequal_p(comp.v, limit.v);
    }
};

// Independently check the returned x, z, s against full-precision input.
// An absolute disc violation alone is inconclusive on tiny high-spin rows:
// a near-zero v can carry a multiplier many orders larger than the data.
AuditMetrics audit_problem(const Problem &p, const std::vector<Mp> &x,
                           const Mp *z, const Mp *s, double theta, double gamma) {
    const int n = p.n_var, count = p.n_disc;
    const auto g = p.prec;
    const auto rnd = MPFR_RNDN;
    AuditMetrics a(g);
    if (static_cast<int>(x.size()) != n || count == 0) return a;
    auto dot = [&](Mp &out, const Mp *row) {
        Mp acc(g);
        for (int j = 0; j < n; ++j) mpfr_fma(acc.v, row[j].v, x[j].v, acc.v, rnd);
        mpfr_set(out.v, acc.v, rnd);
    };
    dot(a.neg_c0, p.c_obj.data());
    dot(a.c2, p.c2_obj.data());
    std::vector<Mp> disc(count, Mp(g)), primal(count, Mp(g)), station(n, Mp(g));
    int bad = 0;
    #pragma omp parallel for schedule(static) reduction(|:bad)
    for (int d = 0; d < count; ++d) {
        const size_t off = static_cast<size_t>(d) * n;
        Mp u(g), v(g), t(g);
        dot(u, p.disc_re.data() + off);
        dot(v, p.disc_im.data() + off);
        const Mp *slack = s + 3 * d;
        auto add_square = [&]() { mpfr_fma(primal[d].v, t.v, t.v, primal[d].v, rnd); };
        mpfr_sub_ui(t.v, slack[0].v, 1, rnd);
        add_square();
        mpfr_sub_ui(t.v, slack[1].v, 1, rnd);
        mpfr_add(t.v, t.v, v.v, rnd);
        add_square();
        mpfr_sub(t.v, slack[2].v, u.v, rnd);
        add_square();
        mpfr_fmma(t.v, u.v, u.v, v.v, v.v, rnd);
        mpfr_mul_2ui(v.v, v.v, 1, rnd);
        mpfr_sub(disc[d].v, t.v, v.v, rnd);
        for (const Mp *w : {slack, z + 3 * d}) {
            mpfr_fmms(t.v, w[0].v, w[0].v, w[1].v, w[1].v, rnd);
            mpfr_fms(t.v, w[2].v, w[2].v, t.v, rnd);
            bad |= mpfr_sgn(w[0].v) < 0 || !mpfr_number_p(t.v) || mpfr_sgn(t.v) > 0;
        }
    }
    Mp ct(g), st(g), obj(g), dual(g), norm(g), t(g);
    mpfr_set_d(ct.v, std::cos(theta), rnd);
    mpfr_set_d(st.v, gamma * std::sin(theta), rnd);
    mpfr_fmms(obj.v, ct.v, a.neg_c0.v, st.v, a.c2.v, rnd);
    mpfr_set_ui(norm.v, 1, rnd);
    for (int j = 0; j < n; ++j) {
        mpfr_fmms(station[j].v, st.v, p.c2_obj[j].v, ct.v, p.c_obj[j].v, rnd);
        mpfr_abs(t.v, station[j].v, rnd);
        mpfr_max(norm.v, norm.v, t.v, rnd);
    }
    #pragma omp parallel for schedule(static)
    for (int j = 0; j < n; ++j) {
        Mp product(g);
        for (int d = 0; d < count; ++d) {
            const size_t k = static_cast<size_t>(d) * n + j;
            mpfr_fmms(product.v, p.disc_im[k].v, z[3*d+1].v, p.disc_re[k].v, z[3*d+2].v, rnd);
            mpfr_add(station[j].v, station[j].v, product.v, rnd);
        }
    }
    mpfr_set_zero(a.rp.v, 1);
    mpfr_set_zero(a.rd.v, 1);
    mpfr_set_inf(a.disc_viol.v, -1);
    for (const auto &r : station) mpfr_fma(a.rd.v, r.v, r.v, a.rd.v, rnd);
    for (int d = 0; d < count; ++d) {
        if (!mpfr_number_p(disc[d].v)) return a;
        mpfr_max(a.disc_viol.v, a.disc_viol.v, disc[d].v, rnd);
        mpfr_add(a.rp.v, a.rp.v, primal[d].v, rnd);
        mpfr_add(t.v, z[3*d].v, z[3*d+1].v, rnd);
        mpfr_add(dual.v, dual.v, t.v, rnd);
    }
    mpfr_sqrt(a.rp.v, a.rp.v, rnd);
    mpfr_sqrt(a.rd.v, a.rd.v, rnd);
    mpfr_div(a.rd.v, a.rd.v, norm.v, rnd);
    std::vector<mpfr_ptr> sp(3*count), zp(3*count);
    for (int i = 0; i < 3*count; ++i) {
        sp[i] = const_cast<mpfr_ptr>(s[i].v);
        zp[i] = const_cast<mpfr_ptr>(z[i].v);
    }
    mpfr_dot(a.comp.v, sp.data(), zp.data(), sp.size(), rnd);
    mpfr_sub(a.gap.v, obj.v, dual.v, rnd);
    mpfr_abs(t.v, obj.v, rnd);
    mpfr_abs(norm.v, dual.v, rnd);
    mpfr_min(norm.v, norm.v, t.v, rnd);
    if (mpfr_cmp_ui(norm.v, 1) < 0) mpfr_set_ui(norm.v, 1, rnd);
    for (Mp *r : {&a.gap, &a.comp}) {
        mpfr_abs(r->v, r->v, rnd);
        mpfr_div(r->v, r->v, norm.v, rnd);
    }
    a.ok = !bad && mpfr_number_p(obj.v) && mpfr_number_p(dual.v)
        && mpfr_number_p(a.rp.v) && mpfr_number_p(a.rd.v)
        && mpfr_number_p(a.gap.v) && mpfr_number_p(a.comp.v);
    return a;
}

bool recover_raw_solution(const Problem &raw_prob, const std::vector<Mp> &qr_R,
                          const std::vector<Mp> &u_sol, std::vector<Mp> &alpha_out) {
    const int n = raw_prob.n_var;
    alpha_out.assign(n, Mp(raw_prob.prec));
    mpfr_t acc, tmp_r;
    mpfr_inits2(raw_prob.prec, acc, tmp_r, (mpfr_ptr)0);
    bool ok = true;
    for (int i = n - 1; i >= 0; --i) {
        mpfr_set(acc, u_sol[i].v, MPFR_RNDN);
        for (int k = i + 1; k < n; ++k) {
            mpfr_mul(tmp_r, qr_R[static_cast<size_t>(i) * n + k].v, alpha_out[k].v, MPFR_RNDN);
            mpfr_sub(acc, acc, tmp_r, MPFR_RNDN);
        }
        mpfr_div(alpha_out[i].v, acc, qr_R[static_cast<size_t>(i) * n + i].v, MPFR_RNDN);
        if (!mpfr_number_p(alpha_out[i].v)) ok = false;
    }
    mpfr_clears(acc, tmp_r, (mpfr_ptr)0);
    return ok;
}

void encode_q_angle(const Problem &prob, double theta_rad, double gamma,
                    int prec_bits, int n_limbs, size_t elem_bytes, std::vector<uint8_t> &q_buf) {
    // Maximize cos(theta)*(-c_0) - gamma*sin(theta)*c_2
    // <=> Minimize -(cos(theta)*c_obj - gamma*sin(theta)*c2_obj)^T x
    const int n = prob.n_var;
    q_buf.resize(static_cast<size_t>(n) * elem_bytes);
    mpfr_t ct, st, t1, t2, val;
    mpfr_inits2(prob.prec, ct, st, t1, t2, val, (mpfr_ptr)0);
    mpfr_set_d(ct, std::cos(theta_rad), MPFR_RNDN);
    mpfr_set_d(st, gamma * std::sin(theta_rad), MPFR_RNDN);
    for (int j = 0; j < n; ++j) {
        mpfr_mul(t1, ct, prob.c_obj[j].v, MPFR_RNDN);
        mpfr_mul(t2, st, prob.c2_obj[j].v, MPFR_RNDN);
        mpfr_sub(val, t1, t2, MPFR_RNDN);
        mpfr_neg(val, val, MPFR_RNDN);
        encode_mpfr_wire(val, prec_bits, n_limbs, q_buf.data() + static_cast<size_t>(j) * elem_bytes);
    }
    mpfr_clears(ct, st, t1, t2, val, (mpfr_ptr)0);
}

PackedProblem pack_sdpx_problem(const Problem &prob, int prec_bits, double theta_rad = 0.0, double gamma = 10.0,
                                WireRows *wire = nullptr) {
    const int head = wire ? wire->head : 0;
    PackedProblem pk;
    pk.n = prob.n_var;
    pk.m = head + 3 * prob.n_disc;
    pk.n_limbs = prec_bits / 64;
    pk.elem_bytes = prec_bits == 53 ? 8 : 12 + static_cast<size_t>(pk.n_limbs) * 8;

    encode_q_angle(prob, theta_rad, gamma, prec_bits, pk.n_limbs, pk.elem_bytes, pk.q_buf);

    pk.b_buf.resize(static_cast<size_t>(pk.m) * pk.elem_bytes);
    mpfr_t one, zero, neg_re;
    mpfr_inits2(prec_bits, one, zero, neg_re, (mpfr_ptr)0);
    mpfr_set_ui(one, 1, MPFR_RNDN);
    mpfr_set_ui(zero, 0, MPFR_RNDN);
    for (int i = 0; i < head; ++i)
        encode_mpfr_wire(zero,prec_bits,pk.n_limbs,pk.b_buf.data()+static_cast<size_t>(i)*pk.elem_bytes);
    for (int d = 0; d < prob.n_disc; ++d) {
        encode_mpfr_wire(one,  prec_bits, pk.n_limbs, pk.b_buf.data() + static_cast<size_t>(head + 3 * d + 0) * pk.elem_bytes);
        encode_mpfr_wire(one,  prec_bits, pk.n_limbs, pk.b_buf.data() + static_cast<size_t>(head + 3 * d + 1) * pk.elem_bytes);
        encode_mpfr_wire(zero, prec_bits, pk.n_limbs, pk.b_buf.data() + static_cast<size_t>(head + 3 * d + 2) * pk.elem_bytes);
    }

    // Raw unboosted Q_3 rows: s_0 = 1, s_1 = 1 - Im, s_2 = Re (SDPX.rs applies internal light-cone boost).
    pk.a_colptr.assign(pk.n + 1, 0);
    if (wire) {
        wire->compact(pk);
    } else {
        pk.a_rowval.reserve(static_cast<size_t>(pk.n) * 2 * prob.n_disc);
        pk.a_nzval.reserve(static_cast<size_t>(pk.n) * 2 * prob.n_disc * pk.elem_bytes);
        std::vector<uint8_t> enc(pk.elem_bytes);

        for (int j = 0; j < pk.n; ++j) {
            pk.a_colptr[j] = pk.a_rowval.size();
            for (int d = 0; d < prob.n_disc; ++d) {
                size_t off = static_cast<size_t>(d) * pk.n + j;
                if (!mpfr_zero_p(prob.disc_im[off].v)) {
                    pk.a_rowval.push_back(3 * d + 1);
                    encode_mpfr_wire(prob.disc_im[off].v, prec_bits, pk.n_limbs, enc.data());
                    pk.a_nzval.insert(pk.a_nzval.end(), enc.begin(), enc.end());
                }
                if (!mpfr_zero_p(prob.disc_re[off].v)) {
                    mpfr_neg(neg_re, prob.disc_re[off].v, MPFR_RNDN);
                    pk.a_rowval.push_back(3 * d + 2);
                    encode_mpfr_wire(neg_re, prec_bits, pk.n_limbs, enc.data());
                    pk.a_nzval.insert(pk.a_nzval.end(), enc.begin(), enc.end());
                }
            }
        }
        pk.a_colptr[pk.n] = pk.a_rowval.size();
    }
    pk.p_colptr.assign(pk.n + 1, 0);
    if (head) pk.cones.push_back(sdpx_cone{1,0,static_cast<uint64_t>(head),sdpx_scalars{}});
    pk.cones.resize(pk.cones.size() + prob.n_disc, sdpx_cone{2,0,3,sdpx_scalars{}});
    mpfr_clears(one, zero, neg_re, (mpfr_ptr)0);
    return pk;
}

// Stream the existing FFI buffers straight into the native benchmark driver.
// SDPXB v1 uses little endian, 64-bit CSC indices, and no settings here.
void emit_problem(const PackedProblem &pk, int bits) {
    uint64_t tag = 0;
    uint32_t width = 0;
    if (sdpx_wire_info(bits, &tag, &width) || width != pk.elem_bytes)
        throw std::runtime_error("unsupported SDPX scalar layout");
    auto bytes = [](const void *p, size_t size) {
        if (size && std::fwrite(p, 1, size, stdout) != size)
            throw std::runtime_error("failed to write SDPXB stream");
    };
    auto u32 = [&](uint32_t x) { uint8_t b[4]; write_le_i32(b, x); bytes(b, 4); };
    auto u64 = [&](uint64_t x) { uint8_t b[8]; write_le_u64(b, x); bytes(b, 8); };
    bytes("SDPXB\0\1\0", 8);
    u32(bits == 53 ? 0 : 2);
    u32(width);
    u64(bits == 53 ? 0 : tag);
    u64(pk.n); u64(pk.m); u64(0); u64(pk.a_rowval.size());
    u64(pk.cones.size()); u64(0); u64(0);
    for (auto &cone : pk.cones) { u32(cone.kind); u32(0); u64(cone.dim); }
    for (auto x : pk.p_colptr) u64(x);
    bytes(pk.q_buf.data(), pk.q_buf.size());
    for (auto x : pk.a_colptr) u64(x);
    for (auto x : pk.a_rowval) u64(x);
    bytes(pk.a_nzval.data(), pk.a_nzval.size());
    bytes(pk.b_buf.data(), pk.b_buf.size());
    if (std::fflush(stdout)) throw std::runtime_error("failed to flush SDPXB stream");
}

bool audit_wire(sdpx_handle *solver, const PackedProblem &pk, const Problem &prob,
                const Problem *raw, const std::vector<Mp> *r, double theta, double gamma,
                AuditMetrics &qr_check, AuditMetrics &raw_check) {
    uint64_t len = 0;
    const size_t count = static_cast<size_t>(pk.n) + 2 * pk.m;
    if (sdpx_result_wire(solver, nullptr, 0, &len) != 0 || len < count * pk.elem_bytes) return false;
    std::vector<uint8_t> out(len);
    if (sdpx_result_wire(solver, out.data(), len, &len) != 0) return false;
    std::vector<Mp> x(pk.n, Mp(prob.prec)), zs(2 * pk.m, Mp(prob.prec));
    for (size_t j = 0; j < count; ++j) {
        auto &v = j < x.size() ? x[j] : zs[j - x.size()];
        if (!decode_mpfr_wire(out.data() + j * pk.elem_bytes, 64 * pk.n_limbs, pk.n_limbs, v.v)
            || !mpfr_number_p(v.v)) return false;
    }
    qr_check = audit_problem(prob, x, zs.data(), zs.data() + pk.m, theta, gamma);
    if (raw && r) {
        std::vector<Mp> alpha;
        if (!recover_raw_solution(*raw, *r, x, alpha)) return false;
        raw_check = audit_problem(*raw, alpha, zs.data(), zs.data() + pk.m, theta, gamma);
    } else {
        raw_check = qr_check;
    }
    return true;
}

// A_raw = A_qr R, so r_d(raw) = Rᵀ r_d(qr) before input rounding.
// Convert the requested *original* feasibility tolerance into QR units.
// Bound ||R||₂ by its Frobenius norm, and ||q_qr||∞ uniformly over a
// scan. This never loosens the QR test. The guard audit still evaluates
// both bases independently, including errors in tiny rows and in the wire.
std::string qr_feasibility(const Problem &p, const std::vector<Mp> *r,
                           const char *requested, double gamma = 0) {
    if (!r) return requested;
    Mp norm(p.prec), scale(p.prec), t(p.prec), u(p.prec);
    for (const auto &v : *r) mpfr_fma(norm.v, v.v, v.v, norm.v, MPFR_RNDU);
    mpfr_sqrt(norm.v, norm.v, MPFR_RNDU);
    mpfr_set_ui(scale.v, 1, MPFR_RNDN);
    for (int j = 0; j < p.n_var; ++j) {
        mpfr_abs(t.v, p.c_obj[j].v, MPFR_RNDU);
        mpfr_abs(u.v, p.c2_obj[j].v, MPFR_RNDU);
        mpfr_mul_d(u.v, u.v, std::abs(gamma), MPFR_RNDU);
        mpfr_add(t.v, t.v, u.v, MPFR_RNDU);
        mpfr_max(scale.v, scale.v, t.v, MPFR_RNDU);
    }
    mpfr_mul(scale.v, scale.v, norm.v, MPFR_RNDU);
    if (mpfr_cmp_ui(scale.v, 1) <= 0) return requested;
    mpfr_set_str(t.v, requested, 10, MPFR_RNDN);
    mpfr_div_2si(t.v, t.v, mpfr_get_exp(scale.v), MPFR_RNDD);
    char buf[64];
    mpfr_snprintf(buf, sizeof(buf), "%.20RDe", t.v);
    std::printf("QR_TOL original=%s internal=%s guard_bits=%ld\n", requested, buf,
                static_cast<long>(mpfr_get_exp(scale.v)));
    return buf;
}

// The free amplitude is on the boundary of each disc. The solver applies
// its interior shift after presolve, boosts and equilibration.
bool start_at_origin(sdpx_handle *h, const PackedProblem &pk) {
    std::vector<uint8_t> x(static_cast<size_t>(pk.n) * pk.elem_bytes);
    Mp zero(pk.n_limbs * 64);
    for (int j = 0; j < pk.n; ++j)
        encode_mpfr_wire(zero.v, pk.n_limbs * 64, pk.n_limbs, x.data() + j * pk.elem_bytes);
    sdpx_scalars point{2, static_cast<uint32_t>(pk.elem_bytes), static_cast<uint64_t>(pk.n),
                       nullptr, reinterpret_cast<const char *const *>(x.data())};
    if (sdpx_set_initial_primal(h, &point) == 0) return true;
    std::fprintf(stderr, "failed to initialize the primal point\n");
    return false;
}

int solve_sdpx_single(const Problem &prob, int prec_bits, int threads,
                      double gap_tol, double feas_tol, int max_iter, const std::string &tag,
                      bool primal_start, const Problem *raw_prob = nullptr, const std::vector<Mp> *qr_R = nullptr) {
    auto t0 = Clock::now();
    PackedProblem pk = pack_sdpx_problem(prob, prec_bits);

    sdpx_scalars empty_sc{2, static_cast<uint32_t>(pk.elem_bytes), 0, nullptr, nullptr};
    sdpx_csc P_csc{static_cast<uint64_t>(pk.n), static_cast<uint64_t>(pk.n), 0, pk.p_colptr.data(), nullptr, empty_sc};
    sdpx_scalars q_sc{2, static_cast<uint32_t>(pk.elem_bytes), static_cast<uint64_t>(pk.n), nullptr, reinterpret_cast<const char *const *>(pk.q_buf.data())};
    sdpx_scalars b_sc{2, static_cast<uint32_t>(pk.elem_bytes), static_cast<uint64_t>(pk.m), nullptr, reinterpret_cast<const char *const *>(pk.b_buf.data())};
    sdpx_scalars a_sc{2, static_cast<uint32_t>(pk.elem_bytes), static_cast<uint64_t>(pk.a_rowval.size()), nullptr, reinterpret_cast<const char *const *>(pk.a_nzval.data())};
    sdpx_csc A_csc{static_cast<uint64_t>(pk.m), static_cast<uint64_t>(pk.n), static_cast<uint64_t>(pk.a_rowval.size()), pk.a_colptr.data(), pk.a_rowval.data(), a_sc};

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
    const auto internal_feas = qr_feasibility(prob, qr_R, feas_str);
    settings.tol_feas = internal_feas.c_str();
    settings.verbose = 0;

    auto t1 = Clock::now();
    sdpx_handle *solver = nullptr;
    int32_t prep_err = sdpx_prepare(&P_csc, &q_sc, &A_csc, &b_sc, pk.cones.data(), pk.cones.size(), &settings, &solver);
    if (prep_err != 0 || !solver) {
        std::fprintf(stderr, "sdpx_prepare failed: tag=%s prec=%d err=%d\n", tag.c_str(), prec_bits, prep_err);
        return 1;
    }
    if (primal_start && !start_at_origin(solver, pk)) {
        sdpx_destroy(solver);
        return 1;
    }
    // sdpx_prepare owns its copies. The warm/cold scan, in contrast,
    // still needs its original packed matrix for each cold prepare.
    std::vector<uint8_t>().swap(pk.a_nzval);
    std::vector<uint64_t>().swap(pk.a_rowval);
    auto t2 = Clock::now();
    int32_t solve_err = sdpx_solve(solver);
    auto t3 = Clock::now();

    sdpx_info res{};
    int32_t info_err = sdpx_get_info(solver, &res);

    AuditMetrics qr_audit, raw_audit;
    bool wire_ok = false;
    std::string err_reason = "ok";
    if (solve_err != 0) err_reason = "solve_failed";
    else if (info_err != 0) err_reason = "info_failed";

    if (solve_err == 0 && info_err == 0) {
        wire_ok = audit_wire(solver, pk, prob, raw_prob, qr_R, 0.0, 0.0, qr_audit, raw_audit);
        if (!wire_ok) err_reason = "invalid_wire";
    }
    const bool status_ok = res.status == 1;
    const bool audit_ok = wire_ok && qr_audit.passes(feas_str, gap_str) && raw_audit.passes(feas_str, gap_str);
    if (err_reason == "ok" && !status_ok) err_reason = "status_not_solved";
    else if (err_reason == "ok" && !audit_ok) err_reason = "audit_failed";

    double rss = 0, hwm = 0;
    read_proc_mem_mib(rss, hwm);
    mpfr_printf("SDPX_RHO tag=%s prec=%d n_var=%d n_disc=%d status=%u iters=%u audit_ok=%d err_reason=%s "
                "pack_s=%.4f prep_s=%.4f solve_s=%.4f neg_c0=%.12f neg_c0_dual=%.12f "
                "raw_neg_c0=%.12Rf raw_c2=%.12Rf pres=%.3e dres=%.3e gap_rel=%.3e "
                "qr_dv=%.15Re raw_dv=%.15Re peak_rss_mib=%.1f raw_obj_guard=%.50Rg "
                "raw_rp=%.8Re raw_rd=%.8Re raw_gap=%.8Re raw_comp=%.8Re qr_ok=%d raw_ok=%d\n",
                tag.c_str(), prec_bits, pk.n, prob.n_disc, res.status, res.iterations,
                audit_ok ? 1 : 0, err_reason.c_str(),
                elapsed_sec(t0, t1), elapsed_sec(t1, t2), elapsed_sec(t2, t3),
                -res.objective, -res.dual_objective,
                raw_audit.neg_c0.v, raw_audit.c2.v,
                res.primal_residual, res.dual_residual, res.gap_rel,
                qr_audit.disc_viol.v, raw_audit.disc_viol.v, hwm, raw_audit.neg_c0.v,
                raw_audit.rp.v, raw_audit.rd.v, raw_audit.gap.v, raw_audit.comp.v,
                qr_audit.passes(feas_str, gap_str), raw_audit.passes(feas_str, gap_str));
    std::fflush(stdout);
    sdpx_destroy(solver);
    return (solve_err == 0 && info_err == 0 && status_ok && audit_ok) ? 0 : 1;
}

int run_warm_scan(const Problem &prob, const Problem *raw_prob, const std::vector<Mp> *qr_R,
                  int prec_bits, int threads, double gap_tol, double feas_tol, int max_iter,
                  int n_angles, double step_deg, double gamma, const std::string &tag, bool primal_start) {
    PackedProblem pk = pack_sdpx_problem(prob, prec_bits, 0.0, gamma);
    sdpx_scalars empty_sc{2, static_cast<uint32_t>(pk.elem_bytes), 0, nullptr, nullptr};
    sdpx_csc P_csc{static_cast<uint64_t>(pk.n), static_cast<uint64_t>(pk.n), 0, pk.p_colptr.data(), nullptr, empty_sc};
    sdpx_scalars b_sc{2, static_cast<uint32_t>(pk.elem_bytes), static_cast<uint64_t>(pk.m), nullptr, reinterpret_cast<const char *const *>(pk.b_buf.data())};
    sdpx_scalars a_sc{2, static_cast<uint32_t>(pk.elem_bytes), static_cast<uint64_t>(pk.a_rowval.size()), nullptr, reinterpret_cast<const char *const *>(pk.a_nzval.data())};
    sdpx_csc A_csc{static_cast<uint64_t>(pk.m), static_cast<uint64_t>(pk.n), static_cast<uint64_t>(pk.a_rowval.size()), pk.a_colptr.data(), pk.a_rowval.data(), a_sc};

    char gap_str[32], feas_str[32];
    std::snprintf(gap_str, sizeof(gap_str), "%.3e", gap_tol);
    std::snprintf(feas_str, sizeof(feas_str), "%.3e", feas_tol);

    sdpx_settings settings{};
    sdpx_default_settings(&settings);
    settings.precision_bits = static_cast<uint32_t>(prec_bits);
    settings.max_threads = static_cast<uint32_t>(threads);
    settings.max_iter = static_cast<uint32_t>(max_iter);
    settings.preprocessing_flags = SDPX_PREPROCESS_RUIZ; // enable sdpx_update
    settings.tol_gap_abs = gap_str;
    settings.tol_gap_rel = gap_str;
    const auto internal_feas = qr_feasibility(prob, qr_R, feas_str, gamma);
    settings.tol_feas = internal_feas.c_str();
    settings.verbose = 0;

    std::printf("=== WARM_SCAN tag=%s prec=%d n_angles=%d step_deg=%.2f gamma=%.2f ===\n",
                tag.c_str(), prec_bits, n_angles, step_deg, gamma);
    double warm_tot_s = 0.0, cold_tot_s = 0.0;
    int warm_tot_it = 0, cold_tot_it = 0;

    bool scan_ok = true;
    auto record = [&](sdpx_handle *h, int rc, const char *phase, int k, double deg, double dt) {
        sdpx_info inf{};
        const bool have_info = sdpx_get_info(h, &inf) == 0;
        AuditMetrics qr, am;
        const bool valid = audit_wire(h, pk, prob, raw_prob, qr_R, deg * M_PI / 180.0, gamma, qr, am);
        const bool pass = rc == 0 && have_info && inf.status == 1 && valid &&
                          qr.passes(feas_str, gap_str) && am.passes(feas_str, gap_str);
        scan_ok &= pass;
        mpfr_printf("SCAN_%s k=%d deg=%.1f rc=%d status=%u iters=%u solve_s=%.4f obj=%.12f "
                    "neg_c0=%.12Rf c2=%.12Rf gap_rel=%.3e raw_dv=%.15Re audit_ok=%d "
                    "pres=%.3e dres=%.3e raw_rp=%.8Re raw_rd=%.8Re raw_gap=%.8Re raw_comp=%.8Re\n",
                    phase, k, deg, rc, inf.status, inf.iterations, dt, -inf.objective,
                    am.neg_c0.v, am.c2.v, inf.gap_rel, am.disc_viol.v, pass ? 1 : 0,
                    inf.primal_residual, inf.dual_residual, am.rp.v, am.rd.v, am.gap.v, am.comp.v);
        std::fflush(stdout);
        return static_cast<int>(inf.iterations);
    };

    // 1. Warm chain on a single persistent handle
    sdpx_handle *h_warm = nullptr;
    {
        sdpx_scalars q_sc{2, static_cast<uint32_t>(pk.elem_bytes), static_cast<uint64_t>(pk.n), nullptr, reinterpret_cast<const char *const *>(pk.q_buf.data())};
        if (sdpx_prepare(&P_csc, &q_sc, &A_csc, &b_sc, pk.cones.data(), pk.cones.size(), &settings, &h_warm) != 0) {
            std::fprintf(stderr, "warm scan prepare failed\n");
            return 1;
        }
    }
    if (primal_start && !start_at_origin(h_warm, pk)) {
        sdpx_destroy(h_warm);
        return 1;
    }
    for (int k = 0; k < n_angles; ++k) {
        double deg = k * step_deg;
        double rad = deg * M_PI / 180.0;
        if (k > 0) {
            encode_q_angle(prob, rad, gamma, prec_bits, pk.n_limbs, pk.elem_bytes, pk.q_buf);
            sdpx_scalars q_sc{2, static_cast<uint32_t>(pk.elem_bytes), static_cast<uint64_t>(pk.n), nullptr, reinterpret_cast<const char *const *>(pk.q_buf.data())};
            int32_t urc = sdpx_update(h_warm, &q_sc, &b_sc);
            if (urc != 0) { std::fprintf(stderr, "sdpx_update fail rc=%d\n", urc); return 1; }
            int32_t wrc = sdpx_warm_start_from(h_warm, h_warm);
            if (wrc != 0) { std::fprintf(stderr, "sdpx_warm_start_from fail rc=%d\n", wrc); return 1; }
        }
        auto ts0 = Clock::now();
        int32_t src = sdpx_solve(h_warm);
        auto ts1 = Clock::now();
        const double dt = elapsed_sec(ts0, ts1);
        warm_tot_s += dt;
        warm_tot_it += record(h_warm, src, "WARM", k, deg, dt);
    }
    sdpx_destroy(h_warm);

    // 2. Independent cold starts for every angle
    for (int k = 0; k < n_angles; ++k) {
        double deg = k * step_deg;
        double rad = deg * M_PI / 180.0;
        encode_q_angle(prob, rad, gamma, prec_bits, pk.n_limbs, pk.elem_bytes, pk.q_buf);
        sdpx_scalars q_sc{2, static_cast<uint32_t>(pk.elem_bytes), static_cast<uint64_t>(pk.n), nullptr, reinterpret_cast<const char *const *>(pk.q_buf.data())};
        sdpx_handle *h_cold = nullptr;
        if (sdpx_prepare(&P_csc, &q_sc, &A_csc, &b_sc, pk.cones.data(), pk.cones.size(), &settings, &h_cold) != 0) return 1;
        if (primal_start && !start_at_origin(h_cold, pk)) {
            sdpx_destroy(h_cold);
            return 1;
        }
        auto ts0 = Clock::now();
        int32_t src = sdpx_solve(h_cold);
        auto ts1 = Clock::now();
        const double dt = elapsed_sec(ts0, ts1);
        cold_tot_s += dt;
        cold_tot_it += record(h_cold, src, "COLD", k, deg, dt);
        sdpx_destroy(h_cold);
    }

    std::printf("SCAN_SUMMARY tag=%s warm_iters=%d warm_s=%.4f cold_iters=%d cold_s=%.4f "
                "iter_speedup=%.3f time_speedup=%.3f\n",
                tag.c_str(), warm_tot_it, warm_tot_s, cold_tot_it, cold_tot_s,
                static_cast<double>(cold_tot_it) / std::max(1, warm_tot_it),
                cold_tot_s / std::max(1e-9, warm_tot_s));
    std::fflush(stdout);
    return scan_ok ? 0 : 1;
}

} // namespace

int main(int argc, char **argv) try {
    int Nmax = 28, Lcut = 12, Ngrid = 300, Nq = 96;
    int prec = 256, guard_prec = 768, threads = 64, use_qr = 0, max_iter = 250;
    int warm_scan = 0, scan_angles = 6;
    bool primal_start = false, emit = false, complete = false;
    double gap_tol = 1e-12, feas_tol = -1.0, scan_step = 3.0, scan_gamma = 10.0;
    std::string tag = "rho", dump_raw = "", dump_qr = "", precs_csv = "";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--emit-sdpxb") emit = true;
        else if (a == "--complete-grid") complete = true;
        else if (a == "--nmax" && i + 1 < argc) Nmax = std::atoi(argv[++i]);
        else if (a == "--lcut" && i + 1 < argc) Lcut = std::atoi(argv[++i]);
        else if (a == "--ngrid" && i + 1 < argc) Ngrid = std::atoi(argv[++i]);
        else if (a == "--nq" && i + 1 < argc) Nq = std::atoi(argv[++i]);
        else if (a == "--prec" && i + 1 < argc) prec = std::atoi(argv[++i]);
        else if (a == "--guard-prec" && i + 1 < argc) guard_prec = std::atoi(argv[++i]);
        else if (a == "--precs" && i + 1 < argc) precs_csv = argv[++i];
        else if (a == "--threads" && i + 1 < argc) threads = std::atoi(argv[++i]);
        else if (a == "--qr" && i + 1 < argc) use_qr = std::atoi(argv[++i]);
        else if (a == "--max-iter" && i + 1 < argc) max_iter = std::atoi(argv[++i]);
        else if (a == "--gap" && i + 1 < argc) gap_tol = std::atof(argv[++i]);
        else if (a == "--feas" && i + 1 < argc) feas_tol = std::atof(argv[++i]);
        else if (a == "--tag" && i + 1 < argc) tag = argv[++i];
        else if (a == "--dump-raw" && i + 1 < argc) dump_raw = argv[++i];
        else if (a == "--dump-qr" && i + 1 < argc) dump_qr = argv[++i];
        else if (a == "--primal-start" && i + 1 < argc) primal_start = std::atoi(argv[++i]) != 0;
        else if (a == "--warm-scan" && i + 1 < argc) warm_scan = std::atoi(argv[++i]);
        else if (a == "--scan-angles" && i + 1 < argc) scan_angles = std::atoi(argv[++i]);
        else if (a == "--scan-step" && i + 1 < argc) scan_step = std::atof(argv[++i]);
        else if (a == "--scan-gamma" && i + 1 < argc) scan_gamma = std::atof(argv[++i]);
    }

    std::vector<int> prec_list;
    if (!precs_csv.empty()) {
        size_t pos = 0;
        while (pos < precs_csv.size()) {
            size_t comma = precs_csv.find(',', pos);
            std::string tok = (comma == std::string::npos) ? precs_csv.substr(pos) : precs_csv.substr(pos, comma - pos);
            if (!tok.empty() && tok != "0") prec_list.push_back(std::atoi(tok.c_str()));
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

    if (emit && (prec_list.size() != 1 || !precs_csv.empty() || guard_prec < prec || use_qr))
        throw std::runtime_error("emit requires one precision, guard >= precision, original basis");
    if (!emit && std::find(prec_list.begin(), prec_list.end(), 53) != prec_list.end())
        throw std::runtime_error("use --emit-sdpxb for Float64");
#ifdef _OPENMP
    omp_set_num_threads(threads);
#endif
    auto tg0 = Clock::now();
    if ((complete && (!emit || Nmax < 2)) || Nmax < 1 || Ngrid < 1 || Nq < 1)
        throw std::invalid_argument("invalid rho grid or basis");
    Problem prob = build_rho_problem(Nmax,Lcut,Ngrid,Nq,guard_prec,emit ? prec : 0,complete);
    auto tg1 = Clock::now();
    if (emit) {
        const auto pk = pack_sdpx_problem(prob,prec,0.0,10.0,&prob.wire);
        auto end = Clock::now();
        emit_problem(pk, prec);
        std::fprintf(stderr, "RHO_GEN %.9f %zu\n", elapsed_sec(tg0, end), prob.spins.size());
        return 0;
    }
    std::printf("GEN_RHO tag=%s Nmax=%d Lcut=%d Lmax=%d n_spins=%zu Ngrid=%d n_var=%d n_disc=%d guard_prec=%d gen_s=%.3f\n",
                tag.c_str(), Nmax, Lcut, prob.spins.back(), prob.spins.size(), Ngrid,
                prob.n_var, prob.n_disc, guard_prec, elapsed_sec(tg0, tg1));
    std::fflush(stdout);

    if (!dump_raw.empty()) write_scone_file(prob, dump_raw);

    int any_fail = 0;
    if (use_qr || !dump_qr.empty()) {
        auto tq0 = Clock::now();
        QrResult qres = qr_precondition(prob, threads);
        auto tq1 = Clock::now();
        std::printf("QR_RHO tag=%s qr_s=%.3f full_rank=%d min_r_diag=%.3e max_orth_err=%.3e\n",
                    tag.c_str(), elapsed_sec(tq0, tq1), qres.full_rank ? 1 : 0,
                    qres.min_r_diag, qres.max_orth_err);
        std::fflush(stdout);
        if (!qres.full_rank) return 1;
        if (!dump_qr.empty()) write_scone_file(qres.qr, dump_qr);

        if (warm_scan) {
            int p = prec_list.empty() ? 256 : prec_list[0];
            double ft = (feas_tol > 0.0) ? feas_tol : default_feas(p);
            return run_warm_scan(qres.qr, &prob, &qres.R, p, threads, gap_tol, ft, max_iter,
                                 scan_angles, scan_step, scan_gamma, tag, primal_start);
        }
        for (int p : prec_list) {
            double ft = (feas_tol > 0.0) ? feas_tol : default_feas(p);
            std::string t = (prec_list.size() > 1) ? (tag + "_p" + std::to_string(p)) : tag;
            if (solve_sdpx_single(qres.qr, p, threads, gap_tol, ft, max_iter, t, primal_start, &prob, &qres.R) != 0) {
                any_fail = 1;
            }
        }
        return any_fail;
    }

    if (warm_scan) {
        int p = prec_list.empty() ? 256 : prec_list[0];
        double ft = (feas_tol > 0.0) ? feas_tol : default_feas(p);
        return run_warm_scan(prob, nullptr, nullptr, p, threads, gap_tol, ft, max_iter,
                             scan_angles, scan_step, scan_gamma, tag, primal_start);
    }
    for (int p : prec_list) {
        double ft = (feas_tol > 0.0) ? feas_tol : default_feas(p);
        std::string t = (prec_list.size() > 1) ? (tag + "_p" + std::to_string(p)) : tag;
        if (solve_sdpx_single(prob, p, threads, gap_tol, ft, max_iter, t, primal_start) != 0) {
            any_fail = 1;
        }
    }
    return any_fail;
} catch (const std::invalid_argument &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 2;
}
