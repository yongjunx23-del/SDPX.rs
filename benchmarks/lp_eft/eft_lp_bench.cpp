// 4D Massless Scalar EFT Positivity LP Benchmark (C++ Native APIs: MOSEK & SDPX.rs)
// Generates exact rational s-t null constraints (GMP mpq_t) and high-precision
// Legendre dispersion kernels (MPFR), then invokes either:
//   - MOSEK 11.1 via direct C API (libmosek64.so.11.1, dlopen/linked)
//   - SDPX.rs v0.9.5 via C-ABI v4 (sdpx.h, f64 zero-copy or canonical LE MPFR wire)
//
// Measures separate gen_time_s, load_time_s, solve_time_s, solver internal time,
// iterations, bounds, residuals, and Linux /proc/self/status VmHWM (Peak RSS).

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <dlfcn.h>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include <gmp.h>
#include <mpfr.h>
#include "sdpx.h"

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_sec(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double>(t1 - t0).count();
}

// Read VmRSS and VmHWM in MiB from /proc/self/status (Linux)
void read_proc_mem_mib(double &rss_mib, double &hwm_mib) {
    rss_mib = -1.0;
    hwm_mib = -1.0;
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

// =============================================================================
// Exact GMP Rational Polynomial & Nullspace Utilities
// =============================================================================
struct Rat {
    mpq_t v;
    Rat() { mpq_init(v); }
    explicit Rat(long long num, unsigned long long den = 1) {
        mpq_init(v);
        mpq_set_si(v, num, den);
        mpq_canonicalize(v);
    }
    Rat(const Rat &o) { mpq_init(v); mpq_set(v, o.v); }
    Rat &operator=(const Rat &o) {
        if (this != &o) mpq_set(v, o.v);
        return *this;
    }
    Rat(Rat &&o) noexcept {
        mpq_init(v);
        mpq_swap(v, o.v);
    }
    Rat &operator=(Rat &&o) noexcept {
        if (this != &o) mpq_swap(v, o.v);
        return *this;
    }
    ~Rat() { mpq_clear(v); }

    bool is_zero() const { return mpq_sgn(v) == 0; }
    Rat operator+(const Rat &o) const { Rat r; mpq_add(r.v, v, o.v); return r; }
    Rat operator-(const Rat &o) const { Rat r; mpq_sub(r.v, v, o.v); return r; }
    Rat operator-() const { Rat r; mpq_neg(r.v, v); return r; }
    Rat operator*(const Rat &o) const { Rat r; mpq_mul(r.v, v, o.v); return r; }
    Rat operator/(const Rat &o) const { Rat r; mpq_div(r.v, v, o.v); return r; }
    Rat &operator+=(const Rat &o) { mpq_add(v, v, o.v); return *this; }
};

using Poly2 = std::map<std::pair<int, int>, Rat>;

Poly2 poly_mul(const Poly2 &a, const Poly2 &b) {
    Poly2 out;
    for (const auto &ka : a) {
        for (const auto &kb : b) {
            std::pair<int, int> key{ka.first.first + kb.first.first,
                                    ka.first.second + kb.first.second};
            out[key] += ka.second * kb.second;
        }
    }
    return out;
}

Poly2 poly_pow(const Poly2 &base, int e) {
    Poly2 res;
    res[{0, 0}] = Rat(1);
    for (int i = 0; i < e; ++i) res = poly_mul(res, base);
    return res;
}

Rat binom_rat(int n, int k) {
    if (k < 0 || k > n) return Rat(0);
    mpz_t b;
    mpz_init(b);
    mpz_bin_uiui(b, static_cast<unsigned long>(n), static_cast<unsigned long>(k));
    Rat r;
    mpq_set_z(r.v, b);
    mpz_clear(b);
    return r;
}

Rat kernel_val(int a, int b) {
    Rat v(b == 0 ? 1 : 0);
    Rat c = binom_rat(a + b, a);
    if ((a + b) % 2 != 0) c = -c;
    v += c;
    return v;
}

Rat eval_B_rat(int ell, int k, int q) {
    Rat s(0);
    int jmax = (q < ell) ? q : ell;
    for (int j = 0; j <= jmax; ++j) {
        Rat c = binom_rat(ell, j) * binom_rat(ell + j, j);
        s += c * kernel_val(k, q - j);
    }
    return s;
}

std::vector<int> rref_rat(std::vector<std::vector<Rat>> &A) {
    int m = static_cast<int>(A.size());
    if (m == 0) return {};
    int n = static_cast<int>(A[0].size());
    std::vector<int> pivots;
    int r = 0;
    for (int c = 0; c < n && r < m; ++c) {
        int piv = -1;
        for (int i = r; i < m; ++i) {
            if (!A[i][c].is_zero()) { piv = i; break; }
        }
        if (piv < 0) continue;
        if (piv != r) std::swap(A[r], A[piv]);
        Rat pv = A[r][c];
        for (int j = c; j < n; ++j) A[r][j] = A[r][j] / pv;
        for (int i = 0; i < m; ++i) {
            if (i != r && !A[i][c].is_zero()) {
                Rat fac = A[i][c];
                for (int j = c; j < n; ++j) A[i][j] = A[i][j] - fac * A[r][j];
            }
        }
        pivots.push_back(c);
        ++r;
    }
    return pivots;
}

std::vector<std::vector<Rat>> nullspace_rat(const std::vector<std::vector<Rat>> &M) {
    auto A = M;
    auto pivots = rref_rat(A);
    int n = static_cast<int>(M[0].size());
    std::vector<bool> is_piv(n, false);
    for (int p : pivots) is_piv[p] = true;
    std::vector<std::vector<Rat>> basis;
    for (int fc = 0; fc < n; ++fc) {
        if (is_piv[fc]) continue;
        std::vector<Rat> vec(n, Rat(0));
        vec[fc] = Rat(1);
        for (size_t ri = 0; ri < pivots.size(); ++ri) {
            vec[pivots[ri]] = -A[ri][fc];
        }
        basis.push_back(std::move(vec));
    }
    return basis;
}

// Each independent s-t null constraint of homogeneous degree d is represented as:
//   N_r(x, ell) = x^(d-2) * sum_{j=0}^{d-2} alpha_{r,j} * C(ell, j) * C(ell+j, j)
// This reduces per-(x, ell) evaluation to a degree-(d-2) exact polynomial in Legendre weights!
struct NullConstraint {
    int degree;               // d in [4, N_max]
    std::vector<Rat> j_coeff; // length d-1: coefficient of C(ell,j)*C(ell+j,j)
};

std::vector<NullConstraint> build_exact_null_constraints(int Nmax) {
    Poly2 px, py;
    px[{2, 0}] = Rat(2); px[{1, 1}] = Rat(2); px[{0, 2}] = Rat(2);
    py[{2, 1}] = Rat(-1); py[{1, 2}] = Rat(-1);

    std::vector<NullConstraint> out;
    for (int d = 4; d <= Nmax; ++d) {
        std::vector<std::pair<int, int>> pairs;
        for (int k = 2; k <= d; ++k) pairs.push_back({k, d - k});
        int np = static_cast<int>(pairs.size());

        std::vector<std::vector<Rat>> bvecs;
        for (int a = 0; a <= d / 2; ++a) {
            int rem = d - 2 * a;
            if (rem % 3 == 0) {
                int b = rem / 3;
                Poly2 p = poly_mul(poly_pow(px, a), poly_pow(py, b));
                std::vector<Rat> row(np, Rat(0));
                for (int idx = 0; idx < np; ++idx) {
                    auto it = p.find(pairs[idx]);
                    if (it != p.end()) row[idx] = it->second;
                }
                bvecs.push_back(std::move(row));
            }
        }
        auto nvs = nullspace_rat(bvecs);
        int nc = static_cast<int>(nvs.size());
        if (nc == 0) continue;

        // Evaluate on even spins 0, 2, ..., 2*d and keep linearly independent rows
        std::vector<int> spins;
        for (int ell = 0; ell <= 2 * d; ell += 2) spins.push_back(ell);
        int ns = static_cast<int>(spins.size());
        std::vector<std::vector<Rat>> eval_T(ns, std::vector<Rat>(nc, Rat(0)));
        for (int sidx = 0; sidx < ns; ++sidx) {
            int ell = spins[sidx];
            for (int r = 0; r < nc; ++r) {
                Rat val(0);
                for (int idx = 0; idx < np; ++idx) {
                    if (!nvs[r][idx].is_zero()) {
                        val += nvs[r][idx] * eval_B_rat(ell, pairs[idx].first, pairs[idx].second);
                    }
                }
                eval_T[sidx][r] = val;
            }
        }
        auto piv_rows = rref_rat(eval_T);
        for (int r : piv_rows) {
            NullConstraint nc_item;
            nc_item.degree = d;
            nc_item.j_coeff.assign(d - 1, Rat(0));
            for (int idx = 0; idx < np; ++idx) {
                int k = pairs[idx].first;
                int q = pairs[idx].second;
                if (nvs[r][idx].is_zero()) continue;
                for (int j = 0; j <= q; ++j) {
                    nc_item.j_coeff[j] += nvs[r][idx] * kernel_val(k, q - j);
                }
            }
            out.push_back(std::move(nc_item));
        }
    }
    return out;
}

// =============================================================================
// Canonical SDPX.rs Little-Endian Wire Encoder for MPFR (64*N bits)
// =============================================================================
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

struct Mp {
    mpfr_t v;
    explicit Mp(mpfr_prec_t prec = 256) { mpfr_init2(v, prec); }
    Mp(const Mp &o) { mpfr_init2(v, mpfr_get_prec(o.v)); mpfr_set(v, o.v, MPFR_RNDN); }
    Mp &operator=(const Mp &o) {
        if (this != &o) { mpfr_set_prec(v, mpfr_get_prec(o.v)); mpfr_set(v, o.v, MPFR_RNDN); }
        return *this;
    }
    Mp(Mp &&o) noexcept { mpfr_init2(v, 2); mpfr_swap(v, o.v); }
    Mp &operator=(Mp &&o) noexcept { if (this != &o) mpfr_swap(v, o.v); return *this; }
    ~Mp() { mpfr_clear(v); }
};

void encode_mpfr_wire(const mpfr_t x, int n_limbs, uint8_t *out) {
    int32_t kind = static_cast<int32_t>(mpfr_custom_get_kind(x));
    int32_t abs_kind = kind < 0 ? -kind : kind;
    write_le_i32(out, kind);
    if (abs_kind == MPFR_REGULAR_KIND) {
        int64_t exp = static_cast<int64_t>(mpfr_custom_get_exp(x));
        write_le_i64(out + 4, exp);
        const mp_limb_t *limbs = x->_mpfr_d;
        for (int i = 0; i < n_limbs; ++i) {
            write_le_u64(out + 12 + 8 * i, static_cast<uint64_t>(limbs[i]));
        }
    } else {
        write_le_i64(out + 4, 0);
        std::memset(out + 12, 0, static_cast<size_t>(n_limbs) * 8);
    }
}

// =============================================================================
// Dynamic MOSEK 11.1 C-API Loader (libmosek64.so.11.1)
// =============================================================================
struct MosekApi {
    void *dl = nullptr;
    using makeenv_fn = int (*)(void **, const char *);
    using maketask_fn = int (*)(void *, int32_t, int32_t, void **);
    using inputdata64_fn = int (*)(void *, int32_t, int32_t, int32_t, int32_t,
                                   const double *, double,
                                   const int64_t *, const int64_t *,
                                   const int32_t *, const double *,
                                   const int *, const double *, const double *,
                                   const int *, const double *, const double *);
    using putintparam_fn = int (*)(void *, int, int32_t);
    using putdouparam_fn = int (*)(void *, int, double);
    using putobjsense_fn = int (*)(void *, int);
    using optimize_fn = int (*)(void *);
    using getintinf_fn = int (*)(void *, int, int32_t *);
    using getdouinf_fn = int (*)(void *, int, double *);
    using getsolsta_fn = int (*)(void *, int, int *);
    using deletetask_fn = int (*)(void **);
    using deleteenv_fn = int (*)(void **);

    makeenv_fn makeenv = nullptr;
    maketask_fn maketask = nullptr;
    inputdata64_fn inputdata64 = nullptr;
    putintparam_fn putintparam = nullptr;
    putdouparam_fn putdouparam = nullptr;
    putobjsense_fn putobjsense = nullptr;
    optimize_fn optimize = nullptr;
    getintinf_fn getintinf = nullptr;
    getdouinf_fn getdouinf = nullptr;
    getsolsta_fn getsolsta = nullptr;
    deletetask_fn deletetask = nullptr;
    deleteenv_fn deleteenv = nullptr;

    bool load(const std::string &so_path) {
        dl = dlopen(so_path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!dl) {
            std::fprintf(stderr, "dlopen(%s) failed: %s\n", so_path.c_str(), dlerror());
            return false;
        }
        auto sym = [&](const char *name) -> void * {
            void *p = dlsym(dl, name);
            if (!p) std::fprintf(stderr, "dlsym(%s) failed: %s\n", name, dlerror());
            return p;
        };
        makeenv = reinterpret_cast<makeenv_fn>(sym("MSK_makeenv"));
        maketask = reinterpret_cast<maketask_fn>(sym("MSK_maketask"));
        inputdata64 = reinterpret_cast<inputdata64_fn>(sym("MSK_inputdata64"));
        putintparam = reinterpret_cast<putintparam_fn>(sym("MSK_putintparam"));
        putdouparam = reinterpret_cast<putdouparam_fn>(sym("MSK_putdouparam"));
        putobjsense = reinterpret_cast<putobjsense_fn>(sym("MSK_putobjsense"));
        optimize = reinterpret_cast<optimize_fn>(sym("MSK_optimize"));
        getintinf = reinterpret_cast<getintinf_fn>(sym("MSK_getintinf"));
        getdouinf = reinterpret_cast<getdouinf_fn>(sym("MSK_getdouinf"));
        getsolsta = reinterpret_cast<getsolsta_fn>(sym("MSK_getsolsta"));
        deletetask = reinterpret_cast<deletetask_fn>(sym("MSK_deletetask"));
        deleteenv = reinterpret_cast<deleteenv_fn>(sym("MSK_deleteenv"));
        return makeenv && maketask && inputdata64 && putintparam && putdouparam &&
               putobjsense && optimize && getintinf && getdouinf && getsolsta &&
               deletetask && deleteenv;
    }
    ~MosekApi() {
        if (dl) dlclose(dl);
    }
};

} // namespace

int main(int argc, char **argv) {
    std::string solver = "sdpx";
    std::string mosek_so = "/public/home/yongjunxu/.local/lib/python3.11/site-packages/mosek/libmosek64.so.11.1";
    std::string mosek_form = "primal"; // primal (n_spec vars, n_eq rows) or dual (n_eq vars, n_spec rows)
    std::string dir = "min";           // min or max of g3_tilde
    int precision = 53;
    int Nmax = 8;
    int Lmax = 200;
    int Nm = 200;
    int threads = 16;
    int kkt_form = 2; // 2 = condensed (optimal for skinny functional LP), 0 = auto
    int max_iter = 500;
    int verbose = 0;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto next_s = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "Missing value for %s\n", arg.c_str()); std::exit(2); }
            return argv[++i];
        };
        if (arg == "--solver") solver = next_s();
        else if (arg == "--precision") precision = std::stoi(next_s());
        else if (arg == "--nmax") Nmax = std::stoi(next_s());
        else if (arg == "--lmax") Lmax = std::stoi(next_s());
        else if (arg == "--nm") Nm = std::stoi(next_s());
        else if (arg == "--threads") threads = std::stoi(next_s());
        else if (arg == "--dir") dir = next_s();
        else if (arg == "--kkt") kkt_form = std::stoi(next_s());
        else if (arg == "--max-iter") max_iter = std::stoi(next_s());
        else if (arg == "--mosek-so") mosek_so = next_s();
        else if (arg == "--mosek-form") mosek_form = next_s();
        else if (arg == "--verbose") verbose = std::stoi(next_s());
        else { std::fprintf(stderr, "Unknown arg: %s\n", arg.c_str()); return 2; }
    }

    auto t_gen0 = Clock::now();

    // 1. Exact rational null constraints
    auto nulls = build_exact_null_constraints(Nmax);
    const int n_null = static_cast<int>(nulls.size());
    const int n_eq = n_null + 1; // col 0 = normalization (g2=1), cols 1..n_null = null constraints
    const int n_spins = Lmax / 2 + 1;
    const uint64_t n_spec = static_cast<uint64_t>(Nm) * static_cast<uint64_t>(n_spins);

    // Working MPFR precision for exact problem generation (>= max(256, precision))
    const mpfr_prec_t gen_prec = (precision > 256) ? precision : 256;
    const mpfr_prec_t out_prec = (precision == 53) ? 53 : precision;
    const int n_limbs = (precision == 53) ? 0 : (precision / 64);
    const size_t wire_stride = (precision == 53) ? 8 : (12 + 8 * static_cast<size_t>(n_limbs));

    // Precompute Chebyshev mass grid x_a = M_UV^2 / m_a^2 in [1e-3, 1.0]
    std::vector<Mp> x_grid;
    x_grid.reserve(Nm);
    for (int a = 0; a < Nm; ++a) x_grid.emplace_back(gen_prec);

    Mp pi_val(gen_prec), tmp1(gen_prec), tmp2(gen_prec), xmin_mp(gen_prec), span_mp(gen_prec);
    mpfr_const_pi(pi_val.v, MPFR_RNDN);
    mpfr_set_str(xmin_mp.v, "0.001", 10, MPFR_RNDN);
    mpfr_ui_sub(span_mp.v, 1, xmin_mp.v, MPFR_RNDN);

    for (int a = 0; a < Nm; ++a) {
        if (a == 0) {
            mpfr_set(x_grid[a].v, xmin_mp.v, MPFR_RNDN);
        } else if (a == Nm - 1) {
            mpfr_set_ui(x_grid[a].v, 1, MPFR_RNDN);
        } else {
            mpfr_mul_ui(tmp1.v, pi_val.v, static_cast<unsigned long>(a), MPFR_RNDN);
            mpfr_div_ui(tmp1.v, tmp1.v, static_cast<unsigned long>(Nm - 1), MPFR_RNDN);
            mpfr_cos(tmp2.v, tmp1.v, MPFR_RNDN);
            mpfr_ui_sub(tmp1.v, 1, tmp2.v, MPFR_RNDN);
            mpfr_div_ui(tmp1.v, tmp1.v, 2, MPFR_RNDN);
            mpfr_mul(tmp1.v, tmp1.v, span_mp.v, MPFR_RNDN);
            mpfr_add(x_grid[a].v, xmin_mp.v, tmp1.v, MPFR_RNDN);
        }
    }

    // Precompute powers x_a^p for p = 0 .. Nmax-2
    const int max_p = Nmax - 2;
    std::vector<Mp> x_pow;
    x_pow.reserve(static_cast<size_t>(Nm) * (max_p + 1));
    for (int a = 0; a < Nm; ++a) {
        for (int p = 0; p <= max_p; ++p) {
            x_pow.emplace_back(gen_prec);
            size_t idx = static_cast<size_t>(a) * (max_p + 1) + p;
            if (p == 0) mpfr_set_ui(x_pow[idx].v, 1, MPFR_RNDN);
            else mpfr_mul(x_pow[idx].v, x_pow[idx - 1].v, x_grid[a].v, MPFR_RNDN);
        }
    }

    // Precompute exact N_r(ell) = sum_j alpha_{r,j} * C(ell,j)*C(ell+j,j) in gen_prec
    std::vector<Mp> N_ell;
    N_ell.reserve(static_cast<size_t>(n_null) * n_spins);
    for (size_t i = 0; i < static_cast<size_t>(n_null) * n_spins; ++i) N_ell.emplace_back(gen_prec);

    std::vector<Mp> col_scale;
    col_scale.reserve(n_null);
    for (int r = 0; r < n_null; ++r) {
        col_scale.emplace_back(gen_prec);
        mpfr_set_ui(col_scale[r].v, 0, MPFR_RNDN);
    }

    // Convert null j_coeff to gen_prec MPFR once
    std::vector<std::vector<Mp>> j_coeff_mp(n_null);
    for (int r = 0; r < n_null; ++r) {
        int len = static_cast<int>(nulls[r].j_coeff.size());
        j_coeff_mp[r].reserve(len);
        for (int j = 0; j < len; ++j) {
            j_coeff_mp[r].emplace_back(gen_prec);
            mpfr_set_q(j_coeff_mp[r][j].v, nulls[r].j_coeff[j].v, MPFR_RNDN);
        }
    }

    std::vector<Mp> leg_c;
    leg_c.reserve(max_p + 1);
    for (int j = 0; j <= max_p; ++j) leg_c.emplace_back(gen_prec);

    for (int sidx = 0; sidx < n_spins; ++sidx) {
        int ell = 2 * sidx;
        mpfr_set_ui(leg_c[0].v, 1, MPFR_RNDN);
        for (int j = 1; j <= max_p; ++j) {
            if (j > ell) {
                mpfr_set_ui(leg_c[j].v, 0, MPFR_RNDN);
            } else {
                unsigned long num = static_cast<unsigned long>(ell - j + 1) *
                                    static_cast<unsigned long>(ell + j);
                unsigned long den = static_cast<unsigned long>(j) * static_cast<unsigned long>(j);
                mpfr_mul_ui(tmp1.v, leg_c[j - 1].v, num, MPFR_RNDN);
                mpfr_div_ui(leg_c[j].v, tmp1.v, den, MPFR_RNDN);
            }
        }
        for (int r = 0; r < n_null; ++r) {
            size_t idx = static_cast<size_t>(r) * n_spins + sidx;
            mpfr_set_ui(N_ell[idx].v, 0, MPFR_RNDN);
            int len = static_cast<int>(j_coeff_mp[r].size());
            for (int j = 0; j < len; ++j) {
                mpfr_fma(N_ell[idx].v, j_coeff_mp[r][j].v, leg_c[j].v, N_ell[idx].v, MPFR_RNDN);
            }
            mpfr_abs(tmp1.v, N_ell[idx].v, MPFR_RNDN);
            if (mpfr_cmp(tmp1.v, col_scale[r].v) > 0) mpfr_set(col_scale[r].v, tmp1.v, MPFR_RNDN);
        }
    }

    // Divide N_ell[r, sidx] by col_scale[r] so every null-constraint column has Linf norm = 1
    for (int r = 0; r < n_null; ++r) {
        if (mpfr_sgn(col_scale[r].v) == 0) mpfr_set_ui(col_scale[r].v, 1, MPFR_RNDN);
        for (int sidx = 0; sidx < n_spins; ++sidx) {
            size_t idx = static_cast<size_t>(r) * n_spins + sidx;
            mpfr_div(N_ell[idx].v, N_ell[idx].v, col_scale[r].v, MPFR_RNDN);
        }
    }

    const int obj_sign = (dir == "max") ? -1 : 1; // min (+c'w) for g3_min, min (-c'w) for g3_max

    double rss_before_load = 0, hwm_before_load = 0;

    // =========================================================================
    // Branch 1: SDPX.rs C-ABI v4 (Functional Form: n = n_eq, m = n_spec)
    //   min -y_0   s.t.  y_0 + sum_r N_r(i) y_r + s_i = obj_sign * c_i,  s >= 0
    // =========================================================================
    if (solver == "sdpx") {
        const uint64_t nnz = n_spec * static_cast<uint64_t>(n_eq);
        std::vector<uint64_t> colptr(n_eq + 1);
        for (int c = 0; c <= n_eq; ++c) colptr[c] = static_cast<uint64_t>(c) * n_spec;
        std::vector<uint64_t> rowval(nnz);
        for (int c = 0; c < n_eq; ++c) {
            uint64_t base = colptr[c];
            for (uint64_t row = 0; row < n_spec; ++row) rowval[base + row] = row;
        }

        std::vector<double> q_f64, b_f64, a_f64;
        std::vector<uint8_t> q_wire, b_wire, a_wire;

        Mp val_mp(gen_prec), out_mp(out_prec);

        if (precision == 53) {
            q_f64.assign(n_eq, 0.0);
            q_f64[0] = -1.0;
            b_f64.resize(n_spec);
            a_f64.resize(nnz);
            for (uint64_t row = 0; row < n_spec; ++row) a_f64[row] = 1.0;
            for (int sidx = 0; sidx < n_spins; ++sidx) {
                long long ell = 2LL * sidx;
                long long c_ell = 3LL - 2LL * ell * (ell + 1LL);
                for (int a = 0; a < Nm; ++a) {
                    uint64_t row = static_cast<uint64_t>(sidx) * Nm + a;
                    mpfr_mul_si(val_mp.v, x_grid[a].v, obj_sign * c_ell, MPFR_RNDN);
                    b_f64[row] = mpfr_get_d(val_mp.v, MPFR_RNDN);
                }
            }
            for (int r = 0; r < n_null; ++r) {
                int p = nulls[r].degree - 2;
                uint64_t base = colptr[r + 1];
                for (int sidx = 0; sidx < n_spins; ++sidx) {
                    const mpfr_t &nr = N_ell[static_cast<size_t>(r) * n_spins + sidx].v;
                    for (int a = 0; a < Nm; ++a) {
                        uint64_t row = static_cast<uint64_t>(sidx) * Nm + a;
                        mpfr_mul(val_mp.v, nr, x_pow[static_cast<size_t>(a) * (max_p + 1) + p].v, MPFR_RNDN);
                        a_f64[base + row] = mpfr_get_d(val_mp.v, MPFR_RNDN);
                    }
                }
            }
        } else {
            q_wire.resize(static_cast<size_t>(n_eq) * wire_stride);
            b_wire.resize(static_cast<size_t>(n_spec) * wire_stride);
            a_wire.resize(static_cast<size_t>(nnz) * wire_stride);

            mpfr_set_si(out_mp.v, -1, MPFR_RNDN);
            encode_mpfr_wire(out_mp.v, n_limbs, q_wire.data());
            mpfr_set_ui(out_mp.v, 0, MPFR_RNDN);
            for (int c = 1; c < n_eq; ++c) {
                encode_mpfr_wire(out_mp.v, n_limbs, q_wire.data() + static_cast<size_t>(c) * wire_stride);
            }
            mpfr_set_ui(out_mp.v, 1, MPFR_RNDN);
            std::vector<uint8_t> one_bytes(wire_stride);
            encode_mpfr_wire(out_mp.v, n_limbs, one_bytes.data());
            for (uint64_t row = 0; row < n_spec; ++row) {
                std::memcpy(a_wire.data() + static_cast<size_t>(row) * wire_stride, one_bytes.data(), wire_stride);
            }
            for (int sidx = 0; sidx < n_spins; ++sidx) {
                long long ell = 2LL * sidx;
                long long c_ell = 3LL - 2LL * ell * (ell + 1LL);
                for (int a = 0; a < Nm; ++a) {
                    uint64_t row = static_cast<uint64_t>(sidx) * Nm + a;
                    mpfr_mul_si(val_mp.v, x_grid[a].v, obj_sign * c_ell, MPFR_RNDN);
                    mpfr_set(out_mp.v, val_mp.v, MPFR_RNDN);
                    encode_mpfr_wire(out_mp.v, n_limbs, b_wire.data() + static_cast<size_t>(row) * wire_stride);
                }
            }
            for (int r = 0; r < n_null; ++r) {
                int p = nulls[r].degree - 2;
                uint64_t base = colptr[r + 1];
                for (int sidx = 0; sidx < n_spins; ++sidx) {
                    const mpfr_t &nr = N_ell[static_cast<size_t>(r) * n_spins + sidx].v;
                    for (int a = 0; a < Nm; ++a) {
                        uint64_t row = static_cast<uint64_t>(sidx) * Nm + a;
                        mpfr_mul(val_mp.v, nr, x_pow[static_cast<size_t>(a) * (max_p + 1) + p].v, MPFR_RNDN);
                        mpfr_set(out_mp.v, val_mp.v, MPFR_RNDN);
                        encode_mpfr_wire(out_mp.v, n_limbs, a_wire.data() + static_cast<size_t>(base + row) * wire_stride);
                    }
                }
            }
        }

        // Release temporary generator tables before solver ingest
        x_grid.clear(); x_pow.clear(); N_ell.clear(); col_scale.clear(); j_coeff_mp.clear(); leg_c.clear();

        auto t_gen1 = Clock::now();
        read_proc_mem_mib(rss_before_load, hwm_before_load);

        sdpx_settings st;
        if (sdpx_default_settings(&st) != 0) {
            std::fprintf(stderr, "sdpx_default_settings failed\n");
            return 1;
        }
        st.precision_bits = static_cast<uint32_t>(precision);
        st.max_threads = static_cast<uint32_t>(threads);
        st.kkt_form = static_cast<uint32_t>(kkt_form);
        st.verbose = static_cast<uint32_t>(verbose);
        st.max_iter = static_cast<uint32_t>(max_iter);

        auto make_scalars = [&](uint64_t count, const double *fp, const uint8_t *wp) -> sdpx_scalars {
            sdpx_scalars s{};
            if (precision == 53) {
                s.kind = 0; s.reserved = 0; s.count = count; s.f64 = fp; s.decimal = nullptr;
            } else {
                s.kind = 2; s.reserved = static_cast<uint32_t>(wire_stride); s.count = count;
                s.f64 = nullptr; s.decimal = reinterpret_cast<const char *const *>(wp);
            }
            return s;
        };

        std::vector<uint64_t> p_colptr(n_eq + 1, 0);
        sdpx_csc P{};
        P.rows = n_eq; P.cols = n_eq; P.nnz = 0;
        P.colptr = p_colptr.data(); P.rowval = nullptr;
        P.values = make_scalars(0, nullptr, nullptr);

        sdpx_csc A{};
        A.rows = n_spec; A.cols = n_eq; A.nnz = nnz;
        A.colptr = colptr.data(); A.rowval = rowval.data();
        A.values = make_scalars(nnz, a_f64.data(), a_wire.data());

        sdpx_scalars q = make_scalars(n_eq, q_f64.data(), q_wire.data());
        sdpx_scalars b = make_scalars(n_spec, b_f64.data(), b_wire.data());

        sdpx_cone cone{};
        cone.kind = 1; // NonnegativeConeT
        cone.reserved = 0;
        cone.dim = n_spec;
        cone.alpha = make_scalars(0, nullptr, nullptr);

        auto t_load0 = Clock::now();
        sdpx_handle *handle = nullptr;
        int32_t rc = sdpx_prepare(&P, &q, &A, &b, &cone, 1, &st, &handle);
        auto t_load1 = Clock::now();
        if (rc != 0 || !handle) {
            char err[1024] = {};
            sdpx_last_error(err, sizeof(err));
            std::fprintf(stderr, "sdpx_prepare rc=%d err=%s\n", rc, err);
            return 1;
        }
        // Release caller copy of input arrays after sdpx_prepare (inputs are copied inside handle)
        {
            std::vector<uint64_t>().swap(colptr);
            std::vector<uint64_t>().swap(rowval);
            std::vector<double>().swap(a_f64);
            std::vector<double>().swap(b_f64);
            std::vector<double>().swap(q_f64);
            std::vector<uint8_t>().swap(a_wire);
            std::vector<uint8_t>().swap(b_wire);
            std::vector<uint8_t>().swap(q_wire);
        }

        char solver_name[128] = {};
        uint64_t req = 0;
        sdpx_get_solver_name(handle, solver_name, sizeof(solver_name), &req);

        auto t_solve0 = Clock::now();
        rc = sdpx_solve(handle);
        auto t_solve1 = Clock::now();
        if (rc != 0) {
            char err[1024] = {};
            sdpx_last_error(err, sizeof(err));
            std::fprintf(stderr, "sdpx_solve rc=%d err=%s\n", rc, err);
            sdpx_destroy(handle);
            return 1;
        }

        sdpx_info info{};
        sdpx_get_info(handle, &info);
        double rss_after = 0, hwm_after = 0;
        read_proc_mem_mib(rss_after, hwm_after);

        // Remember: functional objective = -obj_sign * g3_bound => g3_bound = -obj_sign * info.objective
        double g3_primal = -static_cast<double>(obj_sign) * info.objective;
        double g3_dual = -static_cast<double>(obj_sign) * info.dual_objective;

        std::printf("RESULT solver=sdpx precision=%d Nmax=%d Lmax=%d Nm=%d n_eq=%d n_spec=%llu nnz=%llu dir=%s "
                    "backend=%s status=%u iters=%u gen_s=%.4f load_s=%.4f solve_s=%.4f internal_s=%.4f "
                    "g3=%.12f g3_dual=%.12f pres=%.3e dres=%.3e gap_rel=%.3e "
                    "rss_pre_mib=%.1f rss_post_mib=%.1f peak_rss_mib=%.1f\n",
                    precision, Nmax, Lmax, Nm, n_eq,
                    static_cast<unsigned long long>(n_spec),
                    static_cast<unsigned long long>(nnz),
                    dir.c_str(), solver_name, info.status, info.iterations,
                    elapsed_sec(t_gen0, t_gen1),
                    elapsed_sec(t_load0, t_load1),
                    elapsed_sec(t_solve0, t_solve1),
                    info.solve_time,
                    g3_primal, g3_dual, info.primal_residual, info.dual_residual, info.gap_rel,
                    rss_before_load, rss_after, hwm_after);

        sdpx_destroy(handle);
        return 0;
    }

    // =========================================================================
    // Branch 2: MOSEK 11.1 Direct C API (libmosek64.so.11.1)
    // =========================================================================
    if (solver == "mosek") {
        MosekApi msk;
        if (!msk.load(mosek_so)) return 1;

        const uint64_t nnz = n_spec * static_cast<uint64_t>(n_eq);
        Mp val_mp(gen_prec);

        int32_t numcon = 0, numvar = 0;
        std::vector<double> c_obj;
        std::vector<int64_t> aptrb, aptre;
        std::vector<int32_t> asub;
        std::vector<double> aval;
        std::vector<int> bkc, bkx;
        std::vector<double> blc, buc, blx, bux;

        if (mosek_form == "primal") {
            numcon = n_eq;
            numvar = static_cast<int32_t>(n_spec);
            c_obj.resize(n_spec);
            aptrb.resize(n_spec);
            aptre.resize(n_spec);
            asub.resize(nnz);
            aval.resize(nnz);
            bkc.assign(n_eq, 2); // MSK_BK_FX = 2
            blc.assign(n_eq, 0.0); blc[0] = 1.0;
            buc.assign(n_eq, 0.0); buc[0] = 1.0;
            bkx.assign(n_spec, 0); // MSK_BK_LO = 0
            blx.assign(n_spec, 0.0);
            bux.assign(n_spec, 1e30);

            for (int sidx = 0; sidx < n_spins; ++sidx) {
                long long ell = 2LL * sidx;
                long long c_ell = 3LL - 2LL * ell * (ell + 1LL);
                for (int a = 0; a < Nm; ++a) {
                    uint64_t col = static_cast<uint64_t>(sidx) * Nm + a;
                    mpfr_mul_si(val_mp.v, x_grid[a].v, obj_sign * c_ell, MPFR_RNDN);
                    c_obj[col] = mpfr_get_d(val_mp.v, MPFR_RNDN);

                    int64_t base = static_cast<int64_t>(col) * n_eq;
                    aptrb[col] = base;
                    aptre[col] = base + n_eq;
                    asub[base] = 0;
                    aval[base] = 1.0;
                    for (int r = 0; r < n_null; ++r) {
                        int p = nulls[r].degree - 2;
                        const mpfr_t &nr = N_ell[static_cast<size_t>(r) * n_spins + sidx].v;
                        mpfr_mul(val_mp.v, nr, x_pow[static_cast<size_t>(a) * (max_p + 1) + p].v, MPFR_RNDN);
                        asub[base + 1 + r] = 1 + r;
                        aval[base + 1 + r] = mpfr_get_d(val_mp.v, MPFR_RNDN);
                    }
                }
            }
        } else {
            numcon = static_cast<int32_t>(n_spec);
            numvar = n_eq;
            c_obj.assign(n_eq, 0.0);
            c_obj[0] = -1.0;
            aptrb.resize(n_eq);
            aptre.resize(n_eq);
            asub.resize(nnz);
            aval.resize(nnz);
            bkc.assign(n_spec, 1); // MSK_BK_UP = 1
            blc.assign(n_spec, -1e30);
            buc.resize(n_spec);
            bkx.assign(n_eq, 3); // MSK_BK_FR = 3
            blx.assign(n_eq, -1e30);
            bux.assign(n_eq, 1e30);

            aptrb[0] = 0; aptre[0] = static_cast<int64_t>(n_spec);
            for (uint64_t row = 0; row < n_spec; ++row) {
                asub[row] = static_cast<int32_t>(row);
                aval[row] = 1.0;
            }
            for (int sidx = 0; sidx < n_spins; ++sidx) {
                long long ell = 2LL * sidx;
                long long c_ell = 3LL - 2LL * ell * (ell + 1LL);
                for (int a = 0; a < Nm; ++a) {
                    uint64_t row = static_cast<uint64_t>(sidx) * Nm + a;
                    mpfr_mul_si(val_mp.v, x_grid[a].v, obj_sign * c_ell, MPFR_RNDN);
                    buc[row] = mpfr_get_d(val_mp.v, MPFR_RNDN);
                }
            }
            for (int r = 0; r < n_null; ++r) {
                int p = nulls[r].degree - 2;
                int64_t base = static_cast<int64_t>(r + 1) * static_cast<int64_t>(n_spec);
                aptrb[r + 1] = base;
                aptre[r + 1] = base + static_cast<int64_t>(n_spec);
                for (int sidx = 0; sidx < n_spins; ++sidx) {
                    const mpfr_t &nr = N_ell[static_cast<size_t>(r) * n_spins + sidx].v;
                    for (int a = 0; a < Nm; ++a) {
                        uint64_t row = static_cast<uint64_t>(sidx) * Nm + a;
                        mpfr_mul(val_mp.v, nr, x_pow[static_cast<size_t>(a) * (max_p + 1) + p].v, MPFR_RNDN);
                        asub[base + static_cast<int64_t>(row)] = static_cast<int32_t>(row);
                        aval[base + static_cast<int64_t>(row)] = mpfr_get_d(val_mp.v, MPFR_RNDN);
                    }
                }
            }
        }
        x_grid.clear(); x_pow.clear(); N_ell.clear(); col_scale.clear(); j_coeff_mp.clear(); leg_c.clear();

        auto t_gen1 = Clock::now();
        read_proc_mem_mib(rss_before_load, hwm_before_load);

        void *env = nullptr;
        void *task = nullptr;
        int rc = msk.makeenv(&env, nullptr);
        if (rc != 0) { std::fprintf(stderr, "MSK_makeenv rc=%d\n", rc); return 1; }
        rc = msk.maketask(env, numcon, numvar, &task);
        if (rc != 0) { std::fprintf(stderr, "MSK_maketask rc=%d\n", rc); return 1; }

        // Verified MOSEK 11.1.10 enum constants:
        // iparam.num_threads=100, iparam.optimizer=110 (intpnt=4), iparam.intpnt_basis=17 (never=0)
        // objsense.minimize=0
        msk.putintparam(task, 100, threads);
        msk.putintparam(task, 110, 4); // Interior-point optimizer
        msk.putintparam(task, 17, 0);  // Disable simplex basis crossover (pure IPM comparison)
        msk.putobjsense(task, 0);      // Minimize

        auto t_load0 = Clock::now();
        rc = msk.inputdata64(task, numcon, numvar, numcon, numvar,
                             c_obj.data(), 0.0,
                             aptrb.data(), aptre.data(),
                             asub.data(), aval.data(),
                             bkc.data(), blc.data(), buc.data(),
                             bkx.data(), blx.data(), bux.data());
        auto t_load1 = Clock::now();
        if (rc != 0) {
            std::fprintf(stderr, "MSK_inputdata64 rc=%d\n", rc);
            return 1;
        }
        // Release host copy after MOSEK has ingested problem
        {
            std::vector<double>().swap(c_obj);
            std::vector<int64_t>().swap(aptrb);
            std::vector<int64_t>().swap(aptre);
            std::vector<int32_t>().swap(asub);
            std::vector<double>().swap(aval);
            std::vector<int>().swap(bkc);
            std::vector<int>().swap(bkx);
            std::vector<double>().swap(blc);
            std::vector<double>().swap(buc);
            std::vector<double>().swap(blx);
            std::vector<double>().swap(bux);
        }

        auto t_solve0 = Clock::now();
        rc = msk.optimize(task);
        auto t_solve1 = Clock::now();

        int solsta = -1;
        int32_t iters = -1;
        double opt_time = -1.0, pobj = 0.0, dobj = 0.0;
        msk.getsolsta(task, 0, &solsta); // soltype.itr = 0
        msk.getintinf(task, 17, &iters); // iinfitem.intpnt_iter = 17
        msk.getdouinf(task, 50, &opt_time); // dinfitem.optimizer_time = 50
        msk.getdouinf(task, 18, &pobj); // intpnt_primal_obj = 18
        msk.getdouinf(task, 13, &dobj); // intpnt_dual_obj = 13

        double rss_after = 0, hwm_after = 0;
        read_proc_mem_mib(rss_after, hwm_after);

        double g3_p = (mosek_form == "primal") ? (obj_sign * pobj) : (-obj_sign * pobj);
        double g3_d = (mosek_form == "primal") ? (obj_sign * dobj) : (-obj_sign * dobj);

        std::printf("RESULT solver=mosek(%s) precision=53 Nmax=%d Lmax=%d Nm=%d n_eq=%d n_spec=%llu nnz=%llu dir=%s "
                    "rc=%d solsta=%d iters=%d gen_s=%.4f load_s=%.4f solve_s=%.4f internal_s=%.4f "
                    "g3=%.12f g3_dual=%.12f rss_pre_mib=%.1f rss_post_mib=%.1f peak_rss_mib=%.1f\n",
                    mosek_form.c_str(), Nmax, Lmax, Nm, n_eq,
                    static_cast<unsigned long long>(n_spec),
                    static_cast<unsigned long long>(nnz),
                    dir.c_str(), rc, solsta, iters,
                    elapsed_sec(t_gen0, t_gen1),
                    elapsed_sec(t_load0, t_load1),
                    elapsed_sec(t_solve0, t_solve1),
                    opt_time, g3_p, g3_d,
                    rss_before_load, rss_after, hwm_after);

        msk.deletetask(&task);
        msk.deleteenv(&env);
        return 0;
    }

    std::fprintf(stderr, "Unknown solver: %s\n", solver.c_str());
    return 2;
}
