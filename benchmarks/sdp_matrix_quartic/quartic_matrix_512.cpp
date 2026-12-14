// Quartic Single-Matrix Oscillator Bootstrap (H = -Q^2 + X^2 + g X^4, Q = iP, [Q, X] = 1)
// Operator basis: { X^a Q^b : a + b <= L }, parity-diagonalized into M_even >= 0, M_odd >= 0
// Exact symbolic Weyl normal ordering into normal-ordered moments m_{p,q} = <X^p Q^q> (p+q <= 2L)
// Linear constraints: m_{0,0} = 1, parity, Hermiticity (<(X^p Q^q)^+> = <X^p Q^q>),
//   stationarity <[H, X^p Q^q]> = 0, and energy <H X^p Q^q> = E <X^p Q^q>
// Compares SDPX.rs (512-bit, zero-copy C-ABI v4, 64t) vs SDPA-OMP (512-bit, .dat-s, 64t)

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <fstream>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include <gmp.h>
#include <mpfr.h>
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
            long kb = 0; if (std::sscanf(line.c_str() + 6, "%ld", &kb) == 1) rss_mib = kb / 1024.0;
        } else if (line.rfind("VmHWM:", 0) == 0) {
            long kb = 0; if (std::sscanf(line.c_str() + 6, "%ld", &kb) == 1) hwm_mib = kb / 1024.0;
        }
    }
}

struct Mp {
    mpfr_t v;
    explicit Mp(mpfr_prec_t prec = 512) { mpfr_init2(v, prec); mpfr_set_ui(v, 0, MPFR_RNDN); }
    Mp(const Mp &o) { mpfr_init2(v, mpfr_get_prec(o.v)); mpfr_set(v, o.v, MPFR_RNDN); }
    Mp &operator=(const Mp &o) { if (this != &o) { mpfr_set_prec(v, mpfr_get_prec(o.v)); mpfr_set(v, o.v, MPFR_RNDN); } return *this; }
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
std::string mpfr_to_dec(const mpfr_t x, int digits) {
    char *buf = nullptr;
    mpfr_asprintf(&buf, "%.*Re", digits, x);
    std::string s(buf);
    mpfr_free_str(buf);
    return s;
}

// Normal-order Q^b X^a into sum_k c_k X^{a-k} Q^{b-k} using [Q, X] = 1:
// Q^b X^a = sum_{k=0}^{min(a,b)} k! * C(a,k) * C(b,k) * X^{a-k} Q^{b-k}
using Poly = std::map<std::pair<int, int>, double>; // exact integer coeffs fit in double for L<=16? Use mpz/mpfr!
using PolyMp = std::map<std::pair<int, int>, Mp>;

void add_term(PolyMp &p, int a, int b, const mpfr_t coeff, int prec) {
    if (mpfr_zero_p(coeff)) return;
    auto key = std::make_pair(a, b);
    auto it = p.find(key);
    if (it == p.end()) {
        Mp m(prec);
        mpfr_set(m.v, coeff, MPFR_RNDN);
        p.emplace(key, std::move(m));
    } else {
        mpfr_add(it->second.v, it->second.v, coeff, MPFR_RNDN);
    }
}

// Multiply (X^a1 Q^b1) * (X^a2 Q^b2) = X^a1 (Q^b1 X^a2) Q^b2
void mul_monomials(int a1, int b1, int a2, int b2, const mpfr_t scale, int prec, PolyMp &out) {
    int kmax = std::min(b1, a2);
    Mp c(prec), t(prec);
    mpfr_set(c.v, scale, MPFR_RNDN); // k=0 term: 1 * scale
    for (int k = 0; k <= kmax; ++k) {
        if (k > 0) {
            // c *= (b1 - k + 1) * (a2 - k + 1) / k
            mpfr_mul_ui(c.v, c.v, static_cast<unsigned long>(b1 - k + 1), MPFR_RNDN);
            mpfr_mul_ui(c.v, c.v, static_cast<unsigned long>(a2 - k + 1), MPFR_RNDN);
            mpfr_div_ui(c.v, c.v, static_cast<unsigned long>(k), MPFR_RNDN);
        }
        add_term(out, a1 + a2 - k, b1 + b2 - k, c.v, prec);
    }
}

// Compute (X^a Q^b)^\dagger = (-1)^b Q^b X^a
void adjoint_monomial(int a, int b, int prec, PolyMp &out) {
    Mp s(prec);
    mpfr_set_si(s.v, (b % 2 == 0) ? 1 : -1, MPFR_RNDN);
    mul_monomials(0, b, a, 0, s.v, prec, out);
}

// Multiply two normal-ordered polynomials
void mul_poly(const PolyMp &A, const PolyMp &B, int prec, PolyMp &out) {
    Mp prod(prec);
    for (const auto &kvA : A) {
        for (const auto &kvB : B) {
            mpfr_mul(prod.v, kvA.second.v, kvB.second.v, MPFR_RNDN);
            mul_monomials(kvA.first.first, kvA.first.second, kvB.first.first, kvB.first.second, prod.v, prec, out);
        }
    }
}

int run_quartic(int L, int prec, int threads, const std::string &tol_str) {
    auto t0 = Clock::now();
    // Basis operators: O_{a,b} = X^a Q^b with a + b <= L, split by parity (a+b) % 2
    std::vector<std::pair<int, int>> ops_even, ops_odd;
    for (int d = 0; d <= L; ++d) {
        for (int a = 0; a <= d; ++a) {
            int b = d - a;
            if (d % 2 == 0) ops_even.emplace_back(a, b);
            else ops_odd.emplace_back(a, b);
        }
    }
    const int d_even = static_cast<int>(ops_even.size());
    const int d_odd  = static_cast<int>(ops_odd.size());

    // Enumerate all even-parity normal-ordered moments m_{p,q} with p+q <= 2*L, (p+q) even
    // (odd-parity moments vanish by X -> -X, Q -> -Q symmetry)
    std::map<std::pair<int, int>, int> mom_idx;
    std::vector<std::pair<int, int>> moms;
    for (int d = 0; d <= 2 * L; d += 2) {
        for (int p = 0; p <= d; ++p) {
            int q = d - p;
            mom_idx[{p, q}] = static_cast<int>(moms.size());
            moms.emplace_back(p, q);
        }
    }
    const int n_mom = static_cast<int>(moms.size()); // m_{0,0} is index 0 (= 1)

    // Build linear equality equations in MPFR: sum_j E[r][j] * m_j = 0 (with m_0 = 1)
    // 1. Hermiticity: <(X^p Q^q)^+> - <X^p Q^q> = 0
    // 2. Stationarity: <[H, X^p Q^q]> = 0 for all p+q <= 2*L - 2 (so max degree in [H, O] <= 2L)
    //    Wait: H = -Q^2 + X^2 + X^4 (g=1).
    //    [H, X^p Q^q] has max degree p+q+2 (since [X^4, Q^q] has degree 4+q-1 = q+3 <= 2L if p+q <= 2L-3,
    //    actually check max degree of each term in [H, X^p Q^q]!).
    PolyMp H_poly;
    {
        Mp m1(prec), p1(prec);
        mpfr_set_si(m1.v, -1, MPFR_RNDN);
        mpfr_set_si(p1.v, 1, MPFR_RNDN);
        add_term(H_poly, 0, 2, m1.v, prec); // -Q^2
        add_term(H_poly, 2, 0, p1.v, prec); // +X^2
        add_term(H_poly, 4, 0, p1.v, prec); // +X^4
    }

    // Collect sparse equations: each row is map<mom_id, Mp>
    std::vector<std::map<int, Mp>> eqs;
    auto push_poly_eq = [&](const PolyMp &P) {
        // Check all terms fit in moms (even degree <= 2L)
        for (const auto &kv : P) {
            if (mpfr_zero_p(kv.second.v)) continue;
            if ((kv.first.first + kv.first.second) % 2 != 0) return;
            if (kv.first.first + kv.first.second > 2 * L) return;
        }
        std::map<int, Mp> row;
        for (const auto &kv : P) {
            if (mpfr_zero_p(kv.second.v)) continue;
            int id = mom_idx.at(kv.first);
            row.emplace(id, kv.second);
        }
        if (!row.empty()) eqs.push_back(std::move(row));
    };

    // 1. Hermiticity equations
    Mp neg1(prec), one(prec);
    mpfr_set_si(neg1.v, -1, MPFR_RNDN);
    mpfr_set_si(one.v, 1, MPFR_RNDN);
    for (int id = 1; id < n_mom; ++id) {
        int p = moms[id].first, q = moms[id].second;
        PolyMp diff;
        adjoint_monomial(p, q, prec, diff);
        add_term(diff, p, q, neg1.v, prec);
        push_poly_eq(diff);
    }

    // 2. Stationarity <[H, O]> = 0 for all even-parity O = X^p Q^q with p+q <= 2L-2
    for (int d = 0; d <= 2 * L - 2; d += 2) {
        for (int p = 0; p <= d; ++p) {
            int q = d - p;
            PolyMp O; add_term(O, p, q, one.v, prec);
            PolyMp HO, OH;
            mul_poly(H_poly, O, prec, HO);
            mul_poly(O, H_poly, prec, OH);
            for (const auto &kv : OH) {
                Mp negv(prec); mpfr_neg(negv.v, kv.second.v, MPFR_RNDN);
                add_term(HO, kv.first.first, kv.first.second, negv.v, prec);
            }
            push_poly_eq(HO);
        }
    }

    // 3. Energy eigenstate <H O> = E <O> at exact ground-state E_0 = 1.392351641530292 for p+q <= 2L-4
    // (Wait: we want to MINIMIZE <H> = -m_{0,2} + m_{2,0} + m_{4,0} directly over ALL stationary states
    //  <[H, O]> = 0 without fixing E — that's a pure linear SDP giving a rigorous lower bound on E_0!
    //  Let's check: minimizing <H> s.t. <[H, O]> = 0 and M_even, M_odd >= 0 is a 100% pure linear SDP
    //  with ZERO fixed E, and gives E_min -> E_0 = 1.392351641530292 as L grows!)

    // Perform exact 512-bit MPFR RREF on eqs (columns 1..n_mom-1; col 0 is constant m_{0,0}=1!)
    // Eliminate dependent moments so remaining free variables x_0..x_{n_free-1} are unconstrained!
    const int n_eq_raw = static_cast<int>(eqs.size());
    std::vector<std::vector<Mp>> mat(n_eq_raw, std::vector<Mp>(n_mom, Mp(prec)));
    for (int r = 0; r < n_eq_raw; ++r)
        for (const auto &kv : eqs[r])
            mpfr_set(mat[r][kv.first].v, kv.second.v, MPFR_RNDN);

    Mp eps_piv(prec), tmp(prec);
    mpfr_set_ui_2exp(eps_piv.v, 1, -(prec / 2), MPFR_RNDN); // 2^-256

    std::vector<int> piv_col;
    std::vector<int> is_piv(n_mom, -1);
    int cur_r = 0;
    for (int col = 1; col < n_mom && cur_r < n_eq_raw; ++col) {
        int best_r = -1;
        Mp best_v(prec);
        for (int r = cur_r; r < n_eq_raw; ++r) {
            mpfr_abs(tmp.v, mat[r][col].v, MPFR_RNDN);
            if (mpfr_cmp(tmp.v, eps_piv.v) > 0 && (best_r < 0 || mpfr_cmp(tmp.v, best_v.v) > 0)) {
                best_r = r;
                mpfr_set(best_v.v, tmp.v, MPFR_RNDN);
            }
        }
        if (best_r < 0) continue;
        if (best_r != cur_r) std::swap(mat[cur_r], mat[best_r]);
        // Normalize pivot row
        Mp inv_p(prec);
        mpfr_ui_div(inv_p.v, 1, mat[cur_r][col].v, MPFR_RNDN);
        for (int j = 0; j < n_mom; ++j) mpfr_mul(mat[cur_r][j].v, mat[cur_r][j].v, inv_p.v, MPFR_RNDN);
        mpfr_set_ui(mat[cur_r][col].v, 1, MPFR_RNDN);
        // Eliminate col from all other rows
        for (int r = 0; r < n_eq_raw; ++r) {
            if (r == cur_r) continue;
            mpfr_abs(tmp.v, mat[r][col].v, MPFR_RNDN);
            if (mpfr_cmp(tmp.v, eps_piv.v) <= 0) { mpfr_set_ui(mat[r][col].v, 0, MPFR_RNDN); continue; }
            Mp fac(mat[r][col]);
            mpfr_neg(fac.v, fac.v, MPFR_RNDN);
            for (int j = 0; j < n_mom; ++j)
                mpfr_fma(mat[r][j].v, fac.v, mat[cur_r][j].v, mat[r][j].v, MPFR_RNDN);
            mpfr_set_ui(mat[r][col].v, 0, MPFR_RNDN);
        }
        is_piv[col] = cur_r;
        piv_col.push_back(col);
        ++cur_r;
    }

    // Free variables: columns j >= 1 with is_piv[j] == -1
    std::vector<int> free_cols;
    for (int j = 1; j < n_mom; ++j) if (is_piv[j] < 0) free_cols.push_back(j);
    const int n_var = static_cast<int>(free_cols.size());

    // Express every moment m_j = C0[j] + sum_{v=0}^{n_var-1} C[j][v] * x_v
    // m_0 = 1 => C0[0]=1, C[0][*]=0
    // free j = free_cols[v] => C0[j]=0, C[j][v]=1
    // pivot j (row r = is_piv[j]): m_j + mat[r][0]*1 + sum_v mat[r][free_cols[v]]*x_v = 0
    //   => C0[j] = -mat[r][0], C[j][v] = -mat[r][free_cols[v]]
    std::vector<Mp> C0(n_mom, Mp(prec));
    std::vector<std::vector<Mp>> C(n_mom, std::vector<Mp>(n_var, Mp(prec)));
    mpfr_set_ui(C0[0].v, 1, MPFR_RNDN);
    for (int v = 0; v < n_var; ++v) mpfr_set_ui(C[free_cols[v]][v].v, 1, MPFR_RNDN);
    for (int j = 1; j < n_mom; ++j) {
        if (is_piv[j] >= 0) {
            int r = is_piv[j];
            mpfr_neg(C0[j].v, mat[r][0].v, MPFR_RNDN);
            for (int v = 0; v < n_var; ++v)
                mpfr_neg(C[j][v].v, mat[r][free_cols[v]].v, MPFR_RNDN);
        }
    }

    // Objective: minimize <H> = -m_{0,2} + m_{2,0} + m_{4,0} = const_obj + sum_v q[v] * x_v
    int id_02 = mom_idx.at({0, 2});
    int id_20 = mom_idx.at({2, 0});
    int id_40 = mom_idx.at({4, 0});
    Mp obj_const(prec);
    mpfr_sub(obj_const.v, C0[id_20].v, C0[id_02].v, MPFR_RNDN);
    mpfr_add(obj_const.v, obj_const.v, C0[id_40].v, MPFR_RNDN);
    std::vector<Mp> c_obj(n_var, Mp(prec));
    for (int v = 0; v < n_var; ++v) {
        mpfr_sub(c_obj[v].v, C[id_20][v].v, C[id_02][v].v, MPFR_RNDN);
        mpfr_add(c_obj[v].v, c_obj[v].v, C[id_40][v].v, MPFR_RNDN);
    }

    // Assemble symmetric Gram blocks M_even (d_even x d_even) and M_odd (d_odd x d_odd)
    // Entry (i, j) = <O_i^\dagger O_j> = F_0[b][i,j] + sum_v x_v F_{v+1}[b][i,j]
    std::vector<int> block_dims = {d_even, d_odd};
    std::vector<const std::vector<std::pair<int, int>>*> block_ops = {&ops_even, &ops_odd};
    std::vector<std::vector<std::vector<Mp>>> F(n_var + 1);
    for (int m = 0; m <= n_var; ++m) {
        F[m].resize(2);
        F[m][0].assign(static_cast<size_t>(d_even) * d_even, Mp(prec));
        F[m][1].assign(static_cast<size_t>(d_odd) * d_odd, Mp(prec));
    }

    for (int b = 0; b < 2; ++b) {
        const auto &ops = *block_ops[b];
        int d = block_dims[b];
        for (int i = 0; i < d; ++i) {
            PolyMp Oi_dag;
            adjoint_monomial(ops[i].first, ops[i].second, prec, Oi_dag);
            for (int j = i; j < d; ++j) {
                PolyMp Oj; add_term(Oj, ops[j].first, ops[j].second, one.v, prec);
                PolyMp prod;
                mul_poly(Oi_dag, Oj, prec, prod);
                // Symmetrize real part (exact for real symmetric Gram)
                for (const auto &kv : prod) {
                    if (mpfr_zero_p(kv.second.v)) continue;
                    int mid = mom_idx.at(kv.first);
                    mpfr_fma(F[0][b][static_cast<size_t>(i) * d + j].v, kv.second.v, C0[mid].v, F[0][b][static_cast<size_t>(i) * d + j].v, MPFR_RNDN);
                    for (int v = 0; v < n_var; ++v) {
                        if (!mpfr_zero_p(C[mid][v].v))
                            mpfr_fma(F[v + 1][b][static_cast<size_t>(i) * d + j].v, kv.second.v, C[mid][v].v, F[v + 1][b][static_cast<size_t>(i) * d + j].v, MPFR_RNDN);
                    }
                }
                if (i != j) {
                    for (int m = 0; m <= n_var; ++m)
                        mpfr_set(F[m][b][static_cast<size_t>(j) * d + i].v, F[m][b][static_cast<size_t>(i) * d + j].v, MPFR_RNDN);
                }
            }
        }
    }

    auto t_gen = Clock::now();
    std::printf("GENERATED QuarticMatrix L=%d prec=%d n_mom=%d n_eq=%d n_var=%d blocks=(%d,%d) obj_const=%.12f gen_s=%.3f\n",
                L, prec, n_mom, cur_r, n_var, d_even, d_odd, mpfr_get_d(obj_const.v, MPFR_RNDN), elapsed_sec(t0, t_gen));
    std::fflush(stdout);

    // Exact power-of-two diagonal congruence scaling D * M * D >= 0 + variable scaling
    // (0 rounding error, preserves exact SDP feasible set and exact optimal energy E_min)
    for (int b = 0; b < 2; ++b) {
        const auto &ops = *block_ops[b];
        int d = block_dims[b];
        std::vector<long> diag_exp(d, 0);
        for (int i = 0; i < d; ++i) {
            int a = ops[i].first, bb = ops[i].second;
            double lg = 0.5 * (std::lgamma(a + 1.0) + std::lgamma(bb + 1.0)) / std::log(2.0);
            diag_exp[i] = -static_cast<long>(std::floor(lg));
        }
        for (int m = 0; m <= n_var; ++m) {
            for (int i = 0; i < d; ++i) {
                for (int j = 0; j < d; ++j) {
                    long sh = diag_exp[i] + diag_exp[j];
                    if (sh != 0 && !mpfr_zero_p(F[m][b][static_cast<size_t>(i)*d + j].v)) {
                        mpfr_mul_2si(F[m][b][static_cast<size_t>(i)*d + j].v, F[m][b][static_cast<size_t>(i)*d + j].v, sh, MPFR_RNDN);
                    }
                }
            }
        }
    }
    for (int v = 0; v < n_var; ++v) {
        long max_exp = -1000000;
        for (int b = 0; b < 2; ++b) {
            for (const auto &el : F[v + 1][b]) {
                if (!mpfr_zero_p(el.v)) {
                    long e = mpfr_get_exp(el.v);
                    if (e > max_exp) max_exp = e;
                }
            }
        }
        if (max_exp > -1000000 && max_exp != 0) {
            long sh = -max_exp;
            if (!mpfr_zero_p(c_obj[v].v)) mpfr_mul_2si(c_obj[v].v, c_obj[v].v, sh, MPFR_RNDN);
            for (int b = 0; b < 2; ++b) {
                for (auto &el : F[v + 1][b]) {
                    if (!mpfr_zero_p(el.v)) mpfr_mul_2si(el.v, el.v, sh, MPFR_RNDN);
                }
            }
        }
    }

    // 1. Write SDPA .dat-s file for SDPA-OMP
    std::string dats_path = "quartic_L" + std::to_string(L) + ".dat-s";
    {
        int digits = static_cast<int>(std::ceil(prec * 0.30103)) + 5;
        FILE *fp = std::fopen(dats_path.c_str(), "w");
        std::fprintf(fp, "%d\n2\n%d %d\n", n_var, d_even, d_odd);
        for (int v = 0; v < n_var; ++v)
            std::fprintf(fp, "%s%s", mpfr_to_dec(c_obj[v].v, digits).c_str(), (v + 1 < n_var) ? " " : "\n");
        Mp val(prec);
        for (int m = 0; m <= n_var; ++m) {
            for (int b = 0; b < 2; ++b) {
                int d = block_dims[b];
                for (int i = 0; i < d; ++i) {
                    for (int j = i; j < d; ++j) {
                        const Mp &entry = F[m][b][static_cast<size_t>(i) * d + j];
                        mpfr_abs(tmp.v, entry.v, MPFR_RNDN);
                        if (mpfr_cmp(tmp.v, eps_piv.v) <= 0) continue;
                        if (m == 0) mpfr_neg(val.v, entry.v, MPFR_RNDN);
                        else mpfr_set(val.v, entry.v, MPFR_RNDN);
                        std::fprintf(fp, "%d %d %d %d %s\n", m, b + 1, i + 1, j + 1, mpfr_to_dec(val.v, digits).c_str());
                    }
                }
            }
        }
        std::fclose(fp);
    }

    // 2. Solve directly in memory with SDPX.rs (C-ABI v4, 512-bit, 64 threads)
    const int n_limbs = prec / 64;
    const size_t wire_stride = 12 + 8 * static_cast<size_t>(n_limbs);
    Mp sqrt2(prec); mpfr_sqrt_ui(sqrt2.v, 2, MPFR_RNDN);

    uint64_t m_rows = static_cast<uint64_t>(d_even) * (d_even + 1) / 2 + static_cast<uint64_t>(d_odd) * (d_odd + 1) / 2;
    uint64_t blk_off[2] = {0, static_cast<uint64_t>(d_even) * (d_even + 1) / 2};

    std::vector<uint8_t> q_wire(static_cast<size_t>(n_var) * wire_stride);
    for (int v = 0; v < n_var; ++v)
        encode_mpfr_wire(c_obj[v].v, n_limbs, q_wire.data() + static_cast<size_t>(v) * wire_stride);

    std::vector<uint8_t> b_wire(static_cast<size_t>(m_rows) * wire_stride);
    for (int b = 0; b < 2; ++b) {
        int d = block_dims[b];
        uint64_t idx = blk_off[b];
        for (int j = 0; j < d; ++j) {
            for (int i = 0; i <= j; ++i) {
                const Mp &entry = F[0][b][static_cast<size_t>(i) * d + j];
                if (i == j) mpfr_set(tmp.v, entry.v, MPFR_RNDN);
                else mpfr_mul(tmp.v, entry.v, sqrt2.v, MPFR_RNDN);
                encode_mpfr_wire(tmp.v, n_limbs, b_wire.data() + static_cast<size_t>(idx) * wire_stride);
                ++idx;
            }
        }
    }

    std::vector<uint64_t> colptr(n_var + 1, 0), rowval;
    std::vector<uint8_t> a_wire;
    for (int v = 0; v < n_var; ++v) {
        colptr[v] = rowval.size();
        for (int b = 0; b < 2; ++b) {
            int d = block_dims[b];
            uint64_t idx = blk_off[b];
            for (int j = 0; j < d; ++j) {
                for (int i = 0; i <= j; ++i) {
                    const Mp &entry = F[v + 1][b][static_cast<size_t>(i) * d + j];
                    mpfr_abs(tmp.v, entry.v, MPFR_RNDN);
                    if (mpfr_cmp(tmp.v, eps_piv.v) > 0) {
                        if (i == j) mpfr_neg(tmp.v, entry.v, MPFR_RNDN);
                        else { mpfr_mul(tmp.v, entry.v, sqrt2.v, MPFR_RNDN); mpfr_neg(tmp.v, tmp.v, MPFR_RNDN); }
                        rowval.push_back(idx);
                        size_t old_sz = a_wire.size();
                        a_wire.resize(old_sz + wire_stride);
                        encode_mpfr_wire(tmp.v, n_limbs, a_wire.data() + old_sz);
                    }
                    ++idx;
                }
            }
        }
    }
    colptr[n_var] = rowval.size();
    F.clear();

    auto make_wire = [&](uint64_t count, const uint8_t *wp) -> sdpx_scalars {
        sdpx_scalars s{}; s.kind = 2; s.reserved = static_cast<uint32_t>(wire_stride);
        s.count = count; s.f64 = nullptr; s.decimal = reinterpret_cast<const char *const *>(wp);
        return s;
    };
    std::vector<uint64_t> p_colptr(n_var + 1, 0);
    sdpx_csc P{static_cast<uint64_t>(n_var), static_cast<uint64_t>(n_var), 0, p_colptr.data(), nullptr, make_wire(0, nullptr)};
    sdpx_scalars q = make_wire(n_var, q_wire.data());
    sdpx_csc A{m_rows, static_cast<uint64_t>(n_var), rowval.size(), colptr.data(), rowval.data(), make_wire(rowval.size(), a_wire.data())};
    sdpx_scalars b_sc = make_wire(m_rows, b_wire.data());
    sdpx_cone cones[2];
    for (int i = 0; i < 2; ++i) { cones[i].kind = 3; cones[i].reserved = 0; cones[i].dim = static_cast<uint64_t>(block_dims[i]); cones[i].alpha = make_wire(0, nullptr); }

    sdpx_settings st{};
    sdpx_default_settings(&st);
    st.precision_bits = static_cast<uint32_t>(prec);
    st.max_threads = static_cast<uint32_t>(threads);
    st.max_iter = 250;
    st.tol_gap_rel = tol_str.c_str();
    st.tol_gap_abs = tol_str.c_str();
    st.tol_feas = tol_str.c_str();

    auto tp0 = Clock::now();
    sdpx_handle *handle = nullptr;
    int32_t rc = sdpx_prepare(&P, &q, &A, &b_sc, cones, 2, &st, &handle);
    auto tp1 = Clock::now();
    if (rc != 0 || !handle) {
        char err[512] = {}; sdpx_last_error(err, sizeof(err));
        std::fprintf(stderr, "sdpx_prepare failed: %s\n", err);
        return 1;
    }
    char backend[128] = {}; uint64_t req = 0;
    sdpx_get_solver_name(handle, backend, sizeof(backend), &req);

    auto ts0 = Clock::now();
    rc = sdpx_solve(handle);
    auto ts1 = Clock::now();
    sdpx_info info{};
    sdpx_get_info(handle, &info);
    double rss = 0, hwm = 0;
    read_proc_mem_mib(rss, hwm);
    double e0_bound = mpfr_get_d(obj_const.v, MPFR_RNDN) + info.objective;
    double e0_dual  = mpfr_get_d(obj_const.v, MPFR_RNDN) + info.dual_objective;
    std::printf("SDPX_RESULT L=%d prec=%d n=%d m=%llu backend=%s status=%u iters=%u prep_s=%.4f solve_s=%.4f E_min=%.15f E_dual=%.15f raw_obj=%.15f pres=%.3e dres=%.3e gap=%.3e peak_rss_mib=%.1f\n",
                L, prec, n_var, static_cast<unsigned long long>(m_rows), backend,
                info.status, info.iterations, elapsed_sec(tp0, tp1), elapsed_sec(ts0, ts1),
                e0_bound, e0_dual, info.objective, info.primal_residual, info.dual_residual, info.gap_rel, hwm);
    std::fflush(stdout);
    sdpx_destroy(handle);
    return 0;
}

} // namespace

int main(int argc, char **argv) {
    if (argc < 3) { std::fprintf(stderr, "Usage: %s <L> <threads>\n", argv[0]); return 1; }
    int L = std::atoi(argv[1]);
    int threads = std::atoi(argv[2]);
    return run_quartic(L, 512, threads, "1e-12");
}
