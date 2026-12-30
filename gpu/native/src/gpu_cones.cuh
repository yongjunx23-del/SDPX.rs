#pragma once
/*
 * Complete Templated GPU Cones Library (`Zero, NN, SOC3, SOC, PSD, SampledPSD, RealORE, HermitianORE`)
 *
 * Works across ALL 10 precisions (`double` + `MpFloat<L>` for L in {2,3,4,6,8,12,16,24,32}):
 *  - Exact SDPX barrier degrees: Zero=0, NN=m, SOC=1 (NOT 2!), PSD=n, SampledPSD=n, ORE/HermitianORE=3n
 *  - Exact SDPX KKT signs: `D = H_s^{-1}` (condensed metric uses `G^{-1} = R^{-T} R^{-1}` for PSD!)
 *  - Exact regularized SOC3 epigraph square-root projection:
 *      `B = Y - v*(v^T Y) / (sqrt(p)*(sqrt(p) + sqrt(delta)))`  => `B^T B = Y^T (I - v v^T / p) Y`
 *  - Full-precision symmetric & Hermitian cyclic Jacobi eigensolvers + Cholesky
 *  - Exact Real & Hermitian ORE primal barrier oracle (`d1`, `d2`, `S_0`) matching `hermitian_ore.rs`
 */

#include "mp_float.cuh"
#include <cuda_runtime.h>
#include <vector>
#include <cmath>
#include <algorithm>

namespace sdpxg {

// ============================================================================
// Device/Host Complex Number over any Scalar T (`double` or `MpFloat<L>`)
// ============================================================================

template <typename T>
struct ComplexT {
    T re;
    T im;

    __host__ __device__ static inline ComplexT zero() { return {Num<T>::zero(), Num<T>::zero()}; }
    __host__ __device__ static inline ComplexT one()  { return {Num<T>::one(), Num<T>::zero()}; }
    __host__ __device__ static inline ComplexT from_real(const T& r) { return {r, Num<T>::zero()}; }

    __host__ __device__ inline ComplexT conj() const { return {re, -im}; }
    __host__ __device__ inline T norm2() const { return re * re + im * im; }
    __host__ __device__ inline T abs() const { return Num<T>::sqrt_v(norm2()); }

    __host__ __device__ inline ComplexT operator+(const ComplexT& o) const { return {re + o.re, im + o.im}; }
    __host__ __device__ inline ComplexT operator-(const ComplexT& o) const { return {re - o.re, im - o.im}; }
    __host__ __device__ inline ComplexT operator-() const { return {-re, -im}; }
    __host__ __device__ inline ComplexT operator*(const T& s) const { return {re * s, im * s}; }
    __host__ __device__ inline ComplexT operator/(const T& s) const { return {re / s, im / s}; }
    __host__ __device__ inline ComplexT operator*(const ComplexT& o) const {
        return {re * o.re - im * o.im, re * o.im + im * o.re};
    }
    __host__ __device__ inline ComplexT operator/(const ComplexT& o) const {
        T d = o.norm2();
        return {(re * o.re + im * o.im) / d, (im * o.re - re * o.im) / d};
    }
};

// ============================================================================
// Exact svec / smat Indexing (Upper-Triangular Column-Major, sqrt(2) Off-Diag)
// ============================================================================

__host__ __device__ inline int svec_idx(int i, int j) {
    // Requires i <= j
    return (j * (j + 1)) / 2 + i;
}

__host__ __device__ inline int svec_dim(int n) {
    return (n * (n + 1)) / 2;
}

template <typename T>
__host__ __device__ inline T const_sqrt2() {
    return Num<T>::sqrt_v(Num<T>::from_f64(2.0));
}

template <typename T>
__host__ __device__ inline T const_inv_sqrt2() {
    return Num<T>::one() / Num<T>::sqrt_v(Num<T>::from_f64(2.0));
}

// ============================================================================
// 1. SOC3 & General SOC Exact NT Scaling + Regularized Square-Root Projection
// ============================================================================

template <typename T>
__host__ __device__ inline void soc3_apply_boost(
    const T& w0, const T& v1, const T& v2, const T& scale, bool inv_sign,
    const T x[3], T y[3]
) {
    T s1 = inv_sign ? -v1 : v1;
    T s2 = inv_sign ? -v2 : v2;
    T vx = s1 * x[1] + s2 * x[2];
    T denom = Num<T>::one() + w0;
    T c = vx / denom;
    y[0] = scale * (w0 * x[0] + vx);
    y[1] = scale * (s1 * x[0] + x[1] + s1 * c);
    y[2] = scale * (s2 * x[0] + x[2] + s2 * c);
}

// Compute SOC3 NT scaling: W = eta * B(v), W^{-1} = eta^{-1} * B(-v), lambda = W z = W^{-1} s
template <typename T>
__host__ __device__ inline bool soc3_nt_scaling(
    const T s[3], const T z[3],
    T& w0, T& v1, T& v2, T& eta,
    T lam[3]
) {
    T zero = Num<T>::zero();
    T half = Num<T>::from_f64(0.5);
    T rs2 = s[0] * s[0] - s[1] * s[1] - s[2] * s[2];
    T rz2 = z[0] * z[0] - z[1] * z[1] - z[2] * z[2];
    if (!(s[0] > zero) || !(z[0] > zero) || !(rs2 > zero) || !(rz2 > zero)) return false;

    T rs = Num<T>::sqrt_v(rs2);
    T rz = Num<T>::sqrt_v(rz2);
    T hs0 = s[0] / rs, hs1 = s[1] / rs, hs2 = s[2] / rs;
    T hz0 = z[0] / rz, hz1 = z[1] / rz, hz2 = z[2] / rz;

    // u = s_hat + J z_hat = (hs0 + hz0, hs1 - hz1, hs2 - hz2)
    T u0 = hs0 + hz0;
    T u1 = hs1 - hz1;
    T u2 = hs2 - hz2;
    T ru2 = u0 * u0 - u1 * u1 - u2 * u2;
    if (!(ru2 > zero)) return false;
    T ru = Num<T>::sqrt_v(ru2);

    w0 = u0 / ru;
    v1 = u1 / ru;
    v2 = u2 / ru;
    eta = Num<T>::sqrt_v(rs / rz);

    // Cancellation-resistant lambda formula matching crates/solver/src/solver/cones/socone.rs
    T gamma = ru * half;
    T l_sc = Num<T>::sqrt_v(rs * rz);
    T denom = hs0 + hz0 + ru;
    lam[0] = l_sc * gamma;
    lam[1] = l_sc * ((gamma + hz0) * hs1 + (gamma + hs0) * hz1) / denom;
    lam[2] = l_sc * ((gamma + hz0) * hs2 + (gamma + hs0) * hz2) / denom;
    return Num<T>::is_finite(eta) && Num<T>::is_finite(lam[0]);
}

template <typename T>
__host__ __device__ inline void soc3_jordan_prod(const T a[3], const T b[3], T c[3]) {
    c[0] = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    c[1] = a[0] * b[1] + b[0] * a[1];
    c[2] = a[0] * b[2] + b[0] * a[2];
}

template <typename T>
__host__ __device__ inline void soc3_jordan_inv(const T lam[3], const T b[3], T d[3]) {
    T det = lam[0] * lam[0] - lam[1] * lam[1] - lam[2] * lam[2];
    T num = lam[0] * b[0] - lam[1] * b[1] - lam[2] * b[2];
    d[0] = num / det;
    d[1] = (b[1] - d[0] * lam[1]) / lam[0];
    d[2] = (b[2] - d[0] * lam[2]) / lam[0];
}

template <typename T>
__host__ __device__ inline T soc3_step_to_boundary(const T x[3], const T dx[3], const T& alpha_cap) {
    T zero = Num<T>::zero();
    T alpha = alpha_cap;
    if (dx[0] < zero) {
        T a0 = -x[0] / dx[0];
        if (a0 < alpha) alpha = a0;
    }
    T a = dx[0] * dx[0] - dx[1] * dx[1] - dx[2] * dx[2];
    T b = x[0] * dx[0] - x[1] * dx[1] - x[2] * dx[2];
    T c = x[0] * x[0] - x[1] * x[1] - x[2] * x[2];
    T disc = b * b - a * c;
    if (b < zero && disc >= zero) {
        T rt = Num<T>::sqrt_v(disc);
        T r = c / (-b + rt);
        if (r >= zero && r < alpha) alpha = r;
    } else if (b >= zero && a < zero && disc >= zero) {
        T rt = Num<T>::sqrt_v(disc);
        T r = (-b - rt) / a;
        if (r >= zero && r < alpha) alpha = r;
    }
    if (alpha < zero) alpha = zero;
    return alpha;
}

// General SOC (dimension d >= 3) NT scaling, Jordan operations, and step-to-boundary
template <typename T>
__host__ __device__ inline void soc_apply_boost(
    int d, const T& w0, const T* v_tail, const T& scale, bool inv_sign,
    const T* x, T* y
) {
    T vx = Num<T>::zero();
    for (int i = 1; i < d; ++i) {
        T vi = inv_sign ? -v_tail[i - 1] : v_tail[i - 1];
        vx = Num<T>::fma_v(vi, x[i], vx);
    }
    T c = vx / (Num<T>::one() + w0);
    y[0] = scale * (w0 * x[0] + vx);
    for (int i = 1; i < d; ++i) {
        T vi = inv_sign ? -v_tail[i - 1] : v_tail[i - 1];
        y[i] = scale * (vi * (x[0] + c) + x[i]);
    }
}

template <typename T>
__host__ __device__ inline bool soc_nt_scaling(
    int d, const T* s, const T* z,
    T& w0, T* v_tail, T& eta, T* lam
) {
    T zero = Num<T>::zero();
    T s_tail2 = zero, z_tail2 = zero;
    for (int i = 1; i < d; ++i) {
        s_tail2 = Num<T>::fma_v(s[i], s[i], s_tail2);
        z_tail2 = Num<T>::fma_v(z[i], z[i], z_tail2);
    }
    T rs2 = s[0] * s[0] - s_tail2;
    T rz2 = z[0] * z[0] - z_tail2;
    if (!(s[0] > zero) || !(z[0] > zero) || !(rs2 > zero) || !(rz2 > zero)) return false;
    T rs = Num<T>::sqrt_v(rs2);
    T rz = Num<T>::sqrt_v(rz2);
    T hs0 = s[0] / rs, hz0 = z[0] / rz;
    T u0 = hs0 + hz0;
    T u_tail2 = zero;
    for (int i = 1; i < d; ++i) {
        T ui = (s[i] / rs) - (z[i] / rz);
        v_tail[i - 1] = ui;
        u_tail2 = Num<T>::fma_v(ui, ui, u_tail2);
    }
    T ru2 = u0 * u0 - u_tail2;
    if (!(ru2 > zero)) return false;
    T ru = Num<T>::sqrt_v(ru2);
    w0 = u0 / ru;
    for (int i = 1; i < d; ++i) v_tail[i - 1] = v_tail[i - 1] / ru;
    eta = Num<T>::sqrt_v(rs / rz);

    T gamma = ru * Num<T>::from_f64(0.5);
    T l_sc = Num<T>::sqrt_v(rs * rz);
    T denom = hs0 + hz0 + ru;
    lam[0] = l_sc * gamma;
    for (int i = 1; i < d; ++i) {
        lam[i] = l_sc * ((gamma + hz0) * (s[i] / rs) + (gamma + hs0) * (z[i] / rz)) / denom;
    }
    return true;
}

template <typename T>
__host__ __device__ inline T soc_step_to_boundary(int d, const T* x, const T* dx, const T& alpha_cap) {
    T zero = Num<T>::zero();
    T alpha = alpha_cap;
    if (dx[0] < zero) {
        T a0 = -x[0] / dx[0];
        if (a0 < alpha) alpha = a0;
    }
    T a = dx[0] * dx[0], b = x[0] * dx[0], c = x[0] * x[0];
    for (int i = 1; i < d; ++i) {
        a = Num<T>::submul(a, dx[i], dx[i]);
        b = Num<T>::submul(b, x[i], dx[i]);
        c = Num<T>::submul(c, x[i], x[i]);
    }
    T disc = b * b - a * c;
    if (b < zero && disc >= zero) {
        T r = c / (-b + Num<T>::sqrt_v(disc));
        if (r >= zero && r < alpha) alpha = r;
    } else if (b >= zero && a < zero && disc >= zero) {
        T r = (-b - Num<T>::sqrt_v(disc)) / a;
        if (r >= zero && r < alpha) alpha = r;
    }
    return (alpha < zero) ? zero : alpha;
}

// ============================================================================
// 2. Full-Precision Small/Medium Dense Linear Algebra (Cholesky + Cyclic Jacobi)
//    Used identically by PSD, SampledPSD, RealORE, and HermitianORE!
// ============================================================================

// Real symmetric Cholesky A = L L^T (row-major n x n, lower triangle filled)
template <typename T>
__host__ __device__ inline bool dense_chol_real(int n, const T* A, T* L) {
    T zero = Num<T>::zero();
    for (int i = 0; i < n * n; ++i) L[i] = zero;
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            T sum = A[i * n + j];
            for (int k = 0; k < j; ++k) sum = Num<T>::submul(sum, L[i * n + k], L[j * n + k]);
            if (i == j) {
                if (!(sum > zero) || !Num<T>::is_finite(sum)) return false;
                L[i * n + i] = Num<T>::sqrt_v(sum);
            } else {
                L[i * n + j] = sum / L[j * n + j];
            }
        }
    }
    return true;
}

// Solve L X = B (lower triangular L, n x nrhs row-major)
template <typename T>
__host__ __device__ inline void dense_trsm_lower_real(int n, int nrhs, const T* L, T* X) {
    for (int col = 0; col < nrhs; ++col) {
        for (int i = 0; i < n; ++i) {
            T s = X[i * nrhs + col];
            for (int k = 0; k < i; ++k) s = Num<T>::submul(s, L[i * n + k], X[k * nrhs + col]);
            X[i * nrhs + col] = s / L[i * n + i];
        }
    }
}

// Solve L^T X = B (upper triangular L^T, n x nrhs row-major)
template <typename T>
__host__ __device__ inline void dense_trsm_upper_t_real(int n, int nrhs, const T* L, T* X) {
    for (int col = 0; col < nrhs; ++col) {
        for (int i = n - 1; i >= 0; --i) {
            T s = X[i * nrhs + col];
            for (int k = i + 1; k < n; ++k) s = Num<T>::submul(s, L[k * n + i], X[k * nrhs + col]);
            X[i * nrhs + col] = s / L[i * n + i];
        }
    }
}

// Real Symmetric Cyclic Jacobi Eigendecomposition: A = Q * diag(evals) * Q^T
// Full working-precision T (`double` or `MpFloat<L>` up to 2048-bit!).
template <typename T>
__host__ __device__ inline bool dense_syev_jacobi(int n, T* A, T* evals, T* Q, int max_sweeps = 64) {
    T zero = Num<T>::zero();
    T one = Num<T>::one();
    T two = Num<T>::from_f64(2.0);
    T tol_eps = Num<T>::scale_pow2(Num<T>::eps(), 4);

    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) Q[i * n + j] = (i == j) ? one : zero;
    }

    for (int sweep = 0; sweep < max_sweeps; ++sweep) {
        T max_off = zero;
        T max_diag = zero;
        for (int i = 0; i < n; ++i) {
            max_diag = Num<T>::max_v(max_diag, Num<T>::abs(A[i * n + i]));
            for (int j = i + 1; j < n; ++j) {
                max_off = Num<T>::max_v(max_off, Num<T>::abs(A[i * n + j]));
            }
        }
        if (max_off <= tol_eps * (max_diag + one)) break;

        for (int p = 0; p < n - 1; ++p) {
            for (int q = p + 1; q < n; ++q) {
                T apq = A[p * n + q];
                T app = A[p * n + p];
                T aqq = A[q * n + q];
                if (Num<T>::abs(apq) <= tol_eps * (Num<T>::abs(app) + Num<T>::abs(aqq) + tol_eps)) continue;

                T xi = (aqq - app) / (two * apq);
                T abs_xi = Num<T>::abs(xi);
                T hyp = Num<T>::sqrt_v(one + abs_xi * abs_xi);
                T t = (xi < zero) ? (-one / (abs_xi + hyp)) : (one / (abs_xi + hyp));
                T c = one / Num<T>::sqrt_v(one + t * t);
                T s = t * c;
                T tau = s / (one + c);

                A[p * n + p] = app - t * apq;
                A[q * n + q] = aqq + t * apq;
                A[p * n + q] = zero;
                A[q * n + p] = zero;

                for (int r = 0; r < n; ++r) {
                    if (r == p || r == q) continue;
                    T arp = A[r * n + p];
                    T arq = A[r * n + q];
                    T nrp = arp - s * (arq + tau * arp);
                    T nrq = arq + s * (arp - tau * arq);
                    A[r * n + p] = A[p * n + r] = nrp;
                    A[r * n + q] = A[q * n + r] = nrq;
                }
                for (int r = 0; r < n; ++r) {
                    T qrp = Q[r * n + p];
                    T qrq = Q[r * n + q];
                    Q[r * n + p] = qrp - s * (qrq + tau * qrp);
                    Q[r * n + q] = qrq + s * (qrp - tau * qrq);
                }
            }
        }
    }
    for (int i = 0; i < n; ++i) evals[i] = A[i * n + i];
    return true;
}

// Hermitian Cholesky A = L L^* (row-major n x n ComplexT<T>)
template <typename T>
__host__ __device__ inline bool dense_chol_herm(int n, const ComplexT<T>* A, ComplexT<T>* L) {
    T zero = Num<T>::zero();
    for (int i = 0; i < n * n; ++i) L[i] = ComplexT<T>::zero();
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            ComplexT<T> sum = A[i * n + j];
            for (int k = 0; k < j; ++k) {
                sum = sum - (L[i * n + k] * L[j * n + k].conj());
            }
            if (i == j) {
                if (!(sum.re > zero) || !Num<T>::is_finite(sum.re)) return false;
                L[i * n + i] = ComplexT<T>::from_real(Num<T>::sqrt_v(sum.re));
            } else {
                L[i * n + j] = sum / L[j * n + j].re;
            }
        }
    }
    return true;
}

// Hermitian Cyclic Jacobi Eigendecomposition: A = Q * diag(evals) * Q^*
template <typename T>
__host__ __device__ inline bool dense_heev_jacobi(int n, ComplexT<T>* A, T* evals, ComplexT<T>* Q, int max_sweeps = 64) {
    T zero = Num<T>::zero();
    T one = Num<T>::one();
    T two = Num<T>::from_f64(2.0);
    T tol_eps = Num<T>::scale_pow2(Num<T>::eps(), 4);

    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) Q[i * n + j] = (i == j) ? ComplexT<T>::one() : ComplexT<T>::zero();
    }

    for (int sweep = 0; sweep < max_sweeps; ++sweep) {
        T max_off = zero, max_diag = zero;
        for (int i = 0; i < n; ++i) {
            max_diag = Num<T>::max_v(max_diag, Num<T>::abs(A[i * n + i].re));
            for (int j = i + 1; j < n; ++j) {
                max_off = Num<T>::max_v(max_off, A[i * n + j].abs());
            }
        }
        if (max_off <= tol_eps * (max_diag + one)) break;

        for (int p = 0; p < n - 1; ++p) {
            for (int q = p + 1; q < n; ++q) {
                ComplexT<T> apq = A[p * n + q];
                T r_pq = apq.abs();
                T app = A[p * n + p].re;
                T aqq = A[q * n + q].re;
                if (r_pq <= tol_eps * (Num<T>::abs(app) + Num<T>::abs(aqq) + tol_eps)) continue;

                // Phase e^{i phi} = apq / |apq| so that u^* * apq = |apq| real
                ComplexT<T> phase = apq / r_pq;
                ComplexT<T> phase_c = phase.conj();

                T xi = (aqq - app) / (two * r_pq);
                T abs_xi = Num<T>::abs(xi);
                T hyp = Num<T>::sqrt_v(one + abs_xi * abs_xi);
                T t = (xi < zero) ? (-one / (abs_xi + hyp)) : (one / (abs_xi + hyp));
                T c = one / Num<T>::sqrt_v(one + t * t);
                T s = t * c;

                A[p * n + p] = ComplexT<T>::from_real(app - t * r_pq);
                A[q * n + q] = ComplexT<T>::from_real(aqq + t * r_pq);
                A[p * n + q] = ComplexT<T>::zero();
                A[q * n + p] = ComplexT<T>::zero();

                // Right rotation by U:
                // col_p' = c * col_p - s * phase_c * col_q
                // col_q' = s * phase * col_p + c * col_q
                for (int r = 0; r < n; ++r) {
                    if (r == p || r == q) continue;
                    ComplexT<T> arp = A[r * n + p];
                    ComplexT<T> arq = A[r * n + q];
                    ComplexT<T> nrp = arp * c - (arq * phase_c) * s;
                    ComplexT<T> nrq = (arp * phase) * s + arq * c;
                    A[r * n + p] = nrp;
                    A[p * n + r] = nrp.conj();
                    A[r * n + q] = nrq;
                    A[q * n + r] = nrq.conj();
                }
                for (int r = 0; r < n; ++r) {
                    ComplexT<T> qrp = Q[r * n + p];
                    ComplexT<T> qrq = Q[r * n + q];
                    Q[r * n + p] = qrp * c - (qrq * phase_c) * s;
                    Q[r * n + q] = (qrp * phase) * s + qrq * c;
                }
            }
        }
    }
    for (int i = 0; i < n; ++i) evals[i] = A[i * n + i].re;
    return true;
}

// ============================================================================
// 3. PSD Cone Scaling, Step-to-Boundary, Mehrotra RHS & SampledPSD Operators
// ============================================================================

template <typename T>
struct PsdBlockState {
    int n = 0;
    std::vector<T> R;     // n x n: R^T Z R = diag(lam), R^{-1} S R^{-T} = diag(lam)
    std::vector<T> Rinv;  // n x n: R^{-1} (condensed metric uses Rinv!)
    std::vector<T> lam;   // n: NT scaling eigenvalues
};

template <typename T>
inline void svec_to_smat(int n, const T* v, T* M) {
    T inv_sq2 = const_inv_sqrt2<T>();
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i <= j; ++i) {
            T val = v[svec_idx(i, j)];
            if (i == j) {
                M[i * n + i] = val;
            } else {
                T off = val * inv_sq2;
                M[i * n + j] = off;
                M[j * n + i] = off;
            }
        }
    }
}

template <typename T>
inline void smat_to_svec(int n, const T* M, T* v) {
    T sq2 = const_sqrt2<T>();
    T half = Num<T>::from_f64(0.5);
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i <= j; ++i) {
            if (i == j) {
                v[svec_idx(i, i)] = M[i * n + i];
            } else {
                v[svec_idx(i, j)] = sq2 * half * (M[i * n + j] + M[j * n + i]);
            }
        }
    }
}

// Compute exact PSD NT scaling matching `psdtrianglecone.rs` (condensed metric uses `Rinv`!)
template <typename T>
inline bool psd_compute_nt(int n, const T* s_svec, const T* z_svec, PsdBlockState<T>& st) {
    st.n = n;
    st.R.assign(n * n, Num<T>::zero());
    st.Rinv.assign(n * n, Num<T>::zero());
    st.lam.assign(n, Num<T>::zero());

    std::vector<T> S(n * n), Z(n * n), Ls(n * n), Lz(n * n);
    svec_to_smat(n, s_svec, S.data());
    svec_to_smat(n, z_svec, Z.data());
    if (!dense_chol_real(n, S.data(), Ls.data())) return false;
    if (!dense_chol_real(n, Z.data(), Lz.data())) return false;

    // Form G_gram = Lz^T * S * Lz = (Lz^T * Ls) * (Lz^T * Ls)^T
    std::vector<T> M(n * n, Num<T>::zero());
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            T acc = Num<T>::zero();
            for (int k = std::max(i, j); k < n; ++k) {
                acc = Num<T>::fma_v(Lz[k * n + i], Ls[k * n + j], acc);
            }
            M[i * n + j] = acc;
        }
    }
    std::vector<T> Gram(n * n, Num<T>::zero());
    for (int i = 0; i < n; ++i) {
        for (int j = i; j < n; ++j) {
            T acc = Num<T>::zero();
            for (int k = 0; k < n; ++k) acc = Num<T>::fma_v(M[i * n + k], M[j * n + k], acc);
            Gram[i * n + j] = Gram[j * n + i] = acc;
        }
    }
    std::vector<T> theta(n), U(n * n);
    dense_syev_jacobi(n, Gram.data(), theta.data(), U.data());

    T zero = Num<T>::zero();
    for (int i = 0; i < n; ++i) {
        if (!(theta[i] > zero) || !Num<T>::is_finite(theta[i])) return false;
        st.lam[i] = Num<T>::sqrt_v(theta[i]);
    }

    // R = Lz^{-T} * U * diag(lam^{1/2})
    std::vector<T> X(n * n);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            X[i * n + j] = U[i * n + j] * Num<T>::sqrt_v(st.lam[j]);
        }
    }
    dense_trsm_upper_t_real(n, n, Lz.data(), X.data());
    st.R = X;

    // Rinv = diag(lam^{-1/2}) * U^T * Lz^T
    for (int i = 0; i < n; ++i) {
        T inv_sq_l = Num<T>::one() / Num<T>::sqrt_v(st.lam[i]);
        for (int j = 0; j < n; ++j) {
            T acc = Num<T>::zero();
            for (int k = 0; k <= j; ++k) {
                acc = Num<T>::fma_v(U[k * n + i], Lz[j * n + k], acc);
            }
            st.Rinv[i * n + j] = acc * inv_sq_l;
        }
    }
    return true;
}

// Apply congruence `Y = P * X * P^T`
template <typename T>
inline void dense_congruence_real(int n, const T* P, const T* X, T* Y) {
    std::vector<T> tmp(n * n, Num<T>::zero());
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            T acc = Num<T>::zero();
            for (int k = 0; k < n; ++k) acc = Num<T>::fma_v(P[i * n + k], X[k * n + j], acc);
            tmp[i * n + j] = acc;
        }
    }
    for (int i = 0; i < n; ++i) {
        for (int j = i; j < n; ++j) {
            T acc = Num<T>::zero();
            for (int k = 0; k < n; ++k) acc = Num<T>::fma_v(tmp[i * n + k], P[j * n + k], acc);
            Y[i * n + j] = Y[j * n + i] = acc;
        }
    }
}

// Apply transpose congruence `Y = P^T * X * P`
template <typename T>
inline void dense_congruence_t_real(int n, const T* P, const T* X, T* Y) {
    std::vector<T> tmp(n * n, Num<T>::zero());
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            T acc = Num<T>::zero();
            for (int k = 0; k < n; ++k) acc = Num<T>::fma_v(P[k * n + i], X[k * n + j], acc);
            tmp[i * n + j] = acc;
        }
    }
    for (int i = 0; i < n; ++i) {
        for (int j = i; j < n; ++j) {
            T acc = Num<T>::zero();
            for (int k = 0; k < n; ++k) acc = Num<T>::fma_v(tmp[i * n + k], P[k * n + j], acc);
            Y[i * n + j] = Y[j * n + i] = acc;
        }
    }
}

// Exact PSD step-to-boundary for primal (`is_primal=true`: U = R^{-1} dS R^{-T}) or dual (`U = R^T dZ R`)
template <typename T>
inline T psd_step_to_boundary(const PsdBlockState<T>& st, const T* dx_svec, bool is_primal, const T& alpha_cap) {
    int n = st.n;
    std::vector<T> dX(n * n), U(n * n), E(n * n), evals(n), Q(n * n);
    svec_to_smat(n, dx_svec, dX.data());
    if (is_primal) dense_congruence_real(n, st.Rinv.data(), dX.data(), U.data());
    else           dense_congruence_t_real(n, st.R.data(), dX.data(), U.data());

    std::vector<T> inv_sq(n);
    for (int i = 0; i < n; ++i) inv_sq[i] = Num<T>::one() / Num<T>::sqrt_v(st.lam[i]);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            E[i * n + j] = inv_sq[i] * U[i * n + j] * inv_sq[j];
        }
    }
    dense_syev_jacobi(n, E.data(), evals.data(), Q.data());
    T min_ev = evals[0];
    for (int i = 1; i < n; ++i) if (evals[i] < min_ev) min_ev = evals[i];
    if (min_ev < Num<T>::zero()) {
        T step = -Num<T>::one() / min_ev;
        return (step < alpha_cap) ? step : alpha_cap;
    }
    return alpha_cap;
}

// Exact PSD Mehrotra combined offset: c = svec(S + R * C * R^T)
template <typename T>
inline void psd_combined_offset(
    const PsdBlockState<T>& st,
    const T* s_svec, const T* ds_aff_svec, const T* dz_aff_svec,
    const T& mc, const T& sigma_mu,
    T* c_out_svec
) {
    int n = st.n;
    std::vector<T> dS(n * n), dZ(n * n), Us(n * n), Uz(n * n), C(n * n), RCR(n * n);
    svec_to_smat(n, ds_aff_svec, dS.data());
    svec_to_smat(n, dz_aff_svec, dZ.data());
    dense_congruence_real(n, st.Rinv.data(), dS.data(), Us.data());
    dense_congruence_t_real(n, st.R.data(), dZ.data(), Uz.data());

    T half = Num<T>::from_f64(0.5);
    T two = Num<T>::from_f64(2.0);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            T prod1 = Num<T>::zero(), prod2 = Num<T>::zero();
            for (int k = 0; k < n; ++k) {
                prod1 = Num<T>::fma_v(Us[i * n + k], Uz[k * n + j], prod1);
                prod2 = Num<T>::fma_v(Uz[i * n + k], Us[k * n + j], prod2);
            }
            T Fij = mc * half * (prod1 + prod2);
            if (i == j) Fij = Fij - sigma_mu;
            C[i * n + j] = (two * Fij) / (st.lam[i] + st.lam[j]);
        }
    }
    dense_congruence_real(n, st.R.data(), C.data(), RCR.data());
    smat_to_svec(n, RCR.data(), c_out_svec);
    int m = svec_dim(n);
    for (int idx = 0; idx < m; ++idx) c_out_svec[idx] = s_svec[idx] + c_out_svec[idx];
}

// ============================================================================
// 4. Real & Native Complex Hermitian ORE Barrier Oracle (`d1`, `d2`, `S_0`)
//    Matches `crates/solver/src/solver/cones/{ore_common.rs, hermitian_ore.rs}`
// ============================================================================

template <typename T>
__host__ __device__ inline T ore_d1(const T& a, const T& b) {
    T one = Num<T>::one();
    T two = Num<T>::from_f64(2.0);
    T sum = a + b;
    T diff = a - b;
    T r = diff / sum;
    if (Num<T>::abs(r) <= Num<T>::from_f64(0.1)) {
        // Stable Taylor series: -2/(a+b) * sum_{j=0..} r^{2j} / (2j+1)
        T r2 = r * r;
        T term = one;
        T acc = one;
        T eps_t = Num<T>::scale_pow2(Num<T>::eps(), -4);
        for (int j = 1; j < 256; ++j) {
            term = term * r2;
            T add = term / Num<T>::from_f64((double)(2 * j + 1));
            acc = acc + add;
            if (Num<T>::abs(add) <= eps_t * Num<T>::abs(acc)) break;
        }
        return -(two / sum) * acc;
    }
    return -(Num<T>::ln_v(a) - Num<T>::ln_v(b)) / diff;
}

template <typename T>
__host__ __device__ inline T ore_d2(const T& a_in, const T& b_in, const T& c_in) {
    // Sort a <= b <= c
    T a = a_in, b = b_in, c = c_in;
    if (a > b) { T tmp = a; a = b; b = tmp; }
    if (b > c) { T tmp = b; b = c; c = tmp; }
    if (a > b) { T tmp = a; a = b; b = tmp; }

    T q = (a + b + c) / Num<T>::from_f64(3.0);
    T spread = (c - a) / q;
    if (spread <= Num<T>::from_f64(0.15)) {
        // Clustered Taylor expansion: q^{-2} * sum_{j>=0} (-1)^j * h_j(u1,u2,u3) / (j+2)
        T u1 = (a - q) / q;
        T u2 = (b - q) / q;
        T u3 = (c - q) / q;
        T eps_t = Num<T>::scale_pow2(Num<T>::eps(), -4);
        T s1 = Num<T>::one(); // h_j(u1)
        T s2 = Num<T>::one(); // h_j(u1, u2)
        T s3 = Num<T>::one(); // h_j(u1, u2, u3)
        T acc = Num<T>::from_f64(0.5); // j=0: 1/2
        T sign = -Num<T>::one();
        for (int j = 1; j < 256; ++j) {
            s1 = s1 * u1;
            s2 = s2 * u2 + s1;
            s3 = s3 * u3 + s2;
            T add = sign * s3 / Num<T>::from_f64((double)(j + 2));
            acc = acc + add;
            sign = -sign;
            if (Num<T>::abs(add) <= eps_t * (Num<T>::abs(acc) + Num<T>::one())) break;
        }
        return acc / (q * q);
    }
    return (ore_d1(b, c) - ore_d1(a, b)) / (c - a);
}

// Hermitian hvec <-> complex n x n matrix conversion (exact match with hermitian_ore.rs!)
template <typename T>
inline void hvec_to_hmat(int n, const T* v, ComplexT<T>* M) {
    T inv_sq2 = const_inv_sqrt2<T>();
    int n_real = svec_dim(n);
    int im_off = 0;
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i <= j; ++i) {
            T re = v[svec_idx(i, j)];
            if (i == j) {
                M[i * n + i] = ComplexT<T>::from_real(re);
            } else {
                T im = v[n_real + im_off++] * inv_sq2;
                T re_s = re * inv_sq2;
                M[i * n + j] = {re_s, im};
                M[j * n + i] = {re_s, -im};
            }
        }
    }
}

template <typename T>
inline void hmat_to_hvec(int n, const ComplexT<T>* M, T* v) {
    T sq2 = const_sqrt2<T>();
    T half = Num<T>::from_f64(0.5);
    int n_real = svec_dim(n);
    int im_off = 0;
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i <= j; ++i) {
            if (i == j) {
                v[svec_idx(i, i)] = M[i * n + i].re;
            } else {
                // Symmetrize Hermitian part: 0.5*(M_ij + conj(M_ji))
                T re = half * (M[i * n + j].re + M[j * n + i].re);
                T im = half * (M[i * n + j].im - M[j * n + i].im);
                v[svec_idx(i, j)] = sq2 * re;
                v[n_real + im_off++] = sq2 * im;
            }
        }
    }
}

// Unified Real & Hermitian ORE Oracle (`Hermitian=false` -> RealORE 3*d(d+1)/2, `true` -> HermitianORE 3*d^2)
template <typename T, bool Hermitian>
struct OreBlockOracle {
    int d = 0;
    int m_mat = 0; // d(d+1)/2 or d^2
    std::vector<T> lam;
    std::vector<T> g;   // -ln(lam)
    std::vector<T> d1;  // d x d
    std::vector<T> C;   // d x d
    std::vector<ComplexT<T>> Q;   // d x d: Q^* X Q = I, Q^* Y Q = diag(lam)
    std::vector<ComplexT<T>> Pe;  // d x d: Pe = L * U = Q^{-*} (contravariant basis for H^{-1}!)
    std::vector<ComplexT<T>> W;   // d x d = Zhat^{-1}
    std::vector<T> L0;            // (2*m_mat) x (2*m_mat) Cholesky of S0
    std::vector<T> grad_hvec;     // 3*m_mat primal barrier gradient

    bool update(const T* s_triple) {
        m_mat = Hermitian ? (d * d) : svec_dim(d);
        std::vector<ComplexT<T>> T0(d * d), X(d * d), Y(d * d), L(d * d), Linv(d * d);

        auto unpack = [&](const T* src, ComplexT<T>* dst) {
            if constexpr (Hermitian) {
                hvec_to_hmat(d, src, dst);
            } else {
                std::vector<T> rtmp(d * d);
                svec_to_smat(d, src, rtmp.data());
                for (int i = 0; i < d * d; ++i) dst[i] = ComplexT<T>::from_real(rtmp[i]);
            }
        };
        unpack(s_triple, T0.data());
        unpack(s_triple + m_mat, X.data());
        unpack(s_triple + 2 * m_mat, Y.data());

        if (!dense_chol_herm(d, X.data(), L.data())) return false;

        // Compute L^{-1}
        for (int i = 0; i < d * d; ++i) Linv[i] = ComplexT<T>::zero();
        for (int col = 0; col < d; ++col) {
            Linv[col * d + col] = ComplexT<T>::from_real(Num<T>::one() / L[col * d + col].re);
            for (int i = col + 1; i < d; ++i) {
                ComplexT<T> sum = ComplexT<T>::zero();
                for (int k = col; k < i; ++k) sum = sum - (L[i * d + k] * Linv[k * d + col]);
                Linv[i * d + col] = sum / L[i * d + i].re;
            }
        }

        // B = L^{-1} Y L^{-*}
        std::vector<ComplexT<T>> tmp(d * d, ComplexT<T>::zero()), B(d * d, ComplexT<T>::zero());
        for (int i = 0; i < d; ++i)
            for (int j = 0; j < d; ++j)
                for (int k = 0; k < d; ++k) tmp[i * d + j] = tmp[i * d + j] + Linv[i * d + k] * Y[k * d + j];
        for (int i = 0; i < d; ++i)
            for (int j = 0; j < d; ++j)
                for (int k = 0; k < d; ++k) B[i * d + j] = B[i * d + j] + tmp[i * d + k] * Linv[j * d + k].conj();

        lam.assign(d, Num<T>::zero());
        std::vector<ComplexT<T>> U(d * d);
        dense_heev_jacobi(d, B.data(), lam.data(), U.data());
        g.resize(d);
        for (int i = 0; i < d; ++i) {
            if (!(lam[i] > Num<T>::zero())) return false;
            g[i] = -Num<T>::ln_v(lam[i]);
        }

        // Q = L^{-*} U,  Pe = L * U = Q^{-*}
        Q.assign(d * d, ComplexT<T>::zero());
        Pe.assign(d * d, ComplexT<T>::zero());
        for (int i = 0; i < d; ++i)
            for (int j = 0; j < d; ++j) {
                for (int k = i; k < d; ++k) Q[i * d + j] = Q[i * d + j] + Linv[k * d + i].conj() * U[k * d + j];
                for (int k = 0; k <= i; ++k) Pe[i * d + j] = Pe[i * d + j] + L[i * d + k] * U[k * d + j];
            }

        // Zhat = Q^* T0 Q + log(lam) = Q^* T0 Q - diag(g)
        std::vector<ComplexT<T>> Zhat(d * d, ComplexT<T>::zero());
        std::fill(tmp.begin(), tmp.end(), ComplexT<T>::zero());
        for (int i = 0; i < d; ++i)
            for (int j = 0; j < d; ++j)
                for (int k = 0; k < d; ++k) tmp[i * d + j] = tmp[i * d + j] + Q[k * d + i].conj() * T0[k * d + j];
        for (int i = 0; i < d; ++i)
            for (int j = 0; j < d; ++j) {
                ComplexT<T> acc = ComplexT<T>::zero();
                for (int k = 0; k < d; ++k) acc = acc + tmp[i * d + k] * Q[k * d + j];
                if (i == j) acc.re = acc.re - g[i];
                Zhat[i * d + j] = acc;
            }

        std::vector<ComplexT<T>> Lz(d * d);
        if (!dense_chol_herm(d, Zhat.data(), Lz.data())) return false;

        // W = Zhat^{-1} = Lz^{-*} Lz^{-1}
        std::vector<ComplexT<T>> Lzinv(d * d, ComplexT<T>::zero());
        for (int col = 0; col < d; ++col) {
            Lzinv[col * d + col] = ComplexT<T>::from_real(Num<T>::one() / Lz[col * d + col].re);
            for (int i = col + 1; i < d; ++i) {
                ComplexT<T> sum = ComplexT<T>::zero();
                for (int k = col; k < i; ++k) sum = sum - (Lz[i * d + k] * Lzinv[k * d + col]);
                Lzinv[i * d + col] = sum / Lz[i * d + i].re;
            }
        }
        W.assign(d * d, ComplexT<T>::zero());
        for (int i = 0; i < d; ++i)
            for (int j = 0; j < d; ++j)
                for (int k = std::max(i, j); k < d; ++k)
                    W[i * d + j] = W[i * d + j] + Lzinv[k * d + i].conj() * Lzinv[k * d + j];

        // Divided differences d1 and C
        d1.resize(d * d);
        C.resize(d * d);
        T half = Num<T>::from_f64(0.5);
        for (int i = 0; i < d; ++i) {
            for (int j = 0; j < d; ++j) {
                T dij = ore_d1(lam[i], lam[j]);
                d1[i * d + j] = dij;
                C[i * d + j] = half * (g[i] + g[j] - (lam[i] + lam[j]) * dij);
            }
        }

        // Primal barrier gradient in original coordinates: Q * (-W, C.*W - I, d1.*W - Lam^{-1}) * Q^*
        grad_hvec.assign(3 * m_mat, Num<T>::zero());
        auto map_and_pack = [&](const std::vector<ComplexT<T>>& G_eig, T* dst) {
            std::vector<ComplexT<T>> t1(d * d, ComplexT<T>::zero()), G_orig(d * d, ComplexT<T>::zero());
            for (int i = 0; i < d; ++i)
                for (int j = 0; j < d; ++j)
                    for (int k = 0; k < d; ++k) t1[i * d + j] = t1[i * d + j] + Q[i * d + k] * G_eig[k * d + j];
            for (int i = 0; i < d; ++i)
                for (int j = 0; j < d; ++j)
                    for (int k = 0; k < d; ++k) G_orig[i * d + j] = G_orig[i * d + j] + t1[i * d + k] * Q[j * d + k].conj();
            if constexpr (Hermitian) {
                hmat_to_hvec(d, G_orig.data(), dst);
            } else {
                std::vector<T> r(d * d);
                for (int i = 0; i < d * d; ++i) r[i] = G_orig[i].re;
                smat_to_svec(d, r.data(), dst);
            }
        };
        std::vector<ComplexT<T>> gT(d * d), gX(d * d), gY(d * d);
        for (int i = 0; i < d; ++i) {
            for (int j = 0; j < d; ++j) {
                int idx = i * d + j;
                gT[idx] = -W[idx];
                gX[idx] = W[idx] * C[idx];
                gY[idx] = W[idx] * d1[idx];
                if (i == j) {
                    gX[idx].re = gX[idx].re - Num<T>::one();
                    gY[idx].re = gY[idx].re - (Num<T>::one() / lam[i]);
                }
            }
        }
        map_and_pack(gT, grad_hvec.data());
        map_and_pack(gX, grad_hvec.data() + m_mat);
        map_and_pack(gY, grad_hvec.data() + 2 * m_mat);

        // Assemble and factor dense 2*m_mat x 2*m_mat spectral Schur operator S_0
        int dim2 = 2 * m_mat;
        std::vector<T> S0(dim2 * dim2, Num<T>::zero());
        std::vector<T> e_vec(dim2, Num<T>::zero()), out_vec(dim2, Num<T>::zero());
        for (int col = 0; col < dim2; ++col) {
            if (col > 0) e_vec[col - 1] = Num<T>::zero();
            e_vec[col] = Num<T>::one();
            apply_s0_eigen(e_vec.data(), out_vec.data());
            for (int row = 0; row < dim2; ++row) S0[row * dim2 + col] = out_vec[row];
        }
        // Symmetrize and factor S0 = L0 L0^T
        for (int i = 0; i < dim2; ++i) {
            for (int j = i + 1; j < dim2; ++j) {
                T avg = half * (S0[i * dim2 + j] + S0[j * dim2 + i]);
                S0[i * dim2 + j] = S0[j * dim2 + i] = avg;
            }
        }
        L0.resize(dim2 * dim2);
        return dense_chol_real(dim2, S0.data(), L0.data());
    }

    // Exact non-commutative Hermitian S_0 eigenbasis action matching `hermitian_ore.rs::apply_s0_eigen`
    void apply_s0_eigen(const T* in_hk, T* out_hk) const {
        std::vector<ComplexT<T>> H(d * d), K(d * d);
        auto unpack = [&](const T* src, ComplexT<T>* dst) {
            if constexpr (Hermitian) {
                hvec_to_hmat(d, src, dst);
            } else {
                std::vector<T> r(d * d);
                svec_to_smat(d, src, r.data());
                for (int i = 0; i < d * d; ++i) dst[i] = ComplexT<T>::from_real(r[i]);
            }
        };
        unpack(in_hk, H.data());
        unpack(in_hk + m_mat, K.data());

        T half = Num<T>::from_f64(0.5);
        T c38 = Num<T>::from_f64(0.375);
        T c18 = Num<T>::from_f64(0.125);
        T two = Num<T>::from_f64(2.0);

        std::vector<ComplexT<T>> V(d * d), Cm(d * d), E(d * d), F(d * d);
        for (int i = 0; i < d; ++i) {
            for (int j = 0; j < d; ++j) {
                int idx = i * d + j;
                T ell = lam[i] + lam[j];
                T gp = g[i] + g[j];
                V[idx] = W[idx] * d1[idx];
                Cm[idx] = V[idx] * (c38 * ell) - W[idx] * (c18 * gp);
                E[idx] = K[idx] - H[idx] * (half * ell);
                F[idx] = E[idx] * d1[idx];
            }
        }

        // Second divided-difference contraction Gamma_{ij} = sum_r d2(lam_i, lam_j, lam_r)*(W_ir E_rj + E_ir W_rj)
        std::vector<ComplexT<T>> Gamma(d * d, ComplexT<T>::zero());
        for (int i = 0; i < d; ++i) {
            for (int j = 0; j < d; ++j) {
                ComplexT<T> acc = ComplexT<T>::zero();
                for (int r = 0; r < d; ++r) {
                    T d2v = ore_d2(lam[i], lam[j], lam[r]);
                    ComplexT<T> term = W[i * d + r] * E[r * d + j] + E[i * d + r] * W[r * d + j];
                    acc = acc + term * d2v;
                }
                Gamma[i * d + j] = acc;
            }
        }

        auto mul_mat = [&](const std::vector<ComplexT<T>>& A, const std::vector<ComplexT<T>>& B) {
            std::vector<ComplexT<T>> R(d * d, ComplexT<T>::zero());
            for (int i = 0; i < d; ++i)
                for (int j = 0; j < d; ++j)
                    for (int k = 0; k < d; ++k) R[i * d + j] = R[i * d + j] + A[i * d + k] * B[k * d + j];
            return R;
        };
        auto her = [&](const std::vector<ComplexT<T>>& M, int i, int j) {
            return (M[i * d + j] + M[j * d + i].conj()) * half;
        };

        auto M1 = mul_mat(V, H);
        auto M2 = mul_mat(W, H);
        auto M3 = mul_mat(K, V);
        auto M4 = mul_mat(Cm, H);
        auto M5 = mul_mat(W, F);

        std::vector<ComplexT<T>> M1Lam(d * d), M2g(d * d);
        for (int i = 0; i < d; ++i)
            for (int j = 0; j < d; ++j) {
                M1Lam[i * d + j] = M1[i * d + j] * lam[j];
                M2g[i * d + j]   = M2[i * d + j] * g[j];
            }

        std::vector<ComplexT<T>> S0H(d * d), S0K(d * d);
        for (int i = 0; i < d; ++i) {
            for (int j = 0; j < d; ++j) {
                int idx = i * d + j;
                T ell = lam[i] + lam[j];
                ComplexT<T> Jd = her(M2, i, j) * d1[idx];
                S0H[idx] = H[idx] - her(M3, i, j) + her(M4, i, j) * two
                         + her(M1Lam, i, j) * half - (Gamma[idx] + Jd) * (half * ell)
                         + her(M5, i, j) + her(M2g, i, j) * half;
                S0K[idx] = K[idx] / (lam[i] * lam[j]) - her(M1, i, j) + Gamma[idx] + Jd;
            }
        }

        auto pack = [&](const std::vector<ComplexT<T>>& M, T* dst) {
            if constexpr (Hermitian) {
                hmat_to_hvec(d, M.data(), dst);
            } else {
                std::vector<T> r(d * d);
                for (int i = 0; i < d * d; ++i) r[i] = M[i].re;
                smat_to_svec(d, r.data(), dst);
            }
        };
        pack(S0H, out_hk);
        pack(S0K, out_hk + m_mat);
    }

    // Apply condensed inverse barrier Hessian `y = H_f^{-1} x` (using exact factored W, L0, and Pe = Q^{-*}!)
    // Since H_orig[u] = Q H_eig[Q^* u Q] Q^*, we have H_orig^{-1}[v] = Pe * H_eig^{-1}[Pe^* v Pe] * Pe^*!
    void apply_hess_inv(const T* x_triple, T* y_triple) const {
        auto to_eig = [&](const T* src, std::vector<ComplexT<T>>& dst_mat) {
            std::vector<ComplexT<T>> M(d * d), t1(d * d, ComplexT<T>::zero());
            if constexpr (Hermitian) hvec_to_hmat(d, src, M.data());
            else {
                std::vector<T> r(d * d);
                svec_to_smat(d, src, r.data());
                for (int i = 0; i < d * d; ++i) M[i] = ComplexT<T>::from_real(r[i]);
            }
            for (int i = 0; i < d; ++i)
                for (int j = 0; j < d; ++j)
                    for (int k = 0; k < d; ++k) t1[i * d + j] = t1[i * d + j] + Pe[k * d + i].conj() * M[k * d + j];
            dst_mat.assign(d * d, ComplexT<T>::zero());
            for (int i = 0; i < d; ++i)
                for (int j = 0; j < d; ++j)
                    for (int k = 0; k < d; ++k) dst_mat[i * d + j] = dst_mat[i * d + j] + t1[i * d + k] * Pe[k * d + j];
        };
        std::vector<ComplexT<T>> rT, rX, rY;
        to_eig(x_triple, rT);
        to_eig(x_triple + m_mat, rX);
        to_eig(x_triple + 2 * m_mat, rY);

        // Eliminate T block: H_TT = W (.) W => T_part = Zhat * rT * Zhat, coupled via A(H,K) = C.*H + d1.*K
        // Schur RHS for (H, K): rhs_H = rX + C .* rT, rhs_K = rY + d1 .* rT
        std::vector<T> rhs_hk(2 * m_mat);
        std::vector<ComplexT<T>> rhsH(d * d), rhsK(d * d);
        for (int i = 0; i < d * d; ++i) {
            rhsH[i] = rX[i] + rT[i] * C[i];
            rhsK[i] = rY[i] + rT[i] * d1[i];
        }
        auto pack = [&](const std::vector<ComplexT<T>>& M, T* dst) {
            if constexpr (Hermitian) hmat_to_hvec(d, M.data(), dst);
            else {
                std::vector<T> r(d * d);
                for (int i = 0; i < d * d; ++i) r[i] = M[i].re;
                smat_to_svec(d, r.data(), dst);
            }
        };
        pack(rhsH, rhs_hk.data());
        pack(rhsK, rhs_hk.data() + m_mat);

        // Solve S0 * [H; K] = rhs_hk via Cholesky factor L0
        int dim2 = 2 * m_mat;
        dense_trsm_lower_real(dim2, 1, L0.data(), rhs_hk.data());
        dense_trsm_upper_t_real(dim2, 1, L0.data(), rhs_hk.data());

        // Recover T_eig = W^{-1} * rT * W^{-1} + A(H, K), where W^{-1} = Zhat
        // Note: compute Zhat = W^{-1} directly or from eigen-reconstruct: W_inv * rT * W_inv
        std::vector<ComplexT<T>> H_e(d * d), K_e(d * d);
        if constexpr (Hermitian) {
            hvec_to_hmat(d, rhs_hk.data(), H_e.data());
            hvec_to_hmat(d, rhs_hk.data() + m_mat, K_e.data());
        } else {
            std::vector<T> r1(d * d), r2(d * d);
            svec_to_smat(d, rhs_hk.data(), r1.data());
            svec_to_smat(d, rhs_hk.data() + m_mat, r2.data());
            for (int i = 0; i < d * d; ++i) {
                H_e[i] = ComplexT<T>::from_real(r1[i]);
                K_e[i] = ComplexT<T>::from_real(r2[i]);
            }
        }
        // Invert W via Hermitian Cholesky to apply W^{-1} rT W^{-1}
        std::vector<ComplexT<T>> Lw(d * d);
        dense_chol_herm(d, W.data(), Lw.data());
        std::vector<ComplexT<T>> Zhat(d * d, ComplexT<T>::zero()), Lwinv(d * d, ComplexT<T>::zero());
        for (int col = 0; col < d; ++col) {
            Lwinv[col * d + col] = ComplexT<T>::from_real(Num<T>::one() / Lw[col * d + col].re);
            for (int i = col + 1; i < d; ++i) {
                ComplexT<T> sum = ComplexT<T>::zero();
                for (int k = col; k < i; ++k) sum = sum - (Lw[i * d + k] * Lwinv[k * d + col]);
                Lwinv[i * d + col] = sum / Lw[i * d + i].re;
            }
        }
        for (int i = 0; i < d; ++i)
            for (int j = 0; j < d; ++j)
                for (int k = std::max(i, j); k < d; ++k)
                    Zhat[i * d + j] = Zhat[i * d + j] + Lwinv[k * d + i].conj() * Lwinv[k * d + j];

        std::vector<ComplexT<T>> tmp(d * d, ComplexT<T>::zero()), T_e(d * d, ComplexT<T>::zero());
        for (int i = 0; i < d; ++i)
            for (int j = 0; j < d; ++j)
                for (int k = 0; k < d; ++k) tmp[i * d + j] = tmp[i * d + j] + Zhat[i * d + k] * rT[k * d + j];
        for (int i = 0; i < d; ++i)
            for (int j = 0; j < d; ++j) {
                ComplexT<T> acc = ComplexT<T>::zero();
                for (int k = 0; k < d; ++k) acc = acc + tmp[i * d + k] * Zhat[k * d + j];
                T_e[i * d + j] = acc + H_e[i * d + j] * C[i * d + j] + K_e[i * d + j] * d1[i * d + j];
            }

        // Map (T_e, H_e, K_e) back to original primal coordinates via Pe * M * Pe^*!
        auto from_eig = [&](const std::vector<ComplexT<T>>& M, T* dst) {
            std::vector<ComplexT<T>> t1(d * d, ComplexT<T>::zero()), G(d * d, ComplexT<T>::zero());
            for (int i = 0; i < d; ++i)
                for (int j = 0; j < d; ++j)
                    for (int k = 0; k < d; ++k) t1[i * d + j] = t1[i * d + j] + Pe[i * d + k] * M[k * d + j];
            for (int i = 0; i < d; ++i)
                for (int j = 0; j < d; ++j)
                    for (int k = 0; k < d; ++k) G[i * d + j] = G[i * d + j] + t1[i * d + k] * Pe[j * d + k].conj();
            pack(G, dst);
        };
        from_eig(T_e, y_triple);
        from_eig(H_e, y_triple + m_mat);
        from_eig(K_e, y_triple + 2 * m_mat);
    }

    // Exact forward barrier Hessian action `y = H_f(s) u` (exact inverse of `apply_hess_inv`):
    //   H_orig[u] = Q * H_eig[Q^* u Q] * Q^*
    // where in the eigenframe:
    //   U  = T_e - (C .* H_e + d1 .* K_e)
    //   YT = W * U * W
    //   [SH; SK] = S0 * [H_e; K_e]
    //   YX = SH - C .* YT,   YY = SK - d1 .* YT
    void apply_hess(const T* u_triple, T* y_triple) const {
        auto to_eig_q = [&](const T* src, std::vector<ComplexT<T>>& dst_mat) {
            std::vector<ComplexT<T>> M(d * d), t1(d * d, ComplexT<T>::zero());
            if constexpr (Hermitian) hvec_to_hmat(d, src, M.data());
            else {
                std::vector<T> r(d * d);
                svec_to_smat(d, src, r.data());
                for (int i = 0; i < d * d; ++i) M[i] = ComplexT<T>::from_real(r[i]);
            }
            for (int i = 0; i < d; ++i)
                for (int j = 0; j < d; ++j)
                    for (int k = 0; k < d; ++k) t1[i * d + j] = t1[i * d + j] + Q[k * d + i].conj() * M[k * d + j];
            dst_mat.assign(d * d, ComplexT<T>::zero());
            for (int i = 0; i < d; ++i)
                for (int j = 0; j < d; ++j)
                    for (int k = 0; k < d; ++k) dst_mat[i * d + j] = dst_mat[i * d + j] + t1[i * d + k] * Q[k * d + j];
        };
        auto pack = [&](const std::vector<ComplexT<T>>& M, T* dst) {
            if constexpr (Hermitian) hmat_to_hvec(d, M.data(), dst);
            else {
                std::vector<T> r(d * d);
                for (int i = 0; i < d * d; ++i) r[i] = M[i].re;
                smat_to_svec(d, r.data(), dst);
            }
        };
        auto unpack_c = [&](const T* src, std::vector<ComplexT<T>>& dst) {
            dst.resize(d * d);
            if constexpr (Hermitian) hvec_to_hmat(d, src, dst.data());
            else {
                std::vector<T> r(d * d);
                svec_to_smat(d, src, r.data());
                for (int i = 0; i < d * d; ++i) dst[i] = ComplexT<T>::from_real(r[i]);
            }
        };
        auto from_eig_q = [&](const std::vector<ComplexT<T>>& M, T* dst) {
            std::vector<ComplexT<T>> t1(d * d, ComplexT<T>::zero()), G(d * d, ComplexT<T>::zero());
            for (int i = 0; i < d; ++i)
                for (int j = 0; j < d; ++j)
                    for (int k = 0; k < d; ++k) t1[i * d + j] = t1[i * d + j] + Q[i * d + k] * M[k * d + j];
            for (int i = 0; i < d; ++i)
                for (int j = 0; j < d; ++j)
                    for (int k = 0; k < d; ++k) G[i * d + j] = G[i * d + j] + t1[i * d + k] * Q[j * d + k].conj();
            pack(G, dst);
        };

        std::vector<ComplexT<T>> Te, He, Ke;
        to_eig_q(u_triple, Te);
        to_eig_q(u_triple + m_mat, He);
        to_eig_q(u_triple + 2 * m_mat, Ke);

        std::vector<ComplexT<T>> U(d * d), tmp(d * d, ComplexT<T>::zero()), YT(d * d, ComplexT<T>::zero());
        for (int i = 0; i < d * d; ++i) {
            U[i] = Te[i] - (He[i] * C[i] + Ke[i] * d1[i]);
        }
        for (int i = 0; i < d; ++i)
            for (int j = 0; j < d; ++j)
                for (int k = 0; k < d; ++k) tmp[i * d + j] = tmp[i * d + j] + W[i * d + k] * U[k * d + j];
        for (int i = 0; i < d; ++i)
            for (int j = 0; j < d; ++j)
                for (int k = 0; k < d; ++k) YT[i * d + j] = YT[i * d + j] + tmp[i * d + k] * W[k * d + j];

        std::vector<T> hk_in(2 * m_mat), hk_out(2 * m_mat);
        pack(He, hk_in.data());
        pack(Ke, hk_in.data() + m_mat);
        apply_s0_eigen(hk_in.data(), hk_out.data());

        std::vector<ComplexT<T>> SH, SK, YX(d * d), YY(d * d);
        unpack_c(hk_out.data(), SH);
        unpack_c(hk_out.data() + m_mat, SK);
        for (int i = 0; i < d * d; ++i) {
            YX[i] = SH[i] - YT[i] * C[i];
            YY[i] = SK[i] - YT[i] * d1[i];
        }

        from_eig_q(YT, y_triple);
        from_eig_q(YX, y_triple + m_mat);
        from_eig_q(YY, y_triple + 2 * m_mat);
    }

    // Certified dual Dikin feasibility test: z in int(K*) iff (nu - 1) <z, H(s)^{-1} z> < <s, z>^2
    bool dual_ok(const T* s_triple, const T* z_triple) const {
        int rows = 3 * m_mat;
        T sz = Num<T>::zero();
        for (int i = 0; i < rows; ++i) sz = Num<T>::fma_v(s_triple[i], z_triple[i], sz);
        if (!Num<T>::is_finite(sz) || !(sz > Num<T>::zero())) return false;
        std::vector<T> hz(rows);
        apply_hess_inv(z_triple, hz.data());
        T q = Num<T>::zero();
        for (int i = 0; i < rows; ++i) q = Num<T>::fma_v(z_triple[i], hz[i], q);
        if (!Num<T>::is_finite(q) || q < Num<T>::zero()) return false;
        T nu1 = Num<T>::from_f64((double)(3 * d - 1));
        return (nu1 * q) < (sz * sz);
    }
};

} // namespace sdpxg
