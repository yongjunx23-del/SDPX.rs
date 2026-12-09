//! End to end at 128 bits: the operator relative entropy limit cone
//! K(2, 1) through both KKT forms. With a = 2, c = 1 fixed, N(2, 1) =
//! 2 ln 2 − 1 and G(b) = [Nb², b(1 + N); b(1 + N), 1 + N], so min tr T − b
//! is 1 + N − 1/(4N) at b = 1/(2N).
#![allow(non_snake_case)]
use num_traits::{FromPrimitive, One, Zero};
use sdpx_arithmetic::{Bits128, Scalar};
use sdpx_solver::{algebra::*, solver::*};

#[test]
fn limit_cone_solves_in_both_kkt_forms() {
    type T = Bits128;
    let f = |v: i32| T::from_i32(v).unwrap();
    // x = svec T (t₀₀, √2·t₀₁, t₁₁) | b | a | c
    let q = vec![f(1), f(0), f(1), f(-1), f(0), f(0)];
    let P = CscMatrix::<T>::zeros((6, 6));
    // a = 2, c = 1; then −x + s = 0 with s in the cone
    let mut rows = vec![vec![T::zero(); 6]; 8];
    rows[0][4] = T::one();
    rows[1][5] = T::one();
    for (i, row) in rows[2..].iter_mut().enumerate() {
        row[i] = -T::one();
    }
    let A = CscMatrix::from(&rows);
    let mut b = vec![T::zero(); 8];
    b[0] = f(2);
    b[1] = f(1);
    let cones = [ZeroConeT(2), OpRelEntropyLimitConeT(2, 1)];
    let n = f(2) * f(2).ln() - T::one();
    let (want, want_b) = (T::one() + n - (f(4) * n).recip(), (f(2) * n).recip());
    let tol: T = "1e-25".parse().unwrap();
    for form in ["augmented", "condensed"] {
        let settings = DefaultSettings::<T> {
            kkt_form: form.into(),
            verbose: false,
            tol_gap_abs: tol,
            tol_gap_rel: tol,
            tol_feas: tol,
            ..DefaultSettings::default()
        };
        let mut solver = DefaultSolver::new(&P, &q, &A, &b, &cones, settings).unwrap();
        solver.solve();
        assert_eq!(solver.solution.status, SolverStatus::Solved, "{form}");
        let close: T = "1e-20".parse().unwrap();
        let cost = solver.info.cost_primal;
        assert!((cost - want).abs() < close, "{form}: {cost} vs {want}");
        let x3 = solver.solution.x[3];
        assert!(
            (x3 - want_b).abs() < close.sqrt(),
            "{form}: b = {x3} vs {want_b}"
        );
    }
}

fn solve_ore_n4<T: FloatT>(tol: T, agree: T) {
    let n_mat = 4usize;
    let m = n_mat * (n_mat + 1) / 2; // 10
    let dim = 3 * m; // 30
    let n_vars = m + 2; // svec(T), alpha, beta
    let tri = |i: usize, j: usize| j * (j + 1) / 2 + i;
    let f = |v: f64| T::from_f64(v).unwrap();
    let s2 = T::SQRT_2();

    // Minimize tr(T) - 0.3*alpha + 0.2*beta
    let mut q = vec![T::zero(); n_vars];
    for i in 0..n_mat {
        q[tri(i, i)] = T::one();
    }
    q[m] = f(-0.3);
    q[m + 1] = f(0.2);
    let P = CscMatrix::<T>::zeros((n_vars, n_vars));

    // Constraints: A x + s = b, s in K_ore(4) x R_+^4
    // T = x[0..m] -> -x[k] + s[k] = 0
    // X = 2I + alpha * E_X -> -alpha * svec(E_X) + s[m..2m] = svec(2I)
    // Y = 3I + beta * E_Y -> -beta * svec(E_Y) + s[2m..3m] = svec(3I)
    // -0.5 <= alpha, beta <= 0.5
    let mut rows = vec![vec![T::zero(); n_vars]; dim + 4];
    let mut b = vec![T::zero(); dim + 4];
    for k in 0..m {
        rows[k][k] = -T::one();
    }
    for i in 0..n_mat {
        b[m + tri(i, i)] = f(2.0);
        b[2 * m + tri(i, i)] = f(3.0);
    }
    // Non-commuting E_X and E_Y
    rows[m + tri(0, 0)][m] = f(-0.2);
    rows[m + tri(3, 3)][m] = f(0.2);
    rows[m + tri(0, 1)][m] = f(-0.4) * s2;
    rows[m + tri(2, 3)][m] = f(0.3) * s2;
    rows[2 * m + tri(1, 1)][m + 1] = f(0.2);
    rows[2 * m + tri(2, 2)][m + 1] = f(-0.2);
    rows[2 * m + tri(1, 2)][m + 1] = f(-0.4) * s2;
    rows[2 * m + tri(0, 3)][m + 1] = f(-0.3) * s2;
    // Box bounds: alpha <= 0.5, -alpha <= 0.5, beta <= 0.5, -beta <= 0.5
    rows[dim][m] = T::one();
    b[dim] = f(0.5);
    rows[dim + 1][m] = -T::one();
    b[dim + 1] = f(0.5);
    rows[dim + 2][m + 1] = T::one();
    b[dim + 2] = f(0.5);
    rows[dim + 3][m + 1] = -T::one();
    b[dim + 3] = f(0.5);

    let A = CscMatrix::from(&rows);
    let cones = [OpRelEntropyConeT(n_mat), NonnegativeConeT(4)];
    let mut costs = Vec::new();
    for form in ["augmented", "condensed", "auto"] {
        let settings = DefaultSettings::<T> {
            kkt_form: form.into(),
            verbose: false,
            tol_gap_abs: tol,
            tol_gap_rel: tol,
            tol_feas: tol,
            ..DefaultSettings::default()
        };
        let mut solver = DefaultSolver::new(&P, &q, &A, &b, &cones, settings).unwrap();
        solver.solve();
        assert_eq!(solver.solution.status, SolverStatus::Solved, "{form}");
        if form == "auto" {
            if T::PRECISION_BITS <= 53 {
                assert!(
                    solver.info.linsolver.name.starts_with("condensed_"),
                    "auto should select condensed ORE for binary64, got {}",
                    solver.info.linsolver.name
                );
            } else {
                assert!(
                    !solver.info.linsolver.name.starts_with("condensed_"),
                    "auto should select augmented block-diagonal ORE for wide precision, got {}",
                    solver.info.linsolver.name
                );
            }
        }
        costs.push(solver.info.cost_primal);
    }
    assert!(
        (costs[0] - costs[1]).abs() < agree,
        "augmented {} vs condensed {}",
        costs[0],
        costs[1]
    );
    assert!(
        (costs[1] - costs[2]).abs() < agree,
        "condensed {} vs auto {}",
        costs[1],
        costs[2]
    );
}

#[test]
fn ore_n4_solves_identically_in_condensed_and_augmented_f64() {
    solve_ore_n4::<f64>(1e-9, 1e-8);
}

#[test]
fn ore_n4_solves_identically_in_condensed_and_augmented_mpfr128() {
    solve_ore_n4::<Bits128>("1e-22".parse().unwrap(), "1e-20".parse().unwrap());
}
