//! g₂(δ,−δ), g₃(−δ,−δ). Interpolate the four radial seed polynomials
//! per spin, before expanding them into the much larger table of (m,n)
//! derivatives. This skips the entire pole recursion on a cache hit.
use crate::{
    blocks::{radial_seeds, Poly, Seed},
    jet::{Field, Jet},
    NavConfig,
};
use num_traits::Zero;
use rayon::prelude::*;
use sdpx_arithmetic::Scalar;

type Pair<T> = [Vec<Seed<T>>; 2];
pub fn direct<T: Field>(cfg: NavConfig, d: T) -> Pair<T> {
    let (a, b) = rayon::join(
        || radial_seeds(cfg, d, -d, true),
        || radial_seeds(cfg, -d, -d, true),
    );
    [a, b]
}

pub struct Chebyshev<S> {
    center: S,
    half: S,
    // The jth row contains the DCT weights for the jth Chebyshev node.
    rows: Vec<(Vec<S>, Pair<S>)>,
}

impl<S: Scalar> Chebyshev<S> {
    pub fn new(cfg: NavConfig, n: usize) -> Self {
        let center = S::i(9) / S::i(10);
        let half = S::i(9) / S::i(100);
        let rows: Vec<_> = (0..n)
            .into_par_iter()
            .map(|j| {
                let theta = S::PI() * S::u(2 * j + 1) / S::u(2 * n);
                let x = theta.cos();
                let table = direct(cfg, center + half * x);
                let weights = (0..n)
                    .map(|k| {
                        if k == 0 {
                            S::one() / S::u(n)
                        } else {
                            S::i(2) * (S::u(k) * theta).cos() / S::u(n)
                        }
                    })
                    .collect::<Vec<_>>();
                (weights, table)
            })
            .collect();
        // Crossing a removable pole would invalidate interpolation in this
        // basis. Never pad or silently reorder the pole set.
        for (_, pair) in rows.iter().skip(1) {
            for (block, reference) in pair.iter().flatten().zip(rows[0].1.iter().flatten()) {
                assert_eq!(block.poles, reference.poles);
            }
        }
        Self { center, half, rows }
    }

    pub fn at(&self, d: S) -> Option<Pair<Jet<S>>> {
        // Compare each rational endpoint directly. Subtracting the rounded
        // centre first can put the endpoints one ulp outside the window.
        if self.rows.is_empty() || d < S::i(81) / S::i(100) || d > S::i(99) / S::i(100) {
            return None;
        }
        let x = (d - self.center) / self.half;
        // T_{k+1}=2xT_k-T_{k-1}, differentiated before any interpolation.
        // This evaluation has no removable singularity at a grid node.
        let two = S::i(2);
        let mut t0 = (S::one(), S::zero());
        let mut t1 = (x, S::one() / self.half);
        let terms: Vec<_> = (0..self.rows.len())
            .map(|_| {
                let term = t0;
                (t0, t1) = (
                    t1,
                    (
                        two * x * t1.0 - t0.0,
                        two * (t1.0 / self.half + x * t1.1) - t0.1,
                    ),
                );
                term
            })
            .collect();
        let w: Vec<_> = self
            .rows
            .iter()
            .map(|(a, _)| {
                a.iter()
                    .zip(&terms)
                    .fold((S::zero(), S::zero()), |(v, d), (&c, &(t, dt))| {
                        (v + c * t, d + c * dt)
                    })
            })
            .collect();
        Some(std::array::from_fn(|k| {
            self.rows[0].1[k]
                .par_iter()
                .enumerate()
                .map(|(l, reference)| {
                    let poles = reference.poles.iter().copied().map(Jet::constant).collect();
                    let h = std::array::from_fn(|j| {
                        let mut a = vec![Jet::<S>::zero(); reference.poles.len() + 1];
                        for ((_, pair), &(v, d)) in self.rows.iter().zip(&w) {
                            for (out, &c) in a.iter_mut().zip(&pair[k][l].h[j].0) {
                                out.v += v * c;
                                out.d[1] += d * c;
                            }
                        }
                        for y in &mut a {
                            y.d[0] = -y.d[1];
                        }
                        while a.last().is_some_and(|x| x.is_zero()) {
                            a.pop();
                        }
                        Poly(a)
                    });
                    Seed { poles, h }
                })
                .collect()
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_traits::One;
    use sdpx_arithmetic::Bits256 as Real;

    #[test]
    fn interpolation_matches_direct_jets_and_respects_window() {
        let cfg = NavConfig {
            k_max: 4,
            l_max: 2,
            ..NavConfig::from_lambda(11)
        };
        let cache = Chebyshev::<Real>::new(cfg, 24);
        let one = Real::one();
        assert!(cache.at(Real::i(4) / Real::i(5)).is_none());
        for n in [81, 90, 94, 99] {
            let d = Real::i(n) / Real::i(100);
            let approx = cache.at(d).expect("closed interpolation window");
            let exact = direct(
                cfg,
                Jet {
                    v: d,
                    d: [-one, one],
                },
            );
            for (a, b) in approx.iter().flatten().zip(exact.iter().flatten()) {
                assert_eq!(a.poles, b.poles);
                for (p, q) in a.h.iter().zip(&b.h) {
                    for at in [-1, 0, 1, 3] {
                        let x = Jet::constant(Real::i(at));
                        let val = p.eval(x);
                        let refval = q.eval(x);
                        assert_eq!(val.d[0], -val.d[1]);
                        for (v, u) in [(val.v, refval.v), (val.d[1], refval.d[1])] {
                            assert!((v - u).abs() < (one + u.abs()) * one.scale_pow2(-95));
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn lambda_is_an_inclusive_weighted_derivative_cutoff() {
        for l in [11, 19, 27] {
            let cfg = NavConfig::from_lambda(l);
            let orders = (0..=l / 2).flat_map(|n| (0..=l - 2 * n).map(move |m| (m, n)));
            let odd = orders.clone().filter(|(m, _)| m % 2 == 1).count();
            assert_eq!(cfg.m_max + 2 * cfg.n_max, l);
            assert_eq!(cfg.n_odd, odd);
            assert_eq!(cfg.n_even, orders.count() - odd);
            assert_eq!(cfg.n_comp, 4 * cfg.n_odd + cfg.n_even);
        }
    }
}
