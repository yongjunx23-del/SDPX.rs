//! A single PMP build produces the values and the two physical derivatives.
//! The sampling grid is independent of the external dimensions on the open
//! window. Only the isolated mixed block moves, and it has degree zero.
use crate::{
    blocks::*,
    cache,
    jet::{Field, Jet},
    NavConfig,
};
use num_traits::Zero;
use rayon::prelude::*;
use sdpx_arithmetic::Scalar;
use sdpx_pmp::{Normalization, Result, SamplingGrid};
use sdpx_solver::{
    algebra::FloatT,
    solver::sampled::{sampled_from_numeric, SampledJsonProblem},
};
use std::{str::FromStr, sync::Arc, time::Instant};

type Block<S> = NavBlock<Jet<S>>;
struct Rule<S> {
    shift: S,
    poles: Vec<S>,
    grid: SamplingGrid<S>,
}
pub struct Model<S> {
    cfg: NavConfig,
    g1: ConformalBlockTable<Jet<S>>,
    cache: Option<cache::Chebyshev<S>>,
    rules: Arc<Vec<Rule<S>>>,
    weights: Vec<f64>,
    pub pivot: usize,
}
pub struct Problem<S: FloatT> {
    pub sdp: SampledJsonProblem<S>,
    pub cached: bool,
    pub build_s: f64,
    pub(crate) objective: Normalization<S>,
    rules: Arc<Vec<Rule<S>>>,
    pub(crate) unit: Vec<Jet<S>>,
    pub(crate) sigma: Vec<Jet<S>>,
    pub(crate) blocks: Vec<Block<S>>,
}

fn normalization<S: Scalar>(
    cfg: NavConfig,
    unit: &[Jet<S>],
    blocks: &[Block<S>],
    weights: &mut Vec<f64>,
) -> Vec<Jet<S>> {
    let shifts: &[f64] = match cfg.lambda {
        11 => &[0.05, 0.4, 1.5, 4.0, 10.0, 22.0],
        19 => &[0.03, 0.15, 0.5, 1.2, 2.5, 4.5, 7.5, 12.0, 18.0, 26.0],
        _ => &[
            0.02, 0.1, 0.3, 0.7, 1.3, 2.2, 3.5, 5.2, 7.5, 10.5, 14.5, 19.5, 26.0, 34.0,
        ],
    };
    let vectors: Vec<_> = blocks
        .par_iter()
        .map(|b| {
            let xs = if b.is_point { &[0.][..] } else { shifts };
            xs.iter()
                .map(|&x| {
                    let offset = Jet::f(x);
                    let arg = b.delta_min + offset;
                    let chi = shifted_prefactor(&b.poles, offset, b.delta_min);
                    let mut v = vec![Jet::zero(); unit.len()];
                    for i in 0..b.size {
                        for (y, poly) in v.iter_mut().zip(&b.mat[i][i]) {
                            if !poly.0.is_empty() {
                                *y += chi * poly.eval(arg);
                            }
                        }
                    }
                    (arg.v, v)
                })
                .collect::<Vec<_>>()
        })
        .collect();
    // Fixed positive weights define the same Σ navigator as the reference
    // scan. The binary64 constants are chosen only once at the anchor.
    let sum = |w: &[f64]| {
        let mut v = vec![Jet::<S>::zero(); unit.len()];
        for (&weight, (_, y)) in w.iter().zip(vectors.iter().flatten()) {
            let a = Jet::f(weight);
            for (t, &x) in v.iter_mut().zip(y) {
                *t += a * x;
            }
        }
        v
    };
    if weights.is_empty() {
        let inf = |v: &[Jet<S>]| {
            v.iter()
                .map(|x| x.v.to_f64().unwrap().abs())
                .fold(0.0, f64::max)
        };
        let base = 4. * (3. - 2. * 2f64.sqrt());
        for (delta, v) in vectors.iter().flatten() {
            let d = delta.to_f64().unwrap();
            let norm = inf(v);
            weights.push(base.powf(d) / if norm > 0. { norm } else { 1. });
        }
        let scale = inf(unit) / inf(&sum(weights));
        for x in weights.iter_mut() {
            *x *= scale;
        }
    }
    sum(weights)
}

impl<S: FloatT + FromStr> Model<S> {
    pub fn new(cfg: NavConfig, nodes: usize) -> Self {
        let zero = Jet::<S>::zero();
        let g1 = table(
            cfg,
            zero,
            zero,
            false,
            &radial_seeds(cfg, zero, zero, false),
        );
        Self {
            cfg,
            g1,
            cache: (nodes > 0).then(|| cache::Chebyshev::new(cfg, nodes)),
            pivot: usize::MAX,
            weights: vec![],
            rules: Arc::new(Vec::new()),
        }
    }
    pub fn build(&mut self, point: [S; 2], interpolate: bool) -> Result<Problem<S>> {
        let start = Instant::now();
        let (s, e) = (Jet::variable(point[0], 0), Jet::variable(point[1], 1));
        let delta = e - s;
        let cfg = self.cfg;
        let hit = self
            .cache
            .as_ref()
            .filter(|_| interpolate)
            .and_then(|c| c.at(delta.v));
        let cached = hit.is_some();
        let [r2, r3] = hit.unwrap_or_else(|| cache::direct(cfg, delta));
        let (g2, g3) = rayon::join(
            || table(cfg, delta, -delta, true, &r2),
            || table(cfg, -delta, -delta, true, &r3),
        );
        let (mut unit, mut blocks) = build_ising_blocks(s, e, &self.g1, &g2, &g3, cfg);
        let mut sigma = normalization(cfg, &unit, &blocks, &mut self.weights);
        if self.pivot == usize::MAX {
            self.pivot = (0..cfg.n_comp)
                .max_by(|&i, &j| sigma[i].v.abs().partial_cmp(&sigma[j].v.abs()).unwrap())
                .unwrap();
        }
        let pivot = self.pivot;
        let scale = Jet::i(100);
        unit[pivot] *= scale;
        sigma[pivot] *= scale;
        for b in &mut blocks {
            for row in &mut b.mat {
                for polynomials in row {
                    polynomials[pivot] = polynomials[pivot].scale(scale);
                }
            }
        }
        let obj: Vec<_> = unit.iter().map(|u| u.v).collect();
        let objective = Normalization::new(&obj, sigma.iter().map(|x| x.v).collect(), Some(pivot))?;
        let rc = r_cross::<S>();
        if self.rules.is_empty() {
            self.rules = Arc::new(
                blocks
                    .par_iter()
                    .map(|b| {
                        let poles: Vec<_> = b.poles.iter().map(|p| p.v).collect();
                        let shift = b.delta_min.v;
                        let n = b
                            .mat
                            .iter()
                            .flatten()
                            .flatten()
                            .map(|p| p.0.len())
                            .max()
                            .unwrap()
                            .max(1);
                        let grid = SamplingGrid::new(
                            n,
                            rc.powf(shift),
                            if b.is_point { S::one() } else { rc },
                            poles.iter().map(|&p| p - shift).collect(),
                        )?;
                        Ok(Rule { shift, poles, grid })
                    })
                    .collect::<Result<Vec<_>>>()?,
            );
        }
        if self.rules.len() != blocks.len() {
            return Err("block topology changed".into());
        }
        let cols = blocks
            .par_iter()
            .zip(self.rules.par_iter())
            .map(|(b, r)| {
                if b.delta_min.v != r.shift
                    || !b.poles.iter().map(|p| p.v).eq(r.poles.iter().copied())
                {
                    return Err("pole topology changed outside the scan window".into());
                }
                // Shift only the primal coefficients. The envelope differentiates
                // unshifted polynomials evaluated at the physical dimensions.
                let mut tri = Vec::new();
                for j in 0..b.size {
                    for i in 0..=j {
                        let a: Vec<_> = b.mat[i][j]
                            .iter()
                            .map(|p| Poly(p.0.iter().map(|x| x.v).collect()).shift(r.shift))
                            .collect();
                        tri.push(a);
                    }
                }
                r.grid
                    .sample(b.size, &objective, |i, j, k| &tri[j * (j + 1) / 2 + i][k].0)
            })
            .collect::<Result<Vec<_>>>()?;
        let sdp = sampled_from_numeric(&objective, cols)?;
        Ok(Problem {
            sdp,
            objective,
            blocks,
            unit,
            sigma,
            cached,
            rules: self.rules.clone(),
            build_s: start.elapsed().as_secs_f64(),
        })
    }
}

impl<S: FloatT + FromStr> Problem<S> {
    /// At a fixed base solution a is the physical functional and x are
    /// the sample multipliers. dN = a·(dU + Σ_j x_j dV_j − N dΣ).
    /// Contract over components BEFORE Horner evaluation. No derivative of
    /// the optimizer or of the numerically selected polynomial basis enters.
    pub fn gradient(&self, x: &[S], z: &[S]) -> Result<[S; 2]> {
        let a = self.objective.functional(z)?;
        let nav = self.sdp.objective_constant
            + self
                .sdp
                .problem
                .q
                .iter()
                .zip(x)
                .fold(S::zero(), |q, (&c, &v)| q + c * v);
        let mut grad = [S::zero(); 2];
        for ((&alpha, u), sig) in a.iter().zip(&self.unit).zip(&self.sigma) {
            for k in 0..2 {
                grad[k] += alpha * (u.d[k] - nav * sig.d[k]);
            }
        }
        let mut cursor = 0;
        let jobs: Vec<_> = self
            .blocks
            .iter()
            .zip(self.rules.iter())
            .map(|(b, r)| {
                let n = b.size * (b.size + 1) / 2 * r.grid.nodes().len();
                let values = &x[cursor..cursor + n];
                cursor += n;
                (b, r, values)
            })
            .collect();
        debug_assert_eq!(cursor, x.len());
        let pieces: Vec<_> = jobs
            .par_iter()
            .map(|&(b, r, values)| {
                let mut g = [S::zero(); 2];
                let mut it = values.iter();
                let mut coeff = vec![[S::zero(); 2]; r.grid.nodes().len()];
                for j in 0..b.size {
                    for i in 0..=j {
                        coeff.fill([S::zero(); 2]);
                        for (&alpha, poly) in a.iter().zip(&b.mat[i][j]) {
                            for (out, c) in coeff.iter_mut().zip(&poly.0) {
                                out[0] += alpha * c.d[0];
                                out[1] += alpha * c.d[1];
                            }
                        }
                        for (v, scale) in r.grid.nodes() {
                            let w = *it.next().unwrap() * scale;
                            let arg = v + r.shift;
                            let mut dg = [S::zero(); 2];
                            for pair in coeff.iter().rev() {
                                for k in 0..2 {
                                    dg[k] = dg[k] * arg + pair[k];
                                }
                            }
                            for k in 0..2 {
                                g[k] += w * dg[k];
                            }
                        }
                    }
                }
                g
            })
            .collect();
        // Reproducible reduction in spin order, independent of worker count.
        for g in pieces {
            for k in 0..2 {
                grad[k] += g[k];
            }
        }
        Ok(grad)
    }

    /// Independent reference contraction on the normalized conic problem.
    /// Used only by the high-precision central-difference check.
    pub fn lagrangian(&self, x: &[S], z: &[S]) -> S {
        let p = &self.sdp.problem;
        let mut v = self.sdp.objective_constant;
        for (&b, &m) in p.b[..self.sdp.num_equalities].iter().zip(z) {
            v -= b * m;
        }
        for (k, &u) in x.iter().enumerate() {
            let mut w = p.q[k];
            for i in p.A.colptr[k]..p.A.colptr[k + 1] {
                w += p.A.nzval[i] * z[p.A.rowval[i]];
            }
            v += w * u;
        }
        v
    }
}
