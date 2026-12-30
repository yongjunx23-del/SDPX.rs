#![allow(non_snake_case)]
use super::*;
use crate::algebra::*;

// ---------------
// Residuals type for default problem format
// ---------------

/// Residuals for a standard-form conic program.
pub struct DefaultResiduals<T> {
    // the main KKT residuals
    pub(crate) rx: Vec<T>,
    pub(crate) rz: Vec<T>,
    pub(crate) rτ: T,

    // partial residuals for infeasibility checks
    pub(crate) rx_inf: Vec<T>,
    pub(crate) rz_inf: Vec<T>,

    // various inner products.
    // NB: these are invariant w.r.t equilibration
    pub(crate) products: ResidualProducts<T>,

    // the product Px by itself. Required for infeasibilty checks
    pub(crate) Px: Vec<T>,
    pub(crate) sparse_parallel: Option<sparse_parallel::SparseParallel>,
    pub(crate) sampled_workspace: Option<SampledWorkspace<T>>,
    pub(crate) sampled_pool: Option<std::sync::Arc<rayon::ThreadPool>>,
    /// Binary64 dense-column view of A for serial products; built on first
    /// use and dropped when A's values change.
    pub(crate) a_panel: Option<Option<DenseColumns<T>>>,
}

impl<T> DefaultResiduals<T>
where
    T: FloatT,
{
    /// Create a new `DefaultResiduals` object
    pub fn new(n: usize, m: usize) -> Self {
        let rx = vec![T::zero(); n];
        let rz = vec![T::zero(); m];
        let rτ = T::one();

        let rx_inf = vec![T::zero(); n];
        let rz_inf = vec![T::zero(); m];

        let Px = vec![T::zero(); n];

        Self {
            rx,
            rz,
            rτ,
            rx_inf,
            rz_inf,
            Px,
            sparse_parallel: None,
            products: ResidualProducts::zero(),
            sampled_workspace: None,
            sampled_pool: None,
            a_panel: None,
        }
    }
    pub(super) fn prepare_sparse(
        &mut self,
        data: &DefaultProblemData<T>,
        pool: Option<std::sync::Arc<rayon::ThreadPool>>,
    ) {
        let is_sampled = data.sampled.is_some();
        if self.sampled_workspace.is_none() {
            if let Some(operator) = &data.sampled {
                operator.prepare_constants(pool.as_deref());
                let mut work = SampledWorkspace::new_with_pool(operator, pool.as_deref());
                work.enable_basis_caches();
                self.sampled_workspace = Some(work);
            }
        }
        if !is_sampled {
            self.ensure_panel(data);
        }
        if !is_sampled
            && self.sparse_parallel.is_none()
            && !matches!(self.a_panel, Some(Some(_)))
            && (pool.as_ref().is_some_and(|p| p.current_num_threads() > 1)
                || crate::mpi::World::get().is_some()
                || T::IS_MPFR)
            && sparse_parallel::worthwhile(&data.A)
        {
            self.sparse_parallel = Some(match data.shared_sparse_graph_with_pool(pool.as_deref()) {
                Some(graph) => sparse_parallel::SparseParallel::from_graph(graph),
                None => sparse_parallel::SparseParallel::new(&data.A),
            });
        }
        if let Some(plan) = &mut self.sparse_parallel {
            plan.configure(&data.A, if is_sampled { None } else { pool });
        }
    }

    /// A binary64 dense-column panel serves every thread count, so results
    /// do not depend on it; replicated MPI products keep the row plan.
    fn ensure_panel(&mut self, data: &DefaultProblemData<T>) {
        if self.a_panel.is_none() && crate::mpi::World::get().is_none() {
            self.a_panel = Some(DenseColumns::new(&data.A));
        }
    }

    fn ordinary_products(&mut self, variables: &DefaultVariables<T>, data: &DefaultProblemData<T>) {
        self.ensure_panel(data);
        if let Some(Some(panel)) = &self.a_panel {
            panel.gemv(true, &mut self.rx_inf, &variables.z, -T::one(), T::zero());
            panel.gemv(false, &mut self.rz_inf, &variables.x, T::one(), T::one());
        } else if let Some(plan) = &self.sparse_parallel {
            plan.residual_products(
                &data.A,
                &variables.x,
                &variables.z,
                &mut self.rx_inf,
                &mut self.rz_inf,
            );
        } else {
            data.A
                .t()
                .gemv(&mut self.rx_inf, &variables.z, -T::one(), T::zero());
            data.A
                .gemv(&mut self.rz_inf, &variables.x, T::one(), T::one());
        }
    }
}

impl<T: FloatT> DefaultResiduals<T> {
    pub(crate) fn update_with_pool(
        &mut self,
        variables: &DefaultVariables<T>,
        data: &DefaultProblemData<T>,
        pool: Option<std::sync::Arc<rayon::ThreadPool>>,
    ) {
        self.sampled_pool = pool.clone();
        self.prepare_sparse(data, pool);
        self.update(variables, data);
        self.sampled_pool = None;
    }

    pub(crate) fn update(&mut self, variables: &DefaultVariables<T>, data: &DefaultProblemData<T>) {
        self.update_inner(variables, data, None);
    }

    /// Update residuals while handing queued sampled-block product jobs to
    /// `run` so the caller can overlap them with cone scaling.
    pub(crate) fn update_with_runner(
        &mut self,
        variables: &DefaultVariables<T>,
        data: &DefaultProblemData<T>,
        pool: Option<std::sync::Arc<rayon::ThreadPool>>,
        run: &mut dyn FnMut(Vec<crate::algebra::Job<'_>>),
    ) {
        self.sampled_pool = pool.clone();
        self.prepare_sparse(data, pool);
        self.update_inner(variables, data, Some(run));
        self.sampled_pool = None;
    }

    fn update_inner(
        &mut self,
        variables: &DefaultVariables<T>,
        data: &DefaultProblemData<T>,
        mut run: Option<&mut dyn FnMut(Vec<crate::algebra::Job<'_>>)>,
    ) {
        // various products used multiple times
        let qx = data.q.dot(&variables.x);
        //Px = P*x, P treated as symmetric (skip work when P is structurally zero)
        let xPx = if data.P.nnz() == 0 {
            T::zero()
        } else {
            let symP = data.P.sym_up();
            symP.symv(&mut self.Px, &variables.x, T::one(), T::zero());
            variables.x.dot(&self.Px)
        };

        //partial residual calc so we can check primal/dual
        //infeasibility conditions

        //Same as:
        //rx_inf .= -data.A'* variables.z
        //Same as:  residuals.rz_inf .=  data.A * variables.x + variables.s
        self.rz_inf.copy_from(&variables.s);
        let (bz, sz) = if let Some(operator) = &data.sampled {
            let timer = crate::receipt::start();
            let work = self
                .sampled_workspace
                .get_or_insert_with(|| SampledWorkspace::new(operator));
            let (rx_inf, rz_inf, pool) = (&mut self.rx_inf, &mut self.rz_inf, &self.sampled_pool);
            let (x, z, one) = (&variables.x, &variables.z, T::one());
            let queue = pool.as_ref().filter(|p| {
                p.current_num_threads() > 2 && operator.pooled_halves_apply(work, Some(p))
            });
            let dots = if let Some(pool) = queue {
                // Queued: the linear halves first, then one job per block
                // (adjoint and forward) and the two dots; each output keeps
                // its order.
                let pooled = Some(pool);
                let site = ("sampled.linear.adj", "sampled.linear.fwd");
                work.linear_product_in_pool(
                    operator,
                    true,
                    rx_inf,
                    z,
                    -one,
                    T::zero(),
                    pooled,
                    site.0,
                );
                work.linear_product_in_pool(operator, false, rz_inf, x, one, one, pooled, site.1);
                let (mut bz, mut sz) = (T::zero(), T::zero());
                let queued =
                    match operator.block_product_jobs(rz_inf, x, z, -one, one, work, pooled) {
                        Some(mut jobs) => {
                            let m = data.b.len();
                            // Unmeasured and short: start them first.
                            jobs.push((f64::INFINITY, m, Box::new(|| bz = data.b.dot(z))));
                            jobs.push((f64::INFINITY, m, Box::new(|| sz = variables.s.dot(z))));
                            match run.as_mut() {
                                Some(run) => run(jobs),
                                None => {
                                    let workers = pool.current_num_threads();
                                    pool.install(|| crate::algebra::run_queue(jobs, workers));
                                }
                            }
                            true
                        }
                        None => false,
                    };
                if queued {
                    operator.add_block_adjoints(rx_inf, work);
                } else {
                    operator.adjoint_blocks_with_pool(rx_inf, z, -one, work, pooled);
                    operator.forward_blocks_with_pool(rz_inf, x, one, work, pooled);
                    (bz, sz) = (data.b.dot(z), variables.s.dot(z));
                }
                (bz, sz)
            } else {
                let mut products = || {
                    operator.apply_transpose_with_pool(
                        rx_inf,
                        z,
                        -one,
                        T::zero(),
                        work,
                        pool.as_ref(),
                    );
                    operator.apply_with_pool(rz_inf, x, one, one, work, pool.as_ref());
                };
                // The two row-length dots are serial MPFR reductions independent
                // of the products: run each whole, in order, beside them.
                match pool.as_ref() {
                    Some(pool)
                        if crate::mpi::World::get().is_none() && pool.current_num_threads() > 2 =>
                    {
                        pool.install(|| {
                            rayon::join(products, || {
                                rayon::join(|| data.b.dot(z), || variables.s.dot(z))
                            })
                            .1
                        })
                    }
                    _ => {
                        products();
                        (data.b.dot(z), variables.s.dot(z))
                    }
                }
            };
            crate::receipt::finish("ipm_residual.products", timer);
            dots
        } else {
            self.ordinary_products(variables, data);
            (data.b.dot(&variables.z), variables.s.dot(&variables.z))
        };

        //complete the residuals
        //rx = rx_inf - Px - qτ
        if data.P.nnz() == 0 {
            self.rx
                .waxpby(T::one(), &self.rx_inf, -variables.τ, &data.q);
        } else {
            self.rx.waxpby(-T::one(), &self.Px, -variables.τ, &data.q);
            self.rx.axpby(T::one(), &self.rx_inf, T::one());
        }

        // rz = rz_inf - bτ
        self.rz
            .waxpby(T::one(), &self.rz_inf, -variables.τ, &data.b);

        // τ = qz + bz + κ + xPx/τ;
        self.rτ = qx + bz + variables.κ + xPx / variables.τ;

        //save local versions
        self.products = ResidualProducts {
            qx,
            bz,
            sz,
            xpx: xPx,
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solver::SupportedConeT::NonnegativeConeT;
    use std::sync::Arc;

    fn dense_operator<T: FloatT>(m: usize, n: usize) -> CscMatrix<T> {
        let mut colptr = Vec::with_capacity(n + 1);
        let mut rowval = Vec::with_capacity(m * n);
        let mut nzval = Vec::with_capacity(m * n);
        colptr.push(0);
        let denom = T::from_usize(17).unwrap();
        for col in 0..n {
            for row in 0..m {
                rowval.push(row);
                let value = T::from_usize((row + 3 * col) % 17 + 1).unwrap() / denom;
                nzval.push(value);
            }
            colptr.push(rowval.len());
        }
        CscMatrix::new(m, n, colptr, rowval, nzval)
    }

    fn local_sparse_products_match_serial<T: FloatT>() {
        // The f64 launch threshold is 32768 stored entries.  Keeping exactly
        // that many dense entries also leaves a useful MPFR exercise while
        // preserving a compact, deterministic fixture.
        let (m, n) = (128, 256);
        let a = dense_operator::<T>(m, n);
        let p = CscMatrix::zeros((n, n));
        let q = vec![T::zero(); n];
        let b = vec![T::zero(); m];
        let settings = DefaultSettings {
            verbose: false,
            max_threads: 2,
            presolve_enable: false,
            input_sparse_dropzeros: false,
            equilibrate_enable: false,
            ..DefaultSettings::<T>::default()
        };
        let data = DefaultProblemData::new(&p, &q, &a, &b, &[NonnegativeConeT(m)], &settings);
        let mut variables = DefaultVariables::new(n, m);
        let denom_x = T::from_usize(19).unwrap();
        let denom_z = T::from_usize(23).unwrap();
        for (i, value) in variables.x.iter_mut().enumerate() {
            *value = T::from_usize(i % 19 + 1).unwrap() / denom_x;
        }
        for (i, value) in variables.z.iter_mut().enumerate() {
            *value = T::from_usize(i % 23 + 1).unwrap() / denom_z;
        }
        for (i, value) in variables.s.iter_mut().enumerate() {
            *value = T::from_usize(i % 11 + 1).unwrap() / T::from_usize(11).unwrap();
        }

        let mut serial = DefaultResiduals::new(n, m);
        serial.prepare_sparse(&data, None);
        serial.update(&variables, &data);

        let pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(4)
                .build()
                .unwrap(),
        );
        let mut local = DefaultResiduals::new(n, m);
        local.prepare_sparse(&data, Some(Arc::clone(&pool)));
        if !T::IS_MPFR {
            // Binary64 dense columns use the panel at every thread count.
            assert!(matches!(local.a_panel, Some(Some(_))));
            assert!(local.sparse_parallel.is_none());
        } else {
            let plan = local.sparse_parallel.as_ref().unwrap();
            assert!(plan.has_lanes());
            assert_eq!(plan.test_pool_and_storage().0, 4);
        }
        local.update(&variables, &data);

        // Every row/column lane scans the original CSC positions in order;
        // equality therefore checks the product and the complete residual,
        // rather than only a norm.
        assert_eq!(serial.rx_inf, local.rx_inf);
        assert_eq!(serial.rz_inf, local.rz_inf);
        assert_eq!(serial.rx, local.rx);
        assert_eq!(serial.rz, local.rz);
        assert_eq!(serial.Px, local.Px);
        assert_eq!(serial.rτ, local.rτ);
        assert_eq!(serial.products.qx, local.products.qx);
        assert_eq!(serial.products.bz, local.products.bz);
        assert_eq!(serial.products.sz, local.products.sz);
        assert_eq!(serial.products.xpx, local.products.xpx);
    }

    #[test]
    fn owner_local_sparse_products_f64() {
        local_sparse_products_match_serial::<f64>();
    }

    #[test]
    fn owner_local_sparse_products_mpfr256() {
        local_sparse_products_match_serial::<sdpx_arithmetic::Bits256>();
    }

    #[test]
    fn sampled_unordered_rows_pooled_matches_serial_no_double_count() {
        // Two sampled blocks in reverse row order (`ordered_rows == false`) with
        // enough work (>= 8192) to enter `pooled_halves_apply`, forcing
        // `block_product_jobs` to return `None` while `pool.current_num_threads() > 2`.
        // Regression test: `add_block_adjoints` must NOT be called twice on `!queued`.
        use crate::solver::cones::SupportedConeT::PSDTriangleConeT;
        use std::sync::Arc;
        let (h, kmax, dim) = (8usize, 64usize, 1usize);
        let tri = h * (h + 1) / 2;
        let m = 2 * tri;
        let n = 2 * kmax;
        let basis: Vec<f64> = (0..h * kmax)
            .map(|i| (((i * 37 + 11) % 29) as f64 - 14.0) * 0.1)
            .collect();
        let weights: Vec<f64> = (0..kmax).map(|k| 1.0 + 0.05 * k as f64).collect();
        // Reverse block order (row_start = tri first, then 0) sets `ordered_rows = false`.
        let blocks = vec![
            SampledBlock {
                row_start: tri,
                column_start: 0,
                dim,
                basis_rows: h,
                basis_cols: kmax,
                basis: basis.clone(),
                weights: weights.clone(),
            },
            SampledBlock {
                row_start: 0,
                column_start: kmax,
                dim,
                basis_rows: h,
                basis_cols: kmax,
                basis,
                weights,
            },
        ];
        let linear = CscMatrix::<f64>::zeros((m, n));
        let op = SampledOperator::new(linear.clone(), blocks).unwrap();
        let mat_a = op.materialize();
        let p = CscMatrix::<f64>::zeros((n, n));
        let q: Vec<f64> = (0..n).map(|i| (i as f64 + 1.0) * 0.01).collect();
        let b: Vec<f64> = (0..m).map(|i| (i as f64 + 1.0) * 0.02).collect();
        let settings = DefaultSettings::<f64> {
            verbose: false,
            presolve_enable: false,
            equilibrate_enable: false,
            ..DefaultSettings::default()
        };
        let cones = vec![PSDTriangleConeT(h), PSDTriangleConeT(h)];
        let mut data = DefaultProblemData::new(&p, &q, &mat_a, &b, &cones, &settings);
        data.sampled = Some(Arc::new(op));

        let mut vars = DefaultVariables::new(n, m);
        for (i, v) in vars.x.iter_mut().enumerate() {
            *v = ((i % 13) as f64 - 6.0) * 0.25;
        }
        for (i, v) in vars.z.iter_mut().enumerate() {
            *v = ((i % 17) as f64 - 8.0) * 0.2;
        }
        for (i, v) in vars.s.iter_mut().enumerate() {
            *v = ((i % 11) as f64 + 1.0) * 0.1;
        }

        let mut serial = DefaultResiduals::new(n, m);
        serial.update_with_pool(&vars, &data, None);

        let pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(4)
                .build()
                .unwrap(),
        );
        let mut pooled = DefaultResiduals::new(n, m);
        pooled.update_with_pool(&vars, &data, Some(pool));

        for (a, b) in serial.rx_inf.iter().zip(&pooled.rx_inf) {
            assert!(
                (a - b).abs() <= 1e-12 * a.abs().max(1.0),
                "rx_inf mismatch: serial={a} pooled={b}"
            );
        }
        for (a, b) in serial.rz_inf.iter().zip(&pooled.rz_inf) {
            assert!(
                (a - b).abs() <= 1e-12 * a.abs().max(1.0),
                "rz_inf mismatch: serial={a} pooled={b}"
            );
        }
    }

    #[test]
    fn owner_local_sparse_products_mpfr512() {
        local_sparse_products_match_serial::<sdpx_arithmetic::Bits512>();
    }
}
