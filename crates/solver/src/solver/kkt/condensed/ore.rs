//! Condensed elimination of operator relative entropy cones (`Scaling::OreElim`).
//!
//! Because `Hs = N·D·Nᵀ` with `D = μ⁻¹ diag(Ẑ ⊗_s Ẑ, S₀⁻¹)`, `Ẑ = L_Z L_Zᵀ`,
//! and `S₀ = L₀ L₀ᵀ`, the inverse Hessian factors as
//! `Hs⁻¹ = N⁻ᵀ · μ diag(W ⊗_s W, S₀) · N⁻¹` (`W = L_Z⁻ᵀ L_Z⁻¹`).
//! Letting `Ã = N⁻¹ A`, `F_c = svec(L_Z⁻¹ smat(Ã_{T,c}) L_Z⁻ᵀ)`, and
//! `U = L₀ᵀ Ã_{XY}`, stacking `Z = [F; U]` (`dim × d`) yields
//! `Aᵀ Hs⁻¹ A = μ Zᵀ Z` in BLAS-3 SYRK without forming `S₀⁻¹` or factoring the
//! two KKT leaves.

use super::*;

/// Eliminate matrix-free ORE on any rank layout. With a single process,
/// use the existing factor for full cones and for nontrivial MPFR limit
/// faces. The trailing order is n(n+1) or (n−m)(n+1), respectively.
pub(super) fn ore_order<T: FloatT>(c: &SupportedCone<T>) -> Option<usize> {
    let factored = |n| n >= 4 && crate::mpi::World::get().is_none();
    match c {
        SupportedCone::OpRelEntropyCone(c)
            if crate::solver::cones::matrix_free::<T>(c.n) || factored(c.n) =>
        {
            Some(c.n)
        }
        SupportedCone::OpRelEntropyLimitCone(c)
            if c.matrix_free() || (T::IS_MPFR && c.m < c.n && factored(c.n)) =>
        {
            Some(c.n)
        }
        _ => None,
    }
}

// A panel contains whole rows of Lᵀ, so each output is still a single
// correctly rounded dot. The upper triangle of L can hold other data.
// Pack only the lower triangle and skip the previous panels' zero columns.
fn apply_lt_panels<T: FloatT>(
    l: &[T],
    n: usize,
    buf: &mut [T],
    ld: usize,
    offset: usize,
    pool: &rayon::ThreadPool,
) {
    const PANEL: usize = 512;
    let cols = buf.len() / ld;
    let mut a = Vec::new();
    let mut product = Vec::new();
    for start in (0..n).step_by(PANEL) {
        let k = n - start;
        let rows = PANEL.min(k);
        a.resize(k * rows, T::zero());
        product.resize(rows * cols, T::zero());
        pool.install(|| {
            a.par_chunks_mut(k).enumerate().for_each(|(j, v)| {
                v[..j].fill(T::zero());
                let col = start + j;
                v[j..].copy_from_slice(&l[col * (n + 1)..(col + 1) * n]);
            })
        });
        T::xgemm_pool(
            b'T',
            b'N',
            rows as i32,
            cols as i32,
            k as i32,
            T::one(),
            &a,
            k as i32,
            &buf[offset + start..],
            ld as i32,
            T::zero(),
            &mut product,
            rows as i32,
            pool,
            16,
        );
        // Later rows read only the suffix below the current panel.
        pool.install(|| {
            buf.par_chunks_exact_mut(ld)
                .zip(product.par_chunks_exact(rows))
                .for_each(|(v, x)| {
                    v[offset + start..offset + start + rows].copy_from_slice(x);
                })
        });
    }
}

/// Apply `X[row_off..row_off+m2, :] = L₀ᵀ · X[row_off..row_off+m2, :]` in column chunks
/// for `L₀` (`m2 × m2` lower triangular) and `X` (`ldx × ncols`).
fn apply_lt<T: FloatT>(
    s0l: &[T],
    m2: usize,
    buf: &mut [T],
    ldx: usize,
    row_off: usize,
    ncols: usize,
    pool: Option<&rayon::ThreadPool>,
) {
    if std::any::TypeId::of::<T>() != std::any::TypeId::of::<f64>() {
        // At small orders exact dots cost less than packing a panel.
        if let Some(pool) = pool.filter(|p| {
            T::precision_bits() >= 512 && m2 >= 1024 && ncols >= 256 && p.current_num_threads() > 1
        }) {
            return apply_lt_panels(s0l, m2, &mut buf[..ldx * ncols], ldx, row_off, pool);
        }
        // Ascending rows overwrite only entries that later dots never read.
        // Each dot rounds once, independently of the column partition.
        let column = |x: &mut [T]| {
            let v = &mut x[row_off..row_off + m2];
            for i in 0..m2 {
                v[i] = T::dot_slices(&s0l[i * m2 + i..(i + 1) * m2], &v[i..]);
            }
        };
        match pool.filter(|p| p.current_num_threads() > 1 && ncols > 1) {
            Some(p) => p.install(|| buf.par_chunks_exact_mut(ldx).for_each(column)),
            None => buf.chunks_exact_mut(ldx).for_each(column),
        }
        return;
    }
    let tile = pool
        .map(|p| ncols.div_ceil(p.current_num_threads() * 2).clamp(8, 32))
        .unwrap_or(32);
    let apply_chunk = |chunk: &mut [T]| {
        let cb = chunk.len() / ldx;
        if cb == 0 {
            return;
        }
        // SAFETY: checked above that `TypeId::of::<T>() == TypeId::of::<f64>()`.
        unsafe {
            let s0l_f = std::slice::from_raw_parts(s0l.as_ptr() as *const f64, m2 * m2);
            let chunk_f =
                std::slice::from_raw_parts_mut(chunk.as_mut_ptr() as *mut f64, chunk.len());
            blas::dtrmm(
                b'L',
                b'L',
                b'T',
                b'N',
                m2 as i32,
                cb as i32,
                1.0,
                s0l_f,
                m2 as i32,
                &mut chunk_f[row_off..],
                ldx as i32,
            );
        }
    };
    match pool.filter(|p| p.current_num_threads() > 1 && ncols > tile) {
        Some(pool) => pool.install(|| buf.par_chunks_mut(tile * ldx).for_each(apply_chunk)),
        None => buf.chunks_mut(tile * ldx).for_each(apply_chunk),
    }
}

pub(super) enum OreScaling<T> {
    Full(OpRelEntropyCone<T>),
    Limit(OpRelEntropyLimitCone<T>),
}

impl<T: FloatT> OreScaling<T> {
    pub(super) fn update(&mut self, src: &SupportedCone<T>) {
        match (self, src) {
            (Self::Full(c), SupportedCone::OpRelEntropyCone(s)) => c.copy_scaling_from(s),
            (Self::Limit(c), SupportedCone::OpRelEntropyLimitCone(s)) => c.copy_scaling_from(s),
            _ => unreachable!(),
        }
    }
    pub(super) fn matrix_free(&self) -> bool {
        match self {
            Self::Full(c) => c.matrix_free(),
            Self::Limit(c) => c.matrix_free(),
        }
    }
    pub(super) fn hess_mul(&self, y: &mut [T], x: &[T]) {
        match self {
            Self::Full(c) => c.hess_mul(y, x),
            Self::Limit(c) => c.hess_mul(y, x),
        }
    }
    pub(super) fn hs_prod(&self, y: &mut [T], x: &[T]) {
        match self {
            Self::Full(c) => c.hs_prod(y, x),
            Self::Limit(c) => c.hs_prod(y, x),
        }
    }
    pub(super) fn hs_inv_prod(&self, y: &mut [T], x: &[T]) {
        match self {
            Self::Full(c) => c.hs_inv_prod(y, x),
            Self::Limit(c) => c.hs_inv_prod(y, x),
        }
    }
}

pub(super) struct OreElimBlock<T> {
    pub(super) cone: OreScaling<T>,
    n: usize,
    dim: usize,
    /// Sorted global primal columns touching this ORE cone's rows.
    pub(super) columns: Vec<usize>,
    /// Indices into `columns` whose `A` entries touch rows `m..dim` (the non-T coordinates).
    xy_cols: Vec<usize>,
    /// Per-column spans into `nz` and `a_pos` (`ptr.len() == columns.len() + 1`).
    ptr: Vec<usize>,
    /// Cone-local row indices (`0..dim`), strictly ascending within each column.
    nz: Vec<usize>,
    /// Positions into `A.nzval` corresponding to `nz`.
    a_pos: Vec<usize>,
    /// Sparse Schur mapping (empty when the Schur matrix is dense).
    pub(super) schur_start: Vec<usize>,
    pub(super) schur_positions: Vec<Vec<u32>>,
    /// Reusable workspaces (`Z = [F; U]` `dim × d`, packed active `B_xy` `ny × d_xy`, `gram`).
    z_mat: Vec<T>,
    b_xy: Vec<T>,
    gram: Vec<T>,
}

impl<T: FloatT> OreElimBlock<T> {
    pub(super) fn new(
        source: &SupportedCone<T>,
        columns: Vec<usize>,
        ptr: Vec<usize>,
        nz: Vec<usize>,
        a_pos: Vec<usize>,
    ) -> Self {
        debug_assert_eq!(ptr.len(), columns.len() + 1);
        let n = ore_order(source).unwrap();
        let m = triangular_number(n);
        let cone = match source {
            SupportedCone::OpRelEntropyCone(_) => OreScaling::Full(OpRelEntropyCone::new(n)),
            SupportedCone::OpRelEntropyLimitCone(c) => {
                OreScaling::Limit(OpRelEntropyLimitCone::new(n, c.m))
            }
            _ => unreachable!(),
        };
        let xy_cols: Vec<usize> = (0..columns.len())
            .filter(|&c| nz[ptr[c]..ptr[c + 1]].last().is_some_and(|&r| r >= m))
            .collect();
        Self {
            cone,
            n,
            dim: source.numel(),
            columns,
            xy_cols,
            ptr,
            nz,
            a_pos,
            schur_start: Vec::new(),
            schur_positions: Vec::new(),
            z_mat: Vec::new(),
            b_xy: Vec::new(),
            gram: Vec::new(),
        }
    }

    #[inline(always)]
    fn schur_pos(&self, b: usize, a: usize) -> usize {
        if self.schur_positions.is_empty() {
            triangular_number(self.columns[b]) + self.columns[a]
        } else {
            self.schur_start[b] + self.schur_positions[b][a] as usize
        }
    }

    /// Accumulate `A_kᵀ Hs⁻¹ A_k` into `schur` without forming `S₀` (matrix-free):
    /// one Hessian product `U = Hs⁻¹ V` per touching column in parallel, then
    /// `G = Vᵀ U` symmetrized by averaging both halves.
    fn add_schur_free(&mut self, values: &[T], schur: &mut [T], pool: Option<&rayon::ThreadPool>) {
        let d = self.columns.len();
        let dim = self.dim;
        if d == 0 || dim == 0 {
            return;
        }
        let (ptr, nz, a_pos, cone) = (&self.ptr, &self.nz, &self.a_pos, &self.cone);
        self.gram.resize(d * d, T::zero());
        let products = match cone {
            OreScaling::Full(full) if T::IS_MPFR => Some(full.column_products()),
            _ => None,
        };
        let scratch = || (vec![T::zero(); dim], vec![T::zero(); dim]);
        let column = |(v, u): &mut (Vec<T>, Vec<T>), (k, g): (usize, &mut [T])| {
            let span = ptr[k]..ptr[k + 1];
            for (&r, &p) in nz[span.clone()].iter().zip(&a_pos[span.clone()]) {
                v[r] = values[p];
            }
            if let Some(product) = &products {
                product(v, u, &nz[span]);
                v.fill(T::zero());
            } else if let OreScaling::Limit(c) = cone {
                c.column_product(v, u, &nz[span]);
                v.fill(T::zero());
            } else {
                cone.hess_mul(u, v);
                for &r in &nz[span] {
                    v[r] = T::zero();
                }
            }
            for (i, gi) in g.iter_mut().enumerate() {
                let ispan = ptr[i]..ptr[i + 1];
                *gi = nz[ispan.clone()]
                    .iter()
                    .zip(&a_pos[ispan])
                    .fold(T::zero(), |acc, (&r, &p)| acc + values[p] * u[r]);
            }
        };
        if let Some(pool) = pool.filter(|p| p.current_num_threads() > 1) {
            pool.install(|| {
                self.gram[..d * d]
                    .par_chunks_mut(d)
                    .enumerate()
                    .for_each_init(scratch, column)
            });
        } else {
            let mut work = scratch();
            self.gram[..d * d]
                .chunks_mut(d)
                .enumerate()
                .for_each(|item| column(&mut work, item));
        }
        let half: T = (0.5).as_T();
        for b in 0..d {
            for a in 0..=b {
                schur[self.schur_pos(b, a)] += half * (self.gram[a + b * d] + self.gram[b + a * d]);
            }
        }
    }

    /// Accumulate `μ · (N⁻¹ A_k)ᵀ diag(W ⊗_s W, S₀) (N⁻¹ A_k)` into `schur`
    /// (or matrix-free Hessian products when `self.cone.matrix_free()`).
    pub(super) fn add_schur(
        &mut self,
        values: &[T],
        schur: &mut [T],
        pool: Option<&rayon::ThreadPool>,
    ) {
        if self.cone.matrix_free() {
            return self.add_schur_free(values, schur, pool);
        }
        let d = self.columns.len();
        let n = self.n;
        let m = triangular_number(n);
        if d == 0 || m == 0 {
            return;
        }
        let dim = self.dim;
        let ny = dim - m;
        self.z_mat.resize(dim * d, T::zero());

        let cone = &self.cone;
        let (factor, lzi, mu) = match cone {
            OreScaling::Full(c) => c.condensed_factors(),
            OreScaling::Limit(c) => c.condensed_factors(),
        };
        let s0l = &factor.lower;
        let ptr = &self.ptr;
        let nz = &self.nz;
        let a_pos = &self.a_pos;

        // Stage 1: per-column eigen transform + T-block factor; store the trailing block in z_mat[m..dim].
        let transform_col = |(c, z_col): (usize, &mut [T])| {
            let span = ptr[c]..ptr[c + 1];
            crate::algebra::scratch::with_scratch(|v: &mut Vec<T>| {
                v.resize(dim, T::zero());
                v[..dim].fill(T::zero());
                for (&loc, &ap) in nz[span.clone()].iter().zip(&a_pos[span.clone()]) {
                    v[loc] = values[ap];
                }
                match cone {
                    OreScaling::Full(c) => c.rows().to_eigen_sparse(&mut v[..dim], &nz[span]),
                    OreScaling::Limit(c) => c.rows().to_eigen_sparse(&mut v[..dim], &nz[span]),
                }
                ore_factor_t_column(n, lzi, &v[..m], &mut z_col[..m]);
                factor.gather(&v[m..dim], &mut z_col[m..dim]);
            });
        };
        let small = d <= 16 && dim <= 64;
        match pool.filter(|p| !small && p.current_num_threads() > 1 && d >= 4) {
            Some(pool) => pool.install(|| {
                self.z_mat
                    .par_chunks_exact_mut(dim)
                    .enumerate()
                    .for_each(transform_col)
            }),
            None => self
                .z_mat
                .chunks_exact_mut(dim)
                .enumerate()
                .for_each(transform_col),
        }

        // A tiny factored panel fits in L1. Transform just the active
        // (X,Y) columns, then scatter the upper triangle directly. Ascending
        // i leaves every unread tail of the in-place L^T product intact.
        if small {
            for &c in &self.xy_cols {
                let v = &mut self.z_mat[c * dim + m..(c + 1) * dim];
                for i in 0..ny {
                    v[i] = T::dot_slices(&s0l[i * ny + i..(i + 1) * ny], &v[i..]);
                }
            }
            let col = |j: usize| &self.z_mat[j * dim..(j + 1) * dim];
            for b in 0..d {
                for a in 0..=b {
                    schur[self.schur_pos(b, a)] += mu * T::dot_slices(col(a), col(b));
                }
            }
            return;
        }

        // Stage 2: U = L₀ᵀ · B_xy on columns touching the trailing block.
        let d_xy = self.xy_cols.len();
        if d_xy == d {
            apply_lt(s0l, ny, &mut self.z_mat, dim, m, d, pool);
        } else if d_xy > 0 {
            self.b_xy.resize(ny * d_xy, T::zero());
            for (k, &c) in self.xy_cols.iter().enumerate() {
                self.b_xy[k * ny..(k + 1) * ny]
                    .copy_from_slice(&self.z_mat[c * dim + m..(c + 1) * dim]);
            }
            apply_lt(s0l, ny, &mut self.b_xy[..ny * d_xy], ny, 0, d_xy, pool);
        }

        // Stage 3: G = μ · Zᵀ Z (upper triangle) and scatter.
        self.gram.resize(d * d, T::zero());
        let k_main = if d_xy == d { dim } else { m };
        crate::algebra::syrk_upper_dispatch(
            b'T',
            d,
            k_main,
            mu,
            &self.z_mat,
            dim,
            &mut self.gram,
            pool,
            32,
        );
        for b in 0..d {
            let col = &self.gram[b * d..b * d + b + 1];
            for (a, &v) in col.iter().enumerate() {
                schur[self.schur_pos(b, a)] += v;
            }
        }
        if d_xy < d && d_xy > 0 {
            crate::algebra::syrk_upper_dispatch(
                b'T',
                d_xy,
                ny,
                mu,
                &self.b_xy[..ny * d_xy],
                ny,
                &mut self.gram[..d_xy * d_xy],
                pool,
                32,
            );
            for (kb, &cb) in self.xy_cols.iter().enumerate() {
                let col = &self.gram[kb * d_xy..kb * d_xy + kb + 1];
                for (ka, &v) in col.iter().enumerate() {
                    let ca = self.xy_cols[ka];
                    schur[self.schur_pos(cb, ca)] += v;
                }
            }
        }
    }
}

#[test]
fn triangular_panels_preserve_exact_dots_and_padding() {
    use num_traits::FromPrimitive;
    use sdpx_arithmetic::Bits256 as F;
    let (n, columns, off) = (553, 31, 3);
    let ld = n + off + 4;
    let sample = |i: usize| {
        F::from_f64(((i * 37 % 103) as f64 - 51.0) / 17.0)
            .unwrap()
            .scale_pow2((i % 61) as i64 - 30)
    };
    // Neither the strict upper triangle of L nor the padding is zero.
    let l: Vec<_> = (0..n * n).map(sample).collect();
    let mut x: Vec<_> = (0..ld * columns).map(|i| sample(i * 11)).collect();
    let mut expected = x.clone();
    apply_lt(&l, n, &mut expected, ld, off, columns, None);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(3)
        .build()
        .unwrap();
    apply_lt_panels(&l, n, &mut x, ld, off, &pool);
    assert_eq!(x, expected);
}
