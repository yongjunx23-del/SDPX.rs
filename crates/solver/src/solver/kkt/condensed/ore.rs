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
    let panel = 512usize.min(n.div_ceil(2)).max(64);
    let cols = buf.len() / ld;
    let mut a = Vec::new();
    let mut product = Vec::new();
    for start in (0..n).step_by(panel) {
        let k = n - start;
        let rows = panel.min(k);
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
            T::precision_bits() >= 256 && m2 >= 128 && ncols >= 48 && p.current_num_threads() > 1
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
}

/// Blocks are assembled in sequence. Retain only the largest
/// transform, packed tail and Gram matrix, independent of block count.
#[derive(Default)]
pub(super) struct OreWorkspace<T> {
    z_mat: Vec<T>,
    b_xy: Vec<T>,
    gram: Vec<T>,
}

fn workspace<T: FloatT>(buf: &mut Vec<T>, n: usize) -> &mut [T] {
    if n > buf.len() {
        buf.reserve_exact(n - buf.len());
        buf.resize(n, T::zero());
    }
    &mut buf[..n]
}

/// Destination for ORE Schur accumulation: either direct scatter into the
/// global Schur complement (serial single-block path) or into a block-local
/// packed upper triangle (for parallel cross-block assembly).
enum SchurDst<'a, T> {
    Global(&'a mut [T]),
    Packed(&'a mut [T]),
}

impl<T: FloatT> SchurDst<'_, T> {
    #[inline(always)]
    fn add(&mut self, block: &OreElimBlock<T>, b: usize, a: usize, v: T) {
        match self {
            SchurDst::Global(s) => s[block.schur_pos(b, a)] += v,
            SchurDst::Packed(p) => p[triangular_number(b) + a] += v,
        }
    }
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

    /// Eigen-space BLAS-3 RNS-BLAS Schur assembly for matrix-free ORE/ORL cones.
    /// Stays entirely in eigen coordinates `Ã = N⁻¹ A`, eliminating `from_eigen`
    /// (~50% of per-column FLOPs), `W T W` squaring of κ(L_Z), and scalar
    /// `dot_fma` products:
    /// - Full ORE: `μ (FᵀF + Ã_XᵀÃ_X + Ã_Yᵀ D_λ⁻¹ Ã_Y + Σ_j X_jᵀ (K_j X_j))`
    /// - Limit ORL: `μ (FᵀF + Ã_AᵀÃ_A + Ã_Cᵀ D_λ⁻¹ Ã_C + 2 Σ_j X_jᵀ (K_j X_j))`
    fn add_schur_free_eigen(
        &self,
        values: &[T],
        dst: &mut SchurDst<'_, T>,
        pool: Option<&rayon::ThreadPool>,
        work: &mut OreWorkspace<T>,
    ) -> bool {
        let d = self.columns.len();
        let n = self.n;
        let tn = triangular_number(n);
        let dim = self.dim;
        let d_xy = self.xy_cols.len();
        if d == 0 || tn == 0 {
            return true;
        }
        // Guard peak simultaneously live eigen-space buffers across Stages A+B
        // (`retained work capacities + diag_mat + x_all + gram + xy_acc +
        // per-worker transform scratch`) and Stage C (`retained work capacities
        // + x_all + xy_acc + packed_acc + packed_slab + x_slab + y_slab +
        // per-job (xj, yj) scratch`, after `diag_mat` and `gram` are dropped).
        let (k_blocks, diag_rows) = match &self.cone {
            OreScaling::Full(_) => (n, 2 * tn),
            OreScaling::Limit(c) => (n - c.m, 2 * triangular_number(n - c.m)),
        };
        let kern_rows = k_blocks * n;
        let tri_xy = triangular_number(d_xy);
        let elem_bytes = std::mem::size_of::<T>();
        const EIGEN_PEAK_LIMIT_BYTES: usize = 4usize << 30;
        const Y_SLAB_BYTES_GUARD: usize = 256 << 20;
        let row_bytes_guard = (n.saturating_mul(d_xy).saturating_mul(elem_bytes)).max(1);
        let max_slab_blocks_guard = (Y_SLAB_BYTES_GUARD / row_bytes_guard).clamp(1, k_blocks.max(1));
        let slab_copies = if max_slab_blocks_guard < k_blocks { 2 } else { 1 };
        let slab_elems = max_slab_blocks_guard
            .saturating_mul(n)
            .saturating_mul(d_xy)
            .saturating_mul(slab_copies);
        let retained_work_elems = work
            .z_mat
            .capacity()
            .max(tn.saturating_mul(d))
            .saturating_add(work.b_xy.capacity())
            .saturating_add(work.gram.capacity());
        let workers = pool.map_or(1, |p| p.current_num_threads());
        let transform_scratch_elems = workers
            .min(d)
            .saturating_mul(dim.saturating_add(n.saturating_mul(n).saturating_mul(3)));
        let aux_elems = n
            .saturating_add(tn)
            .saturating_add(d.saturating_mul(2 * std::mem::size_of::<usize>()).div_ceil(elem_bytes));
        let stage_ab_elems = retained_work_elems
            .saturating_add(aux_elems)
            .saturating_add((diag_rows + kern_rows).saturating_mul(d_xy))
            .saturating_add(d.saturating_mul(d))
            .saturating_add(tri_xy)
            .saturating_add(transform_scratch_elems);
        let per_job_xy_elems = n.saturating_mul(d_xy).saturating_mul(2);
        let stage_c_base_elems = retained_work_elems
            .saturating_add(aux_elems)
            .saturating_add(kern_rows.saturating_mul(d_xy))
            .saturating_add(tri_xy.saturating_mul(3))
            .saturating_add(slab_elems);
        let max_limit_elems = EIGEN_PEAK_LIMIT_BYTES / elem_bytes;
        let stage_c_min_elems = stage_c_base_elems.saturating_add(per_job_xy_elems);
        if stage_ab_elems.max(stage_c_min_elems) > max_limit_elems {
            return false;
        }
        let max_par_j_jobs = if per_job_xy_elems == 0 {
            usize::MAX
        } else {
            (max_limit_elems.saturating_sub(stage_c_base_elems) / per_job_xy_elems).max(1)
        };

        let (ptr, nz, a_pos, cone) = (&self.ptr, &self.nz, &self.a_pos, &self.cone);
        let (lzi, mu, lam, kernels, kernel_scale): (&[T], T, &[T], &[T], T) = match cone {
            OreScaling::Full(c) => {
                let (lam, kernels, lzi, mu) = c.free_factors();
                (lzi, mu, lam, kernels, mu)
            }
            OreScaling::Limit(c) => {
                let (lk, lzi, mu) = c.free_factors();
                (lzi, mu, &lk.lam, &lk.kernels, mu + mu)
            }
        };
        let inv_sqrt_lam: Vec<T> = lam.iter().map(|&l| l.sqrt().recip()).collect();
        let k_len = lam.len();
        let mut diag_scale = vec![T::zero(); triangular_number(k_len)];
        for j in 0..k_len {
            let rj = inv_sqrt_lam[j];
            for i in 0..=j {
                diag_scale[i + triangular_number(j)] = inv_sqrt_lam[i] * rj;
            }
        }

        // Map column index -> compact xy column index (or usize::MAX for T-only).
        let mut xy_idx = vec![usize::MAX; d];
        for (k, &c) in self.xy_cols.iter().enumerate() {
            xy_idx[c] = k;
        }

        // Buffers: f_mat (tn × d) in work.z_mat, diag_mat (diag_rows × d_xy),
        // x_all (kern_rows × d_xy), y_all (kern_rows × d_xy).
        let f_mat = workspace(&mut work.z_mat, tn * d);
        let mut diag_mat = vec![T::zero(); diag_rows * d_xy];
        let mut x_all = vec![T::zero(); kern_rows * d_xy];

        let diag_ptr = diag_mat.as_mut_ptr() as usize;
        let x_ptr = x_all.as_mut_ptr() as usize;

        let sqrt2 = T::SQRT_2();
        let inv_sqrt2 = T::FRAC_1_SQRT_2();
        let transform_col = |(v, lzi_cache): &mut (Vec<T>, crate::algebra::ResidueCache),
                             (c, f_col): (usize, &mut [T])| {
            let span = ptr[c]..ptr[c + 1];
            v.resize(dim, T::zero());
            v[..dim].fill(T::zero());
            for (&loc, &ap) in nz[span.clone()].iter().zip(&a_pos[span.clone()]) {
                v[loc] = values[ap];
            }
            match cone {
                OreScaling::Full(fc) => fc.rows().to_eigen_sparse(&mut v[..dim], &nz[span]),
                OreScaling::Limit(lc) => lc.rows().to_eigen_sparse(&mut v[..dim], &nz[span]),
            }
            crate::solver::cones::ore_factor_t_column_cached(
                n,
                lzi,
                &v[..tn],
                f_col,
                Some(lzi_cache),
            );
            let kxy = xy_idx[c];
            if kxy == usize::MAX {
                return;
            }
            // SAFETY: each `c` with `kxy != MAX` owns distinct column `kxy` of `diag_mat` and `x_all`.
            let (d_col, x_col) = unsafe {
                (
                    std::slice::from_raw_parts_mut(
                        (diag_ptr as *mut T).add(kxy * diag_rows),
                        diag_rows,
                    ),
                    std::slice::from_raw_parts_mut(
                        (x_ptr as *mut T).add(kxy * kern_rows),
                        kern_rows,
                    ),
                )
            };
            match cone {
                OreScaling::Full(_) => {
                    let (h, kv) = v[tn..3 * tn].split_at(tn);
                    d_col[..tn].copy_from_slice(h);
                    for i in 0..tn {
                        d_col[tn + i] = kv[i] * diag_scale[i];
                    }
                    for j in 0..n {
                        let base = j * n;
                        for i in 0..n {
                            let e = i.min(j) + triangular_number(i.max(j));
                            let u = lam[i].mul_add(h[e], -kv[e]);
                            x_col[base + i] = if i == j { sqrt2 * u } else { u };
                        }
                    }
                }
                OreScaling::Limit(lc) => {
                    let m_face = lc.m;
                    let k_face = n - m_face;
                    let mk = m_face * k_face;
                    let tk = triangular_number(k_face);
                    let h = &v[tn..tn + mk];
                    let a_svec = &v[tn + mk..tn + mk + tk];
                    let c_svec = &v[tn + mk + tk..tn + mk + 2 * tk];
                    d_col[..tk].copy_from_slice(a_svec);
                    for i in 0..tk {
                        d_col[tk + i] = c_svec[i] * diag_scale[i];
                    }
                    // Unpack symmetric A, C (k_face × k_face) and compute ba = bh * A.
                    crate::algebra::scratch::with_scratch(
                        |(a_mat, c_mat, ba): &mut (Vec<T>, Vec<T>, Vec<T>)| {
                            let kk = k_face * k_face;
                            a_mat.resize(kk, T::zero());
                            c_mat.resize(kk, T::zero());
                            for j in 0..k_face {
                                for i in 0..j {
                                    let e = i + triangular_number(j);
                                    let av = a_svec[e] * inv_sqrt2;
                                    let cv = c_svec[e] * inv_sqrt2;
                                    a_mat[i + j * k_face] = av;
                                    a_mat[j + i * k_face] = av;
                                    c_mat[i + j * k_face] = cv;
                                    c_mat[j + i * k_face] = cv;
                                }
                                let e = j + triangular_number(j);
                                a_mat[j + j * k_face] = a_svec[e];
                                c_mat[j + j * k_face] = c_svec[e];
                            }
                            if m_face > 0 {
                                ba.resize(mk, T::zero());
                                T::xgemm(
                                    b'N',
                                    b'N',
                                    m_face as i32,
                                    k_face as i32,
                                    k_face as i32,
                                    T::one(),
                                    &lc.rows().bh,
                                    m_face as i32,
                                    &a_mat[..kk],
                                    k_face as i32,
                                    T::zero(),
                                    &mut ba[..mk],
                                    m_face as i32,
                                );
                            }
                            for j in 0..k_face {
                                let base = j * n;
                                for p in 0..m_face {
                                    x_col[base + p] = h[p + j * m_face] - ba[p + j * m_face];
                                }
                                for i in 0..k_face {
                                    x_col[base + m_face + i] = lam[i]
                                        .mul_add(a_mat[i + j * k_face], -c_mat[i + j * k_face]);
                                }
                            }
                        },
                    );
                }
            }
        };

        let shared_lzi_cache = match cone {
            OreScaling::Full(c) => c.lzi_cache(),
            OreScaling::Limit(c) => c.lzi_cache(),
        };
        let make_state = || (Vec::<T>::new(), shared_lzi_cache.clone());
        match pool.filter(|p| p.current_num_threads() > 1 && d >= 4) {
            Some(pool) => pool.install(|| {
                f_mat
                    .par_chunks_exact_mut(tn)
                    .enumerate()
                    .for_each_init(make_state, transform_col)
            }),
            None => {
                let mut st = make_state();
                for item in f_mat.chunks_exact_mut(tn).enumerate() {
                    transform_col(&mut st, item);
                }
            }
        }

        // Stage A: T-block Gram `μ · Fᵀ F` (use a local buffer so `work.gram`
        // keeps its bounded slab contract across mixed factored/free blocks).
        let mut gram = vec![T::zero(); d * d];
        crate::algebra::syrk_upper_dispatch(b'T', d, tn, mu, f_mat, tn, &mut gram, pool, 32);
        if d_xy == 0 {
            for b in 0..d {
                let col = &gram[b * d..b * d + b + 1];
                for (a, &v) in col.iter().enumerate() {
                    dst.add(self, b, a, v);
                }
            }
            return true;
        }
        // Accumulate ONLY the overlapping `(xy_cols × xy_cols)` upper triangle
        // (`tri(d_xy)` scalars, NOT `tri(d)`) across Stages A, B, and C before
        // adding once into `dst`. Non-overlapping entries receive only Stage A
        // and scatter immediately once, preserving exact `S + ((A + B) + C)`
        // grouping across direct and packed paths without quadratic extra RAM.
        let tri_xy = triangular_number(d_xy);
        let mut xy_slot = vec![usize::MAX; d];
        for (k, &c) in self.xy_cols.iter().enumerate() {
            xy_slot[c] = k;
        }
        let mut xy_acc = vec![T::zero(); tri_xy];
        for b in 0..d {
            let kb = xy_slot[b];
            let col = &gram[b * d..b * d + b + 1];
            if kb == usize::MAX {
                for (a, &v) in col.iter().enumerate() {
                    dst.add(self, b, a, v);
                }
            } else {
                let row0 = triangular_number(kb);
                for (a, &v) in col.iter().enumerate() {
                    let ka = xy_slot[a];
                    if ka == usize::MAX {
                        dst.add(self, b, a, v);
                    } else {
                        xy_acc[row0 + ka] = v;
                    }
                }
            }
        }

        // Stage B: Diagonal logdet Gram `μ · Dᵀ D` on `xy_cols`.
        crate::algebra::syrk_upper_dispatch(
            b'T',
            d_xy,
            diag_rows,
            mu,
            &diag_mat,
            diag_rows,
            &mut gram[..d_xy * d_xy],
            pool,
            32,
        );
        for kb in 0..d_xy {
            let row0 = triangular_number(kb);
            let col = &gram[kb * d_xy..kb * d_xy + kb + 1];
            for (ka, &v) in col.iter().enumerate() {
                xy_acc[row0 + ka] += v;
            }
        }

        // Stage C + D: Slabbed BLAS-3 kernel products `Y_j = K_j X_j` and
        // upper-triangle inner product `Σ_slab X_slabᵀ Y_slab` bounded to <= 256 MiB.
        drop(diag_mat);
        drop(gram);
        const Y_SLAB_BYTES: usize = 256 << 20;
        let row_bytes = (n * d_xy * std::mem::size_of::<T>()).max(1);
        let max_slab_blocks = (Y_SLAB_BYTES / row_bytes).clamp(1, k_blocks.max(1));
        let tri_xy = triangular_number(d_xy);
        let mut packed_acc = vec![T::zero(); tri_xy];
        let mut packed_slab = vec![T::zero(); tri_xy];
        let mut x_slab = Vec::new();
        let mut y_slab = Vec::new();
        for j0 in (0..k_blocks).step_by(max_slab_blocks) {
            let j1 = (j0 + max_slab_blocks).min(k_blocks);
            let sb = j1 - j0;
            let slab_rows = sb * n;
            y_slab.resize(slab_rows * d_xy, T::zero());
            let use_full_x = j0 == 0 && j1 == k_blocks;
            if !use_full_x {
                x_slab.resize(slab_rows * d_xy, T::zero());
                for c in 0..d_xy {
                    x_slab[c * slab_rows..(c + 1) * slab_rows].copy_from_slice(
                        &x_all[c * kern_rows + j0 * n..c * kern_rows + j1 * n],
                    );
                }
            }
            let x_ref: &[T] = if use_full_x {
                &x_all
            } else {
                &x_slab[..slab_rows * d_xy]
            };
            let y_ptr = y_slab.as_mut_ptr() as usize;
            let parallel_j = pool.is_some_and(|p| {
                let t = p.current_num_threads();
                t > 1 && sb > 1 && max_par_j_jobs >= t.min(sb)
            });
            let per_j_ways = if parallel_j {
                pool.map(|p| p.current_num_threads().div_ceil(sb).max(1))
                    .unwrap_or(1)
            } else {
                workers
            };
            let apply_j = |jl: usize| {
                let j = j0 + jl;
                let kj = &kernels[j * n * n..(j + 1) * n * n];
                let x_off = jl * n;
                crate::algebra::scratch::with_scratch(|(xj, yj): &mut (Vec<T>, Vec<T>)| {
                    xj.resize(n * d_xy, T::zero());
                    yj.resize(n * d_xy, T::zero());
                    for c in 0..d_xy {
                        xj[c * n..(c + 1) * n].copy_from_slice(
                            &x_ref[c * slab_rows + x_off..c * slab_rows + x_off + n],
                        );
                    }
                    crate::algebra::with_split_hint(per_j_ways, || {
                        T::xgemm(
                            b'N',
                            b'N',
                            n as i32,
                            d_xy as i32,
                            n as i32,
                            T::one(),
                            kj,
                            n as i32,
                            &xj[..n * d_xy],
                            n as i32,
                            T::zero(),
                            &mut yj[..n * d_xy],
                            n as i32,
                        );
                    });
                    // SAFETY: each `jl` owns strictly disjoint rows `[jl*n..(jl+1)*n)` in every column.
                    unsafe {
                        for c in 0..d_xy {
                            std::ptr::copy_nonoverlapping(
                                yj.as_ptr().add(c * n),
                                (y_ptr as *mut T).add(c * slab_rows + x_off),
                                n,
                            );
                        }
                    }
                });
            };
            if parallel_j {
                pool.unwrap()
                    .install(|| (0..sb).into_par_iter().for_each(apply_j));
            } else {
                (0..sb).for_each(apply_j);
            }

            let exact = T::xgemm_upper_exact(
                b'T',
                b'N',
                d_xy,
                d_xy,
                slab_rows,
                x_ref,
                slab_rows,
                &y_slab[..slab_rows * d_xy],
                slab_rows,
                &mut packed_slab,
                pool,
                None,
            );
            if exact {
                for (acc, &v) in packed_acc.iter_mut().zip(&packed_slab) {
                    *acc += v;
                }
            } else {
                let y_ref = &y_slab[..slab_rows * d_xy];
                let mut cols: Vec<(usize, &mut [T])> = Vec::with_capacity(d_xy);
                let mut rest = &mut packed_slab[..];
                for kb in 0..d_xy {
                    let (col, tail) = rest.split_at_mut(kb + 1);
                    cols.push((kb, col));
                    rest = tail;
                }
                let dot_col = |(kb, out): (usize, &mut [T])| {
                    let yb = &y_ref[kb * slab_rows..(kb + 1) * slab_rows];
                    for ka in 0..=kb {
                        let xa = &x_ref[ka * slab_rows..(ka + 1) * slab_rows];
                        out[ka] = T::dot_slices(xa, yb);
                    }
                };
                match pool.filter(|p| p.current_num_threads() > 1 && d_xy >= 4) {
                    Some(pool) => pool.install(|| cols.into_par_iter().for_each(dot_col)),
                    None => cols.into_iter().for_each(dot_col),
                }
                for (acc, &v) in packed_acc.iter_mut().zip(&packed_slab) {
                    *acc += v;
                }
            }
        }
        for (kb, &cb) in self.xy_cols.iter().enumerate() {
            let row0 = triangular_number(kb);
            for (ka, &ca) in self.xy_cols[..=kb].iter().enumerate() {
                let v = xy_acc[row0 + ka] + kernel_scale * packed_acc[row0 + ka];
                if !v.is_zero() {
                    dst.add(self, cb, ca, v);
                }
            }
        }
        true
    }

    /// Apply the Hessian once per touching column. In MPFR, order by
    /// decreasing support so each off-diagonal pair uses the sparser
    /// column for the final exact dot. Scatter only that triangle.
    /// Binary64 retains the average of both orientations.
    fn add_schur_free(
        &self,
        values: &[T],
        dst: &mut SchurDst<'_, T>,
        pool: Option<&rayon::ThreadPool>,
        buf: &mut Vec<T>,
    ) {
        let d = self.columns.len();
        let dim = self.dim;
        if d == 0 || dim == 0 {
            return;
        }
        let (ptr, nz, a_pos, cone) = (&self.ptr, &self.nz, &self.a_pos, &self.cone);
        // Bound the MPFR Gram scratch to a few columns per worker.
        let mut order: Vec<_> = (0..d).collect();
        if T::IS_MPFR {
            order.sort_unstable_by_key(|&i| std::cmp::Reverse(ptr[i + 1] - ptr[i]));
        }
        let nthreads = pool.map_or(1, |p| p.current_num_threads());
        let height = if T::IS_MPFR { (4 * nthreads).min(d) } else { d };
        let gram = workspace(buf, height * d);
        let products = match cone {
            OreScaling::Full(full) if T::IS_MPFR => Some(full.column_products()),
            _ => None,
        };
        let scratch = || (vec![T::zero(); dim], vec![T::zero(); dim]);
        let column = |(v, u): &mut (Vec<T>, Vec<T>), (b, g): (usize, &mut [T])| {
            let k = order[b];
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
            let first = if T::IS_MPFR { b } else { 0 };
            for (&i, gi) in order[first..].iter().zip(&mut g[first..]) {
                let span = ptr[i]..ptr[i + 1];
                let terms = nz[span.clone()]
                    .iter()
                    .zip(&a_pos[span])
                    .map(|(&r, &p)| (&values[p], &u[r]));
                *gi = if T::IS_MPFR {
                    T::dot_fma(terms)
                } else {
                    terms.fold(T::zero(), |a, (&x, &y)| a + x * y)
                };
            }
        };
        let half: T = (0.5).as_T();
        for base in (0..d).step_by(height) {
            let count = (d - base).min(height);
            let buf = &mut gram[..count * d];
            if let Some(pool) = pool.filter(|p| p.current_num_threads() > 1) {
                pool.install(|| {
                    buf.par_chunks_mut(d)
                        .enumerate()
                        .for_each_init(scratch, |work, (i, g)| column(work, (base + i, g)))
                });
            } else {
                let mut work = scratch();
                for (i, g) in buf.chunks_mut(d).enumerate() {
                    column(&mut work, (base + i, g));
                }
            }
            for (j, col) in buf.chunks_exact(d).enumerate() {
                let b = base + j;
                if T::IS_MPFR {
                    let x = order[b];
                    for (&y, &value) in order[b..].iter().zip(&col[b..]) {
                        dst.add(self, x.max(y), x.min(y), value);
                    }
                } else {
                    for a in 0..=b {
                        dst.add(self, b, a, half * (col[a] + buf[b + a * d]));
                    }
                }
            }
        }
    }

    /// Accumulate `μ · (N⁻¹ A_k)ᵀ diag(W ⊗_s W, S₀) (N⁻¹ A_k)` into `schur`
    /// (or matrix-free Hessian products when `self.cone.matrix_free()`).
    pub(super) fn add_schur(
        &self,
        values: &[T],
        schur: &mut [T],
        pool: Option<&rayon::ThreadPool>,
        work: &mut OreWorkspace<T>,
    ) {
        self.add_schur_into(values, &mut SchurDst::Global(schur), pool, work);
    }

    /// Compute this block's upper-triangular Schur contribution into a local
    /// packed buffer of length `t(self.columns.len())` for parallel cross-block
    /// ORE assembly, then scatter into `schur` via [`Self::scatter_packed`].
    pub(super) fn compute_schur_packed(
        &self,
        values: &[T],
        pool: Option<&rayon::ThreadPool>,
        work: &mut OreWorkspace<T>,
    ) -> Vec<T> {
        let mut packed = vec![T::zero(); triangular_number(self.columns.len())];
        self.add_schur_into(values, &mut SchurDst::Packed(&mut packed), pool, work);
        packed
    }

    pub(super) fn scatter_packed(&self, packed: &[T], schur: &mut [T]) {
        let (mut cur_b, mut cur_a) = (0usize, 0usize);
        self.scatter_packed_flat(&mut cur_b, &mut cur_a, packed, schur);
    }

    /// Scatter a flat slice `slab` starting at packed upper-triangle element
    /// `(cur_b, cur_a)` into `schur`, advancing `(cur_b, cur_a)` in place.
    pub(super) fn scatter_packed_flat(
        &self,
        cur_b: &mut usize,
        cur_a: &mut usize,
        slab: &[T],
        schur: &mut [T],
    ) {
        for &v in slab {
            if !v.is_zero() {
                schur[self.schur_pos(*cur_b, *cur_a)] += v;
            }
            *cur_a += 1;
            if *cur_a > *cur_b {
                *cur_b += 1;
                *cur_a = 0;
            }
        }
    }

    pub(super) fn active_cols(&self) -> usize {
        self.columns.len()
    }

    pub(super) fn order(&self) -> usize {
        self.n
    }

    pub(super) fn work_estimate(&self) -> u128 {
        let d = self.columns.len() as u128;
        let n = self.n as u128;
        d.saturating_mul(d).saturating_mul(n.saturating_mul(n)).max(1)
    }

    fn add_schur_into(
        &self,
        values: &[T],
        dst: &mut SchurDst<'_, T>,
        pool: Option<&rayon::ThreadPool>,
        work: &mut OreWorkspace<T>,
    ) {
        if self.cone.matrix_free() {
            // Compare BLAS-3 eigen-space Gram (eliminating `from_eigen` and
            // running `FᵀF`, `DᵀD`, `K_j X_j`, `XᵀY` through RNS-BLAS) against
            // per-column `add_schur_free` (3 congruences in `from_eigen` +
            // scalar `K_j` + sparse `dot_fma`).
            let d = self.columns.len();
            let d_xy = self.xy_cols.len();
            let n = self.n;
            if T::IS_MPFR && n >= 12 && d >= 16 && self.dim > 0 {
                let tn = triangular_number(n) as u128;
                let (k_blocks, diag_rows) = match &self.cone {
                    OreScaling::Full(_) => (n as u128, 2 * tn),
                    OreScaling::Limit(c) => {
                        let k = (n - c.m) as u128;
                        (k, 2 * triangular_number(n - c.m) as u128)
                    }
                };
                let kern_rows = k_blocks * n as u128;
                let rns_speedup: u128 = if T::precision_bits() >= 256 { 12 } else { 6 };
                let eigen_cost = (d as u128 * d as u128 * tn) / 2
                    + (d_xy as u128 * d_xy as u128 * (diag_rows + kern_rows)) / 2
                    + d_xy as u128 * kern_rows * n as u128;
                let free_cost = 6 * d as u128 * (n as u128).pow(3)
                    + rns_speedup
                        * (d_xy as u128 * kern_rows * n as u128
                            + (d as u128 * self.nz.len() as u128) / 2);
                if eigen_cost < free_cost && self.add_schur_free_eigen(values, dst, pool, work) {
                    return;
                }
            }
            return self.add_schur_free(values, dst, pool, &mut work.gram);
        }
        let d = self.columns.len();
        let n = self.n;
        let m = triangular_number(n);
        if d == 0 || m == 0 {
            return;
        }
        let dim = self.dim;
        let ny = dim - m;
        let z_mat = workspace(&mut work.z_mat, dim * d);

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
        let transform_col = |(v, lzi_cache): &mut (Vec<T>, crate::algebra::ResidueCache),
                             (c, z_col): (usize, &mut [T])| {
            let span = ptr[c]..ptr[c + 1];
            v.resize(dim, T::zero());
            v[..dim].fill(T::zero());
            for (&loc, &ap) in nz[span.clone()].iter().zip(&a_pos[span.clone()]) {
                v[loc] = values[ap];
            }
            match cone {
                OreScaling::Full(c) => c.rows().to_eigen_sparse(&mut v[..dim], &nz[span]),
                OreScaling::Limit(c) => c.rows().to_eigen_sparse(&mut v[..dim], &nz[span]),
            }
            crate::solver::cones::ore_factor_t_column_cached(
                n,
                lzi,
                &v[..m],
                &mut z_col[..m],
                Some(lzi_cache),
            );
            factor.gather(&v[m..dim], &mut z_col[m..dim]);
        };
        let shared_lzi_cache = match cone {
            OreScaling::Full(c) => c.lzi_cache(),
            OreScaling::Limit(c) => c.lzi_cache(),
        };
        let make_state = || (Vec::<T>::new(), shared_lzi_cache.clone());
        let small = d <= 16 && dim <= 64;
        match pool.filter(|p| !small && p.current_num_threads() > 1 && d >= 4) {
            Some(pool) => pool.install(|| {
                z_mat
                    .par_chunks_exact_mut(dim)
                    .enumerate()
                    .for_each_init(make_state, transform_col)
            }),
            None => {
                let mut st = make_state();
                for item in z_mat.chunks_exact_mut(dim).enumerate() {
                    transform_col(&mut st, item);
                }
            }
        }

        // A tiny factored panel fits in L1. Transform just the active
        // (X,Y) columns, then scatter the upper triangle directly. Ascending
        // i leaves every unread tail of the in-place L^T product intact.
        if small {
            for &c in &self.xy_cols {
                let v = &mut z_mat[c * dim + m..(c + 1) * dim];
                for i in 0..ny {
                    v[i] = T::dot_slices(&s0l[i * ny + i..(i + 1) * ny], &v[i..]);
                }
            }
            let col = |j: usize| &z_mat[j * dim..(j + 1) * dim];
            for b in 0..d {
                for a in 0..=b {
                    dst.add(self, b, a, mu * T::dot_slices(col(a), col(b)));
                }
            }
            return;
        }

        // Stage 2: U = L₀ᵀ · B_xy on columns touching the trailing block.
        let d_xy = self.xy_cols.len();
        if d_xy == d {
            apply_lt(s0l, ny, z_mat, dim, m, d, pool);
        } else if d_xy > 0 {
            let b_xy = workspace(&mut work.b_xy, ny * d_xy);
            for (k, &c) in self.xy_cols.iter().enumerate() {
                b_xy[k * ny..(k + 1) * ny].copy_from_slice(&z_mat[c * dim + m..(c + 1) * dim]);
            }
            apply_lt(s0l, ny, b_xy, ny, 0, d_xy, pool);
        }

        // Stage 3: G = μ · Zᵀ Z (upper triangle) and scatter.
        let gram = workspace(&mut work.gram, d * d);
        let k_main = if d_xy == d { dim } else { m };
        crate::algebra::syrk_upper_dispatch(b'T', d, k_main, mu, z_mat, dim, gram, pool, 32);
        if d_xy < d && d_xy > 0 {
            // Combine overlapping `(xy_cols × xy_cols)` T and XY terms locally
            // before scattering once into `dst`, so direct and packed execution
            // evaluate the exact same `S + (A + B)` grouping.
            let mut xy_slot = vec![usize::MAX; d];
            for (k, &c) in self.xy_cols.iter().enumerate() {
                xy_slot[c] = k;
            }
            let mut xy_acc = vec![T::zero(); triangular_number(d_xy)];
            for b in 0..d {
                let kb = xy_slot[b];
                let col = &gram[b * d..b * d + b + 1];
                if kb == usize::MAX {
                    for (a, &v) in col.iter().enumerate() {
                        dst.add(self, b, a, v);
                    }
                } else {
                    let row0 = triangular_number(kb);
                    for (a, &v) in col.iter().enumerate() {
                        let ka = xy_slot[a];
                        if ka == usize::MAX {
                            dst.add(self, b, a, v);
                        } else {
                            xy_acc[row0 + ka] = v;
                        }
                    }
                }
            }
            crate::algebra::syrk_upper_dispatch(
                b'T',
                d_xy,
                ny,
                mu,
                &work.b_xy[..ny * d_xy],
                ny,
                &mut gram[..d_xy * d_xy],
                pool,
                32,
            );
            for (kb, &cb) in self.xy_cols.iter().enumerate() {
                let row0 = triangular_number(kb);
                let col = &gram[kb * d_xy..kb * d_xy + kb + 1];
                for (ka, &v) in col.iter().enumerate() {
                    let ca = self.xy_cols[ka];
                    dst.add(self, cb, ca, xy_acc[row0 + ka] + v);
                }
            }
        } else {
            for b in 0..d {
                let col = &gram[b * d..b * d + b + 1];
                for (a, &v) in col.iter().enumerate() {
                    dst.add(self, b, a, v);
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

#[test]
fn sparse_limit_gram_matches_full_hessian_columns() {
    use num_traits::{One, Zero};
    use sdpx_arithmetic::{Bits512 as F, Scalar};
    let mut cone = SupportedCone::OpRelEntropyLimitCone(OpRelEntropyLimitCone::<F>::new(28, 2));
    let dim = cone.numel();
    let mut s = vec![F::zero(); dim];
    let mut z = s.clone();
    cone.unit_initialization(&mut z, &mut s);
    assert!(cone.update_scaling(&s, &z, (0.37).as_T()));

    // A mix of T-only columns, full columns, and singleton trailing entries
    // with ties in the column lengths and gaps in the global column map.
    let mut ptr = vec![0];
    let (mut nz, mut val, mut columns) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..21 {
        let mut col = vec![F::zero(); dim];
        let (lo, hi, delta) = match i % 4 {
            0 => (i, 101, 7),
            1 => (dim - i, dim, dim),
            _ => (i, dim, 5 + i),
        };
        for j in (lo..hi).step_by(delta) {
            let a: F = (((i * 7 + j * 3) % 13) as f64 - 5.25).as_T();
            col[j] = a;
            nz.push(j);
            val.push(a);
        }
        ptr.push(nz.len());
        columns.push(col);
    }
    let d = columns.len();
    let mut block = OreElimBlock::new(
        &cone,
        (0..d).map(|i| 2 * i).collect(),
        ptr,
        nz,
        (0..val.len()).collect(),
    );
    block.cone.update(&cone);
    assert!(block.cone.matrix_free());
    let mut expected = vec![F::one(); triangular_number(2 * d)];
    let mut y = vec![F::zero(); dim];
    for (j, col) in columns.iter().enumerate() {
        block.cone.hess_mul(&mut y, col);
        for (i, v) in columns[..=j].iter().enumerate() {
            expected[triangular_number(2 * j) + 2 * i] += F::dot_slices(v, &y);
        }
    }

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(3)
        .build()
        .unwrap();
    let mut workspace = OreWorkspace::default();
    let mut serial = vec![F::one(); expected.len()];
    let mut threaded = serial.clone();
    block.add_schur(&val, &mut serial, None, &mut workspace);
    block.add_schur(&val, &mut threaded, Some(&pool), &mut workspace);
    assert_eq!(serial, threaded);
    assert!(workspace.gram.len() <= 4 * pool.current_num_threads() * d);
    // An unrelated earlier block may leave arbitrary values in this buffer.
    workspace.gram.fill(F::one());
    let mut reused = vec![F::one(); expected.len()];
    block.add_schur(&val, &mut reused, None, &mut workspace);
    assert_eq!(serial, reused);
    let tol: F = (1e-130).as_T();
    for (&got, &want) in serial.iter().zip(&expected) {
        assert!((got - want).abs() <= tol * (F::one() + want.abs()));
    }
}
