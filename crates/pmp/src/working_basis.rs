//! Working-basis ("framing") functional transformation, feasibility start-measure
//! balancing, and canonical `ProblemRecord` compatibility metadata adapted from
//! SDPB `experimental-cpu` (`cpu-10-working-basis`, Dec 2026).
//!
//! Convention: `alpha_orig = T * alpha_work` where sparse column-major `T` satisfies
//! `T^T G T = I`, so `p' = T^T p`, `n' = T^T n`, `a' = T^T a` makes the initial
//! Schur Gram matrix `Q^(0) ≈ I + v v^T` well-conditioned without changing the
//! feasible set or optimum.
use crate::{
    require,
    sampling::{number, sample_orthonormal_basis_mgs},
    Normalization, Result, SampledColumns,
};
use sdpx_arithmetic::Scalar;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;
use std::str::FromStr;

/// Canonical fingerprint of one PMP block embedded in `.sdpxb` metadata for
/// safe cross-point warm starts, `ope_oracle`, and certification validation.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub struct BlockRecord {
    pub index: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    pub dim: usize,
    pub num_points: usize,
    pub domain: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sample_weight: Option<String>,
    pub sample_points_sha256: String,
    pub sample_scalings_sha256: String,
}

/// Canonical problem compatibility record embedded in `.sdpxb` metadata.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub struct ProblemRecord {
    pub schema: String,
    pub num_equalities: usize,
    pub normalization_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub working_basis_sha256: Option<String>,
    pub encoding_rule: String,
    pub blocks: Vec<BlockRecord>,
}

/// Optional working-basis framing metadata stored in `.sdpxb` metadata JSON
/// (fully backward-compatible with v1.0 readers).
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct FrameMeta {
    pub working_basis_file: String,
    pub working_basis_sha256: String,
    pub q_precision: usize,
    pub expected_digits_lost: f64,
    pub original_pivot: usize,
    pub working_pivot: usize,
    pub original_normalization: Vec<String>,
    pub working_normalization: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub initial_scale_log2: Vec<i64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub start_measure_factors: Vec<Vec<String>>,
}

/// Sparse column-oriented working basis `T` (`alpha_orig = T * alpha_work`).
#[derive(Clone, Debug)]
pub struct WorkingBasis<T> {
    pub dim: usize,
    /// `columns[j]` holds `(row_i, T_{i,j})` sorted by ascending `row_i`.
    pub columns: Vec<Vec<(usize, T)>>,
    pub q_precision: usize,
    pub expected_digits_lost: f64,
    pub original_norm: Vec<T>,
    pub working_norm: Vec<T>,
    pub original_pivot: usize,
    pub working_pivot: usize,
    pub basis_sha256: String,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct WorkingBasisFile {
    schema: String,
    dim: usize,
    q_precision: usize,
    expected_digits_lost: f64,
    original_pivot: usize,
    working_pivot: usize,
    original_normalization: Vec<String>,
    working_normalization: Vec<String>,
    /// Sparse columns: each column is `[(row_i, decimal_value)]`.
    columns: Vec<Vec<(usize, String)>>,
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let digest = hasher.finalize();
    let mut s = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

pub fn sha256_scalars<T: Scalar>(vals: &[T]) -> String {
    let mut hasher = Sha256::new();
    hasher.update((vals.len() as u64).to_le_bytes());
    if let Some(ws) = T::wire_size() {
        let mut buf = vec![0u8; ws];
        for &v in vals {
            if v.write_wire(&mut buf) {
                hasher.update(&buf);
            } else {
                hasher.update(v.decimal_string().as_bytes());
            }
        }
    } else {
        for &v in vals {
            hasher.update(v.decimal_string().as_bytes());
            hasher.update(b"\n");
        }
    }
    let digest = hasher.finalize();
    let mut s = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

impl<T: Scalar + FromStr> WorkingBasis<T> {
    pub fn write_sidecar(&self, path: &Path) -> Result<String> {
        let payload = WorkingBasisFile {
            schema: "sdpx.working_basis.v1".to_owned(),
            dim: self.dim,
            q_precision: self.q_precision,
            expected_digits_lost: self.expected_digits_lost,
            original_pivot: self.original_pivot,
            working_pivot: self.working_pivot,
            original_normalization: self.original_norm.iter().map(Scalar::decimal_string).collect(),
            working_normalization: self.working_norm.iter().map(Scalar::decimal_string).collect(),
            columns: self
                .columns
                .iter()
                .map(|col| {
                    col.iter()
                        .map(|&(i, v)| (i, v.decimal_string()))
                        .collect::<Vec<_>>()
                })
                .collect(),
        };
        let bytes = serde_json::to_vec(&payload)?;
        let hash = sha256_hex(&bytes);
        require(!path.exists(), "working basis sidecar already exists")?;
        let parent = path.parent().unwrap_or_else(|| Path::new("."));
        let file_name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("basis.json");
        static TMP_COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let seq = TMP_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let tmp_path = parent.join(format!(
            ".{file_name}.tmp.{}.{seq}",
            std::process::id()
        ));
        struct TmpCleanup<'a>(&'a Path);
        impl Drop for TmpCleanup<'_> {
            fn drop(&mut self) {
                let _ = fs::remove_file(self.0);
            }
        }
        let mut tmp_file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)?;
        let _tmp_guard = TmpCleanup(&tmp_path);
        use std::io::Write;
        tmp_file.write_all(&bytes)?;
        tmp_file.flush()?;
        tmp_file.sync_all()?;
        drop(tmp_file);
        // Atomic no-clobber publish: fails if `path` was created concurrently,
        // and never exposes partial writes at `path`.
        fs::hard_link(&tmp_path, path)?;
        Ok(hash)
    }

    pub fn read_sidecar(path: &Path, expected_sha256: Option<&str>) -> Result<Self> {
        let bytes = fs::read(path)?;
        let hash = sha256_hex(&bytes);
        if let Some(exp) = expected_sha256 {
            require(
                hash == exp,
                "working basis sidecar SHA-256 mismatch against .sdpxb metadata",
            )?;
        }
        let f: WorkingBasisFile = serde_json::from_slice(&bytes)?;
        require(
            f.schema == "sdpx.working_basis.v1",
            "unsupported working basis sidecar schema",
        )?;
        require(
            f.dim >= 2
                && f.q_precision >= 64
                && f.columns.len() == f.dim
                && f.original_normalization.len() == f.dim
                && f.working_normalization.len() == f.dim,
            "inconsistent working basis dimensions or precision",
        )?;
        require(
            f.original_pivot < f.dim && f.working_pivot < f.dim,
            "working basis pivot index out of range",
        )?;
        let parse_vec = |v: &[String]| -> Result<Vec<T>> {
            v.iter().map(|s| crate::decimal::<T>(s)).collect()
        };
        let original_norm = parse_vec(&f.original_normalization)?;
        let working_norm = parse_vec(&f.working_normalization)?;
        require(
            !original_norm[f.original_pivot].is_zero() && !working_norm[f.working_pivot].is_zero(),
            "working basis normalization pivot is zero",
        )?;
        let mut columns = Vec::with_capacity(f.dim);
        for (j, col) in f.columns.iter().enumerate() {
            require(!col.is_empty(), "working basis column is empty")?;
            let mut parsed = Vec::with_capacity(col.len());
            let mut prev_row: Option<usize> = None;
            let mut has_nonzero = false;
            for &(i, ref s) in col {
                require(i < f.dim, "working basis row index out of range")?;
                if let Some(pr) = prev_row {
                    require(i > pr, "working basis column row indices must be strictly increasing")?;
                }
                prev_row = Some(i);
                let val = crate::decimal::<T>(s)?;
                if !val.is_zero() {
                    has_nonzero = true;
                }
                parsed.push((i, val));
            }
            require(has_nonzero, &format!("working basis column {j} is identically zero"))?;
            columns.push(parsed);
        }
        // Reject singular or duplicate-column donor bases via full-rank check on T.
        // Fast path: upper-triangular T (generated by `build_working_basis`) only needs
        // nonzero diagonal entries; general bases run partial-pivoting elimination in T.
        let is_upper_tri = columns
            .iter()
            .enumerate()
            .all(|(j, col)| col.iter().all(|&(i, _)| i <= j));
        if is_upper_tri {
            for (j, col) in columns.iter().enumerate() {
                let diag = col
                    .iter()
                    .find(|&&(i, _)| i == j)
                    .map(|&(_, v)| v)
                    .unwrap_or_else(T::zero);
                require(
                    diag.is_finite() && !diag.is_zero(),
                    "working basis matrix is singular (zero diagonal in upper-triangular T)",
                )?;
            }
        } else {
            let d = f.dim;
            let mut mat = vec![T::zero(); d * d];
            for (j, col) in columns.iter().enumerate() {
                for &(i, v) in col {
                    mat[i * d + j] = v;
                }
            }
            let mut max_entry = T::zero();
            for &v in &mat {
                let a = v.abs();
                if a > max_entry {
                    max_entry = a;
                }
            }
            let rank_tol = max_entry.scale_pow2(-((T::precision_bits().saturating_sub(32)) as i64));
            for k in 0..d {
                let mut piv_row = k;
                let mut piv_abs = mat[k * d + k].abs();
                for r in (k + 1)..d {
                    let a = mat[r * d + k].abs();
                    if a > piv_abs {
                        piv_abs = a;
                        piv_row = r;
                    }
                }
                require(
                    piv_abs.is_finite() && piv_abs > rank_tol,
                    "working basis matrix is numerically singular",
                )?;
                if piv_row != k {
                    for c in k..d {
                        mat.swap(k * d + c, piv_row * d + c);
                    }
                }
                let piv = mat[k * d + k];
                for r in (k + 1)..d {
                    let factor = mat[r * d + k] / piv;
                    if !factor.is_zero() {
                        mat[r * d + k] = T::zero();
                        for c in (k + 1)..d {
                            let val = mat[r * d + c] - factor * mat[k * d + c];
                            mat[r * d + c] = val;
                        }
                    }
                }
            }
        }
        Ok(Self {
            dim: f.dim,
            columns,
            q_precision: f.q_precision,
            expected_digits_lost: f.expected_digits_lost,
            original_norm,
            working_norm,
            original_pivot: f.original_pivot,
            working_pivot: f.working_pivot,
            basis_sha256: hash,
        })
    }

    /// Transform a vector `v` by `T^T`: `out[j] = sum_{(i, T_ij) in col(j)} T_ij * v[i]`.
    pub fn apply_transpose(&self, v: &[T]) -> Result<Vec<T>> {
        require(v.len() == self.dim, "working basis vector length mismatch")?;
        let mut out = Vec::with_capacity(self.dim);
        let mut lhs = Vec::new();
        let mut rhs = Vec::new();
        for col in &self.columns {
            lhs.clear();
            rhs.clear();
            for &(i, t_ij) in col {
                lhs.push(t_ij);
                rhs.push(v[i]);
            }
            let val = T::dot_slices(&lhs, &rhs);
            require(val.is_finite(), "working basis transpose overflow")?;
            out.push(val);
        }
        Ok(out)
    }

    /// Map solver equality dual `z_work` (in SDPX conic sign convention: `alpha'_j = -z_work[idx(j)]`)
    /// back to the full physical functional `alpha_orig = T * alpha_work`, verifying
    /// `|n_orig · alpha_orig - 1| <= 2^{-(prec - 16)}`.
    pub fn to_original_functional(&self, z_work: &[T]) -> Result<Vec<T>> {
        require(
            z_work.len() + 1 == self.dim,
            "working-basis equality dual length mismatch",
        )?;
        let mut alpha_work = vec![T::zero(); self.dim];
        let mut lhs = Vec::with_capacity(self.dim);
        let mut rhs = Vec::with_capacity(self.dim);
        for j in 0..self.dim {
            if j == self.working_pivot {
                continue;
            }
            let zj = z_work[if j < self.working_pivot { j } else { j - 1 }];
            alpha_work[j] = -zj;
            lhs.push(self.working_norm[j]);
            rhs.push(alpha_work[j]);
        }
        let dot_rest = T::dot_slices(&lhs, &rhs);
        alpha_work[self.working_pivot] = (T::one() - dot_rest) / self.working_norm[self.working_pivot];
        require(
            alpha_work[self.working_pivot].is_finite(),
            "working-basis pivot recovery overflow",
        )?;

        // Transpose `columns` -> `rows` and compute `alpha_orig = T * alpha_work`.
        let mut rows: Vec<Vec<(usize, T)>> = vec![Vec::new(); self.dim];
        for (j, col) in self.columns.iter().enumerate() {
            for &(i, t_ij) in col {
                rows[i].push((j, t_ij));
            }
        }
        let mut alpha_orig = Vec::with_capacity(self.dim);
        for row in &rows {
            lhs.clear();
            rhs.clear();
            for &(j, t_ij) in row {
                lhs.push(t_ij);
                rhs.push(alpha_work[j]);
            }
            let v = T::dot_slices(&lhs, &rhs);
            require(v.is_finite(), "original-basis functional overflow")?;
            alpha_orig.push(v);
        }
        // Verify original-basis normalization with backward-error conditioning scale and
        // effective precision `min(q_precision, T::precision_bits())` (safe under both
        // large `||alpha||` and precision escalation).
        let norm_dot = T::dot_slices(&self.original_norm, &alpha_orig);
        let mut abs_dot = T::zero();
        for (&n_i, &a_i) in self.original_norm.iter().zip(&alpha_orig) {
            abs_dot += n_i.abs() * a_i.abs();
        }
        let eff_prec = self.q_precision.min(T::precision_bits());
        require(
            eff_prec >= 64,
            "working basis precision must be >= 64 bits for normalization check",
        )?;
        let tol_shift = -((eff_prec - 24) as i64);
        let norm_tol = (T::one() + abs_dot).scale_pow2(tol_shift);
        require(
            norm_dot.is_finite() && (norm_dot - T::one()).abs() <= norm_tol,
            "working-basis functional recovery failed original normalization check",
        )?;
        Ok(alpha_orig)
    }
}

/// Dense symmetric lower Cholesky `A = L L^T` (in-place lower triangle) for small
/// dense matrices (bilinear Gram `H` of size `K × K` or component Gram block `G`).
fn dense_cholesky_lower<T: Scalar>(n: usize, a: &mut [T]) -> Result<()> {
    for j in 0..n {
        for i in j..n {
            let mut sum = a[i * n + j];
            if j > 0 {
                let row_i = &a[i * n..i * n + j];
                let row_j = &a[j * n..j * n + j];
                sum -= T::dot_slices(row_i, row_j);
            }
            if i == j {
                require(
                    sum.is_finite() && sum > T::zero(),
                    "working basis Gram matrix is not positive definite; increase --working-basis-precision",
                )?;
                a[i * n + j] = sum.sqrt();
            } else {
                a[i * n + j] = sum / a[j * n + j];
            }
        }
        for i in 0..j {
            a[i * n + j] = T::zero();
        }
    }
    Ok(())
}

/// Forward solve `L * x = b` in place for lower-triangular row-major `L` (`n × n`).
fn solve_lower_vec<T: Scalar>(n: usize, l: &[T], b: &mut [T]) {
    for i in 0..n {
        let mut s = b[i];
        if i > 0 {
            s -= T::dot_slices(&l[i * n..i * n + i], &b[..i]);
        }
        b[i] = s / l[i * n + i];
    }
}

/// Invert lower-triangular row-major `L` (`n × n`), returning row-major `L^{-1}`.
fn invert_lower<T: Scalar>(n: usize, l: &[T]) -> Result<Vec<T>> {
    let mut inv = vec![T::zero(); n * n];
    for j in 0..n {
        let d_jj = l[j * n + j];
        require(d_jj > T::zero() && d_jj.is_finite(), "singular Cholesky factor")?;
        inv[j * n + j] = T::one() / d_jj;
        for i in (j + 1)..n {
            let mut s = T::zero();
            for k in j..i {
                s += l[i * n + k] * inv[k * n + j];
            }
            inv[i * n + j] = -s / l[i * n + i];
        }
    }
    Ok(inv)
}

/// Partition functional components into sparsity-preserving independent Gram
/// blocks following SDPB `component_classes.cxx`.
fn build_gram_blocks(entries: &[Vec<(usize, usize)>]) -> Result<Vec<Vec<usize>>> {
    let n_comp = entries.len();
    for (n, e) in entries.iter().enumerate() {
        require(
            !e.is_empty(),
            &format!("working basis: functional component {n} does not appear in any non-constant block"),
        )?;
    }
    // 1. Group identical entry sets.
    let mut by_set: BTreeMap<Vec<(usize, usize)>, Vec<usize>> = BTreeMap::new();
    for (n, e) in entries.iter().enumerate() {
        by_set.entry(e.clone()).or_default().push(n);
    }
    let mut classes: Vec<(BTreeSet<(usize, usize)>, Vec<usize>)> = by_set
        .into_iter()
        .map(|(k, v)| (k.into_iter().collect(), v))
        .collect();

    // 2. Merge strictly overlapping (incomparable) classes.
    loop {
        let mut merged = false;
        'outer: for i in 0..classes.len() {
            for j in (i + 1)..classes.len() {
                let disjoint = classes[i].0.is_disjoint(&classes[j].0);
                if disjoint {
                    continue;
                }
                let i_sub_j = classes[i].0.is_subset(&classes[j].0);
                let j_sub_i = classes[j].0.is_subset(&classes[i].0);
                if !i_sub_j && !j_sub_i {
                    let (set_j, mut comps_j) = classes.remove(j);
                    classes[i].0.extend(set_j);
                    classes[i].1.append(&mut comps_j);
                    classes[i].1.sort_unstable();
                    merged = true;
                    break 'outer;
                }
            }
        }
        if !merged {
            break;
        }
    }

    // 3. Sort classes by `(entries.len(), components[0])`.
    classes.sort_by(|a, b| a.0.len().cmp(&b.0.len()).then(a.1[0].cmp(&b.1[0])));

    // 4. Partition into maximal independent Gram blocks (descendants first, maximal last).
    let mut assigned = vec![false; classes.len()];
    let mut blocks = Vec::new();
    for i in (0..classes.len()).rev() {
        if assigned[i] {
            continue;
        }
        assigned[i] = true;
        let mut group = Vec::new();
        for j in 0..i {
            if !assigned[j] && classes[j].0.is_subset(&classes[i].0) {
                assigned[j] = true;
                group.extend_from_slice(&classes[j].1);
            }
        }
        group.extend_from_slice(&classes[i].1);
        blocks.push(group);
    }
    Ok(blocks)
}

/// Construct a sparsity-preserving working basis `T` such that `T^T G T = I`
/// on the initial-step Gram matrix `G` built from unnormalized sampled blocks
/// (where `block.c` holds component 0 and `block.b` holds `-`component `1..N`,
/// matching SDPB's `component_sample` sign convention).
///
/// Degree-0 blocks (`block.points < 2`) are skipped during Gram construction.
pub fn build_working_basis<T: Scalar + FromStr>(
    unnormalized_blocks: &[SampledColumns<T>],
    initial_scale_log2: &[i64],
    is_feasibility: bool,
    original_norm: &[T],
    q_precision: usize,
) -> Result<WorkingBasis<T>> {
    let n_comp = original_norm.len();
    require(n_comp >= 2, "working basis requires at least 2 functional components")?;

    // Per-block bilinear Gram Cholesky L_H and per-(block, pair) sparse component supports.
    struct BlockGramData<T> {
        k_count: usize,
        l_h: Vec<T>,
        pairs: Vec<(usize, usize, Vec<usize>, Vec<Vec<T>>)>, // (r, s, comps, cols[c][k])
    }

    let mut entries: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n_comp];
    let mut block_data: Vec<Option<BlockGramData<T>>> = Vec::with_capacity(unnormalized_blocks.len());

    for (b_idx, blk) in unnormalized_blocks.iter().enumerate() {
        let k_count = blk.points;
        if k_count < 2 {
            block_data.push(None);
            continue;
        }
        // Form K × K bilinear Gram H_{kl} = sum_parity ((V_p^T V_p)_{kl})^2.
        let mut h = vec![T::zero(); k_count * k_count];
        for parity in 0..2 {
            let v = &blk.bases[parity];
            if v.is_empty() {
                continue;
            }
            let n_p = v.len() / k_count;
            for k in 0..k_count {
                let vk = &v[k * n_p..(k + 1) * n_p];
                for l in 0..=k {
                    let vl = &v[l * n_p..(l + 1) * n_p];
                    let g = T::dot_slices(vk, vl);
                    let g2 = g * g;
                    h[k * k_count + l] += g2;
                    if l != k {
                        h[l * k_count + k] += g2;
                    }
                }
            }
        }
        dense_cholesky_lower(k_count, &mut h)?;

        let mut pairs = Vec::new();
        let mut pair_idx = 0usize;
        for s in 0..blk.dim {
            for r in 0..=s {
                let base = pair_idx * k_count;
                let mut col_map: BTreeMap<usize, Vec<T>> = BTreeMap::new();
                // Component 0: +c[base + k]
                let mut c0 = vec![T::zero(); k_count];
                let mut c0_nz = false;
                for k in 0..k_count {
                    let val = blk.c[base + k];
                    if !val.is_zero() {
                        c0[k] = val;
                        c0_nz = true;
                    }
                }
                if c0_nz {
                    col_map.insert(0, c0);
                }
                // Components 1..N: -B[base + k, n-1] (critical SDPB sign convention!)
                for k in 0..k_count {
                    for &(col_j, val) in &blk.b[base + k] {
                        let comp = col_j + 1;
                        let vec_c = col_map.entry(comp).or_insert_with(|| vec![T::zero(); k_count]);
                        vec_c[k] = -val;
                    }
                }
                let mut comps = Vec::with_capacity(col_map.len());
                let mut cols = Vec::with_capacity(col_map.len());
                for (comp, mut col) in col_map {
                    if col.iter().all(|x| x.is_zero()) {
                        continue;
                    }
                    solve_lower_vec(k_count, &h, &mut col);
                    entries[comp].push((b_idx, pair_idx));
                    comps.push(comp);
                    cols.push(col);
                }
                pairs.push((r, s, comps, cols));
                pair_idx += 1;
            }
        }
        block_data.push(Some(BlockGramData {
            k_count,
            l_h: h,
            pairs,
        }));
    }

    let gram_blocks = build_gram_blocks(&entries)?;
    let mut comp_to_block = vec![(0usize, 0usize); n_comp];
    for (g_idx, comps) in gram_blocks.iter().enumerate() {
        for (local, &comp) in comps.iter().enumerate() {
            comp_to_block[comp] = (g_idx, local);
        }
    }

    let mut grams: Vec<Vec<T>> = gram_blocks
        .iter()
        .map(|comps| vec![T::zero(); comps.len() * comps.len()])
        .collect();

    for (b_idx, bd_opt) in block_data.iter().enumerate() {
        let Some(bd) = bd_opt else { continue };
        let eb = if is_feasibility {
            0
        } else {
            initial_scale_log2.get(b_idx).copied().unwrap_or(0)
        };
        let _ = bd.k_count;
        let _ = &bd.l_h;
        for (r, s, comps, cols) in &bd.pairs {
            if comps.is_empty() {
                continue;
            }
            let w_pair = if r == s { T::one() } else { number::<T>(2) }.scale_pow2(2 * eb);
            let g_idx = comp_to_block[comps[0]].0;
            let m = gram_blocks[g_idx].len();
            let g_mat = &mut grams[g_idx];
            for a in 0..comps.len() {
                let la = comp_to_block[comps[a]].1;
                for b in 0..=a {
                    let lb = comp_to_block[comps[b]].1;
                    let dot = T::dot_slices(&cols[a], &cols[b]) * w_pair;
                    g_mat[la * m + lb] += dot;
                    if la != lb {
                        g_mat[lb * m + la] += dot;
                    }
                }
            }
        }
    }

    let mut columns: Vec<Vec<(usize, T)>> = vec![Vec::new(); n_comp];
    let mut diag_sqrt: Vec<T> = vec![T::zero(); n_comp];
    for (g_idx, comps) in gram_blocks.iter().enumerate() {
        let m = comps.len();
        for (local, &comp) in comps.iter().enumerate() {
            let d = grams[g_idx][local * m + local];
            require(
                d.is_finite() && d > T::zero(),
                "nonpositive Gram diagonal in working basis",
            )?;
            diag_sqrt[comp] = d.sqrt();
        }
        dense_cholesky_lower(m, &mut grams[g_idx])?;
        let l_inv = invert_lower(m, &grams[g_idx])?;
        // T^{(B)} = (L^{-1})^T (upper triangular): T_{comps[i], comps[j]} = L^{-1}_{j, i} for i <= j.
        for j in 0..m {
            let col_j = comps[j];
            let mut col = Vec::with_capacity(j + 1);
            for i in 0..=j {
                let val = l_inv[j * m + i];
                if !val.is_zero() {
                    col.push((comps[i], val));
                }
            }
            col.sort_unstable_by_key(|(row_i, _)| *row_i);
            columns[col_j] = col;
        }
    }

    // Expected digits lost: max_j log10(sum_i |T_{ij}| * sqrt(G_{ii})).
    let mut expected_digits_lost = 0.0_f64;
    for col in &columns {
        let mut s = T::zero();
        for &(i, t_ij) in col {
            s += t_ij.abs() * diag_sqrt[i];
        }
        if let Some((m, e)) = s.frexp_f64() {
            if m > 0.0 {
                let d = (m.log2() + e as f64) * std::f64::consts::LOG10_2;
                if d > expected_digits_lost {
                    expected_digits_lost = d;
                }
            }
        }
    }
    let min_q_bits = ((2.0 * expected_digits_lost + 5.0) / std::f64::consts::LOG10_2).ceil() as usize;
    let actual_q_bits = q_precision.min(T::precision_bits());
    if actual_q_bits < min_q_bits {
        return Err(format!(
            "working basis expected cancellation ({:.1} digits) requires >= {} bits of arithmetic precision (active {})",
            expected_digits_lost, min_q_bits, actual_q_bits
        )
        .into());
    }

    let original_pivot = (1..n_comp).fold(0, |k, i| {
        if original_norm[i].abs() > original_norm[k].abs() {
            i
        } else {
            k
        }
    });
    let mut tmp_basis = WorkingBasis {
        dim: n_comp,
        columns,
        q_precision,
        expected_digits_lost,
        original_norm: original_norm.to_vec(),
        working_norm: Vec::new(),
        original_pivot,
        working_pivot: 0,
        basis_sha256: String::new(),
    };
    let working_norm = tmp_basis.apply_transpose(original_norm)?;
    let working_pivot = (1..n_comp).fold(0, |k, i| {
        if working_norm[i].abs() > working_norm[k].abs() {
            i
        } else {
            k
        }
    });
    require(
        !working_norm[working_pivot].is_zero(),
        "working-basis normalization became identically zero",
    )?;
    tmp_basis.working_norm = working_norm;
    tmp_basis.working_pivot = working_pivot;
    Ok(tmp_basis)
}

/// Apply start-measure scaling `f_k = G_k^{-a}` (for feasibility problems on
/// `poleQuadrature` grids) to an unnormalized sampled block, returning the
/// per-point scale factors `f_k` and updating `block` and its MGS bilinear bases.
pub fn balance_encoding_scalings<T: Scalar>(
    block: &mut SampledColumns<T>,
    encoding_points: &[T],
    encoding_weights: &mut [T],
    norm: &[T],
    exponent: f64,
) -> Result<Vec<T>> {
    let k_count = block.points;
    if k_count < 2 || exponent <= 0.0 {
        return Ok(vec![T::one(); k_count]);
    }
    require(
        exponent <= 1.0 && exponent.is_finite(),
        "start_measure_exponent must lie in [0, 1]",
    )?;
    let n_comp = norm.len();
    let pivot = (1..n_comp).fold(0, |k, i| if norm[i].abs() > norm[k].abs() { i } else { k });
    let inv_nm = T::one() / norm[pivot];
    let num_pairs = block.dim * (block.dim + 1) / 2;

    let mut g_max = vec![T::zero(); k_count];
    let mut vals = vec![T::zero(); n_comp];
    for pair in 0..num_pairs {
        let base = pair * k_count;
        for k in 0..k_count {
            vals.fill(T::zero());
            vals[0] = block.c[base + k];
            for &(col_j, v) in &block.b[base + k] {
                vals[col_j + 1] = -v;
            }
            let vm_scaled = vals[pivot] * inv_nm;
            let mut m = vm_scaled.abs();
            for j in 0..n_comp {
                if j == pivot {
                    continue;
                }
                let diff = (vals[j] - norm[j] * vm_scaled).abs();
                if diff > m {
                    m = diff;
                }
            }
            if m > g_max[k] {
                g_max[k] = m;
            }
        }
    }

    let neg_exp = T::from_f64(-exponent).ok_or("invalid start_measure_exponent")?;
    let mut factors = Vec::with_capacity(k_count);
    for k in 0..k_count {
        let f_k = if g_max[k].is_zero() {
            T::one()
        } else if (exponent - 1.0).abs() < 1e-15 {
            T::one() / g_max[k]
        } else if (exponent - 0.5).abs() < 1e-15 {
            T::one() / g_max[k].sqrt()
        } else {
            g_max[k].powf(neg_exp)
        };
        require(f_k.is_finite() && f_k > T::zero(), "invalid start measure factor")?;
        factors.push(f_k);
        encoding_weights[k] *= f_k;
    }

    for pair in 0..num_pairs {
        let base = pair * k_count;
        for k in 0..k_count {
            let f_k = factors[k];
            block.c[base + k] *= f_k;
            for (_, v) in &mut block.b[base + k] {
                *v *= f_k;
            }
        }
    }

    let degree = k_count - 1;
    let sizes = [degree / 2 + 1, (degree + 1) / 2];
    let mu0 = encoding_weights.to_vec();
    let mu1: Vec<T> = encoding_points
        .iter()
        .zip(encoding_weights.iter())
        .map(|(&y, &w)| y * w)
        .collect();
    block.bases = sample_orthonormal_basis_mgs(encoding_points, &[mu0, mu1], sizes)?;
    Ok(factors)
}

/// Apply working basis `T^T` to an unnormalized sampled block with per-component,
/// per-point cancellation checking, then eliminate `working_norm` to produce a
/// standard normalized `SampledColumns<T>`.
pub fn apply_working_basis_to_block<T: Scalar>(
    unnormalized: &SampledColumns<T>,
    basis: &WorkingBasis<T>,
    working_norm: &Normalization<T>,
    extra_bits: usize,
) -> Result<(SampledColumns<T>, usize)> {
    let k_count = unnormalized.points;
    let num_pairs = unnormalized.dim * (unnormalized.dim + 1) / 2;
    let n_comp = basis.dim;
    let pivot = working_norm.pivot;
    let inv_pivot = T::one() / working_norm.norm[pivot];

    let mut new_c = vec![T::zero(); num_pairs * k_count];
    let mut new_b: Vec<Vec<(usize, T)>> = (0..num_pairs * k_count).map(|_| Vec::new()).collect();
    let mut max_bits_lost = 0usize;

    let mut raw_comp = vec![T::zero(); n_comp];
    let mut work_comp = vec![T::zero(); n_comp];
    let mut lhs = Vec::new();
    let mut rhs = Vec::new();

    for pair in 0..num_pairs {
        let base = pair * k_count;
        for k in 0..k_count {
            raw_comp.fill(T::zero());
            raw_comp[0] = unnormalized.c[base + k];
            for &(col_j, v) in &unnormalized.b[base + k] {
                raw_comp[col_j + 1] = -v;
            }
            for j in 0..n_comp {
                let col = &basis.columns[j];
                lhs.clear();
                rhs.clear();
                let mut m_abs = T::zero();
                for &(i, t_ij) in col {
                    let v = raw_comp[i];
                    if !v.is_zero() {
                        lhs.push(t_ij);
                        rhs.push(v);
                        m_abs += t_ij.abs() * v.abs();
                    }
                }
                let val = if lhs.is_empty() {
                    T::zero()
                } else {
                    T::dot_slices(&lhs, &rhs)
                };
                if !m_abs.is_zero() {
                    if val.is_zero() {
                        if extra_bits > 0 && lhs.len() > 1 {
                            return Err(
                                "working basis change cancelled nonzero terms to exact zero".into(),
                            );
                        }
                    } else if let (Some((ma, ea)), Some((mv, ev))) =
                        (m_abs.frexp_f64(), val.abs().frexp_f64())
                    {
                        let bits = ((ma.log2() + ea as f64) - (mv.log2() + ev as f64))
                            .max(0.0)
                            .ceil() as usize;
                        if bits > max_bits_lost {
                            max_bits_lost = bits;
                        }
                        if extra_bits > 0 {
                            let guard = 32usize.max(
                                4 + ((col.len() + 2) as f64).log2().ceil() as usize,
                            );
                            if bits + guard > extra_bits {
                                return Err(format!(
                                    "working basis cancellation ({bits} bits + {guard} guard) exceeds extra precision ({extra_bits} bits)"
                                )
                                .into());
                            }
                        }
                    }
                }
                work_comp[j] = val;
            }

            let cp = work_comp[pivot] * inv_pivot;
            require(cp.is_finite(), "working-basis constant overflow")?;
            new_c[base + k] = cp;
            let mut eq_row = 0usize;
            for j in 0..n_comp {
                if j == pivot {
                    continue;
                }
                let v = -(work_comp[j] - working_norm.norm[j] * cp);
                require(v.is_finite(), "working-basis coefficient overflow")?;
                if !v.is_zero() {
                    new_b[base + k].push((eq_row, v));
                }
                eq_row += 1;
            }
        }
    }

    Ok((
        SampledColumns {
            dim: unnormalized.dim,
            points: k_count,
            width: working_norm.rhs.len(),
            c: new_c,
            b: new_b,
            bases: unnormalized.bases.clone(),
        },
        max_bits_lost,
    ))
}
