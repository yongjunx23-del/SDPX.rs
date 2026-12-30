//! SDPB-style dual feasibility "jump" for `find_dual_feasible`.
//!
//! Uses the shared [`sdpx_arithmetic::sampled_cert::correct_and_verify_block_group`]
//! correction and Weyl spectral certification, then re-evaluates every
//! stationarity equation `q + A^T z_corr = 0` against the full original
//! [`SampledOperator`] (including uncovered and linear-only columns) and checks
//! dual-cone membership of all non-sampled rows.
use super::*;
use crate::solver::SupportedConeT;
use sdpx_arithmetic::sampled_cert::{correct_and_verify_block_group, ParityGram};
use std::collections::{BTreeMap, BTreeSet};

/// Full symmetric matrix from svec (upper triangle by columns, sqrt(2) off-diagonal).
fn unpack<T: FloatT>(svec: &[T], side: usize) -> Vec<T> {
    let mut m = Matrix::zeros((side, side));
    svec_to_mat(&mut m, svec);
    m.data
}

/// Pack a symmetric row/column-major `side × side` matrix back into svec.
fn pack<T: FloatT>(data: &[T], side: usize, out: &mut [T]) {
    let mut m = Matrix::zeros((side, side));
    m.data.copy_from_slice(data);
    mat_to_svec(out, &m);
}

enum ExactSum<T: FloatT> {
    Native(T),
    Widened(sdpx_arithmetic::Bits256),
}

fn f64_to_b256<T: FloatT>(v: T) -> sdpx_arithmetic::Bits256 {
    use num_traits::FromPrimitive;
    use sdpx_arithmetic::{Bits256, Scalar};
    Bits256::from_f64(v.to_f64().unwrap_or(f64::NAN)).unwrap_or_else(Bits256::nan)
}

/// Exact-accumulated evaluation of
/// `q_p + sum(extra_terms) + sum_{i in col} lin.nzval[i] * z[lin.rowval[i]]`
/// in the native MPFR precision or widened `Bits256` (for `f64`).
fn exact_col_sum<T: FloatT>(
    q_p: T,
    extra_terms: &[T],
    lin: &CscMatrix<T>,
    col: usize,
    z: &[T],
) -> ExactSum<T> {
    let range = lin.colptr[col]..lin.colptr[col + 1];
    let cap = 1 + extra_terms.len() + range.len();
    if T::IS_MPFR {
        let mut a = Vec::with_capacity(cap);
        let mut b = Vec::with_capacity(cap);
        let one = T::one();
        a.push(q_p);
        b.push(one);
        for &t in extra_terms {
            a.push(t);
            b.push(one);
        }
        for idx in range {
            a.push(lin.nzval[idx]);
            b.push(z[lin.rowval[idx]]);
        }
        ExactSum::Native(T::dot_slices(&a, &b))
    } else {
        use num_traits::FromPrimitive;
        use sdpx_arithmetic::{Bits256, Scalar};
        let mut a = Vec::with_capacity(cap);
        let mut b = Vec::with_capacity(cap);
        let one = Bits256::from_f64(1.0).unwrap();
        a.push(f64_to_b256(q_p));
        b.push(one);
        for &t in extra_terms {
            a.push(f64_to_b256(t));
            b.push(one);
        }
        for idx in range {
            a.push(f64_to_b256(lin.nzval[idx]));
            b.push(f64_to_b256(z[lin.rowval[idx]]));
        }
        ExactSum::Widened(Bits256::dot_slices(&a, &b))
    }
}

/// Check exact-accumulated stationarity directly in the exact accumulator
/// precision (without narrowing `f64` sums back to `f64`, preventing
/// sub-`2^-1074` underflow from spoofing exact zero). When `tol_scale` is
/// `None`, requires exact zero; when `Some((tol, scale))`, requires
/// `|exact| <= tol * scale`.
fn exact_col_stationarity_within_tol<T: FloatT>(
    q_p: T,
    extra_terms: &[T],
    lin: &CscMatrix<T>,
    col: usize,
    z: &[T],
    tol_scale: Option<(T, T)>,
) -> bool {
    match exact_col_sum(q_p, extra_terms, lin, col, z) {
        ExactSum::Native(exact) => {
            if !exact.is_finite() {
                return false;
            }
            match tol_scale {
                None => exact == T::zero(),
                Some((tol, scale)) => scale.is_finite() && exact.abs() <= tol * scale,
            }
        }
        ExactSum::Widened(exact) => {
            use num_traits::Zero;
            use sdpx_arithmetic::{Bits256, Scalar};
            if !exact.is_finite() {
                return false;
            }
            match tol_scale {
                None => exact == Bits256::zero(),
                Some((tol, scale)) => {
                    scale.is_finite() && exact.abs() <= f64_to_b256(tol) * f64_to_b256(scale)
                }
            }
        }
    }
}

/// Exact-accumulated target `-exact_col_sum(q_p, [], lin, col, z) / w` keeping
/// widened `Bits256` precision through the division for `f64` and rejecting
/// representational underflow (nonzero widened target narrowing to zero) or
/// nonfinite values.
fn exact_col_target<T: FloatT>(
    q_p: T,
    lin: &CscMatrix<T>,
    col: usize,
    z: &[T],
    w: T,
) -> Option<T> {
    if w == T::zero() || !w.is_finite() {
        return None;
    }
    match exact_col_sum(q_p, &[], lin, col, z) {
        ExactSum::Native(exact) => {
            if !exact.is_finite() {
                return None;
            }
            let t = -exact / w;
            if !t.is_finite() || (exact != T::zero() && t == T::zero()) {
                return None;
            }
            Some(t)
        }
        ExactSum::Widened(exact) => {
            use num_traits::{ToPrimitive, Zero};
            use sdpx_arithmetic::{Bits256, Scalar};
            if !exact.is_finite() {
                return None;
            }
            let bw = f64_to_b256(w);
            if !bw.is_finite() || bw == Bits256::zero() {
                return None;
            }
            let bt = -exact / bw;
            if !bt.is_finite() {
                return None;
            }
            let narrowed = T::from_f64(bt.to_f64()?)?;
            if !narrowed.is_finite() || (bt != Bits256::zero() && narrowed == T::zero()) {
                return None;
            }
            Some(narrowed)
        }
    }
}

impl<T: FloatT> SampledOperator<T> {
    /// Attempt to construct and rigorously certify a corrected original-coordinate
    /// dual witness `z_corr` satisfying `q + A^T z_corr = 0` and dual cone
    /// membership (`cones`). Returns `Some(z_corr)` only if every sampled Gram
    /// group passes the shared Weyl spectral certificate, every non-sampled cone
    /// row is dual-feasible, and every column of `q + A^T z_corr` meets the
    /// componentwise residual tolerance.
    pub fn dual_jump(
        &self,
        q: &[T],
        z: &[T],
        cones: &[SupportedConeT],
        tol_feas: T,
    ) -> Option<Vec<T>> {
        let lin = &self.linear;
        if q.len() != lin.n || z.len() != lin.m {
            return None;
        }
        if !q.iter().all(|v| v.is_finite()) || !z.iter().all(|v| v.is_finite()) {
            return None;
        }
        if self.blocks.is_empty() {
            return None;
        }

        // Verify non-sampled cones are dual-feasible and every PSD cone is
        // owned by a sampled block (so all PSD rows are certified via Cholesky).
        let mut sampled_psd_ranges: BTreeSet<(usize, usize)> = BTreeSet::new();
        for b in &self.blocks {
            let side = b.dim.checked_mul(b.basis_rows)?;
            let len = side.checked_mul(side + 1)?.checked_div(2)?;
            sampled_psd_ranges.insert((b.row_start, len));
        }
        let mut offset = 0usize;
        for cone in cones {
            let nvars = cone.nvars();
            let end = offset.checked_add(nvars)?;
            if end > z.len() {
                return None;
            }
            match cone {
                SupportedConeT::ZeroConeT(_) => {
                    // Dual of ZeroCone is R^d (all finite entries valid).
                }
                SupportedConeT::NonnegativeConeT(_) => {
                    if !z[offset..end].iter().all(|&v| v >= T::zero()) {
                        return None;
                    }
                }
                SupportedConeT::PSDTriangleConeT(_) => {
                    if !sampled_psd_ranges.contains(&(offset, nvars)) {
                        // Uncovered PSD cone cannot be certified by sampled Gram jump.
                        return None;
                    }
                }
                _ => {
                    // Other cone families are not handled by the sampled Gram jump.
                    return None;
                }
            }
            offset = end;
        }
        if offset != z.len() {
            return None;
        }

        // Group blocks by column_start (supports non-adjacent parities) and
        // reject overlapping or inconsistent column layouts.
        let mut groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (idx, b) in self.blocks.iter().enumerate() {
            groups.entry(b.column_start).or_default().push(idx);
        }

        let mut z_corr = z.to_vec();
        let mut prev_col_end = 0usize;
        let mut col_abs_scale = vec![T::zero(); lin.n];
        for p in 0..lin.n {
            let mut s = q[p].abs();
            for idx in lin.colptr[p]..lin.colptr[p + 1] {
                s += (lin.nzval[idx] * z_corr[lin.rowval[idx]]).abs();
            }
            col_abs_scale[p] = s;
        }

        for (col_start, block_indices) in groups {
            if col_start < prev_col_end {
                // Overlapping column ranges across distinct groups.
                return None;
            }
            let first = &self.blocks[block_indices[0]];
            let (dim, np) = (first.dim, first.basis_cols);
            if dim == 0 || np == 0 || first.basis_rows == 0 {
                return None;
            }
            let pairs = dim.checked_mul(dim + 1)?.checked_div(2)?;
            let cols = pairs.checked_mul(np)?;
            let col_end = col_start.checked_add(cols)?;
            if col_end > lin.n {
                return None;
            }
            prev_col_end = col_end;

            if !block_indices.iter().all(|&bi| {
                let b = &self.blocks[bi];
                b.dim == dim && b.basis_cols == np && b.weights == first.weights
            }) {
                return None;
            }

            let mut targets = Vec::with_capacity(cols);
            for p in 0..cols {
                let t = exact_col_target(q[col_start + p], lin, col_start + p, z, first.weights[p])?;
                targets.push(t);
            }

            let mut gram_storage: Vec<(usize, usize, usize, usize, Vec<T>)> =
                Vec::with_capacity(block_indices.len());
            for &bi in &block_indices {
                let b = &self.blocks[bi];
                let side = dim * b.basis_rows;
                let len = side * (side + 1) / 2;
                let y = unpack(&z_corr[b.row_start..b.row_start + len], side);
                gram_storage.push((bi, b.basis_rows, side, len, y));
            }

            let mut parts: Vec<ParityGram<'_, T>> = gram_storage
                .iter_mut()
                .map(|(bi, h, side, _, y)| ParityGram {
                    h: *h,
                    side: *side,
                    basis_col_major: &self.blocks[*bi].basis,
                    y: y.as_mut_slice(),
                })
                .collect();

            let report = correct_and_verify_block_group(dim, np, &targets, &mut parts).ok()?;
            if !report.certified {
                return None;
            }

            // Write corrected Gram matrices back into z_corr and accumulate
            // per-column magnitude scales for the full-operator residual audit.
            for (bi, h, side, len, y) in &gram_storage {
                let b = &self.blocks[*bi];
                pack(y, *side, &mut z_corr[b.row_start..b.row_start + *len]);
                let y_diag_max = (0..*side).fold(T::zero(), |m, i| m.max(y[i * *side + i].abs()));
                let mut pair = 0usize;
                for s in 0..dim {
                    for r in 0..=s {
                        for k in 0..np {
                            let p = pair * np + k;
                            let qk = &b.basis[k * *h..(k + 1) * *h];
                            let mut abs_form = T::zero();
                            let mut q_norm_sq = T::zero();
                            for a in 0..*h {
                                q_norm_sq += qk[a] * qk[a];
                                let mut inner = T::zero();
                                for c in 0..*h {
                                    let y_ac = y[(r * *h + a) * *side + s * *h + c].abs();
                                    inner += y_ac * qk[c].abs();
                                }
                                abs_form += qk[a].abs() * inner;
                            }
                            let eff = abs_form.max(if r != s {
                                y_diag_max * q_norm_sq
                            } else {
                                T::zero()
                            });
                            col_abs_scale[col_start + p] += b.weights[p].abs() * eff;
                        }
                        pair += 1;
                    }
                }
            }
        }

        // Re-evaluate EVERY stationarity equation q + A^T z_corr = 0 using exact
        // joint accumulation over q[p], all sampled PSD adjoint terms, and all
        // linear CSC entries (including short <4-nnz columns and uncovered columns).
        let mut work = SampledWorkspace::new(self);
        let mut psd_terms: Vec<Vec<T>> = vec![Vec::new(); lin.n];
        for (b, w) in self.blocks.iter().zip(&mut work.blocks) {
            w.adjoint_terms(b, block_rows(b, &z_corr), T::one(), |i, term| {
                psd_terms[b.column_start + i].push(term);
            });
        }

        let strict_tol = tol_feas.min(T::epsilon().sqrt()).min((1e-6).as_T());
        for p in 0..lin.n {
            if !col_abs_scale[p].is_finite() {
                return None;
            }
            let tol_scale = if psd_terms[p].is_empty() {
                // Columns not covered by any sampled PSD block cannot be repaired
                // by Gram correction, so any nonzero exact stationarity residual
                // is uncertified and must be rejected BEFORE narrowing to f64.
                None
            } else {
                Some((strict_tol, col_abs_scale[p]))
            };
            if !exact_col_stationarity_within_tol(
                q[p],
                &psd_terms[p],
                lin,
                p,
                &z_corr,
                tol_scale,
            ) {
                return None;
            }
        }

        Some(z_corr)
    }
}
