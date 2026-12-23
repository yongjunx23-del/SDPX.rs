//! Typed in-memory builder from `sdpx_pmp::SampledColumns<T>` to a sampled conic problem.
//!
//! File-based sampled problems use the canonical binary `.sdpxb` (v1.0) format
//! produced by `sdpx-pmp2sdp` / `sdpx_pmp::write_sdpxb`.
use super::*;
#[cfg(feature = "pmp")]
use crate::solver::SupportedConeT;
use serde::{Deserialize, Serialize};

/// Original matrix block location in the conic slack and dual vectors.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SampledGramLayout {
    /// Zero-based original block index.
    pub block_index: usize,
    /// Even (0) or odd (1) basis.
    pub parity: usize,
    /// Zero-based first svec row.
    pub row_start: usize,
    /// PSD matrix order. Off-diagonal svec entries include sqrt(2).
    pub side: usize,
}

/// Primal sampled formulation: min c'lambda, B'lambda=b,
/// X_j=sum_p lambda_p A_jp positive semidefinite.
pub struct SampledJsonProblem<T: FloatT> {
    /// Shared conic input: x=lambda; PSD s=svec(X), z=svec(Y).
    pub problem: JsonProblem<T>,
    /// Add to either conic objective to recover the original objective.
    pub objective_constant: T,
    /// y=-z[..num_equalities] in the original functional convention.
    pub num_equalities: usize,
    /// Matrix recovery map in input block/parity order.
    pub grams: Vec<SampledGramLayout>,
}

#[cfg(feature = "pmp")]
fn bad(message: impl Into<String>) -> SolverError {
    SolverError::SampledInput(message.into())
}

#[cfg(feature = "pmp")]
fn triangle(n: usize) -> Result<usize, SolverError> {
    n.checked_add(1)
        .and_then(|v| n.checked_mul(v))
        .map(|v| v / 2)
        .ok_or_else(|| bad("sampled dimensions overflow"))
}

/// Build the structured sampled conic input directly from in-memory
/// `sdpx_pmp::SampledColumns<T>` without any file or decimal serialization round trip.
#[cfg(feature = "pmp")]
pub fn sampled_from_numeric<T: FloatT>(
    objective: &sdpx_pmp::Normalization<T>,
    blocks: impl IntoIterator<Item = sdpx_pmp::SampledColumns<T>>,
) -> Result<SampledJsonProblem<T>, SolverError> {
    let objective_constant = objective.constant;
    let mut rhs = objective.rhs.clone();
    let equalities = rhs.len();
    let mut cones = Vec::new();
    if equalities > 0 {
        cones.push(SupportedConeT::ZeroConeT(equalities));
    }
    let mut q = Vec::new();
    let mut colptr = vec![0];
    let mut rowval = Vec::new();
    let mut nzval = Vec::new();
    let mut sampled = Vec::new();
    let mut grams = Vec::new();
    let mut rows = equalities;
    for (block_index, data) in blocks.into_iter().enumerate() {
        let count = triangle(data.dim)?
            .checked_mul(data.points)
            .ok_or_else(|| bad("sampled column count overflow"))?;
        if data.dim == 0 || data.points == 0 || data.c.len() != count || data.b.len() != count {
            return Err(bad("inconsistent sampled block dimensions"));
        }
        if data.width != equalities {
            return Err(bad("sampled B width mismatch"));
        }
        let column_start = q.len();
        for (c, b) in data.c.into_iter().zip(data.b) {
            if !c.is_finite()
                || b.last().is_some_and(|e| e.0 >= equalities)
                || b.windows(2).any(|w| w[0].0 >= w[1].0)
                || b.iter().any(|v| !v.1.is_finite())
            {
                return Err(bad("invalid sampled column"));
            }
            q.push(c);
            for (row, value) in b {
                rowval.push(row);
                nzval.push(value);
            }
            colptr.push(nzval.len());
        }
        for (parity, values) in data.bases.into_iter().enumerate() {
            if values.is_empty() {
                continue;
            }
            if values.len() % data.points != 0 || !values.iter().all(|x| x.is_finite()) {
                return Err(bad("invalid sampled basis"));
            }
            let height = values.len() / data.points;
            let side = data
                .dim
                .checked_mul(height)
                .ok_or_else(|| bad("sampled PSD order overflow"))?;
            let end = rows
                .checked_add(triangle(side)?)
                .ok_or_else(|| bad("sampled row count overflow"))?;
            sampled.push(SampledBlock {
                row_start: rows,
                column_start,
                dim: data.dim,
                basis_rows: height,
                basis_cols: data.points,
                basis: values,
                weights: vec![-T::one(); count],
            });
            grams.push(SampledGramLayout {
                block_index,
                parity,
                row_start: rows,
                side,
            });
            cones.push(SupportedConeT::PSDTriangleConeT(side));
            rows = end;
        }
    }
    rhs.resize(rows, T::zero());
    let n = q.len();
    Ok(SampledJsonProblem {
        problem: JsonProblem {
            P: CscMatrix::zeros((n, n)),
            q,
            A: CscMatrix {
                m: rows,
                n,
                colptr,
                rowval,
                nzval,
            },
            b: rhs,
            cones,
            settings: DefaultSettings::default(),
            sampled,
        },
        objective_constant,
        num_equalities: equalities,
        grams,
    })
}
