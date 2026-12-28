use crate::{algebra::*, solver::*};

use serde::{de::DeserializeOwned, Deserialize, Serialize};
use std::io::Write;
use std::io::Read;

/// Portable conic input using Clarabel's CSC JSON layout.
///
/// MPFR scalars use decimal strings; Float64 uses JSON numbers. Optional
/// sampled blocks define PSD coefficients and `A` stores only the
/// ordinary linear entries, just as in `DefaultSolver::new_sampled`.
#[derive(Serialize, Deserialize)]
#[serde(bound = "T: Serialize + DeserializeOwned", deny_unknown_fields)]
#[allow(non_snake_case)]
pub struct JsonProblem<T: FloatT> {
    /// Upper-triangle quadratic objective matrix.
    #[serde(deserialize_with = "deferred::csc")]
    pub P: CscMatrix<T>,
    /// Linear objective.
    #[serde(deserialize_with = "deferred::values")]
    pub q: Vec<T>,
    /// Constraint matrix (ordinary entries only when sampled blocks are used).
    #[serde(deserialize_with = "deferred::csc")]
    pub A: CscMatrix<T>,
    /// Constraint right-hand side.
    #[serde(deserialize_with = "deferred::values")]
    pub b: Vec<T>,
    /// Ordered cone descriptors.
    pub cones: Vec<SupportedConeT>,
    /// Solver settings; absent fields retain core defaults.
    #[serde(default)]
    pub settings: DefaultSettings<T>,
    /// Factor-authoritative PSD input, without a materialized copy in JSON.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sampled: Vec<SampledBlock<T>>,
}

impl<T: FloatT + Serialize + DeserializeOwned> JsonProblem<T> {
    /// Read input without setting up or solving it. Settings can be edited
    /// before calling [`Self::into_solver`].
    pub fn read(reader: impl Read) -> Result<Self, SolverError> {
        Ok(serde_json::from_reader(reader)?)
    }

    /// Write the original input and factors; no scaling or materialization.
    pub fn write(&self, writer: impl Write) -> Result<(), SolverError> {
        Ok(serde_json::to_writer(writer, self)?)
    }

    /// Exact identity of the input and its effective settings, for checking
    /// that every MPI rank read the same problem. Values hash by their binary
    /// payload rather than decimal text, and long arrays hash on the calling
    /// Rayon pool.
    pub fn rank_identity(&self) -> Result<[u8; 32], SolverError> {
        use sha2::{Digest, Sha256};
        let mut hash = Sha256::new();
        hash.update(problem_rank_identity(
            &self.P,
            &self.q,
            &self.A,
            &self.b,
            &self.cones,
            &self.sampled,
        ));
        hash.update(serde_json::to_vec(&self.settings)?);
        Ok(hash.finalize().into())
    }

    /// Append new constraint rows and cones from a delta problem onto `self`
    /// in place (cutting-plane / active-set workflow without rewriting large
    /// base `.sdpxb` files).
    ///
    /// Requires both problems to have ordinary (non-sampled) constraints, the
    /// same number of primal variables `n`, zero `delta.P`, and zero `delta.q`.
    pub fn append_cones_from(&mut self, delta: Self) -> Result<(), SolverError> {
        let bad = |msg: &str| {
            SolverError::IoError(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                msg.to_string(),
            ))
        };
        if !self.sampled.is_empty() || !delta.sampled.is_empty() {
            return Err(bad(
                "append_cones_from does not support sampled PSD blocks",
            ));
        }
        let n = self.q.len();
        let m_old = self.b.len();
        self.P
            .check_format()
            .map_err(|e| bad(&format!("invalid base problem CSC matrix P: {e}")))?;
        self.A
            .check_format()
            .map_err(|e| bad(&format!("invalid base problem CSC matrix A: {e}")))?;
        delta
            .A
            .check_format()
            .map_err(|e| bad(&format!("invalid delta cut CSC matrix A: {e}")))?;
        delta
            .P
            .check_format()
            .map_err(|e| bad(&format!("invalid delta cut CSC matrix P: {e}")))?;
        if self.P.n != n || self.P.m != n || self.A.n != n || self.A.m != m_old {
            return Err(bad("base problem P/A dimensions do not match q/b"));
        }
        let base_cone_rows = super::checked_cone_rows(&self.cones)?;
        if base_cone_rows != m_old {
            return Err(bad("base problem cone dimensions do not match b length"));
        }
        if delta.q.len() != n || delta.A.n != n || delta.P.n != n || delta.P.m != n {
            return Err(bad(
                "delta cut problem variable dimension n differs from base problem",
            ));
        }
        if delta.P.nnz() != 0 || delta.q.iter().any(|v| *v != T::zero()) {
            return Err(bad(
                "delta cut problem must have zero P and zero q (rows/cones only)",
            ));
        }
        let m_add = delta.b.len();
        if delta.A.m != m_add {
            return Err(bad("delta cut problem A row count does not match b"));
        }
        let delta_cone_rows = super::checked_cone_rows(&delta.cones)?;
        if delta_cone_rows != m_add {
            return Err(bad(
                "delta cut cone dimensions do not match delta b length",
            ));
        }
        if m_add == 0 {
            return Ok(());
        }
        let m_new = m_old
            .checked_add(m_add)
            .ok_or_else(|| bad("combined row count overflow"))?;
        let nnz_new = self
            .A
            .nzval
            .len()
            .checked_add(delta.A.nzval.len())
            .ok_or_else(|| bad("combined nnz overflow"))?;

        let mut colptr = Vec::with_capacity(n + 1);
        let mut rowval = Vec::with_capacity(nnz_new);
        let mut nzval = Vec::with_capacity(nnz_new);
        colptr.push(0);
        for j in 0..n {
            let r_old = self.A.colptr[j]..self.A.colptr[j + 1];
            rowval.extend_from_slice(&self.A.rowval[r_old.clone()]);
            nzval.extend_from_slice(&self.A.nzval[r_old]);
            let r_add = delta.A.colptr[j]..delta.A.colptr[j + 1];
            rowval.extend(delta.A.rowval[r_add.clone()].iter().map(|&r| m_old + r));
            nzval.extend_from_slice(&delta.A.nzval[r_add]);
            colptr.push(rowval.len());
        }
        self.A = CscMatrix::new(m_new, n, colptr, rowval, nzval);
        self.b.extend(delta.b);
        self.cones.extend(delta.cones);
        Ok(())
    }

    /// Build the shared Rust solver, validating serialized dimensions first.
    pub fn into_solver(self) -> Result<DefaultSolver<T>, SolverError> {
        DefaultSolver::from_prepared(self.into_prepared()?)
    }

    pub(crate) fn into_prepared(self) -> Result<super::PreparedProblem<T>, SolverError> {
        if !self.sampled.is_empty() {
            return super::PreparedProblem::new_sampled_cow(
                std::borrow::Cow::Owned(self.P),
                std::borrow::Cow::Owned(self.q),
                std::borrow::Cow::Owned(self.A),
                std::borrow::Cow::Owned(self.b),
                &self.cones,
                self.sampled,
                self.settings,
            );
        }
        super::PreparedProblem::new_cow(
            std::borrow::Cow::Owned(self.P),
            std::borrow::Cow::Owned(self.q),
            std::borrow::Cow::Owned(self.A),
            std::borrow::Cow::Owned(self.b),
            &self.cones,
            self.settings,
        )
    }
}

fn feed_u64(hash: &mut sha2::Sha256, value: u64) {
    use sha2::Digest;
    hash.update(value.to_le_bytes());
}

fn feed_bytes(hash: &mut sha2::Sha256, bytes: &[u8]) {
    use sha2::Digest;
    feed_u64(hash, bytes.len() as u64);
    hash.update(bytes);
}

fn feed_scalar<T: FloatT>(hash: &mut sha2::Sha256, value: T) {
    feed_u64(hash, T::precision_bits() as u64);
    feed_u64(hash, T::wire_tag());
    if let Some(size) = T::wire_size() {
        let (mut stack, mut heap) = ([0u8; 512], Vec::new());
        let bytes = if size <= stack.len() {
            &mut stack[..size]
        } else {
            heap.resize(size, 0);
            &mut heap[..]
        };
        if T::write_wire(value, bytes) {
            feed_bytes(hash, bytes);
            return;
        }
    }
    feed_bytes(hash, value.to_string().as_bytes());
}

fn feed_chunked<V: Sync>(
    hash: &mut sha2::Sha256,
    values: &[V],
    feed: impl Fn(&mut sha2::Sha256, &V) + Sync,
) {
    use rayon::prelude::*;
    use sha2::{Digest, Sha256};
    const CHUNK: usize = 1 << 16;
    let digest = |chunk: &[V]| -> [u8; 32] {
        let mut hash = Sha256::new();
        chunk.iter().for_each(|value| feed(&mut hash, value));
        hash.finalize().into()
    };
    feed_u64(hash, values.len() as u64);
    let digests: Vec<[u8; 32]> = if rayon::current_thread_index().is_some() {
        values.par_chunks(CHUNK).map(digest).collect()
    } else {
        values.chunks(CHUNK).map(digest).collect()
    };
    digests.iter().for_each(|digest| hash.update(digest));
}

fn feed_scalars<T: FloatT>(hash: &mut sha2::Sha256, values: &[T]) {
    use rayon::prelude::*;
    use sha2::{Digest, Sha256};
    const CHUNK: usize = 1 << 16;
    feed_u64(hash, values.len() as u64);
    feed_u64(hash, T::precision_bits() as u64);
    feed_u64(hash, T::wire_tag());
    if let Some(size) = T::wire_size() {
        feed_u64(hash, size as u64);
        let digest = |chunk: &[T]| -> [u8; 32] {
            let mut h = Sha256::new();
            let mut buf = vec![0u8; chunk.len().min(4096) * size];
            for sub in chunk.chunks(4096) {
                let bytes = &mut buf[..sub.len() * size];
                let mut ok = true;
                for (&v, dst) in sub.iter().zip(bytes.chunks_exact_mut(size)) {
                    if !T::write_wire(v, dst) {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    h.update(bytes);
                } else {
                    for &v in sub {
                        feed_scalar(&mut h, v);
                    }
                }
            }
            h.finalize().into()
        };
        let digests: Vec<[u8; 32]> = if rayon::current_thread_index().is_some() {
            values.par_chunks(CHUNK).map(digest).collect()
        } else {
            values.chunks(CHUNK).map(digest).collect()
        };
        digests.iter().for_each(|d| hash.update(d));
        return;
    }
    feed_chunked(hash, values, |hash, &value| feed_scalar(hash, value));
}

fn feed_cones(hash: &mut sha2::Sha256, cones: &[SupportedConeT]) {
    feed_u64(hash, cones.len() as u64);
    for cone in cones {
        let (kind, aux, dim) = cone.to_wire_record().expect("valid cone record");
        feed_u64(hash, kind as u64);
        feed_u64(hash, dim);
        if aux != 0 {
            feed_u64(hash, aux as u64);
        }
    }
}

fn problem_rank_identity<T: FloatT>(
    p: &CscMatrix<T>,
    q: &[T],
    a: &CscMatrix<T>,
    b: &[T],
    cones: &[SupportedConeT],
    sampled: &[SampledBlock<T>],
) -> [u8; 32] {
    use sha2::{Digest, Sha256};
    let mut hash = Sha256::new();
    feed_bytes(&mut hash, b"SDPX-rank-identity-v1");
    for matrix in [p, a] {
        feed_u64(&mut hash, matrix.m as u64);
        feed_u64(&mut hash, matrix.n as u64);
        feed_chunked(&mut hash, &matrix.colptr, |hash, &v| {
            feed_u64(hash, v as u64)
        });
        feed_chunked(&mut hash, &matrix.rowval, |hash, &v| {
            feed_u64(hash, v as u64)
        });
        feed_scalars(&mut hash, &matrix.nzval);
    }
    feed_scalars(&mut hash, q);
    feed_scalars(&mut hash, b);
    feed_cones(&mut hash, cones);
    feed_u64(&mut hash, sampled.len() as u64);
    for block in sampled {
        feed_u64(&mut hash, block.row_start as u64);
        feed_u64(&mut hash, block.column_start as u64);
        feed_u64(&mut hash, block.dim as u64);
        feed_u64(&mut hash, block.basis_rows as u64);
        feed_u64(&mut hash, block.basis_cols as u64);
        feed_scalars(&mut hash, &block.basis);
        feed_scalars(&mut hash, &block.weights);
    }
    hash.finalize().into()
}

/// High-precision arrays decode after the read: each decimal string is kept
/// as text while the JSON is parsed, then goes through `T`'s own visitor on
/// the calling rayon pool (the CLI installs its `--threads` pool). Values are
/// those of the ordinary read; only an error loses its line and column, and
/// names the element instead. (d6n640q: 10.7M entries, 1.9 s of decimal
/// conversion in a 2.5 s read.)
mod deferred {
    use crate::algebra::{CscMatrix, FloatT};
    use serde::de::{self, value, DeserializeOwned, DeserializeSeed, SeqAccess, Visitor};
    use serde::{Deserialize, Deserializer};
    use std::fmt;
    use std::marker::PhantomData;

    pub(super) fn values<'de, D, T>(deserializer: D) -> Result<Vec<T>, D::Error>
    where
        D: Deserializer<'de>,
        T: FloatT + DeserializeOwned,
    {
        if !T::IS_MPFR || rayon::current_thread_index().is_none() {
            return Vec::<T>::deserialize(deserializer);
        }
        deserializer.deserialize_seq(Values(PhantomData))
    }

    pub(super) fn csc<'de, D, T>(deserializer: D) -> Result<CscMatrix<T>, D::Error>
    where
        D: Deserializer<'de>,
        T: FloatT + DeserializeOwned,
    {
        // The fields of `CscMatrix`'s derived form, with deferred values.
        #[derive(Deserialize)]
        #[serde(bound = "T: FloatT + DeserializeOwned")]
        struct Csc<T: FloatT> {
            m: usize,
            n: usize,
            colptr: Vec<usize>,
            rowval: Vec<usize>,
            #[serde(deserialize_with = "values")]
            nzval: Vec<T>,
        }
        let Csc {
            m,
            n,
            colptr,
            rowval,
            nzval,
        } = Csc::<T>::deserialize(deserializer)?;
        Ok(CscMatrix {
            m,
            n,
            colptr,
            rowval,
            nzval,
        })
    }

    /// One array element as read: decimal text at `text[start..start + len]`,
    /// or an integer or float token.
    enum Token {
        Text { start: usize, len: u32 },
        I64(i64),
        U64(u64),
        F64(f64),
    }

    struct Values<T>(PhantomData<T>);

    impl<'de, T: FloatT + DeserializeOwned> Visitor<'de> for Values<T> {
        type Value = Vec<T>;

        fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
            f.write_str("an array of finite decimal strings")
        }

        fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Vec<T>, A::Error> {
            let mut text = String::new();
            let mut tokens = Vec::with_capacity(seq.size_hint().unwrap_or(0));
            while let Some(token) = seq.next_element_seed(Element(&mut text))? {
                tokens.push(token);
            }
            let decode = |(k, token): (usize, &Token)| -> Result<T, String> {
                let value = match *token {
                    Token::Text { start, len } => {
                        let text = &text[start..start + len as usize];
                        T::deserialize(value::StrDeserializer::<value::Error>::new(text))
                    }
                    Token::I64(v) => T::deserialize(value::I64Deserializer::<value::Error>::new(v)),
                    Token::U64(v) => T::deserialize(value::U64Deserializer::<value::Error>::new(v)),
                    Token::F64(v) => T::deserialize(value::F64Deserializer::<value::Error>::new(v)),
                };
                value.map_err(|e| format!("array element {k}: {e}"))
            };
            let values: Result<Vec<T>, String> = if rayon::current_thread_index().is_some() {
                use rayon::prelude::*;
                tokens.par_iter().enumerate().map(decode).collect()
            } else {
                tokens.iter().enumerate().map(decode).collect()
            };
            values.map_err(de::Error::custom)
        }
    }

    struct Element<'a>(&'a mut String);

    impl<'de> DeserializeSeed<'de> for Element<'_> {
        type Value = Token;

        fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Token, D::Error> {
            deserializer.deserialize_any(self)
        }
    }

    impl<'de> Visitor<'de> for Element<'_> {
        type Value = Token;

        fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
            f.write_str("a finite decimal string")
        }

        fn visit_str<E: de::Error>(self, text: &str) -> Result<Token, E> {
            let len =
                u32::try_from(text.len()).map_err(|_| E::custom("decimal string too long"))?;
            let start = self.0.len();
            self.0.push_str(text);
            Ok(Token::Text { start, len })
        }

        fn visit_i64<E: de::Error>(self, value: i64) -> Result<Token, E> {
            Ok(Token::I64(value))
        }

        fn visit_u64<E: de::Error>(self, value: u64) -> Result<Token, E> {
            Ok(Token::U64(value))
        }

        fn visit_f64<E: de::Error>(self, value: f64) -> Result<Token, E> {
            Ok(Token::F64(value))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rank_identity_is_independent_of_the_pool_and_sees_every_value() {
        let n = 150_000;
        let a = CscMatrix::new(
            n,
            1,
            vec![0, n],
            (0..n).collect(),
            (0..n).map(|k| k as f64 * 0.5 - 7.0).collect(),
        );
        let p = CscMatrix::zeros((1, 1));
        let b: Vec<f64> = (0..n).map(|k| 1.0 / (k + 1) as f64).collect();
        let cones = [SupportedConeT::NonnegativeConeT(n)];
        let identity =
            |a: &CscMatrix<f64>, b: &[f64]| problem_rank_identity(&p, &[1.0], a, b, &cones, &[]);
        let serial = identity(&a, &b);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(3)
            .build()
            .unwrap();
        assert_eq!(pool.install(|| identity(&a, &b)), serial);
        let mut changed = b.clone();
        changed[n - 1] = f64::from_bits(changed[n - 1].to_bits() + 1);
        assert_ne!(identity(&a, &changed), serial);
        let mut changed = a.clone();
        changed.rowval.swap(70_000, 70_001);
        assert_ne!(identity(&changed, &b), serial);
    }
}
