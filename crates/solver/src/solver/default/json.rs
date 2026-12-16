use crate::{algebra::*, solver::*};

use serde::{de::DeserializeOwned, Deserialize, Serialize};
use std::io::Write;
use std::{fs::File, io, io::Read};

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
    pub cones: Vec<SupportedConeT<T>>,
    /// Solver settings; absent fields retain core defaults.
    #[serde(default, serialize_with = "serialize_settings")]
    pub settings: DefaultSettings<T>,
    /// Factor-authoritative PSD input, without a materialized copy in JSON.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sampled: Vec<SampledBlock<T>>,
}

impl<T: FloatT + Serialize + DeserializeOwned> JsonProblem<T> {
    /// Read input without setting up or solving it. Settings can be edited
    /// before calling [`Self::into_solver`].
    pub fn read(reader: impl Read) -> Result<Self, SolverError> {
        let mut data: Self = serde_json::from_reader(reader)?;
        desanitize_settings(&mut data.settings);
        Ok(data)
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
        let mut settings = self.settings.clone();
        sanitize_settings(&mut settings);
        hash.update(serde_json::to_vec(&settings)?);
        Ok(hash.finalize().into())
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
    feed_chunked(hash, values, |hash, &value| feed_scalar(hash, value));
}

fn feed_cones<T: FloatT>(hash: &mut sha2::Sha256, cones: &[SupportedConeT<T>]) {
    feed_u64(hash, cones.len() as u64);
    for cone in cones {
        match cone {
            SupportedConeT::ZeroConeT(n) => {
                feed_u64(hash, 0);
                feed_u64(hash, *n as u64);
            }
            SupportedConeT::NonnegativeConeT(n) => {
                feed_u64(hash, 1);
                feed_u64(hash, *n as u64);
            }
            SupportedConeT::SecondOrderConeT(n) => {
                feed_u64(hash, 2);
                feed_u64(hash, *n as u64);
            }
            SupportedConeT::ExponentialConeT() => feed_u64(hash, 3),
            SupportedConeT::PowerConeT(alpha) => {
                feed_u64(hash, 4);
                feed_scalar(hash, *alpha);
            }
            SupportedConeT::GenPowerConeT(alpha, dim2) => {
                feed_u64(hash, 5);
                feed_u64(hash, alpha.len() as u64);
                feed_u64(hash, *dim2 as u64);
                for &value in alpha {
                    feed_scalar(hash, value);
                }
            }
            SupportedConeT::PSDTriangleConeT(n) => {
                feed_u64(hash, 6);
                feed_u64(hash, *n as u64);
            }
            SupportedConeT::OpRelEntropyConeT(n) => {
                feed_u64(hash, 7);
                feed_u64(hash, *n as u64);
            }
            SupportedConeT::OpRelEntropyLimitConeT(n, m) => {
                feed_u64(hash, 8);
                feed_u64(hash, *n as u64);
                feed_u64(hash, *m as u64);
            }
        }
    }
}

fn problem_rank_identity<T: FloatT>(
    p: &CscMatrix<T>,
    q: &[T],
    a: &CscMatrix<T>,
    b: &[T],
    cones: &[SupportedConeT<T>],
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

fn serialize_settings<T, S>(settings: &DefaultSettings<T>, serializer: S) -> Result<S::Ok, S::Error>
where
    T: FloatT + Serialize + DeserializeOwned,
    S: serde::Serializer,
{
    let mut settings = settings.clone();
    sanitize_settings(&mut settings);
    settings.serialize(serializer)
}

impl<T> SolverJSONReadWrite<T> for DefaultSolver<T>
where
    T: FloatT + DeserializeOwned + Serialize,
{
    fn save_to_file(&self, file: &mut File) -> Result<(), io::Error> {
        if self.data.sampled_input {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "sampled solver export cannot preserve original factors; use JsonProblem::write before constructing the solver",
            ));
        }
        // The inverse of an extreme row boost need not be representable.
        // Reuse the same original data that certifies the returned point.
        let raw = self.data.boost_input.as_ref();
        let mut json_data = JsonProblem {
            P: raw.map_or(&self.data.P, |d| &d.P).clone(),
            q: raw.map_or(&self.data.q, |d| &d.q).clone(),
            A: raw.map_or(&self.data.A, |d| &d.A).clone(),
            b: raw.map_or(&self.data.b, |d| &d.b).clone(),
            cones: self.data.cones.clone(),
            settings: self.settings.clone(),
            sampled: Vec::new(),
        };

        if raw.is_none() {
            let eq = &self.data.equilibration;
            json_data.P.lrscale(&eq.dinv, &eq.dinv);
            json_data.q.hadamard(&eq.dinv);
            json_data.P.scale(eq.c.recip());
            json_data.q.scale(eq.c.recip());
            json_data.A.lrscale(&eq.einv, &eq.dinv);
            json_data.b.hadamard(&eq.einv);
        }

        // sanitize settings to remove values that
        // can't be serialized, i.e. infs
        sanitize_settings(&mut json_data.settings);

        // write to file
        let mut writer = io::BufWriter::with_capacity(1 << 20, file);
        serde_json::to_writer(&mut writer, &json_data)?;
        writer.flush()
    }

    fn load_from_file(
        file: &mut File,
        settings: Option<DefaultSettings<T>>,
    ) -> Result<Self, SolverError> {
        let mut data = JsonProblem::read(io::BufReader::with_capacity(4 << 20, file))?;
        if let Some(settings) = settings {
            data.settings = settings;
        }
        data.into_solver()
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

pub(super) fn sanitize_settings<T: FloatT>(settings: &mut DefaultSettings<T>) {
    if settings.time_limit == f64::INFINITY {
        settings.time_limit = f64::MAX;
    }
}

pub(super) fn desanitize_settings<T: FloatT>(settings: &mut DefaultSettings<T>) {
    if settings.time_limit == f64::MAX {
        settings.time_limit = f64::INFINITY;
    }
}
