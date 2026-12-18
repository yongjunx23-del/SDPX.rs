//! Audit the original, unscaled linear conic model. The two benchmark
//! front ends share the same residual definitions and export formats.
use sdpx_solver::{algebra::FloatT, solver::*};
use serde::Serialize;
use serde_json::{json, Value};
use std::{
    fs::File,
    io::{BufWriter, Write},
    path::Path,
};
fn max<T: FloatT>(x: T, y: T) -> T {
    if x > y {
        x
    } else {
        y
    }
}
fn inf<T: FloatT>(v: &[T]) -> T {
    v.iter().fold(T::zero(), |a, b| max(a, b.abs()))
}
fn dot<T: FloatT>(x: &[T], y: &[T]) -> T {
    // With a light-cone pair z0 ≈ −z1, a naive left fold can erase
    // all preceding terms even when both coordinates are exact. The
    // high-precision backend accumulates the products before rounding.
    T::dot_slices(x, y)
}

/// The conic format intentionally contains only the mathematical problem.
/// Preserve the benchmark's sign, units and affine offset in a small companion
/// file, bound to the exact exported bytes. Hash the stream while writing it.
pub fn companion(path: &Path) -> std::path::PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(".bench.json");
    name.into()
}

pub fn export<T: FloatT + Serialize + serde::de::DeserializeOwned>(
    p: &JsonProblem<T>,
    path: &Path,
    mut meta: Value,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    use sha2::{Digest, Sha256};

    struct CheckedWriter(File, Sha256);
    impl Write for CheckedWriter {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            let n = self.0.write(buf)?;
            self.1.update(&buf[..n]);
            Ok(n)
        }
        fn flush(&mut self) -> std::io::Result<()> {
            self.0.flush()
        }
    }

    let settings = &p.settings;
    let mut sink = CheckedWriter(File::create(path)?, Sha256::new());
    let mut dst = BufWriter::with_capacity(1 << 20, &mut sink);
    match path.extension().and_then(|s| s.to_str()) {
        Some("json") => p.write(&mut dst)?,
        Some("sdpxb") => BinaryProblem::write_parts(
            &mut dst,
            &p.P,
            &p.q,
            &p.A,
            &p.b,
            &p.cones,
            &p.sampled,
            &serde_json::to_vec(&settings)?,
            BinaryOptions::default_for::<T>(),
        )?,
        _ => return Err("export must use .json or .sdpxb".into()),
    }

    dst.flush()?;
    drop(dst);
    meta["sha256"] = json!(format!("{:x}", sink.1.finalize()));
    meta["precision"] = json!(T::precision_bits());
    meta["schema"] = json!("sdpx.benchmark.input.v1");
    serde_json::to_writer(File::create(companion(path))?, &meta)?;
    Ok(())
}

pub fn write_point<T: FloatT + Serialize>(
    path: &Path,
    solution: &DefaultSolution<T>,
) -> std::io::Result<()> {
    #[derive(Serialize)]
    struct Point<'a, U> {
        x: &'a [U],
        s: &'a [U],
        z: &'a [U],
    }
    let mut dst = BufWriter::new(File::create(path)?);
    serde_json::to_writer(
        &mut dst,
        &Point {
            x: &solution.x,
            s: &solution.s,
            z: &solution.z,
        },
    )?;
    dst.flush()?;
    Ok(())
}

pub fn audit<T: FloatT + Serialize>(
    p: &JsonProblem<T>,
    s: &DefaultSolution<T>,
    offset: T,
) -> Result<Value, String> {
    let mut out = json!({"accepted":false,"residuals":null});
    if s.x.iter().chain(&s.z).chain(&s.s).all(|v| v.is_finite()) {
        // Unscaled input data; keep the sampled factors authoritative. No
        // materialization of a PMP's tensor-product coefficient matrix.
        let op = SampledOperator::new(p.A.clone(), p.sampled.clone())?;
        let mut scratch = SampledWorkspace::new(&op);
        let mut rp: Vec<T> = s.s.iter().zip(&p.b).map(|(&a, &b)| a - b).collect();
        let mut rd = p.q.clone();
        op.apply(&mut rp, &s.x, T::one(), T::one(), &mut scratch);
        op.apply_transpose(&mut rd, &s.z, T::one(), T::one(), &mut scratch);
        let primal = dot(&p.q, &s.x);
        let dual = -dot(&p.b, &s.z);
        let gap = (primal - dual).abs();
        let comp = dot(&s.s, &s.z).abs();
        let a = inf(&rp);
        let b = inf(&rd);
        let rp_rel = a / (T::one() + inf(&p.b));
        let rd_rel = b / (T::one() + inf(&p.q));
        let mag = if primal.abs() < dual.abs() {
            primal.abs()
        } else {
            dual.abs()
        };
        let bound = max(p.settings.tol_gap_abs, mag * p.settings.tol_gap_rel);
        let ok = s.status == SolverStatus::Solved
            && rp.iter().chain(&rd).all(|v| v.is_finite())
            && rp_rel <= p.settings.tol_feas
            && rd_rel <= p.settings.tol_feas
            && gap <= bound
            && comp <= bound;
        out["accepted"] = json!(ok);
        out["objective"] = json!(primal + offset);
        out["dual_objective"] = json!(dual + offset);
        out["residuals"] = json!({"primal_abs":a,"dual_abs":b,"primal":rp_rel,"dual":rd_rel,
            "gap":gap,"complementarity":comp,"gap_limit":bound});
    }
    Ok(out)
}

#[cfg(test)]
#[test]
fn original_objective_preserves_cancellation_across_cones() {
    use sdpx_arithmetic::Bits256 as T;
    let one: T = "1".parse().unwrap();
    let lead: T = "3.625".parse().unwrap();
    let large: T = "4.5e108".parse().unwrap();
    assert_eq!(dot(&[one; 3], &[lead, large, -large]), lead);
    assert_eq!(dot(&[one; 3], &[large, lead, -large]), lead);
}
