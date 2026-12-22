//! Polynomial matrix programs to SDPB sampled SDP directories.
//!
//! Adapted from SDPB 3.1.0 pmp2sdp (MIT); see provenance/SDPB-LICENSE.
//! Decimal strings are parsed directly at the caller's MPFR precision. No
//! solver, MPI installation, Julia runtime, or BLAS provider is required.
mod numeric;
pub use numeric::{Normalization, SampledColumns, SamplingGrid};
pub mod post;
mod resample;
mod sampling;
mod sdpxb;
pub use sdpxb::write_sdpxb;
mod stream;
pub use stream::convert_file;
mod xml;
pub use sampling::Prefactor;
use sampling::Damped;
use sdpx_arithmetic::Scalar;
use serde::{Deserialize, Serialize};
use std::{
    fs,
    io::{BufWriter, Write},
    path::Path,
    str::FromStr,
};

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
fn require(ok: bool, message: &str) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(message.into())
    }
}
fn decimal<T: Scalar + FromStr>(s: &str) -> Result<T> {
    sdpx_arithmetic::sys::parse_finite_decimal(s, true).map_err(|e| format!("{e}: {s}").into())
}
fn numbers<T: Scalar + FromStr>(values: &[String]) -> Result<Vec<T>> {
    values.iter().map(|s| decimal(s)).collect()
}

fn strings<T: Scalar>(values: &[T]) -> Vec<String> {
    values.iter().map(Scalar::decimal_string).collect()
}
type Polynomials = Vec<Vec<Vec<Vec<String>>>>;

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PolynomialMatrixProgram {
    pub objective: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub normalization: Option<Vec<String>>,
    #[serde(rename = "PositiveMatrixWithPrefactorArray")]
    pub matrices: Vec<PolynomialMatrix>,
}
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct PolynomialMatrix {
    pub polynomials: Polynomials,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        alias = "DampedRational"
    )]
    pub prefactor: Option<Prefactor>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reduced_prefactor: Option<Prefactor>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sample_points: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sample_scalings: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reduced_sample_scalings: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bilinear_basis: Option<Vec<Vec<String>>>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        rename = "bilinearBasis_0"
    )]
    pub bilinear_basis_even: Option<Vec<Vec<String>>>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        rename = "bilinearBasis_1"
    )]
    pub bilinear_basis_odd: Option<Vec<Vec<String>>>,
}
impl PolynomialMatrixProgram {
    /// Read SDPB JSON or legacy XML. JSON numerical fields must be strings.
    pub fn read(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        match path.extension().and_then(|v| v.to_str()) {
            Some("json") => Ok(serde_json::from_reader(std::io::BufReader::with_capacity(
                4 << 20,
                fs::File::open(path)?,
            ))?),
            Some("xml") => xml::read(std::io::BufReader::with_capacity(
                4 << 20,
                fs::File::open(path)?,
            )),
            _ => Err("PMP input must have a .json or .xml extension".into()),
        }
    }

    /// Convert at T's fixed precision into a new SDPB JSON directory.
    /// Existing paths are refused. Blocks are converted and written one at a
    /// time, without constructing the expanded SDP coefficient matrix.
    pub fn write_sdp<T: Scalar + FromStr>(&self, destination: impl AsRef<Path>) -> Result<()> {
        self.write_sdp_with_threads::<T>(destination, 1)
    }

    /// Convert independent blocks with at most `threads` workers, writing each
    /// output row immediately. Files and block order equal serial output.
    /// The output directory is removed on failure after all workers join.
    pub fn write_sdp_with_threads<T: Scalar + FromStr>(
        &self,
        destination: impl AsRef<Path>,
        threads: usize,
    ) -> Result<()> {
        require(threads > 0, "threads must be positive")?;
        write_output::<T>(
            &self.objective,
            self.normalization.as_deref(),
            self.matrices.len(),
            destination.as_ref(),
            false,
            |prepared| {
                let destination = destination.as_ref();
                let write_block = |index: usize| -> Result<_> {
                    write_block(&self.matrices[index], prepared, index, destination)
                };
                let workers = threads.min(self.matrices.len());
                let mut completed = if workers == 1 {
                    (0..self.matrices.len())
                        .map(write_block)
                        .collect::<Result<Vec<_>>>()?
                } else {
                    // Dispatch largest blocks first (LPT) to avoid tail stragglers;
                    // claim the next block only after writing the current one.
                    let mut order: Vec<usize> = (0..self.matrices.len()).collect();
                    order.sort_by_key(|&i| {
                        let m = &self.matrices[i];
                        let dim = m.polynomials.len();
                        let deg = m
                            .polynomials
                            .first()
                            .and_then(|r| r.first())
                            .and_then(|v| v.first())
                            .map_or(1, Vec::len);
                        std::cmp::Reverse(dim.saturating_mul(dim).saturating_mul(deg))
                    });
                    let next = std::sync::atomic::AtomicUsize::new(0);
                    let order = &order;
                    std::thread::scope(|scope| -> Result<Vec<_>> {
                        let mut handles = Vec::with_capacity(workers);
                        let mut spawn_error = None;
                        for _ in 0..workers {
                            let task = || -> Result<Vec<_>> {
                                let mut completed = Vec::new();
                                loop {
                                    let slot =
                                        next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                    let Some(&index) = order.get(slot) else {
                                        return Ok(completed);
                                    };
                                    completed.push(write_block(index)?);
                                }
                            };
                            match std::thread::Builder::new().spawn_scoped(scope, task) {
                                Ok(handle) => handles.push(handle),
                                Err(error) => {
                                    spawn_error = Some(error);
                                    break;
                                }
                            }
                        }
                        // Join every worker before propagating errors or cleaning up.
                        let results: Vec<_> = handles
                            .into_iter()
                            .map(|handle| {
                                handle
                                    .join()
                                    .unwrap_or_else(|_| Err("conversion worker panicked".into()))
                            })
                            .collect();
                        if let Some(error) = spawn_error {
                            return Err(error.into());
                        }
                        Ok(results
                            .into_iter()
                            .collect::<Result<Vec<_>>>()?
                            .into_iter()
                            .flatten()
                            .collect())
                    })?
                };
                completed.sort_unstable_by_key(|(index, _)| *index);
                Ok(completed.into_iter().map(|(_, info)| info).collect())
            },
        )
    }
}

fn normalization<T: Scalar + FromStr>(
    objective: &[String],
    normalization: Option<&[String]>,
) -> Result<Normalization<T>> {
    let objective = numbers::<T>(objective)?;
    require(
        !objective.is_empty(),
        "objective must contain a constant coordinate",
    )?;
    let norm = match normalization {
        Some(v) => numbers::<T>(v)?,
        None => {
            let mut v = vec![T::zero(); objective.len()];
            v[0] = T::one();
            v
        }
    };
    Normalization::new(&objective, norm, None)
}

impl PolynomialMatrixProgram {
    /// Prepare the physical objective and normalization once for typed sampling.
    pub fn normalization<T: Scalar + FromStr>(&self) -> Result<Normalization<T>> {
        require(
            !self.matrices.is_empty(),
            "PMP must contain at least one matrix",
        )?;
        normalization(&self.objective, self.normalization.as_deref())
    }
}

impl PolynomialMatrix {
    /// Sample one parsed block on the same rule as the streaming writer.
    /// The caller can parallelize across blocks without any temporary files.
    pub fn sample<T: Scalar + FromStr>(
        &self,
        obj: &Normalization<T>,
        resample: bool,
    ) -> Result<SampledColumns<T>> {
        let matrix = sampling_source(self, resample)?;
        let (grid, _) = rule(
            matrix.as_ref().unwrap_or(self),
            &self.polynomials,
            &obj.norm,
            None,
        )?;
        let dim = self.polynomials.len();
        let mut entries = Vec::with_capacity(dim * (dim + 1) / 2);
        for j in 0..dim {
            for row in &self.polynomials[..=j] {
                entries.push(
                    row[j]
                        .iter()
                        .map(|s| numbers::<T>(s))
                        .collect::<Result<Vec<_>>>()?,
                );
            }
        }
        grid.sample(dim, obj, |i, j, k| &entries[j * (j + 1) / 2 + i][k])
    }
}

fn sampling_source(matrix: &PolynomialMatrix, resample: bool) -> Result<Option<PolynomialMatrix>> {
    let polynomials = &matrix.polynomials;
    if resample
        && matrix.prefactor.is_none()
        && matrix.sample_points.as_ref().is_some_and(|p| p.len() > 1)
        && matrix.sample_scalings.is_some()
    {
        let (points, scalings) = (
            matrix.sample_points.as_ref(),
            matrix.sample_scalings.as_ref(),
        );
        require(
            matrix.reduced_prefactor.is_none(),
            "reducedPrefactor requires prefactor",
        )?;
        let count = polynomials
            .iter()
            .flatten()
            .flatten()
            .map(Vec::len)
            .max()
            .unwrap_or(0);
        require(
            points.unwrap().len() == count,
            "sample points must match the polynomial degree",
        )?;
        let prefactor = resample::prefactor(points.unwrap(), scalings.unwrap())?;
        return Ok(prefactor.map(|p| PolynomialMatrix {
            prefactor: Some(p),
            ..Default::default()
        }));
    }
    Ok(None)
}

fn rule<T: Scalar + FromStr>(
    m: &PolynomialMatrix,
    polynomials: &Polynomials,
    norm: &[T],
    index: Option<usize>,
) -> Result<(SamplingGrid<T>, Option<serde_json::Value>)> {
    let dim = polynomials.len();
    require(
        dim > 0 && polynomials.iter().all(|row| row.len() == dim),
        "polynomial matrix must be nonempty and square",
    )?;
    let mut degree = 0;
    for row in polynomials {
        for vector in row {
            require(
                vector.len() == norm.len(),
                "polynomial vector and objective lengths differ",
            )?;
            for poly in vector {
                require(
                    !poly.is_empty(),
                    "polynomial coefficient list cannot be empty",
                )?;
                degree = degree.max(poly.len() - 1);
            }
        }
    }
    for r in 0..dim {
        for c in 0..r {
            // Equal strings need parsing only once, when evaluating the upper
            // triangle. Otherwise preserve numeric (not textual) symmetry.
            let (a, b) = (&polynomials[r][c], &polynomials[c][r]);
            if a != b {
                for (a, b) in a.iter().zip(b) {
                    require(a.len() == b.len(), "polynomial matrix must be symmetric")?;
                    for (a, b) in a.iter().zip(b) {
                        require(
                            decimal::<T>(a)? == decimal::<T>(b)?,
                            "polynomial matrix must be symmetric",
                        )?;
                    }
                }
            }
        }
    }
    let prefactor = Damped::<T>::read(m.prefactor.as_ref(), degree)?;
    require(
        m.reduced_prefactor.is_none() || m.prefactor.is_some(),
        "reducedPrefactor requires prefactor",
    )?;
    let reduced = m
        .reduced_prefactor
        .as_ref()
        .map(|p| Damped::read(Some(p), degree))
        .transpose()?;
    let reduced = reduced.as_ref().unwrap_or(&prefactor);
    let count = (degree + 1)
        .checked_add(reduced.poles.len())
        .and_then(|n| n.checked_sub(prefactor.poles.len()))
        .ok_or("invalid reduced sample count")?;
    require(count > 0, "reduced sample count must be positive")?;
    let points = match &m.sample_points {
        Some(v) => numbers(v)?,
        None => sampling::points(count, &reduced)?,
    };
    require(
        points.len() == count
            && points.iter().all(|&x| x >= T::zero())
            && points.windows(2).all(|w| w[0] < w[1]),
        "sample points must be nonnegative, increasing and match the polynomial degree",
    )?;
    let scales = match &m.sample_scalings {
        Some(v) => numbers(v)?,
        None => prefactor.scalings(&points)?,
    };
    let reduced_scalings = match &m.reduced_sample_scalings {
        Some(v) => Some(numbers(v)?),
        None if m.reduced_prefactor.is_some() => Some(reduced.scalings(&points)?),
        None => None,
    };
    let rscales = reduced_scalings.as_deref().unwrap_or(&scales);
    require(
        [scales.as_slice(), rscales]
            .iter()
            .all(|s| s.len() == count && s.iter().all(|&v| v > T::zero())),
        "sample scalings must be positive and match sample points",
    )?;
    let supplied = [
        m.bilinear_basis_even.as_ref().or(m.bilinear_basis.as_ref()),
        m.bilinear_basis_odd.as_ref().or(m.bilinear_basis.as_ref()),
    ];
    let effective_degree = count - 1;
    let sizes = [effective_degree / 2 + 1, (effective_degree + 1) / 2];
    let basis = if supplied.iter().all(Option::is_none) {
        sampling::basis(&points, rscales)?
    } else {
        let mut result = [Vec::new(), Vec::new()];
        for parity in 0..2 {
            if sizes[parity] == 0 {
                continue;
            }
            let input = supplied[parity].ok_or("both bilinear basis parities must be supplied")?;
            require(
                input.len() >= sizes[parity],
                "bilinear basis has too few polynomials",
            )?;
            for (j, poly) in input.iter().take(sizes[parity]).enumerate() {
                let mut coeff = numbers::<T>(poly)?;
                while coeff.len() > j + 1 && coeff.last() == Some(&T::zero()) {
                    coeff.pop();
                }
                require(
                    coeff.len() == j + 1 && coeff[j] != T::zero(),
                    "bilinear polynomial j must have degree j",
                )?;
                result[parity].push(coeff);
            }
        }
        result
    };
    let metadata = index.map(|index| serde_json::json!({"index":index,"path":"","dim":dim,"prefactor":prefactor.metadata(),"reducedPrefactor":reduced.metadata(),"samplePoints":strings(&points),"sampleScalings":strings(&scales),"reducedSampleScalings":strings(rscales)}));
    let grid = SamplingGrid::from_rule(points, scales, reduced_scalings, &basis, degree + 1)?;
    Ok((grid, metadata))
}

struct Prepared<T> {
    norm: Vec<T>,
    pivot: usize,
    /// Replace explicit sample points by the SDPB 3.1 rule (the CLI default).
    resample: bool,
}

fn write_block<T: Scalar + FromStr>(
    matrix: &PolynomialMatrix,
    prepared: &Prepared<T>,
    index: usize,
    destination: &Path,
) -> Result<(usize, serde_json::Value)> {
    let file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(destination.join(format!("block_data_{index}.json")))?;
    let mut output = BufWriter::with_capacity(1 << 20, file);
    let polynomials = &matrix.polynomials;
    let resampled =
        sampling_source(matrix, prepared.resample).map_err(|e| format!("block {index}: {e}"))?;
    let matrix = resampled.as_ref().unwrap_or(matrix);
    let (count, info) = convert::<T>(
        matrix,
        polynomials,
        &prepared.norm,
        prepared.pivot,
        index,
        &mut output,
    )
    .map_err(|e| format!("block {index}: {e}"))?;
    output.flush()?;
    write_json(
        destination,
        &format!("block_info_{index}.json"),
        &serde_json::json!({"dim":info["dim"],"num_points":count}),
    )?;
    Ok((index, info))
}

pub(crate) fn init_sdpxb_prep<T: Scalar + FromStr>(
    objective: &[String],
    normalization: Option<&[String]>,
    resample: bool,
) -> Result<(Normalization<T>, Prepared<T>)> {
    require(
        T::precision_bits() >= 128,
        "PMP conversion requires MPFR precision of at least 128 bits",
    )?;
    let norm_obj = self::normalization::<T>(objective, normalization)?;
    let prepared = Prepared {
        norm: norm_obj.norm.clone(),
        pivot: norm_obj.pivot,
        resample,
    };
    Ok((norm_obj, prepared))
}

pub(crate) fn sample_block<T: Scalar + FromStr>(
    matrix: &PolynomialMatrix,
    prepared: &Prepared<T>,
    index: usize,
) -> Result<SampledColumns<T>> {
    let polynomials = &matrix.polynomials;
    let resampled =
        sampling_source(matrix, prepared.resample).map_err(|e| format!("block {index}: {e}"))?;
    let matrix = resampled.as_ref().unwrap_or(matrix);
    sample_columns::<T>(
        matrix,
        polynomials,
        &prepared.norm,
        prepared.pivot,
        index,
    )
    .map_err(|e| format!("block {index}: {e}").into())
}

fn sample_columns<T: Scalar + FromStr>(
    m: &PolynomialMatrix,
    polynomials: &Polynomials,
    norm: &[T],
    pivot: usize,
    index: usize,
) -> Result<SampledColumns<T>> {
    let dim = polynomials.len();
    let (grid, _) = rule(m, polynomials, norm, Some(index))?;
    let count = grid.points.len();
    let total_cols = dim * (dim + 1) / 2 * count;
    let width = norm.len() - 1;
    let inverse = T::one() / norm[pivot];
    let mut c_out = Vec::with_capacity(total_cols);
    let mut b_out: Vec<Vec<(usize, T)>> = (0..total_cols).map(|_| Vec::new()).collect();
    let mut cps = Vec::with_capacity(dim * (dim + 1) / 2);
    for col in 0..dim {
        for row in polynomials.iter().take(col + 1) {
            let cp: Vec<_> = numbers::<T>(&row[col][pivot])?
                .into_iter()
                .map(|a| a * inverse)
                .collect();
            for k in 0..count {
                let value = grid.eval_scaled(k, &cp);
                require(value.is_finite(), "constraint constant overflow")?;
                c_out.push(value);
            }
            cps.push(cp);
        }
    }
    let mut col_base = 0usize;
    let mut cp_idx = 0usize;
    for col in 0..dim {
        for row in polynomials.iter().take(col + 1) {
            let v = &row[col];
            let cp = &cps[cp_idx];
            cp_idx += 1;
            let mut eq_row = 0usize;
            for i in 0..norm.len() {
                if i == pivot {
                    continue;
                }
                let mut p = numbers::<T>(&v[i])?;
                if !norm[i].is_zero() {
                    p.resize(p.len().max(cp.len()), T::zero());
                    for (a, &b) in p.iter_mut().zip(cp) {
                        *a -= norm[i] * b;
                    }
                }
                if !p.iter().all(|x| x.is_zero()) {
                    for k in 0..count {
                        let value = -grid.eval_scaled(k, &p);
                        require(value.is_finite(), "constraint coefficient overflow")?;
                        if !value.is_zero() {
                            b_out[col_base + k].push((eq_row, value));
                        }
                    }
                }
                eq_row += 1;
            }
            col_base += count;
        }
    }
    Ok(SampledColumns {
        dim,
        points: count,
        width,
        c: c_out,
        b: b_out,
        bases: grid.bases,
    })
}

pub(crate) fn init_output<T: Scalar + FromStr>(
    objective: &[String],
    normalization: Option<&[String]>,
    destination: &Path,
    resample: bool,
) -> Result<Prepared<T>> {
    require(
        T::precision_bits() >= 128,
        "PMP conversion requires MPFR precision of at least 128 bits",
    )?;
    let Normalization {
        pivot,
        constant,
        norm,
        rhs: b,
    } = self::normalization::<T>(objective, normalization)?;
    require(!destination.exists(), "output path already exists")?;
    fs::create_dir(destination)?;
    if let Err(err) = write_json(
        destination,
        "objectives.json",
        &serde_json::json!({"constant":constant.decimal_string(),"b":strings(&b)}),
    ) {
        let _ = fs::remove_dir_all(destination);
        return Err(err);
    }
    Ok(Prepared {
        norm,
        pivot,
        resample,
    })
}

pub(crate) fn finish_output<T: Scalar + FromStr>(
    prepared: &Prepared<T>,
    has_normalization: bool,
    metadata: &[serde_json::Value],
    destination: &Path,
) -> Result<()> {
    require(!metadata.is_empty(), "PMP must contain at least one matrix")?;
    if has_normalization {
        write_json(
            destination,
            "normalization.json",
            &serde_json::json!({"normalization":strings(&prepared.norm)}),
        )?;
    }
    write_json(destination, "pmp_info.json", metadata)?;
    // Publish control last, only after all workers and input validation finish.
    write_json(
        destination,
        "control.json",
        &serde_json::json!({"num_blocks":metadata.len(),"command":format!("sdpx-pmp2sdp --precision {}", T::precision_bits())}),
    )
}

fn write_output<T: Scalar + FromStr>(
    objective: &[String],
    normalization: Option<&[String]>,
    count: usize,
    destination: &Path,
    resample: bool,
    blocks: impl FnOnce(&Prepared<T>) -> Result<Vec<serde_json::Value>>,
) -> Result<()> {
    require(count > 0, "PMP must contain at least one matrix")?;
    let prepared = init_output::<T>(objective, normalization, destination, resample)?;
    let result = (|| {
        let metadata = blocks(&prepared)?;
        require(
            metadata.len() == count,
            "matrix count changed while reading input",
        )?;
        finish_output::<T>(&prepared, normalization.is_some(), &metadata, destination)
    })();
    if result.is_err() {
        let _ = fs::remove_dir_all(destination);
    }
    result
}

fn write_json(path: &Path, name: &str, value: &(impl Serialize + ?Sized)) -> Result<()> {
    let file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path.join(name))?;
    let mut output = BufWriter::with_capacity(1 << 20, file);
    serde_json::to_writer(&mut output, value)?;
    output.write_all(b"\n")?;
    output.flush()?;
    Ok(())
}
fn convert<T: Scalar + FromStr>(
    m: &PolynomialMatrix,
    polynomials: &Polynomials,
    norm: &[T],
    pivot: usize,
    index: usize,
    output: &mut impl Write,
) -> Result<(usize, serde_json::Value)> {
    let dim = polynomials.len();
    let (grid, metadata) = rule(m, polynomials, norm, Some(index))?;
    let count = grid.points.len();
    output.write_all(b"{\"bilinear_bases_even\":[")?;
    for (parity, basis) in grid.bases.iter().enumerate() {
        if parity == 1 {
            output.write_all(b"],\"bilinear_bases_odd\":[")?;
        }
        let h = basis.len() / count;
        for j in 0..h {
            if j > 0 {
                output.write_all(b",")?;
            }
            output.write_all(b"[")?;
            for k in 0..count {
                if k > 0 {
                    output.write_all(b",")?;
                }
                output.write_all(b"\"")?;
                basis[k * h + j].write_decimal(output)?;
                output.write_all(b"\"")?;
            }
            output.write_all(b"]")?;
        }
    }
    output.write_all(b"],\"c\":[")?;
    let inverse = T::one() / norm[pivot];
    let mut first = true;
    let mut cps = Vec::with_capacity(dim * (dim + 1) / 2);
    for c in 0..dim {
        for row in polynomials.iter().take(c + 1) {
            let cp: Vec<_> = numbers::<T>(&row[c][pivot])?
                .into_iter()
                .map(|a| a * inverse)
                .collect();
            for k in 0..count {
                let value = grid.eval_scaled(k, &cp);
                require(value.is_finite(), "constraint constant overflow")?;
                if !first {
                    output.write_all(b",")?;
                }
                first = false;
                output.write_all(b"\"")?;
                value.write_decimal(output)?;
                output.write_all(b"\"")?;
            }
            cps.push(cp);
        }
    }
    output.write_all(b"],\"B\":[")?;
    let mut first = true;
    let mut cp_idx = 0usize;
    for c in 0..dim {
        for row in polynomials.iter().take(c + 1) {
            let v = &row[c];
            let cp = &cps[cp_idx];
            cp_idx += 1;
            let mut adjusted = Vec::with_capacity(norm.len() - 1);
            for i in 0..norm.len() {
                if i != pivot {
                    let mut p = numbers::<T>(&v[i])?;
                    if !norm[i].is_zero() {
                        p.resize(p.len().max(cp.len()), T::zero());
                        for (a, &b) in p.iter_mut().zip(cp) {
                            *a -= norm[i] * b;
                        }
                    }
                    adjusted.push(p);
                }
            }
            let is_zero: Vec<bool> = adjusted
                .iter()
                .map(|p| p.iter().all(|c| c.is_zero()))
                .collect();
            for k in 0..count {
                if !first {
                    output.write_all(b",")?;
                }
                first = false;
                output.write_all(b"[")?;
                for (ai, p) in adjusted.iter().enumerate() {
                    if ai > 0 {
                        output.write_all(b",")?;
                    }
                    if is_zero[ai] {
                        output.write_all(b"\"0\"")?;
                    } else {
                        let value = -grid.eval_scaled(k, p);
                        require(value.is_finite(), "constraint coefficient overflow")?;
                        output.write_all(b"\"")?;
                        value.write_decimal(output)?;
                        output.write_all(b"\"")?;
                    }
                }
                output.write_all(b"]")?;
            }
        }
    }
    output.write_all(b"]}\n")?;
    Ok((count, metadata.unwrap()))
}
