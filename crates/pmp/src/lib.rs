//! Polynomial matrix programs to canonical binary `.sdpxb` (v1.0) files.
//!
//! Adapted from SDPB 3.1.0 pmp2sdp (MIT); see provenance/SDPB-LICENSE.
//! Supports binary `.pmpb` (v1.0) plus external SDPB `.json` and `.xml` inputs,
//! emitting compact canonical binary `.sdpxb` (v1.0) without decimal intermediates.
mod numeric;
pub use numeric::{Normalization, SampledColumns, SamplingGrid};
pub mod pmpb;
pub use pmpb::{BinaryPmp, BinaryPmpMatrix};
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
use std::{fs, path::Path, str::FromStr};

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
fn require(ok: bool, message: &str) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(message.into())
    }
}

/// Evaluate `work(index, &items[index])` across at most `workers` scoped
/// threads in longest-processing-time (LPT) order, returning outputs in
/// original input order `0..items.len()`.
pub(crate) fn parallel_lpt_map<Item: Sync, Out: Send>(
    items: &[Item],
    workers: usize,
    cost: impl Fn(&Item) -> usize,
    work: impl Fn(usize, &Item) -> Result<Out> + Sync,
) -> Result<Vec<Out>> {
    let used = workers.max(1).min(items.len().max(1));
    if used <= 1 {
        return items
            .iter()
            .enumerate()
            .map(|(i, item)| work(i, item))
            .collect();
    }
    let costs: Vec<usize> = items.iter().map(cost).collect();
    let mut order: Vec<usize> = (0..items.len()).collect();
    order.sort_unstable_by(|&a, &b| costs[b].cmp(&costs[a]));
    let next = std::sync::atomic::AtomicUsize::new(0);
    let order_ref = &order;
    let work_ref = &work;
    let mut results: Vec<(usize, Out)> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(used);
        for _ in 0..used {
            handles.push(scope.spawn(|| -> Result<Vec<_>> {
                let mut out = Vec::new();
                loop {
                    let slot = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(&idx) = order_ref.get(slot) else {
                        return Ok(out);
                    };
                    out.push((idx, work_ref(idx, &items[idx])?));
                }
            }));
        }
        let mut all = Vec::with_capacity(items.len());
        for handle in handles {
            all.extend(
                handle
                    .join()
                    .unwrap_or_else(|_| Err("conversion worker panicked".into()))?,
            );
        }
        Result::Ok(all)
    })?;
    results.sort_unstable_by_key(|(idx, _)| *idx);
    Ok(results.into_iter().map(|(_, out)| out).collect())
}
fn decimal<T: Scalar + FromStr>(s: &str) -> Result<T> {
    sdpx_arithmetic::sys::parse_finite_decimal(s, true).map_err(|e| format!("{e}: {s}").into())
}
fn numbers<T: Scalar + FromStr>(values: &[String]) -> Result<Vec<T>> {
    values.iter().map(|s| decimal(s)).collect()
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
    /// Read SDPB JSON or legacy XML. JSON numerical fields must be strings and
    /// the top-level JSON value must be an object (not a positional array).
    pub fn read(path: impl AsRef<Path>) -> Result<Self> {
        use std::io::BufRead;
        let path = path.as_ref();
        match path.extension().and_then(|v| v.to_str()) {
            Some("json") => {
                let mut reader = std::io::BufReader::with_capacity(4 << 20, fs::File::open(path)?);
                loop {
                    let buf = reader.fill_buf()?;
                    if buf.is_empty() {
                        return Err("empty JSON PMP input".into());
                    }
                    if let Some(pos) = buf.iter().position(|b| !matches!(b, b' ' | b'\t' | b'\r' | b'\n')) {
                        if buf[pos] != b'{' {
                            return Err("JSON PMP input must be a top-level object".into());
                        }
                        break;
                    }
                    let n = buf.len();
                    reader.consume(n);
                }
                Ok(serde_json::from_reader(reader)?)
            }
            Some("xml") => xml::read(std::io::BufReader::with_capacity(
                4 << 20,
                fs::File::open(path)?,
            )),
            _ => Err("PMP input must have a .json or .xml extension".into()),
        }
    }

    /// Convert at T's fixed precision directly into a canonical binary `.sdpxb` (v1.0) file.
    pub fn write_sdpxb<T: Scalar + FromStr>(&self, destination: impl AsRef<Path>) -> Result<()> {
        self.write_sdpxb_with_threads::<T>(destination, 1)
    }

    /// Convert independent blocks with at most `threads` workers and write directly
    /// to a canonical binary `.sdpxb` (v1.0) file. Output is bitwise identical across
    /// thread counts; existing destination paths are refused.
    pub fn write_sdpxb_with_threads<T: Scalar + FromStr>(
        &self,
        destination: impl AsRef<Path>,
        threads: usize,
    ) -> Result<()> {
        require(threads > 0, "threads must be positive")?;
        require(!self.matrices.is_empty(), "PMP must contain at least one matrix")?;
        let destination = destination.as_ref();
        require(!destination.exists(), "output path already exists")?;
        let (norm, prepared) =
            init_sdpxb_prep::<T>(&self.objective, self.normalization.as_deref(), false)?;
        let blocks = parallel_lpt_map(
            &self.matrices,
            threads,
            |m| {
                let dim = m.polynomials.len();
                let deg = m
                    .polynomials
                    .iter()
                    .flatten()
                    .flatten()
                    .map(|p| p.len().max(1))
                    .max()
                    .unwrap_or(1);
                dim.saturating_mul(dim).saturating_mul(deg)
            },
            |i, m| sample_block(m, &prepared, i),
        )?;
        write_sdpxb(&norm, &blocks, destination)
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
        let grid = rule(
            matrix.as_ref().unwrap_or(self),
            &self.polynomials,
            &obj.norm,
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
) -> Result<SamplingGrid<T>> {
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
    let grid = SamplingGrid::from_rule(points, scales, reduced_scalings, &basis, degree + 1)?;
    Ok(grid)
}

pub(crate) struct Prepared<T> {
    norm: Vec<T>,
    pivot: usize,
    /// Replace explicit sample points by the SDPB 3.1 rule (the CLI default).
    resample: bool,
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
    sample_columns::<T>(matrix, polynomials, &prepared.norm, prepared.pivot)
        .map_err(|e| format!("block {index}: {e}").into())
}

fn sample_columns<T: Scalar + FromStr>(
    m: &PolynomialMatrix,
    polynomials: &Polynomials,
    norm: &[T],
    pivot: usize,
) -> Result<SampledColumns<T>> {
    let dim = polynomials.len();
    let grid = rule(m, polynomials, norm)?;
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
    let mut p_buf: Vec<T> = Vec::with_capacity(count);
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
                p_buf.clear();
                for s in &v[i] {
                    p_buf.push(decimal::<T>(s)?);
                }
                if !norm[i].is_zero() {
                    if p_buf.len() < cp.len() {
                        p_buf.resize(cp.len(), T::zero());
                    }
                    let ni = norm[i];
                    for (a, &b) in p_buf.iter_mut().zip(cp) {
                        *a -= ni * b;
                    }
                }
                if !p_buf.iter().all(|x| x.is_zero()) {
                    for k in 0..count {
                        let value = -grid.eval_scaled(k, &p_buf);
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
