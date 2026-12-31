//! Polynomial matrix programs to canonical binary `.sdpxb` (v1.0) files.
//!
//! Adapted from SDPB 3.1.0 pmp2sdp (MIT); see provenance/SDPB-LICENSE.
//! Supports binary `.pmpb` (v1.0) plus external SDPB `.json` and `.xml` inputs,
//! emitting compact canonical binary `.sdpxb` (v1.0) without decimal intermediates.
pub mod encoding;
pub use encoding::EncodingRule;
mod numeric;
pub use numeric::{Normalization, SampledColumns, SamplingGrid};
pub mod pmpb;
pub use pmpb::{BinaryPmp, BinaryPmpMatrix};
mod resample;
mod sampling;
mod sdpxb;
pub use sdpxb::{write_sdpxb, write_sdpxb_with_meta};
mod stream;
pub use stream::{convert_file, convert_file_with_options, ConvertOptions};
pub mod working_basis;
pub use working_basis::{BlockRecord, FrameMeta, ProblemRecord, WorkingBasis};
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
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum PolynomialBasis {
    #[default]
    Monomial,
    Chebyshev,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct Domain {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interval: Option<[String; 2]>,
    #[serde(default)]
    pub polynomial_basis: PolynomialBasis,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct PolynomialMatrix {
    #[serde(default)]
    pub polynomials: Polynomials,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sampled_values: Option<Polynomials>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub num_sample_points: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub domain: Option<Domain>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_num_poles: Option<usize>,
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
                let grid = m.sampled_values.as_ref().unwrap_or(&m.polynomials);
                let dim = grid.len();
                let deg = grid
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
        let src = matrix.as_ref().unwrap_or(self);
        let (grid, _poles, _is_interval) = build_block_grid(src, self, &obj.norm)?;
        if let Some(sv) = &self.sampled_values {
            let dim = sv.len();
            let mut entries = Vec::with_capacity(dim * (dim + 1) / 2);
            for j in 0..dim {
                for row in &sv[..=j] {
                    entries.push(
                        row[j]
                            .iter()
                            .map(|s| numbers::<T>(s))
                            .collect::<Result<Vec<_>>>()?,
                    );
                }
            }
            return grid.sample_values(dim, obj, |i, j, k| &entries[j * (j + 1) / 2 + i][k]);
        }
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
    if matrix.sampled_values.is_some()
        || matrix.domain.as_ref().and_then(|d| d.interval.as_ref()).is_some()
    {
        return Ok(None);
    }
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

/// Apply optional `maxNumPoles` reduction by keeping up to `max_poles` rightmost
/// (least negative) poles of `pref`.
fn apply_max_num_poles<T: Scalar>(pref: &Damped<T>, max_poles: usize) -> Damped<T> {
    if pref.poles.len() <= max_poles {
        return Damped {
            constant: pref.constant,
            base: pref.base,
            poles: pref.poles.clone(),
        };
    }
    let mut sorted = pref.poles.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let keep = sorted.split_off(sorted.len() - max_poles);
    Damped {
        constant: pref.constant,
        base: pref.base,
        poles: keep,
    }
}

/// Validate a block (`polynomials` OR `sampledValues`, half-line OR closed interval)
/// and construct its `SamplingGrid`, returning `(grid, reduced_poles, is_interval)`.
pub(crate) fn build_block_grid<T: Scalar + FromStr>(
    m: &PolynomialMatrix,
    data: &PolynomialMatrix,
    norm: &[T],
) -> Result<(SamplingGrid<T>, Vec<T>, bool)> {
    let has_polys = !data.polynomials.is_empty();
    let has_sv = data.sampled_values.is_some();
    require(
        has_polys ^ has_sv,
        "matrix must supply exactly one of polynomials or sampledValues",
    )?;

    let interval_bounds: Option<(T, T)> = match &data.domain {
        Some(dom) => match &dom.interval {
            Some([a_s, b_s]) => {
                let a = decimal::<T>(a_s)?;
                let b = decimal::<T>(b_s)?;
                require(a.is_finite() && b.is_finite() && a < b, "closed interval requires a < b")?;
                Some((a, b))
            }
            None => {
                require(
                    dom.polynomial_basis == PolynomialBasis::Monomial,
                    "chebyshev polynomialBasis requires domain.interval",
                )?;
                None
            }
        },
        None => None,
    };
    let use_chebyshev = data
        .domain
        .as_ref()
        .is_some_and(|d| d.polynomial_basis == PolynomialBasis::Chebyshev);

    let (dim, degree, count_from_data) = if let Some(sv) = &data.sampled_values {
        let dim = sv.len();
        require(
            dim > 0 && sv.iter().all(|row| row.len() == dim),
            "sampledValues matrix must be nonempty and square",
        )?;
        let mut inferred_k = data
            .sample_points
            .as_ref()
            .map(Vec::len)
            .or(data.num_sample_points);
        if let (Some(sp), Some(nk)) = (&data.sample_points, data.num_sample_points) {
            require(
                sp.len() == nk,
                "samplePoints length differs from numSamplePoints",
            )?;
        }
        for row in sv {
            for vector in row {
                require(
                    vector.len() == norm.len(),
                    "sampledValues vector and objective lengths differ",
                )?;
                for vals in vector {
                    if !vals.is_empty() {
                        if let Some(k) = inferred_k {
                            require(vals.len() == k, "inconsistent sampledValues vector length")?;
                        } else {
                            inferred_k = Some(vals.len());
                        }
                    }
                }
            }
        }
        for r in 0..dim {
            for c in 0..r {
                let (a, b) = (&sv[r][c], &sv[c][r]);
                if a != b {
                    for (a, b) in a.iter().zip(b) {
                        require(a.len() == b.len(), "sampledValues matrix must be symmetric")?;
                        for (a, b) in a.iter().zip(b) {
                            require(
                                decimal::<T>(a)? == decimal::<T>(b)?,
                                "sampledValues matrix must be symmetric",
                            )?;
                        }
                    }
                }
            }
        }
        let k = inferred_k.ok_or("could not determine sample count for sampledValues block")?;
        require(k > 0, "sample count must be positive")?;
        (dim, k - 1, k)
    } else {
        let polynomials = &data.polynomials;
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
        (dim, degree, degree + 1)
    };

    // Closed-interval branch (Markov-Lukacs SOS + 2-pass MGS basis).
    if let Some((a, b)) = interval_bounds {
        require(
            m.reduced_prefactor.is_none() && data.max_num_poles.is_none(),
            "reducedPrefactor and maxNumPoles are not supported on closed intervals",
        )?;
        let count = count_from_data;
        let points = match &m.sample_points {
            Some(v) => numbers::<T>(v)?,
            None => sampling::chebyshev_interval_points(count, a, b)?,
        };
        require(
            points.len() == count && points.iter().all(|&x| x >= a && x <= b),
            "interval sample points must lie inside [a, b] and match degree",
        )?;
        // Verify distinctness while preserving caller order (important for sampledValues).
        let mut sorted_pts = points.clone();
        sorted_pts.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
        require(
            sorted_pts.windows(2).all(|w| w[0] < w[1]),
            "interval sample points must be distinct",
        )?;

        // Always validate closed-interval prefactor pole locations and sign parity,
        // even when explicit sampleScalings are supplied.
        let validated_interval_pf = match &m.prefactor {
            Some(pf) => Some(Damped::<T>::read_interval(pf, a, b)?),
            None => None,
        };
        let scales = match &m.sample_scalings {
            Some(v) => numbers::<T>(v)?,
            None => match &validated_interval_pf {
                Some(damped) => damped.scalings_interval(&points)?,
                None => {
                    // Equilibrated default scalings: 1 / max(S_k, S_max * sqrt(eps)).
                    let mut s_max_k = vec![T::zero(); count];
                    let u_coords: Vec<T> = points
                        .iter()
                        .map(|&x| sampling::interval_map_u(x, a, b))
                        .collect();
                    if let Some(sv) = &data.sampled_values {
                        for c_idx in 0..dim {
                            for r_idx in 0..=c_idx {
                                for comp in &sv[r_idx][c_idx] {
                                    if comp.is_empty() {
                                        continue;
                                    }
                                    for (k, s_str) in comp.iter().enumerate() {
                                        let v = decimal::<T>(s_str)?.abs();
                                        if v > s_max_k[k] {
                                            s_max_k[k] = v;
                                        }
                                    }
                                }
                            }
                        }
                    } else {
                        for c_idx in 0..dim {
                            for r_idx in 0..=c_idx {
                                for poly in &data.polynomials[r_idx][c_idx] {
                                    let coeff = numbers::<T>(poly)?;
                                    for k in 0..count {
                                        let val = if use_chebyshev {
                                            sampling::evaluate_chebyshev(&coeff, u_coords[k])
                                        } else {
                                            sampling::evaluate(&coeff, points[k])
                                        }
                                        .abs();
                                        if val > s_max_k[k] {
                                            s_max_k[k] = val;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    let global_max = s_max_k.iter().copied().fold(T::zero(), Scalar::max);
                    if global_max.is_zero() {
                        vec![T::one(); count]
                    } else {
                        let floor = global_max * T::epsilon().sqrt();
                        s_max_k
                            .into_iter()
                            .map(|sk| T::one() / sk.max(floor))
                            .collect()
                    }
                }
            },
        };
        if let Some(rs) = &m.reduced_sample_scalings {
            let parsed_rs = numbers::<T>(rs)?;
            require(
                parsed_rs == scales,
                "interval reducedSampleScalings must equal sampleScalings",
            )?;
        }
        require(
            scales.len() == count && scales.iter().all(|&v| v > T::zero() && v.is_finite()),
            "interval sample scalings must be positive and match sample points",
        )?;

        let effective_degree = count - 1;
        let sizes = [effective_degree / 2 + 1, (effective_degree + 1) / 2];
        let measures = sampling::interval_sos_weights(&points, &scales, a, b);
        let u_coords: Vec<T> = points
            .iter()
            .map(|&x| sampling::interval_map_u(x, a, b))
            .collect();
        let supplied = [
            m.bilinear_basis_even.as_ref().or(m.bilinear_basis.as_ref()),
            m.bilinear_basis_odd.as_ref().or(m.bilinear_basis.as_ref()),
        ];
        let bases = if supplied.iter().all(Option::is_none) {
            sampling::sample_orthonormal_basis_mgs(&u_coords, &measures, sizes)?
        } else {
            let mut out = [Vec::new(), Vec::new()];
            for parity in 0..2 {
                if sizes[parity] == 0 {
                    continue;
                }
                let input =
                    supplied[parity].ok_or("both bilinear basis parities must be supplied")?;
                require(
                    input.len() >= sizes[parity],
                    "bilinear basis has too few polynomials",
                )?;
                let mut polys = Vec::with_capacity(sizes[parity]);
                for (j, poly) in input.iter().take(sizes[parity]).enumerate() {
                    let mut coeff = numbers::<T>(poly)?;
                    while coeff.len() > j + 1 && coeff.last() == Some(&T::zero()) {
                        coeff.pop();
                    }
                    require(
                        coeff.len() == j + 1 && coeff[j] != T::zero(),
                        "bilinear polynomial j must have degree j",
                    )?;
                    polys.push(coeff);
                }
                let mut col_major = Vec::with_capacity(count * sizes[parity]);
                for k in 0..count {
                    let sc = measures[parity][k].sqrt();
                    for poly in &polys {
                        let ev = if use_chebyshev {
                            sampling::evaluate_chebyshev(poly, u_coords[k])
                        } else {
                            sampling::evaluate(poly, points[k])
                        };
                        let v = sc * ev;
                        require(v.is_finite(), "interval sampled basis overflow")?;
                        col_major.push(v);
                    }
                }
                out[parity] = col_major;
            }
            out
        };
        let cheb = if use_chebyshev { Some((a, b)) } else { None };
        let grid = SamplingGrid::from_sampled_bases(points, scales, None, bases, degree + 1, cheb)?;
        return Ok((grid, Vec::new(), true));
    }

    // Half-line branch `[0, +infty)`.
    let prefactor = Damped::<T>::read(m.prefactor.as_ref(), degree)?;
    require(
        m.reduced_prefactor.is_none() || m.prefactor.is_some(),
        "reducedPrefactor requires prefactor",
    )?;
    let reduced_owned = if let Some(rp) = m.reduced_prefactor.as_ref() {
        let mut parsed = Damped::read(Some(rp), degree)?;
        if let Some(max_poles) = data.max_num_poles {
            if max_poles < parsed.poles.len() {
                if has_sv {
                    return Err("maxNumPoles cannot drop poles from a sampledValues block".into());
                }
                parsed = apply_max_num_poles(&parsed, max_poles);
            }
        }
        Some(parsed)
    } else if let Some(max_poles) = data.max_num_poles {
        if max_poles < prefactor.poles.len() {
            if has_sv {
                return Err("maxNumPoles cannot drop poles from a sampledValues block".into());
            }
            Some(apply_max_num_poles(&prefactor, max_poles))
        } else {
            None
        }
    } else {
        None
    };
    let reduced = reduced_owned.as_ref().unwrap_or(&prefactor);
    let count = if has_sv {
        count_from_data
    } else {
        (degree + 1)
            .checked_add(reduced.poles.len())
            .and_then(|n| n.checked_sub(prefactor.poles.len()))
            .ok_or("invalid reduced sample count")?
    };
    require(count > 0, "reduced sample count must be positive")?;
    let points = match &m.sample_points {
        Some(v) => numbers(v)?,
        None => sampling::points(count, reduced)?,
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
        None if reduced_owned.is_some() => Some(reduced.scalings(&points)?),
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
    let reduced_poles = reduced.poles.clone();
    let grid = SamplingGrid::from_rule(points, scales, reduced_scalings, &basis, degree + 1)?;
    Ok((grid, reduced_poles, false))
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
    let resampled =
        sampling_source(matrix, prepared.resample).map_err(|e| format!("block {index}: {e}"))?;
    let src = resampled.as_ref().unwrap_or(matrix);
    sample_columns::<T>(src, matrix, &prepared.norm, prepared.pivot)
        .map_err(|e| format!("block {index}: {e}").into())
}

/// Sample one block returning `(columns, grid, reduced_poles, is_interval)`.
/// When `unnormalized == true`, component 0 goes into `c` and `-component[1..]`
/// go into `b` (matching SDPB's `component_sample` convention for `WorkingBasis`).
pub(crate) fn sample_block_detailed<T: Scalar + FromStr>(
    matrix: &PolynomialMatrix,
    norm: &[T],
    pivot: usize,
    resample: bool,
    unnormalized: bool,
    index: usize,
) -> Result<(SampledColumns<T>, SamplingGrid<T>, Vec<T>, bool)> {
    let resampled =
        sampling_source(matrix, resample).map_err(|e| format!("block {index}: {e}"))?;
    let src = resampled.as_ref().unwrap_or(matrix);
    let (grid, poles, is_interval) =
        build_block_grid(src, matrix, norm).map_err(|e| format!("block {index}: {e}"))?;
    let cols = if unnormalized {
        let mut fake_norm = vec![T::zero(); norm.len()];
        fake_norm[0] = T::one();
        let fake_obj = Normalization::new(&vec![T::zero(); norm.len()], fake_norm, Some(0))?;
        sample_columns_on_grid(matrix, &grid, &fake_obj.norm, 0)
            .map_err(|e| format!("block {index}: {e}"))?
    } else {
        sample_columns_on_grid(matrix, &grid, norm, pivot)
            .map_err(|e| format!("block {index}: {e}"))?
    };
    Ok((cols, grid, poles, is_interval))
}

fn sample_columns<T: Scalar + FromStr>(
    m: &PolynomialMatrix,
    data: &PolynomialMatrix,
    norm: &[T],
    pivot: usize,
) -> Result<SampledColumns<T>> {
    let (grid, _poles, _is_interval) = build_block_grid(m, data, norm)?;
    sample_columns_on_grid(data, &grid, norm, pivot)
}

fn sample_columns_on_grid<T: Scalar + FromStr>(
    data: &PolynomialMatrix,
    grid: &SamplingGrid<T>,
    norm: &[T],
    pivot: usize,
) -> Result<SampledColumns<T>> {
    let count = grid.points.len();
    let width = norm.len() - 1;
    let inverse = T::one() / norm[pivot];
    if let Some(sv) = &data.sampled_values {
        let dim = sv.len();
        let total_cols = dim * (dim + 1) / 2 * count;
        let mut c_out = Vec::with_capacity(total_cols);
        let mut b_out: Vec<Vec<(usize, T)>> = (0..total_cols).map(|_| Vec::new()).collect();
        let mut cp = vec![T::zero(); count];
        let mut col_base = 0usize;
        for col in 0..dim {
            for row in sv.iter().take(col + 1) {
                let v = &row[col];
                let cp_empty = v[pivot].is_empty();
                if cp_empty {
                    cp.fill(T::zero());
                } else {
                    for (k, s) in v[pivot].iter().enumerate() {
                        cp[k] = decimal::<T>(s)? * inverse;
                    }
                }
                for k in 0..count {
                    let val = if cp_empty {
                        T::zero()
                    } else {
                        grid.scales[k] * cp[k]
                    };
                    require(val.is_finite(), "constraint constant overflow")?;
                    c_out.push(val);
                }
                let mut eq_row = 0usize;
                for i in 0..norm.len() {
                    if i == pivot {
                        continue;
                    }
                    let vi_empty = v[i].is_empty();
                    if !(vi_empty && (cp_empty || norm[i].is_zero())) {
                        let ni = norm[i];
                        for k in 0..count {
                            let vik = if vi_empty {
                                T::zero()
                            } else {
                                decimal::<T>(&v[i][k])?
                            };
                            let val = -(grid.scales[k] * (vik - ni * cp[k]));
                            require(val.is_finite(), "constraint coefficient overflow")?;
                            if !val.is_zero() {
                                b_out[col_base + k].push((eq_row, val));
                            }
                        }
                    }
                    eq_row += 1;
                }
                col_base += count;
            }
        }
        return Ok(SampledColumns {
            dim,
            points: count,
            width,
            c: c_out,
            b: b_out,
            bases: grid.bases.clone(),
        });
    }
    let polynomials = &data.polynomials;
    let dim = polynomials.len();
    let total_cols = dim * (dim + 1) / 2 * count;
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
        bases: grid.bases.clone(),
    })
}
