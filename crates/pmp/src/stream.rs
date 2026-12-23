//! Parallel PMP -> canonical `.sdpxb` (v1.0) file converter.
//!
//! Accepts binary `.pmpb` (v1.0) plus external SDPB `.xml` and `.json` inputs,
//! sampling all polynomial matrix blocks in parallel and writing a single compact
//! `.sdpxb` (v1.0) binary file without decimal intermediates.
use crate::{require, BinaryPmp, PolynomialMatrix, Result};
use sdpx_arithmetic::Scalar;
use serde::de::{DeserializeSeed, Error, IgnoredAny, MapAccess, SeqAccess, Visitor};
use std::{
    fmt,
    fs::File,
    io::BufReader,
    path::Path,
    str::FromStr,
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc::sync_channel,
        Arc, Mutex,
    },
};

#[derive(Debug, PartialEq)]
pub(crate) struct Header {
    pub objective: Vec<String>,
    pub normalization: Option<Vec<String>>,
    pub count: usize,
}

type Emit<'a> = Option<&'a mut dyn FnMut(PolynomialMatrix) -> Result<()>>;
struct Matrices<'a>(Emit<'a>);
impl<'de> DeserializeSeed<'de> for Matrices<'_> {
    type Value = usize;
    fn deserialize<D: serde::Deserializer<'de>>(
        self,
        d: D,
    ) -> std::result::Result<usize, D::Error> {
        d.deserialize_seq(self)
    }
}
impl<'de> Visitor<'de> for Matrices<'_> {
    type Value = usize;
    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("a polynomial matrix array")
    }
    fn visit_seq<A: SeqAccess<'de>>(mut self, mut seq: A) -> std::result::Result<usize, A::Error> {
        let mut count = 0usize;
        if let Some(emit) = &mut self.0 {
            while let Some(matrix) = seq.next_element::<PolynomialMatrix>()? {
                emit(matrix).map_err(A::Error::custom)?;
                count = count
                    .checked_add(1)
                    .ok_or_else(|| A::Error::custom("too many matrices"))?;
            }
        } else {
            while seq.next_element::<IgnoredAny>()?.is_some() {
                count = count
                    .checked_add(1)
                    .ok_or_else(|| A::Error::custom("too many matrices"))?;
            }
        }
        Ok(count)
    }
}
struct Program<'a>(Emit<'a>);
impl<'de> DeserializeSeed<'de> for Program<'_> {
    type Value = Header;
    fn deserialize<D: serde::Deserializer<'de>>(
        self,
        d: D,
    ) -> std::result::Result<Header, D::Error> {
        d.deserialize_map(self)
    }
}
impl<'de> Visitor<'de> for Program<'_> {
    type Value = Header;
    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("a polynomial matrix program")
    }
    fn visit_map<A: MapAccess<'de>>(mut self, mut map: A) -> std::result::Result<Header, A::Error> {
        let (mut objective, mut normalization, mut count) = (None, None, None);
        while let Some(key) = map.next_key::<String>()? {
            match key.as_str() {
                "objective" => {
                    if objective.is_some() {
                        return Err(A::Error::duplicate_field("objective"));
                    }
                    objective = Some(map.next_value()?);
                }
                "normalization" => {
                    if normalization.is_some() {
                        return Err(A::Error::duplicate_field("normalization"));
                    }
                    normalization = Some(map.next_value()?);
                }
                "PositiveMatrixWithPrefactorArray" => {
                    if count.is_some() {
                        return Err(A::Error::duplicate_field(
                            "PositiveMatrixWithPrefactorArray",
                        ));
                    }
                    count = Some(map.next_value_seed(Matrices(self.0.take()))?);
                }
                _ => {
                    return Err(A::Error::unknown_field(
                        &key,
                        &[
                            "objective",
                            "normalization",
                            "PositiveMatrixWithPrefactorArray",
                        ],
                    ))
                }
            }
        }
        Ok(Header {
            objective: objective.ok_or_else(|| A::Error::missing_field("objective"))?,
            normalization: normalization.flatten(),
            count: count
                .ok_or_else(|| A::Error::missing_field("PositiveMatrixWithPrefactorArray"))?,
        })
    }
}
fn scan(path: &Path, emit: Emit<'_>) -> Result<Header> {
    let input = BufReader::with_capacity(4 << 20, File::open(path)?);
    match path.extension().and_then(|v| v.to_str()) {
        Some("xml") => crate::xml::scan(input, emit),
        Some("json") => {
            let mut d = serde_json::Deserializer::from_reader(input);
            let header = Program(emit).deserialize(&mut d)?;
            d.end()?;
            Ok(header)
        }
        _ => Err("PMP input must have a .pmpb, .json, or .xml extension".into()),
    }
}

/// Single-pass parallel XML -> `.sdpxb` (v1.0) conversion.
fn convert_xml_single_pass_sdpxb<T: Scalar + FromStr>(
    input: &Path,
    destination: &Path,
    threads: usize,
    resample: bool,
) -> Result<Option<(usize, usize)>> {
    let file = File::open(input)?;
    let prep_cell: std::sync::OnceLock<(crate::Normalization<T>, Arc<crate::Prepared<T>>)> =
        std::sync::OnceLock::new();
    let failed = AtomicBool::new(false);
    let (sender, receiver) = sync_channel::<(usize, Vec<u8>)>(threads.min(24).max(4));
    let receiver = Arc::new(Mutex::new(receiver));

    std::thread::scope(|scope| -> Result<Option<(usize, usize)>> {
        let mut handles = Vec::new();
        let mut sender_opt = Some(sender);
        let mut index = 0usize;

        let mut on_objective = |objective: &[String]| -> Result<()> {
            let (norm, prep) = crate::init_sdpxb_prep::<T>(objective, None, resample)?;
            let prep = Arc::new(prep);
            if threads > 1 {
                for _ in 0..threads {
                    let rx = Arc::clone(&receiver);
                    let prep = Arc::clone(&prep);
                    let failed = &failed;
                    let handle = std::thread::Builder::new().spawn_scoped(
                        scope,
                        move || -> Result<Vec<(usize, crate::SampledColumns<T>)>> {
                            let mut completed = Vec::new();
                            loop {
                                let next = rx.lock().map_err(|_| "input queue poisoned")?.recv();
                                let Ok((idx, raw)) = next else {
                                    return Ok(completed);
                                };
                                let matrix = match crate::xml::parse_matrix_bytes(&raw) {
                                    Ok(m) => m,
                                    Err(error) => {
                                        failed.store(true, Ordering::Relaxed);
                                        return Err(error);
                                    }
                                };
                                drop(raw);
                                match crate::sample_block(&matrix, &prep, idx) {
                                    Ok(cols) => completed.push((idx, cols)),
                                    Err(error) => {
                                        failed.store(true, Ordering::Relaxed);
                                        return Err(error);
                                    }
                                }
                            }
                        },
                    )?;
                    handles.push(handle);
                }
            }
            let _ = prep_cell.set((norm, prep));
            Ok(())
        };

        let mut serial_completed: Vec<(usize, crate::SampledColumns<T>)> = Vec::new();
        let mut emit_raw = |raw: Vec<u8>| -> Result<()> {
            if threads == 1 {
                let (_, prep) = prep_cell.get().expect("objective initialized");
                let matrix = crate::xml::parse_matrix_bytes(&raw)?;
                drop(raw);
                serial_completed.push((index, crate::sample_block(&matrix, prep, index)?));
                index += 1;
                return Ok(());
            }
            require(!failed.load(Ordering::Relaxed), "conversion worker failed")?;
            sender_opt
                .as_ref()
                .expect("sender open")
                .send((index, raw))
                .map_err(|_| "conversion workers stopped")?;
            index += 1;
            Ok(())
        };

        let parsed = crate::xml::frame_blocks_single_pass(file, &mut on_objective, &mut emit_raw);
        drop(sender_opt.take());
        drop(receiver);
        let worker_results: Vec<_> = handles
            .into_iter()
            .map(|h| {
                h.join()
                    .unwrap_or_else(|_| Err("conversion worker panicked".into()))
            })
            .collect();
        let Some(count) = parsed? else {
            return Ok(None);
        };
        let mut completed = if threads == 1 {
            serial_completed
        } else {
            worker_results
                .into_iter()
                .collect::<Result<Vec<_>>>()?
                .into_iter()
                .flatten()
                .collect()
        };
        require(
            completed.len() == count,
            "matrix count changed while reading input",
        )?;
        completed.sort_unstable_by_key(|(idx, _)| *idx);
        let blocks: Vec<_> = completed.into_iter().map(|(_, cols)| cols).collect();
        let (norm, _) = prep_cell.get().expect("objective initialized");
        crate::write_sdpxb::<T>(norm, &blocks, destination)?;
        Ok(Some((count, threads.min(count.max(1)))))
    })
}

/// Convert a `.pmpb` (v1.0), `.json`, or `.xml` PMP file directly to canonical
/// binary `.sdpxb` (v1.0). Returns `(num_blocks, workers_used)`.
pub fn convert_file<T: Scalar + FromStr>(
    input: impl AsRef<Path>,
    destination: impl AsRef<Path>,
    threads: usize,
    resample: bool,
) -> Result<(usize, usize)> {
    let (input, destination) = (input.as_ref(), destination.as_ref());
    require(!destination.exists(), "output path already exists")?;
    if input.extension().and_then(|v| v.to_str()) == Some("pmpb") {
        let pmp = BinaryPmp::<T>::read_file(input)?;
        return pmp.write_sdpxb(destination, threads);
    }
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    let workers = if threads > 0 { threads } else { cores }.max(1);
    if input.extension().and_then(|v| v.to_str()) == Some("xml") {
        if let Some(done) =
            convert_xml_single_pass_sdpxb::<T>(input, destination, workers, resample)?
        {
            return Ok(done);
        }
    }
    let mut matrices = Vec::new();
    let mut collect = |matrix: PolynomialMatrix| {
        matrices.push(matrix);
        Ok(())
    };
    let header = scan(input, Some(&mut collect))?;
    require(!matrices.is_empty(), "PMP must contain at least one matrix")?;
    let (norm, prepared) = crate::init_sdpxb_prep::<T>(
        &header.objective,
        header.normalization.as_deref(),
        resample,
    )?;
    let used_workers = workers.min(matrices.len());
    let blocks: Vec<crate::SampledColumns<T>> = if used_workers <= 1 {
        matrices
            .iter()
            .enumerate()
            .map(|(i, m)| crate::sample_block(m, &prepared, i))
            .collect::<Result<Vec<_>>>()?
    } else {
        // Longest-processing-time (LPT) order avoids straggler tail latency
        // when large dim×dim blocks sit near the end of the input file.
        let costs: Vec<usize> = matrices
            .iter()
            .map(|m| {
                let d = m.polynomials.len();
                let max_deg = m
                    .polynomials
                    .iter()
                    .flatten()
                    .flatten()
                    .map(|p| p.len().max(1))
                    .max()
                    .unwrap_or(1);
                d * d * max_deg
            })
            .collect();
        let mut order: Vec<usize> = (0..matrices.len()).collect();
        order.sort_unstable_by(|&a, &b| costs[b].cmp(&costs[a]));
        let next = std::sync::atomic::AtomicUsize::new(0);
        let matrices_ref = &matrices;
        let order_ref = &order;
        let prep_ref = &prepared;
        let mut results: Vec<(usize, crate::SampledColumns<T>)> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(used_workers);
            for _ in 0..used_workers {
                handles.push(scope.spawn(|| -> Result<Vec<_>> {
                    let mut out = Vec::new();
                    loop {
                        let k = next.fetch_add(1, Ordering::Relaxed);
                        let Some(&i) = order_ref.get(k) else {
                            return Ok(out);
                        };
                        out.push((i, crate::sample_block(&matrices_ref[i], prep_ref, i)?));
                    }
                }));
            }
            let mut all = Vec::with_capacity(matrices_ref.len());
            for h in handles {
                all.extend(
                    h.join()
                        .unwrap_or_else(|_| Err("conversion worker panicked".into()))?,
                );
            }
            Result::Ok(all)
        })?;
        results.sort_unstable_by_key(|(i, _)| *i);
        results.into_iter().map(|(_, cols)| cols).collect()
    };
    // Release raw polynomial string DOM before serializing the binary `.sdpxb`.
    drop(matrices);
    let count = blocks.len();
    crate::write_sdpxb::<T>(&norm, &blocks, destination)?;
    Ok((count, used_workers))
}
