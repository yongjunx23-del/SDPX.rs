//! Parallel PMP -> canonical `.sdpxb` (v1.0) file converter.
//!
//! Accepts binary `.pmpb` (v1.0) plus external SDPB `.xml` and `.json` inputs,
//! sampling all polynomial matrix blocks in parallel and writing a single compact
//! `.sdpxb` (v1.0) binary file without decimal intermediates.
use crate::{require, BinaryPmp, PolynomialMatrix, PolynomialMatrixProgram, Result};
use sdpx_arithmetic::Scalar;
use std::{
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

fn load_program(path: &Path) -> Result<(Vec<String>, Option<Vec<String>>, Vec<PolynomialMatrix>)> {
    match path.extension().and_then(|v| v.to_str()) {
        Some("json") => {
            let pmp = PolynomialMatrixProgram::read(path)?;
            Ok((pmp.objective, pmp.normalization, pmp.matrices))
        }
        Some("xml") => {
            let mut matrices = Vec::new();
            let mut collect = |matrix: PolynomialMatrix| {
                matrices.push(matrix);
                Ok(())
            };
            let input = BufReader::with_capacity(4 << 20, File::open(path)?);
            let header = crate::xml::scan(input, Some(&mut collect))?;
            Ok((header.objective, header.normalization, matrices))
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
    let mut receiver_opt = Some(Arc::new(Mutex::new(receiver)));

    std::thread::scope(|scope| -> Result<Option<(usize, usize)>> {
        let mut handles = Vec::new();
        let mut sender_opt = Some(sender);
        let mut index = 0usize;

        let mut on_objective = |objective: &[String]| -> Result<()> {
            let (norm, prep) = crate::init_sdpxb_prep::<T>(objective, None, resample)?;
            let prep = Arc::new(prep);
            if threads > 1 {
                // Relinquish the producer's handle to `receiver` as soon as
                // workers are spawned so that if every worker exits on error
                // or panic, the channel disconnects immediately and any
                // blocked `sender.send(...)` wakes with `Err` instead of
                // deadlocking.
                let rx_shared = receiver_opt
                    .take()
                    .ok_or("duplicate objective in XML stream")?;
                for _ in 0..threads {
                    let rx = Arc::clone(&rx_shared);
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
                drop(rx_shared);
            } else {
                drop(receiver_opt.take());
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
        drop(receiver_opt.take());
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
    let (objective, normalization, matrices) = load_program(input)?;
    require(!matrices.is_empty(), "PMP must contain at least one matrix")?;
    let (norm, prepared) =
        crate::init_sdpxb_prep::<T>(&objective, normalization.as_deref(), resample)?;
    let used_workers = workers.min(matrices.len());
    let blocks = crate::parallel_lpt_map(
        &matrices,
        used_workers,
        |m| {
            let d = m.polynomials.len();
            let max_deg = m
                .polynomials
                .iter()
                .flatten()
                .flatten()
                .map(|p| p.len().max(1))
                .max()
                .unwrap_or(1);
            d.saturating_mul(d).saturating_mul(max_deg)
        },
        |i, m| crate::sample_block(m, &prepared, i),
    )?;
    // Release raw polynomial string DOM before serializing the binary `.sdpxb`.
    drop(matrices);
    let count = blocks.len();
    crate::write_sdpxb::<T>(&norm, &blocks, destination)?;
    Ok((count, used_workers))
}
