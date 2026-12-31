//! Parallel PMP -> canonical `.sdpxb` (v1.0) file converter.
//!
//! Accepts binary `.pmpb` (v1.0) plus external SDPB `.xml` and `.json` inputs,
//! sampling all polynomial matrix blocks in parallel and writing a single compact
//! `.sdpxb` (v1.0) binary file without decimal intermediates.
use crate::{
    encoding::{interpolate_to_encoding_points, pole_quadrature_encoding_points, EncodingRule},
    require,
    working_basis::{
        apply_working_basis_to_block, balance_encoding_scalings, build_working_basis,
        sha256_scalars, BlockRecord, FrameMeta, ProblemRecord, WorkingBasis,
    },
    BinaryPmp, Normalization, PolynomialMatrix, PolynomialMatrixProgram, Result,
};
use sdpx_arithmetic::Scalar;
use std::{
    fs::File,
    io::BufReader,
    path::{Path, PathBuf},
    str::FromStr,
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc::sync_channel,
        Arc, Mutex,
    },
};

/// Conversion options for `convert_file_with_options`, supporting SDPB
/// `experimental-cpu` two-set encoding (`poleQuadrature`) and working-basis framing.
#[derive(Clone, Debug)]
pub struct ConvertOptions {
    pub threads: usize,
    pub resample: bool,
    pub encoding_rule: EncodingRule,
    pub encoding_extra_precision: usize,
    pub working_basis_precision: Option<usize>,
    pub working_basis_from: Option<PathBuf>,
    pub working_basis_extra_precision: usize,
    pub start_measure_exponent: f64,
    pub pmp_precision: Option<usize>,
}

impl Default for ConvertOptions {
    fn default() -> Self {
        Self {
            threads: 0,
            resample: true,
            encoding_rule: EncodingRule::SamplePoints,
            encoding_extra_precision: 128,
            working_basis_precision: None,
            working_basis_from: None,
            working_basis_extra_precision: 128,
            start_measure_exponent: 0.5,
            pmp_precision: None,
        }
    }
}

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
    convert_file_with_options::<T>(
        input,
        destination,
        &ConvertOptions {
            threads,
            resample,
            ..Default::default()
        },
    )
}

/// Convert a PMP file to `.sdpxb` with full `poleQuadrature`, working-basis
/// framing, closed-interval Chebyshev, `sampledValues`, and `ProblemRecord` support.
pub fn convert_file_with_options<T: Scalar + FromStr>(
    input: impl AsRef<Path>,
    destination: impl AsRef<Path>,
    opts: &ConvertOptions,
) -> Result<(usize, usize)> {
    let (input, destination) = (input.as_ref(), destination.as_ref());
    require(!destination.exists(), "output path already exists")?;
    require(
        opts.start_measure_exponent.is_finite()
            && opts.start_measure_exponent >= 0.0
            && opts.start_measure_exponent <= 1.0,
        "start_measure_exponent must lie in [0, 1]",
    )?;
    if let Some(q_prec) = opts.working_basis_precision {
        require(
            q_prec >= 64 && q_prec <= T::precision_bits(),
            "working_basis_precision must lie in [64, active conversion precision]",
        )?;
    }
    let need_frame_pre = opts.working_basis_precision.is_some() || opts.working_basis_from.is_some();
    let basis_path = destination.with_extension("basis.json");
    if need_frame_pre {
        require(
            !basis_path.exists(),
            "working basis sidecar path already exists; refusing to overwrite",
        )?;
    }
    let use_advanced = opts.encoding_rule != EncodingRule::SamplePoints
        || opts.working_basis_precision.is_some()
        || opts.working_basis_from.is_some();
    if input.extension().and_then(|v| v.to_str()) == Some("pmpb") {
        require(
            !use_advanced,
            "encoding-points and working-basis framing require .json or .xml input",
        )?;
        let pmp = BinaryPmp::<T>::read_file(input)?;
        return pmp.write_sdpxb(destination, opts.threads);
    }
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    let workers = if opts.threads > 0 { opts.threads } else { cores }.max(1);
    if !use_advanced && input.extension().and_then(|v| v.to_str()) == Some("xml") {
        if let Some(done) =
            convert_xml_single_pass_sdpxb::<T>(input, destination, workers, opts.resample)?
        {
            return Ok(done);
        }
    }
    let (objective, normalization, matrices) = load_program(input)?;
    require(!matrices.is_empty(), "PMP must contain at least one matrix")?;
    let (orig_norm, _prepared) =
        crate::init_sdpxb_prep::<T>(&objective, normalization.as_deref(), opts.resample)?;
    let obj_vals: Vec<T> = objective
        .iter()
        .map(|s| crate::decimal::<T>(s))
        .collect::<Result<Vec<_>>>()?;
    let is_feasibility = obj_vals.iter().all(|v| v.is_zero());
    let used_workers = workers.min(matrices.len());
    let need_frame = opts.working_basis_precision.is_some() || opts.working_basis_from.is_some();

    let block_cost = |m: &PolynomialMatrix| {
        let src = m.sampled_values.as_ref().unwrap_or(&m.polynomials);
        let d = src.len();
        let max_deg = src
            .iter()
            .flatten()
            .flatten()
            .map(|p| p.len().max(1))
            .max()
            .unwrap_or(1);
        d.saturating_mul(d).saturating_mul(max_deg)
    };

    // Sample every block (unnormalized when building/applying a working basis).
    let sampled = crate::parallel_lpt_map(
        &matrices,
        used_workers,
        block_cost,
        |i, m| {
            let (mut cols, grid, poles, is_interval) = crate::sample_block_detailed::<T>(
                m,
                &orig_norm.norm,
                orig_norm.pivot,
                opts.resample,
                need_frame,
                i,
            )?;
            let mut enc_pts = grid.points_slice().to_vec();
            let mut enc_wts = grid.scales_slice().to_vec();
            let mut init_scale_log2 = 0i64;
            let mut digits_lost = 0.0_f64;

            if opts.encoding_rule == EncodingRule::PoleQuadrature
                && !is_interval
                && cols.points >= 2
            {
                let (ep, ew) = pole_quadrature_encoding_points::<T>(cols.points, &poles)?;
                let (reenc, lost, slog2) = interpolate_to_encoding_points(
                    &cols,
                    grid.points_slice(),
                    grid.reduced_scales_slice(),
                    &ep,
                    &ew,
                    opts.encoding_extra_precision,
                )?;
                cols = reenc;
                enc_pts = ep;
                enc_wts = ew;
                init_scale_log2 = slog2;
                digits_lost = lost;
            }
            let domain_str = if is_interval {
                "closedInterval".to_owned()
            } else {
                "halfLine".to_owned()
            };
            Ok((
                cols,
                enc_pts,
                enc_wts,
                init_scale_log2,
                digits_lost,
                domain_str,
                m.label.clone(),
            ))
        },
    )?;
    drop(matrices);

    if let Some(pmp_bits) = opts.pmp_precision {
        let out_bits = T::precision_bits();
        for (i, item) in sampled.iter().enumerate() {
            let lost_bits = (item.4 / std::f64::consts::LOG10_2).ceil() as usize;
            if out_bits + lost_bits > pmp_bits {
                return Err(format!(
                    "block {i}: encoding lost {lost_bits} bits, leaving fewer than {out_bits} bits from --pmp-precision {pmp_bits}"
                )
                .into());
            }
        }
    }

    let mut cols_vec = Vec::with_capacity(sampled.len());
    let mut enc_pts_vec = Vec::with_capacity(sampled.len());
    let mut enc_wts_vec = Vec::with_capacity(sampled.len());
    let mut scale_log2_vec = Vec::with_capacity(sampled.len());
    let mut domain_vec = Vec::with_capacity(sampled.len());
    let mut label_vec = Vec::with_capacity(sampled.len());
    for (c, ep, ew, sl, _dl, dom, lbl) in sampled {
        cols_vec.push(c);
        enc_pts_vec.push(ep);
        enc_wts_vec.push(ew);
        scale_log2_vec.push(sl);
        domain_vec.push(dom);
        label_vec.push(lbl);
    }

    let mut start_measure_factors: Vec<Vec<String>> = Vec::new();
    let (final_norm, final_blocks, frame_meta, basis_sha256) = if need_frame {
        // Optional feasibility start-measure scaling G^{-a} before working basis.
        if is_feasibility
            && opts.encoding_rule == EncodingRule::PoleQuadrature
            && opts.working_basis_from.is_none()
            && opts.start_measure_exponent > 0.0
        {
            for i in 0..cols_vec.len() {
                if domain_vec[i] == "halfLine" && cols_vec[i].points >= 2 {
                    let fac = balance_encoding_scalings(
                        &mut cols_vec[i],
                        &enc_pts_vec[i],
                        &mut enc_wts_vec[i],
                        &orig_norm.norm,
                        opts.start_measure_exponent,
                    )?;
                    start_measure_factors.push(fac.iter().map(Scalar::decimal_string).collect());
                } else {
                    start_measure_factors.push(Vec::new());
                }
            }
        }

        let mut wb = if let Some(donor) = &opts.working_basis_from {
            let mut loaded = WorkingBasis::<T>::read_sidecar(donor, None)?;
            // Always transform the CURRENT problem's normalization (never silently adopt donor's).
            let cur_work_norm = loaded.apply_transpose(&orig_norm.norm)?;
            let cur_work_pivot = (1..cur_work_norm.len()).fold(0, |k, i| {
                if cur_work_norm[i].abs() > cur_work_norm[k].abs() {
                    i
                } else {
                    k
                }
            });
            require(
                !cur_work_norm[cur_work_pivot].is_zero(),
                "donor working basis annihilates current normalization",
            )?;
            loaded.original_norm = orig_norm.norm.clone();
            loaded.original_pivot = orig_norm.pivot;
            loaded.working_norm = cur_work_norm;
            loaded.working_pivot = cur_work_pivot;
            loaded
        } else {
            let q_prec = opts.working_basis_precision.unwrap_or(T::precision_bits());
            build_working_basis(
                &cols_vec,
                &scale_log2_vec,
                is_feasibility,
                &orig_norm.norm,
                q_prec,
            )?
        };
        let working_obj = wb.apply_transpose(&obj_vals)?;
        let working_norm =
            Normalization::new(&working_obj, wb.working_norm.clone(), Some(wb.working_pivot))?;

        let transformed_with_loss = crate::parallel_lpt_map(
            &cols_vec,
            used_workers,
            |b| b.c.len(),
            |_i, blk| {
                apply_working_basis_to_block(
                    blk,
                    &wb,
                    &working_norm,
                    opts.working_basis_extra_precision,
                )
            },
        )?;
        let mut transformed = Vec::with_capacity(transformed_with_loss.len());
        let mut max_wb_lost = 0usize;
        for (tb, lost) in transformed_with_loss {
            max_wb_lost = max_wb_lost.max(lost);
            transformed.push(tb);
        }
        if let Some(pmp_bits) = opts.pmp_precision {
            let out_bits = T::precision_bits();
            if out_bits + max_wb_lost > pmp_bits {
                return Err(format!(
                    "working-basis transformation lost {max_wb_lost} bits, leaving fewer than {out_bits} bits from --pmp-precision {pmp_bits}"
                )
                .into());
            }
        }

        // Write sidecar ONLY after all transformations succeed; remove on binary write error.
        let basis_hash = wb.write_sidecar(&basis_path)?;
        wb.basis_sha256 = basis_hash.clone();

        let frame = FrameMeta {
            working_basis_file: basis_path
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| "working.basis.json".to_owned()),
            working_basis_sha256: basis_hash.clone(),
            q_precision: wb.q_precision,
            expected_digits_lost: wb.expected_digits_lost,
            original_pivot: wb.original_pivot,
            working_pivot: wb.working_pivot,
            original_normalization: wb.original_norm.iter().map(Scalar::decimal_string).collect(),
            working_normalization: wb.working_norm.iter().map(Scalar::decimal_string).collect(),
            initial_scale_log2: scale_log2_vec,
            start_measure_factors,
        };
        (working_norm, transformed, Some(frame), Some(basis_hash))
    } else {
        (orig_norm, cols_vec, None, None)
    };

    let emit_record = use_advanced
        || label_vec.iter().any(Option::is_some)
        || domain_vec.iter().any(|d| d != "halfLine");
    let problem_record = if emit_record {
        let block_records: Vec<BlockRecord> = (0..final_blocks.len())
            .map(|i| BlockRecord {
                index: i,
                label: label_vec[i].clone(),
                dim: final_blocks[i].dim,
                num_points: final_blocks[i].points,
                domain: domain_vec[i].clone(),
                sample_weight: if final_blocks[i].points == 1 {
                    enc_wts_vec[i].first().map(Scalar::decimal_string)
                } else {
                    None
                },
                sample_points_sha256: sha256_scalars(&enc_pts_vec[i]),
                sample_scalings_sha256: sha256_scalars(&enc_wts_vec[i]),
            })
            .collect();
        Some(ProblemRecord {
            schema: "sdpx.problem_record.v1".to_owned(),
            num_equalities: final_norm.rhs.len(),
            normalization_sha256: sha256_scalars(&final_norm.norm),
            working_basis_sha256: basis_sha256,
            encoding_rule: opts.encoding_rule.as_str().to_owned(),
            blocks: block_records,
        })
    } else {
        None
    };

    let count = final_blocks.len();
    let write_res = crate::write_sdpxb_with_meta::<T>(
        &final_norm,
        &final_blocks,
        destination,
        problem_record,
        frame_meta,
    );
    if write_res.is_err() && need_frame {
        let _ = std::fs::remove_file(&basis_path);
    }
    write_res?;
    Ok((count, used_workers))
}
