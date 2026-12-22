//! Bounded file conversion: scan the header, then feed one matrix per worker.
use crate::{require, write_block, write_output, PolynomialMatrix, Result};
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
        _ => Err("PMP input must have a .json or .xml extension".into()),
    }
}

/// Convert a JSON or XML file without retaining all its polynomial matrices.
/// A header scan supports any field order. The second pass feeds at most one
/// matrix per worker plus the reader's current matrix. Output matches the
/// in-memory API; errors join workers before removing this call's directory.
/// Returns the number of converted blocks and workers. `threads == 0` uses
/// the available cores whose largest-block workspace fits in half the memory
/// allocation (physical RAM capped by cgroups and PBS). With `resample`, blocks given as
/// explicit sample points and scalings (PyCFTBoot/SDPB.m XML) take the SDPB
/// 3.1 points and bases of their recovered prefactor instead.
/// Single-pass parallel XML conversion when `threads > 0` and `<objective>`
/// precedes `<polynomialVectorMatrices>` (standard SDPB XML layout). The reader
/// thread frames raw `<polynomialVectorMatrix>` byte blocks at multi-GB/s so
/// all worker threads run XML parsing + decimal conversion in parallel.
/// Returns `Ok(None)` if the XML uses an unusual layout so the caller falls
/// back transparently to the two-pass path.
fn convert_xml_single_pass<T: Scalar + FromStr>(
    input: &Path,
    destination: &Path,
    threads: usize,
    resample: bool,
) -> Result<Option<(usize, usize)>> {
    let file = File::open(input)?;
    let prepared_cell: std::sync::OnceLock<Arc<crate::Prepared<T>>> = std::sync::OnceLock::new();
    let failed = AtomicBool::new(false);
    let (sender, receiver) = sync_channel::<(usize, Vec<u8>)>(threads.min(24).max(4));
    let receiver = Arc::new(Mutex::new(receiver));
    let created_dir = AtomicBool::new(false);

    let res = std::thread::scope(|scope| -> Result<Option<(usize, usize)>> {
        let mut handles: Vec<
            std::thread::ScopedJoinHandle<'_, Result<Vec<(usize, serde_json::Value)>>>,
        > = Vec::new();
        let mut sender_opt = Some(sender);
        let mut index = 0usize;

        let mut on_objective = |objective: &[String]| -> Result<()> {
            let prep = Arc::new(crate::init_output::<T>(
                objective,
                None,
                destination,
                resample,
            )?);
            created_dir.store(true, Ordering::Relaxed);
            if threads > 1 {
                handles.reserve(threads);
                for _ in 0..threads {
                    let rx = Arc::clone(&receiver);
                    let prep = Arc::clone(&prep);
                    let failed = &failed;
                    let handle = std::thread::Builder::new().spawn_scoped(
                        scope,
                        move || -> Result<Vec<_>> {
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
                                match write_block(&matrix, &prep, idx, destination) {
                                    Ok(info) => completed.push(info),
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
            let _ = prepared_cell.set(prep);
            Ok(())
        };

        let mut serial_completed: Vec<(usize, serde_json::Value)> = Vec::new();
        let mut emit_raw = |raw: Vec<u8>| -> Result<()> {
            if threads == 1 {
                let prep = prepared_cell.get().expect("objective initialized");
                let matrix = crate::xml::parse_matrix_bytes(&raw)?;
                drop(raw);
                serial_completed.push(write_block(&matrix, prep, index, destination)?);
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
        // Drop the local Arc<Mutex<Receiver>> reference before joining workers.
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
        let metadata: Vec<_> = completed.into_iter().map(|(_, info)| info).collect();
        let prep = prepared_cell.get().expect("objective initialized");
        crate::finish_output::<T>(prep, false, &metadata, destination)?;
        Ok(Some((count, threads.min(count.max(1)))))
    });

    if res.is_err() && created_dir.load(Ordering::Relaxed) {
        let _ = std::fs::remove_dir_all(destination);
    }
    res
}

fn convert_xml_single_pass_sdpxb<T: Scalar + FromStr>(
    input: &Path,
    destination: &Path,
    threads: usize,
    resample: bool,
) -> Result<Option<(usize, usize)>> {
    require(!destination.exists(), "output path already exists")?;
    let file = File::open(input)?;
    let prep_cell: std::sync::OnceLock<(crate::Normalization<T>, Arc<crate::Prepared<T>>)> =
        std::sync::OnceLock::new();
    let failed = AtomicBool::new(false);
    let (sender, receiver) = sync_channel::<(usize, Vec<u8>)>(threads.min(24).max(4));
    let receiver = Arc::new(Mutex::new(receiver));

    std::thread::scope(|scope| -> Result<Option<(usize, usize)>> {
        let mut handles: Vec<
            std::thread::ScopedJoinHandle<'_, Result<Vec<(usize, crate::SampledColumns<T>)>>>,
        > = Vec::new();
        let mut sender_opt = Some(sender);
        let mut index = 0usize;

        let mut on_objective = |objective: &[String]| -> Result<()> {
            let (norm, prep) = crate::init_sdpxb_prep::<T>(objective, None, resample)?;
            let prep = Arc::new(prep);
            if threads > 1 {
                handles.reserve(threads);
                for _ in 0..threads {
                    let rx = Arc::clone(&receiver);
                    let prep = Arc::clone(&prep);
                    let failed = &failed;
                    let handle = std::thread::Builder::new().spawn_scoped(
                        scope,
                        move || -> Result<Vec<_>> {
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

fn convert_file_sdpxb<T: Scalar + FromStr>(
    input: &Path,
    destination: &Path,
    threads: usize,
    resample: bool,
) -> Result<(usize, usize)> {
    require(!destination.exists(), "output path already exists")?;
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
        let next = std::sync::atomic::AtomicUsize::new(0);
        let matrices_ref = &matrices;
        let prep_ref = &prepared;
        let mut results: Vec<(usize, crate::SampledColumns<T>)> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(used_workers);
            for _ in 0..used_workers {
                handles.push(scope.spawn(|| -> Result<Vec<_>> {
                    let mut out = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some(m) = matrices_ref.get(i) else {
                            return Ok(out);
                        };
                        out.push((i, crate::sample_block(m, prep_ref, i)?));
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
    let count = blocks.len();
    crate::write_sdpxb::<T>(&norm, &blocks, destination)?;
    Ok((count, used_workers))
}

pub fn convert_file<T: Scalar + FromStr>(
    input: impl AsRef<Path>,
    destination: impl AsRef<Path>,
    threads: usize,
    resample: bool,
) -> Result<(usize, usize)> {
    let (input, destination) = (input.as_ref(), destination.as_ref());
    if destination.extension().and_then(|v| v.to_str()) == Some("sdpxb") {
        return convert_file_sdpxb::<T>(input, destination, threads, resample);
    }
    if input.extension().and_then(|v| v.to_str()) == Some("xml") {
        let xml_threads = if threads > 0 {
            threads
        } else {
            let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
            let mem = effective_memory();
            if mem == 0 {
                1
            } else {
                let file_bytes = std::fs::metadata(input).map_or(0, |m| m.len());
                let per_worker = file_bytes.saturating_mul(3).clamp(32 << 20, 256 << 20);
                let slots = (mem / 2 / per_worker).max(1).min(usize::MAX as u64) as usize;
                cores.min(slots)
            }
        };
        if let Some(done) =
            convert_xml_single_pass::<T>(input, destination, xml_threads, resample)?
        {
            return Ok(done);
        }
    }
    let mut largest = 1;
    let mut estimate = |matrix| {
        largest = largest.max(workspace_bytes::<T>(&matrix, resample));
        Ok(())
    };
    let header = scan(
        input,
        if threads == 0 {
            Some(&mut estimate)
        } else {
            None
        },
    )?;
    let workers = if threads > 0 {
        threads
    } else {
        let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
        // Account for up to workers.min(16) matrices queued in the bounded channel
        // alongside the in-flight worker workspaces.
        let slots = (effective_memory() / 2 / largest)
            .max(1)
            .min(usize::MAX as u64) as usize;
        let max_workers = if slots <= 2 {
            1
        } else if slots <= 8 {
            slots / 2
        } else {
            slots - 4
        };
        cores.min(max_workers)
    }
    .min(header.count.max(1));
    write_output::<T>(
        &header.objective,
        header.normalization.as_deref(),
        header.count,
        destination,
        resample,
        |prepared| {
            if workers == 1 {
                let mut completed = Vec::with_capacity(header.count);
                let mut emit = |matrix| {
                    let (_, info) = write_block(&matrix, prepared, completed.len(), destination)?;
                    completed.push(info);
                    Ok(())
                };
                let actual = scan(input, Some(&mut emit))?;
                require(actual == header, "PMP header changed while reading input")?;
                return Ok(completed);
            }
            let failed = AtomicBool::new(false);
            std::thread::scope(|scope| -> Result<_> {
                // Bounded buffer overlaps parsing of subsequent matrices with
                // conversion workers while keeping peak memory bounded.
                let (sender, receiver) =
                    sync_channel::<(usize, PolynomialMatrix)>(workers.min(16).max(4));
                let receiver = Arc::new(Mutex::new(receiver));
                let mut handles = Vec::with_capacity(workers);
                let mut spawn_error = None;
                for _ in 0..workers {
                    let receiver = Arc::clone(&receiver);
                    let failed = &failed;
                    let task = move || -> Result<Vec<_>> {
                        let mut completed = Vec::new();
                        loop {
                            let next = receiver.lock().map_err(|_| "input queue poisoned")?.recv();
                            let Ok((index, matrix)) = next else {
                                return Ok(completed);
                            };
                            match write_block(&matrix, prepared, index, destination) {
                                Ok(info) => completed.push(info),
                                Err(error) => {
                                    failed.store(true, Ordering::Relaxed);
                                    return Err(error);
                                }
                            }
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
                // Only workers own the receiver. If they all fail or panic,
                // its last owner closes the channel and wakes a blocked send.
                drop(receiver);
                let parsed = if spawn_error.is_none() {
                    let mut index = 0usize;
                    let mut emit = |matrix| {
                        require(!failed.load(Ordering::Relaxed), "conversion worker failed")?;
                        sender
                            .send((index, matrix))
                            .map_err(|_| "conversion workers stopped")?;
                        index += 1;
                        Ok(())
                    };
                    scan(input, Some(&mut emit))
                } else {
                    Err("cannot start conversion workers".into())
                };
                drop(sender);
                let results: Vec<_> = handles
                    .into_iter()
                    .map(|h| {
                        h.join()
                            .unwrap_or_else(|_| Err("conversion worker panicked".into()))
                    })
                    .collect();
                if let Some(error) = spawn_error {
                    return Err(error.into());
                }
                let mut completed: Vec<_> = results
                    .into_iter()
                    .collect::<Result<Vec<_>>>()?
                    .into_iter()
                    .flatten()
                    .collect();
                require(parsed? == header, "PMP header changed while reading input")?;
                completed.sort_unstable_by_key(|(index, _)| *index);
                Ok(completed.into_iter().map(|(_, info)| info).collect())
            })
        },
    )?;
    Ok((header.count, workers))
}

// Input strings and vectors remain live while conversion builds both basis
// parities and the adjusted polynomial vector for one matrix entry. Recovery
// also keeps derivative polynomials at 2048 bits. Budget the largest block,
// not a mean that lets many small blocks hide one large worker allocation.
fn workspace_bytes<T: Scalar>(m: &PolynomialMatrix, resample: bool) -> u64 {
    let mut bytes = 0u64;
    let mut add = |s: &String| bytes = bytes.saturating_add(s.capacity() as u64 + 128);
    let mut count = 1usize;
    let mut variables = 0usize;
    for vector in m.polynomials.iter().flatten() {
        variables = variables.max(vector.len());
        for poly in vector {
            count = count.max(poly.len());
            poly.iter().for_each(&mut add);
        }
    }
    for p in [m.prefactor.as_ref(), m.reduced_prefactor.as_ref()]
        .into_iter()
        .flatten()
    {
        add(&p.constant);
        add(&p.base);
        p.poles.iter().for_each(&mut add);
    }
    for v in [
        &m.sample_points,
        &m.sample_scalings,
        &m.reduced_sample_scalings,
    ]
    .into_iter()
    .flatten()
    {
        v.iter().for_each(&mut add);
    }
    for basis in [
        &m.bilinear_basis,
        &m.bilinear_basis_even,
        &m.bilinear_basis_odd,
    ]
    .into_iter()
    .flatten()
    {
        basis.iter().flatten().for_each(&mut add);
    }
    count = count.max(m.sample_points.as_ref().map_or(0, Vec::len));
    count = count.saturating_add(m.reduced_prefactor.as_ref().map_or(0, |p| p.poles.len()));
    let scalar = if resample && m.prefactor.is_none() && m.sample_points.is_some() {
        std::mem::size_of::<T>().max(std::mem::size_of::<sdpx_arithmetic::MpFloat<32>>())
    } else {
        std::mem::size_of::<T>()
    } as u64;
    let n = count as u64;
    bytes
        .saturating_mul(2)
        .saturating_add(
            scalar.saturating_mul(
                n.saturating_mul(n)
                    .saturating_mul(4)
                    .saturating_add(n.saturating_mul(variables as u64).saturating_mul(4))
                    .saturating_add(n.saturating_mul(16)),
            ),
        )
        .saturating_add(16 << 20)
}

fn memory_size(text: &str) -> Option<u64> {
    let text = text.trim().to_ascii_lowercase();
    let end = text
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(text.len());
    let n: u64 = text[..end].parse().ok()?;
    let shift = match text[end..].trim() {
        "" | "b" => 0,
        "kb" | "kib" => 10,
        "mb" | "mib" => 20,
        "gb" | "gib" => 30,
        "tb" | "tib" => 40,
        _ => return None,
    };
    n.checked_mul(1 << shift)
}

fn effective_memory() -> u64 {
    let mut memory = sdpx_arithmetic::sys::node_memory_bytes().unwrap_or(0);
    let pbs = ["PBS_RESC_MEM", "PBS_MEM"]
        .into_iter()
        .filter_map(|key| std::env::var(key).ok().and_then(|s| memory_size(&s)))
        .min();
    let pbs = pbs.or_else(|| {
        let job = std::env::var("PBS_JOBID").ok()?;
        use std::process::{Command, Stdio};
        use std::time::{Duration, Instant};
        let mut child = Command::new("qstat")
            .args(["-f", &job])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .ok()?;
        // Drain the pipe while waiting: a dump beyond its buffer (a long
        // `qsub -V` Variable_List) would otherwise block qstat until killed.
        let mut stdout = child.stdout.take()?;
        let reader = std::thread::spawn(move || {
            let mut text = String::new();
            std::io::Read::read_to_string(&mut stdout, &mut text).map(|_| text)
        });
        let deadline = Instant::now() + Duration::from_secs(2);
        let status = loop {
            match child.try_wait() {
                Ok(Some(status)) => break status,
                Ok(None) if Instant::now() < deadline => {
                    std::thread::sleep(Duration::from_millis(20))
                }
                _ => {
                    let _ = child.kill();
                    let _ = child.wait();
                    return None;
                }
            }
        };
        let text = reader.join().ok()?.ok()?;
        if !status.success() {
            return None;
        }
        text.lines()
            .filter_map(|line| {
                let (key, value) = line.trim().split_once('=')?;
                matches!(key.trim(), "Resource_List.mem" | "Resource_List.vmem")
                    .then(|| memory_size(value))
                    .flatten()
            })
            .min()
    });
    if let Some(limit) = pbs {
        memory = memory.min(limit);
    } else if std::env::var_os("PBS_JOBID").is_some() {
        // An unenforced PBS allocation may be smaller than host RAM; when
        // qstat is unavailable, auto mode conservatively uses one worker.
        memory = 0;
    }
    memory
}

#[cfg(test)]
mod tests {
    use super::*;
    use sdpx_arithmetic::{Bits1024, Bits128};

    #[test]
    fn worker_workspace_tracks_large_blocks_and_precision() {
        let mut m = PolynomialMatrix::default();
        m.polynomials = vec![vec![vec![vec!["1".into(); 1000]]]];
        let low = workspace_bytes::<Bits128>(&m, false);
        let high = workspace_bytes::<Bits1024>(&m, false);
        assert!(high > low * 2);
        let small = workspace_bytes::<Bits128>(&PolynomialMatrix::default(), false);
        assert!(low > small * 4);
        assert_eq!(memory_size("32gb"), Some(32 << 30));
        assert_eq!(memory_size("1048576"), Some(1 << 20));
    }
}
