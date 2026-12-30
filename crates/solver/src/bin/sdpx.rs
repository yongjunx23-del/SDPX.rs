//! Native entry point; all numerical work stays in the shared solver.
use sdpx_arithmetic::{with_frontend_precisions, FRONTEND_PRECISION_HELP};
use sdpx_solver::{algebra::FloatT, io::ConfigurablePrintTarget, solver::*, MpiContext};
use serde::{de::DeserializeOwned, Serialize};
use sha2::{Digest, Sha256};
use std::{
    env,
    error::Error,
    fs::File,
    io::{self, BufReader, BufWriter, Read, Write},
    path::PathBuf,
    process::ExitCode,
    str::FromStr,
    time::Instant,
};

const USAGE: &str = "SDPX — native conic solver (v1.0)\n\
Usage: sdpx INPUT [--precision BITS] [--settings FILE] [--output FILE]\n\
                     [--threads N] [--quiet] [--summary-only] [--progressive-precision]\n\
                     [--feasibility-jump] [--find-dual-feasible]\n\
                     [--append-cuts FILE]... [--checkpoint FILE [--checkpoint-every N]]\n\
                     [--warm-checkpoint FILE [--warm-gap GAP]] [--restart FILE]\n\
BITS defaults to wire precision for wire-encoded .sdpxb, or 53 (Float64) otherwise.\n\
INPUT is canonical binary (.sdpxb v1.0), conic JSON, or '-' for stdin (auto-detected).\n\
--append-cuts merges one or more delta .sdpxb/JSON cut files (new rows/cones with zero P, q)\n\
onto INPUT in memory without rewriting large base problem files.\n\
--settings replaces input settings; unspecified settings use core defaults.\n\
Progress goes to stderr, one decimal JSON result to stdout or --output.\n\
--summary-only omits large x/s/z vectors from the decimal JSON output (keeping objectives, residuals, and sampled_y).\n\
Under MPI (`mpirun -np R sdpx INPUT --threads T`), all ranks share the unified\n\
hybrid MPI+Rayon solver path.\n\
--checkpoint writes the accepted iterate every N (default 10) iterations and\n\
on solve completion in binary SDPXCKP1 (v1.0) format;\n\
--warm-checkpoint writes a centered mid-solve snapshot (target gap controlled by --warm-gap);\n\
--restart starts from such a file (including automatic cross-precision casting):\n\
an exact continuation for the same input, a hot start for a nearby input (e.g. rotated q),\n\
or an append-cone warm start when new cones/rows are appended (cutting-plane / active-set).\n\
The iteration counter restarts from zero.\n\
Exit: 0 fully solved/infeasible; 2 incomplete/reduced accuracy; 1 input/I/O error.";

#[derive(Default)]
struct Options {
    input: Option<PathBuf>,
    append_cuts: Vec<PathBuf>,
    output: Option<PathBuf>,
    settings: Option<PathBuf>,
    precision: Option<usize>,
    threads: Option<u32>,
    checkpoint: Option<PathBuf>,
    checkpoint_every: Option<u32>,
    warm_checkpoint: Option<PathBuf>,
    warm_gap: Option<String>,
    restart: Option<PathBuf>,
    quiet: bool,
    summary_only: bool,
    progressive_precision: bool,
    feasibility_jump: bool,
    find_dual_feasible: bool,
}

// Borrow large solution vectors so writing a point doesn't allocate a second
// decimal-string copy of every high-precision entry.
#[derive(Serialize)]
struct ResultRecord<'a, T: Serialize> {
    version: &'static str,
    precision_bits: usize,
    status: String,
    iterations: u32,
    objective: Option<T>,
    dual_objective: Option<T>,
    primal_residual: Option<T>,
    dual_residual: Option<T>,
    x: &'a [T],
    s: &'a [T],
    z: &'a [T],
    native_seconds: f64,
    api_seconds: f64,
    load_seconds: f64,
    threads_requested: u32,
    cone_threads: usize,
    partitions: usize,
    linear_solver: &'a str,
    linear_solver_threads: usize,
    kkt_form: &'static str,
    settings: serde_json::Value,
    original_objective: Option<T>,
    original_dual_objective: Option<T>,
    sampled_y: Option<Vec<T>>,
    sampled: Option<serde_json::Value>,
    mpi_world_size: usize,
    output_rank: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    warm_checkpoint_centered: Option<bool>,
}

/// Write a JSON array of high-precision scalars in parallel chunks using
/// `Scalar::write_decimal` (zero per-scalar heap `String` allocation), falling
/// back to `serde_json::to_writer` for binary64 or small arrays.
fn write_scalar_array_json<T: FloatT + Serialize>(
    out: &mut dyn Write,
    values: &[T],
    pool: Option<&rayon::ThreadPool>,
) -> io::Result<()> {
    if !T::IS_MPFR || values.len() < 4096 {
        return serde_json::to_writer(out, values)
            .map_err(|e| io::Error::new(io::ErrorKind::Other, e));
    }
    const CHUNK: usize = 4096;
    let format_chunk = |chunk: &[T]| -> Vec<u8> {
        let mut buf = Vec::with_capacity(chunk.len() * 80);
        for (i, v) in chunk.iter().enumerate() {
            if i > 0 {
                buf.push(b',');
            }
            buf.push(b'"');
            let _ = v.write_decimal(&mut buf);
            buf.push(b'"');
        }
        buf
    };
    out.write_all(b"[")?;
    if let Some(p) = pool.filter(|p| p.current_num_threads() > 1) {
        use rayon::prelude::*;
        // Format bounded batches of chunks in parallel so memory stays O(threads * CHUNK).
        let batch_chunks = (p.current_num_threads() * 2).max(4);
        let batch_elems = batch_chunks * CHUNK;
        let mut first_elem = true;
        for batch in values.chunks(batch_elems) {
            let formatted: Vec<Vec<u8>> =
                p.install(|| batch.par_chunks(CHUNK).map(format_chunk).collect());
            for bytes in formatted {
                if !bytes.is_empty() {
                    if !first_elem {
                        out.write_all(b",")?;
                    }
                    out.write_all(&bytes)?;
                    first_elem = false;
                }
            }
        }
    } else {
        for (ci, chunk) in values.chunks(CHUNK).enumerate() {
            if ci > 0 {
                out.write_all(b",")?;
            }
            let bytes = format_chunk(chunk);
            out.write_all(&bytes)?;
        }
    }
    out.write_all(b"]")
}

/// Serialize `ResultRecord` identically to `serde_json::to_writer`, accelerating
/// large MPFR `x`/`s`/`z` arrays with parallel chunked `write_decimal`.
fn write_result_record_json<T: FloatT + Serialize>(
    out: &mut dyn Write,
    r: &ResultRecord<'_, T>,
    pool: Option<&rayon::ThreadPool>,
) -> CliResult<()> {
    if !T::IS_MPFR || (r.x.len() + r.s.len() + r.z.len() < 4096) {
        serde_json::to_writer(out, r)?;
        return Ok(());
    }
    macro_rules! field {
        ($sep:expr, $name:literal, $val:expr) => {{
            if $sep {
                out.write_all(b",")?;
            }
            out.write_all(concat!("\"", $name, "\":").as_bytes())?;
            serde_json::to_writer(&mut *out, $val)?;
        }};
    }
    out.write_all(b"{")?;
    field!(false, "version", &r.version);
    field!(true, "precision_bits", &r.precision_bits);
    field!(true, "status", &r.status);
    field!(true, "iterations", &r.iterations);
    field!(true, "objective", &r.objective);
    field!(true, "dual_objective", &r.dual_objective);
    field!(true, "primal_residual", &r.primal_residual);
    field!(true, "dual_residual", &r.dual_residual);
    out.write_all(b",\"x\":")?;
    write_scalar_array_json(out, r.x, pool)?;
    out.write_all(b",\"s\":")?;
    write_scalar_array_json(out, r.s, pool)?;
    out.write_all(b",\"z\":")?;
    write_scalar_array_json(out, r.z, pool)?;
    field!(true, "native_seconds", &r.native_seconds);
    field!(true, "api_seconds", &r.api_seconds);
    field!(true, "load_seconds", &r.load_seconds);
    field!(true, "threads_requested", &r.threads_requested);
    field!(true, "cone_threads", &r.cone_threads);
    field!(true, "partitions", &r.partitions);
    field!(true, "linear_solver", &r.linear_solver);
    field!(true, "linear_solver_threads", &r.linear_solver_threads);
    field!(true, "kkt_form", &r.kkt_form);
    field!(true, "settings", &r.settings);
    field!(true, "original_objective", &r.original_objective);
    field!(true, "original_dual_objective", &r.original_dual_objective);
    field!(true, "sampled_y", &r.sampled_y);
    field!(true, "sampled", &r.sampled);
    field!(true, "mpi_world_size", &r.mpi_world_size);
    field!(true, "output_rank", &r.output_rank);
    if let Some(centered) = r.warm_checkpoint_centered {
        field!(true, "warm_checkpoint_centered", &centered);
    }
    out.write_all(b"}")?;
    Ok(())
}

type CliResult<T> = Result<T, Box<dyn Error>>;

// Keep MPI stage control at the input/output boundary. All numerical work
// still uses the same solver as a serial caller.
fn stage<T>(mpi: MpiContext, result: CliResult<T>) -> CliResult<T> {
    if mpi.all_succeeded(result.is_ok()) {
        result
    } else {
        Err(result
            .err()
            .unwrap_or_else(|| "another MPI rank failed this stage".into()))
    }
}

struct Identity(Sha256);
impl Write for Identity {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.0.update(bytes);
        Ok(bytes.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Runs `f` in a pool of `--threads` workers, or on the caller without one.
/// One thread runs on the caller: a pool's extra thread would switch receipts
/// of the single-threaded solve to CPU clocks (`receipt::cpu_clocks`).
fn within_threads<R: Send>(threads: Option<u32>, f: impl FnOnce() -> R + Send) -> CliResult<R> {
    let stack_bytes = sdpx_solver::algebra::min_worker_stack_bytes();
    Ok(match threads.filter(|&t| t > 1) {
        Some(threads) => rayon::ThreadPoolBuilder::new()
            .num_threads(threads as usize)
            .stack_size(stack_bytes)
            .build()?
            .install(f),
        None => f(),
    })
}

fn agree<T: Serialize>(mpi: MpiContext, value: &T) -> CliResult<()> {
    if mpi.size() == 1 {
        return Ok(());
    }
    let mut identity = Identity(Sha256::new());
    stage(
        mpi,
        serde_json::to_writer(&mut identity, value).map_err(Into::into),
    )?;
    if !mpi.agree_signature(identity.0.finalize().into()) {
        return Err("MPI ranks disagree on input or configuration".into());
    }
    Ok(())
}

fn parse_options<I>(args: I, rank: usize) -> CliResult<Option<Options>>
where
    I: IntoIterator<Item = String>,
{
    let mut args = args.into_iter();
    let mut out = Options::default();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--help" | "-h" => {
                if rank == 0 {
                    println!("{USAGE}\nSupported precisions: {FRONTEND_PRECISION_HELP}");
                }
                return Ok(None);
            }
            "--version" | "-V" => {
                if rank == 0 {
                    println!("SDPX {}", env!("CARGO_PKG_VERSION"));
                }
                return Ok(None);
            }
            "--quiet" | "-q" => out.quiet = true,
            "--summary-only" => out.summary_only = true,
            "--progressive-precision" => out.progressive_precision = true,
            "--feasibility-jump" => out.feasibility_jump = true,
            "--find-dual-feasible" => out.find_dual_feasible = true,
            "--precision" | "--threads" | "--settings" | "--output" | "--checkpoint"
            | "--checkpoint-every" | "--warm-checkpoint" | "--warm-gap" | "--restart"
            | "--append-cuts" => {
                let value = args
                    .next()
                    .ok_or_else(|| format!("missing value for {arg}"))?;
                match arg.as_str() {
                    "--precision" => out.precision = Some(value.parse()?),
                    "--threads" => out.threads = Some(value.parse()?),
                    "--settings" => out.settings = Some(value.into()),
                    "--output" => out.output = Some(value.into()),
                    "--checkpoint" => out.checkpoint = Some(value.into()),
                    "--checkpoint-every" => out.checkpoint_every = Some(value.parse()?),
                    "--warm-checkpoint" => out.warm_checkpoint = Some(value.into()),
                    "--warm-gap" => {
                        if value.trim().is_empty() {
                            return Err("--warm-gap must be a positive decimal in (0, 1)".into());
                        }
                        out.warm_gap = Some(value);
                    }
                    "--restart" => out.restart = Some(value.into()),
                    "--append-cuts" => out.append_cuts.push(value.into()),
                    _ => unreachable!(),
                }
            }
            "-" => {
                if out.input.replace(arg.into()).is_some() {
                    return Err("only one input is supported".into());
                }
            }
            _ if arg.starts_with('-') => return Err(format!("unknown option {arg}").into()),
            _ => {
                if out.input.replace(arg.into()).is_some() {
                    return Err("only one input is supported".into());
                }
            }
        }
    }
    if out.input.is_none() {
        return Err(format!(
            "missing input\n{USAGE}\nSupported precisions: {FRONTEND_PRECISION_HELP}"
        )
        .into());
    }
    Ok(Some(out))
}

fn options(mpi: MpiContext) -> CliResult<Option<Options>> {
    parse_options(env::args().skip(1), mpi.rank())
}

fn read_prefix(reader: &mut impl Read, limit: usize) -> io::Result<Vec<u8>> {
    let mut buf = vec![0u8; limit];
    let mut filled = 0usize;
    while filled < limit {
        match reader.read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    buf.truncate(filled);
    Ok(buf)
}

enum OpenedInput {
    Stdin(Vec<u8>),
    File { prefix: Vec<u8>, file: File },
}

/// Probe effective solver precision before typed dispatch:
/// - Wire `.sdpxb` with omitted `--precision` auto-selects the file's wire precision.
/// - Wire `.sdpxb` with explicit mismatched `--precision` fails clearly.
/// - Raw f64 `.sdpxb` and JSON inputs default to 53 bits unless `--precision` is given.
/// Keeps the opened handle and consumed prefix for BOTH stdin and named paths
/// so FIFOs and process-substitution streams are never opened twice.
fn resolve_precision(options: &Options, mpi: MpiContext) -> CliResult<(usize, OpenedInput)> {
    let path = options.input.as_ref().unwrap();
    let (prec, opened) = stage(
        mpi,
        (|| -> CliResult<(usize, OpenedInput)> {
            let (prefix, opened) = if path.as_os_str() == "-" {
                if mpi.size() > 1 {
                    return Err("MPI stdin is not supported; use a shared input file".into());
                }
                let p = read_prefix(&mut io::stdin().lock(), sdpx_arithmetic::sdpxb::HEADER_BYTES)?;
                (p.clone(), OpenedInput::Stdin(p))
            } else {
                if path.is_dir() {
                    return Err(
                        "directory inputs are removed in v1.0; convert PMP inputs to .sdpxb with `sdpx-pmp2sdp`"
                            .into(),
                    );
                }
                let mut f = File::open(path)?;
                let p = read_prefix(&mut f, sdpx_arithmetic::sdpxb::HEADER_BYTES)?;
                (p.clone(), OpenedInput::File { prefix: p, file: f })
            };
            let detected = sdpx_arithmetic::sdpxb::probe_wire_precision(&prefix)?;
            let effective = match (detected, options.precision) {
                (Some(wire_prec), Some(req)) if wire_prec != req => {
                    return Err(format!(
                        ".sdpxb input is wire-encoded at {wire_prec}-bit precision, which does not match --precision {req}"
                    )
                    .into());
                }
                (Some(wire_prec), _) => wire_prec,
                (None, req) => req.unwrap_or(53),
            };
            Ok((effective, opened))
        })(),
    )?;
    agree(mpi, &prec)?;
    Ok((prec, opened))
}

/// Run a fast lower-precision IPM stage (`C` = `Bits128` or `Bits256`) to switching
/// tolerance `switch_tol_str` (`10^{-floor(w/10)}`) and lift its centered checkpoint
/// via exact dyadic promotion into a warm start for target precision `T`.
fn run_progressive_warmstart<T, C>(
    problem: &JsonProblem<T>,
    load_threads: Option<u32>,
    mpi: MpiContext,
    switch_tol_str: &str,
    quiet: bool,
) -> CliResult<Option<sdpx_solver::solver::Checkpoint<T>>>
where
    T: PrecompiledSolver + Serialize + DeserializeOwned,
    C: PrecompiledSolver + Serialize + DeserializeOwned + FromStr,
{
    let coarse_prob = stage(
        mpi,
        within_threads(load_threads, || problem.cast_precision::<C>())
            .and_then(|res| res.map_err(Into::into)),
    );
    let mut coarse_prob = match coarse_prob {
        Ok(p) => p,
        Err(_) => return Ok(None),
    };
    let switch_tol = match stage(
        mpi,
        sdpx_arithmetic::sys::parse_finite_decimal::<C>(switch_tol_str, true).map_err(Into::into),
    ) {
        Ok(v) => v,
        Err(_) => return Ok(None),
    };
    coarse_prob.settings.tol_gap_abs = switch_tol;
    coarse_prob.settings.tol_gap_rel = switch_tol;
    coarse_prob.settings.tol_feas = switch_tol;
    coarse_prob.settings.max_iter = coarse_prob.settings.max_iter.min(60);
    if quiet {
        coarse_prob.settings.verbose = false;
    }
    let mut coarse_solver = match stage(
        mpi,
        C::precompiled_into_solver(coarse_prob).map_err(Into::into),
    ) {
        Ok(s) => s,
        Err(_) => return Ok(None),
    };
    let _ = coarse_solver.set_warm_checkpoint_gap(Some(switch_tol));
    if mpi.rank() == 0 && !quiet {
        eprintln!(
            "sdpx progressive-precision: warm-starting at {}-bit (target switch tol {switch_tol_str}) -> {}-bit",
            C::precision_bits(),
            T::precision_bits()
        );
        coarse_solver.print_to_stream(Box::new(io::stderr()));
    } else {
        coarse_solver.print_to_sink();
    }
    C::precompiled_solve(&mut coarse_solver);
    let lifted = stage(
        mpi,
        coarse_solver
            .warm_checkpoint()
            .or_else(|_| coarse_solver.snapshot_checkpoint())
            .and_then(|ckpt| ckpt.cast_precision::<T>())
            .map_err(Into::into),
    );
    let lifted = match lifted {
        Ok(c) => c,
        Err(_) => return Ok(None),
    };
    if mpi.rank() == 0 && !quiet {
        eprintln!(
            "sdpx progressive-precision: lifted {}-bit stage ({} iters, {:?}) -> {}-bit polish",
            C::precision_bits(),
            coarse_solver.solution.iterations,
            coarse_solver.solution.status,
            T::precision_bits()
        );
    }
    Ok(Some(lifted))
}

fn run<T: PrecompiledSolver + Serialize + DeserializeOwned + FromStr>(
    options: Options,
    opened: OpenedInput,
    mpi: MpiContext,
) -> CliResult<u8> {
    let start = Instant::now();
    let mut objective_constant = T::zero();
    let mut sampled_metadata = None::<serde_json::Value>;
    let mut equalities = 0;
    let load_threads = options
        .threads
        .filter(|&t| t > 0)
        .or_else(|| {
            let path = options.settings.as_ref()?;
            #[derive(serde::Deserialize)]
            struct SettingsThreads {
                max_threads: Option<u32>,
            }
            let file = File::open(path).ok()?;
            let parsed: SettingsThreads = serde_json::from_reader(BufReader::new(file)).ok()?;
            parsed.max_threads.filter(|&t| t > 0)
        })
        .or_else(|| {
            // Default to parallel .sdpxb decoding using available cores when neither
            // `--threads` nor `settings.max_threads` specified an explicit count.
            let n = sdpx_solver::solver::worker_budget(0) as u32;
            (n > 1).then_some(n)
        });
    let problem = stage(
        mpi,
        (|| -> CliResult<JsonProblem<T>> {
            let (mut problem, bin_meta_json) = match opened {
                OpenedInput::Stdin(prefix) => {
                    if mpi.size() > 1 {
                        return Err("MPI stdin is not supported; use a shared input file".into());
                    }
                    within_threads(load_threads, || {
                        let chained = io::Cursor::new(prefix).chain(io::stdin().lock());
                        JsonProblem::<T>::read_auto_with_meta(BufReader::with_capacity(
                            4 << 20,
                            chained,
                        ))
                    })??
                }
                OpenedInput::File { prefix, file } => {
                    // High-precision arrays decode on the pool after the read.
                    // A 4 MiB buffer avoids tens of thousands of 8 KiB reads on parallel filesystems.
                    let reader = BufReader::with_capacity(4 << 20, io::Cursor::new(prefix).chain(file));
                    within_threads(load_threads, move || {
                        JsonProblem::<T>::read_auto_with_meta(reader)
                    })??
                }
            };
            if !bin_meta_json.is_empty() {
                #[derive(serde::Deserialize)]
                struct EmbeddedSampledMeta {
                    objective_constant: String,
                    num_equalities: usize,
                    grams: serde_json::Value,
                }
                let meta: EmbeddedSampledMeta = serde_json::from_slice(&bin_meta_json)?;
                if meta.num_equalities > problem.b.len() {
                    return Err("embedded sampled num_equalities exceeds constraint rows".into());
                }
                objective_constant =
                    sdpx_arithmetic::sys::parse_finite_decimal::<T>(&meta.objective_constant, true)
                        .map_err(|e| {
                            format!("invalid objective_constant in .sdpxb sampled metadata: {e}")
                        })?;
                equalities = meta.num_equalities;
                sampled_metadata = Some(serde_json::json!({
                    "objective_constant": objective_constant,
                    "num_equalities": equalities,
                    "grams": meta.grams,
                }));
            }
            for cuts_path in &options.append_cuts {
                let file = File::open(cuts_path)?;
                let reader = BufReader::with_capacity(4 << 20, file);
                let delta = within_threads(load_threads, move || JsonProblem::<T>::read_auto(reader))??;
                problem.append_cones_from(delta)?;
            }
            if let Some(path) = &options.settings {
                problem.settings = serde_json::from_reader(BufReader::new(File::open(path)?))?;
            }
            if let Some(threads) = options.threads {
                problem.settings.max_threads = threads;
            }
            if options.quiet {
                problem.settings.verbose = false;
            }
            if options.feasibility_jump {
                problem.settings.feasibility_jump = true;
            }
            if options.find_dual_feasible {
                problem.settings.find_dual_feasible = true;
            }
            if mpi.rank() == 0
                && mpi.size() > 1
                && !options.quiet
                && problem.settings.max_threads > 64
            {
                eprintln!(
                    "sdpx note: MPI run with {} ranks x {} threads/rank; on dual-socket nodes, \
                     2 ranks/node x 64 threads/rank (--map-by ppr:2:node) typically avoids cross-NUMA contention.",
                    mpi.size(),
                    problem.settings.max_threads
                );
            }
            Ok(problem)
        })(),
    )?;
    // Hash authoritative parsed values (binary payloads, within --threads) and
    // effective settings. Recovery metadata is part of identity.
    let identity = match mpi.size() {
        1 => None,
        _ => Some(stage(
            mpi,
            within_threads(load_threads, || problem.rank_identity())
                .and_then(|identity| Ok(identity?)),
        )?),
    };
    agree(mpi, &(identity, &sampled_metadata, T::precision_bits()))?;
    let load_seconds = start.elapsed().as_secs_f64();
    let solve_start = Instant::now();
    // Optional progressive-precision warm start (`Bits256 -> >=512-bit`, `Bits128 -> 256/384-bit`)
    let mut problem = problem;
    let progressive_ckpt = if options.progressive_precision
        && options.restart.is_none()
        && T::precision_bits() >= 256
    {
        let stage1_start = Instant::now();
        let ckpt = if T::precision_bits() >= 512 {
            run_progressive_warmstart::<T, sdpx_arithmetic::Bits256>(
                &problem,
                load_threads,
                mpi,
                "1e-25",
                options.quiet,
            )?
        } else {
            run_progressive_warmstart::<T, sdpx_arithmetic::Bits128>(
                &problem,
                load_threads,
                mpi,
                "1e-12",
                options.quiet,
            )?
        };
        // Deduct coarse-stage elapsed time from the target stage's time_limit budget.
        let elapsed = stage1_start.elapsed().as_secs_f64();
        if problem.settings.time_limit.is_finite() {
            problem.settings.time_limit = (problem.settings.time_limit - elapsed).max(0.0);
        }
        ckpt
    } else {
        None
    };
    let mut solver = stage(mpi, T::precompiled_into_solver(problem).map_err(Into::into))?;
    if let Some(ckpt) = progressive_ckpt {
        let digest = stage(mpi, ckpt.canonical_digest().map_err(Into::into))?;
        agree(mpi, &digest)?;
        solver.set_restart_checkpoint(ckpt);
        if stage(mpi, solver.check_restart().map_err(Into::into)).is_err() {
            // Fall back cleanly across all ranks to cold start if cross-precision warm remap is rejected.
            solver.clear_restart();
        }
    }
    if let Some(path) = &options.checkpoint {
        solver.set_checkpoint(path, options.checkpoint_every.unwrap_or(10));
    }
    if let Some(ref gap_str) = options.warm_gap {
        let gap_t = sdpx_arithmetic::sys::parse_finite_decimal::<T>(gap_str, true)
            .map_err(|e| format!("invalid --warm-gap '{gap_str}': {e}"))?;
        stage(mpi, solver.set_warm_checkpoint_gap(Some(gap_t)).map_err(Into::into))?;
    }
    if let Some(path) = &options.restart {
        let ckpt = stage(mpi, solver.load_restart_file(path).map_err(Into::into))?;
        let digest = stage(mpi, ckpt.canonical_digest().map_err(Into::into))?;
        agree(mpi, &digest)?;
        solver.set_restart_checkpoint(ckpt);
        stage(mpi, solver.check_restart().map_err(Into::into))?;
    }
    if mpi.rank() == 0 {
        solver.print_to_stream(Box::new(io::stderr()));
    } else {
        solver.print_to_sink();
    }
    T::precompiled_solve(&mut solver);
    let api_seconds = solve_start.elapsed().as_secs_f64();
    let s = &solver.solution;
    agree(mpi, &(s.status as u32, s.iterations))?;
    let complete = matches!(
        s.status,
        SolverStatus::Solved
            | SolverStatus::DualFeasible
            | SolverStatus::PrimalInfeasible
            | SolverStatus::DualInfeasible
    );
    stage(
        mpi,
        (|| -> CliResult<()> {
            if mpi.rank() != 0 {
                return Ok(());
            }
            let warm_checkpoint_centered = if let Some(ref warm_path) = options.warm_checkpoint {
                solver.write_warm_checkpoint(warm_path)?;
                Some(solver.has_centered_warm_snapshot())
            } else {
                None
            };
            let receipt_settings = solver.settings().clone();
            let result = ResultRecord {
                version: env!("CARGO_PKG_VERSION"),
                precision_bits: T::precision_bits(),
                status: format!("{:?}", s.status),
                iterations: s.iterations,
                objective: s.obj_val.is_finite().then_some(s.obj_val),
                dual_objective: s.obj_val_dual.is_finite().then_some(s.obj_val_dual),
                primal_residual: s.r_prim.is_finite().then_some(s.r_prim),
                dual_residual: s.r_dual.is_finite().then_some(s.r_dual),
                x: if options.summary_only { &[] } else { &s.x },
                s: if options.summary_only { &[] } else { &s.s },
                z: if options.summary_only { &[] } else { &s.z },
                native_seconds: s.solve_time,
                api_seconds,
                load_seconds,
                threads_requested: solver.settings().max_threads,
                cone_threads: solver.cones.cone_threads(),
                partitions: 1,
                linear_solver: &solver.info.linsolver.name,
                linear_solver_threads: solver.info.linsolver.threads,
                kkt_form: if solver.info.linsolver.name.starts_with("condensed_") {
                    "condensed"
                } else {
                    "augmented"
                },
                // Only the small settings object is materialized as JSON; the point
                // remains streamed. This object can be reused with --settings.
                settings: serde_json::to_value(receipt_settings)?,
                original_objective: sampled_metadata
                    .as_ref()
                    .filter(|_| s.obj_val.is_finite())
                    .map(|_| objective_constant + s.obj_val),
                original_dual_objective: sampled_metadata
                    .as_ref()
                    .filter(|_| s.obj_val_dual.is_finite())
                    .map(|_| objective_constant + s.obj_val_dual),
                sampled_y: sampled_metadata
                    .as_ref()
                    .map(|_| s.z[..equalities].iter().map(|z| -*z).collect()),
                sampled: sampled_metadata,
                mpi_world_size: mpi.size(),
                output_rank: mpi.rank(),
                warm_checkpoint_centered,
            };
            let mut output: Box<dyn Write> = match options.output {
                Some(path) => Box::new(BufWriter::with_capacity(1 << 20, File::create(path)?)),
                None => Box::new(BufWriter::with_capacity(1 << 20, io::stdout().lock())),
            };
            write_result_record_json(&mut *output, &result, solver.cones.thread_pool().as_deref())?;
            writeln!(output)?;
            output.flush()?;
            Ok(())
        })(),
    )?;
    Ok(if complete { 0 } else { 2 })
}

/// Keep medium scratch buffers on the heap to avoid repeated `mmap`/`munmap`
/// TLB shootdowns while returning large (`> 16 MiB`) transient slabs promptly
/// so 64–128 glibc thread arenas do not hoard tens of gigabytes of dead heap.
/// Explicit threshold, padding, or `GLIBC_TUNABLES` environment settings leave
/// allocator tuning to glibc.
fn tune_allocator() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        let configured = [
            "MALLOC_MMAP_THRESHOLD_",
            "MALLOC_TRIM_THRESHOLD_",
            "MALLOC_TOP_PAD_",
            "GLIBC_TUNABLES",
        ]
        .iter()
        .any(|name| std::env::var_os(name).is_some());
        if !configured {
            // SAFETY: mallopt only adjusts allocator parameters; it is called
            // once, before any worker threads exist.
            // Use a fixed 2 MiB M_MMAP_THRESHOLD (disabling glibc's dynamic
            // escalation up to 32 MiB) plus M_ARENA_MAX = 16:
            // - Sub-2 MiB per-thread scratch and residual vectors stay on the
            //   fast heap (avoiding Linux 3.10 mmap_sem / TLB-shootdown
            //   contention across 128 threads),
            // - >= 2 MiB transient RNS/KKT/MPI slabs mmap/munmap cleanly back
            //   to the OS instead of fragmenting non-main glibc 2.17 arenas,
            // - Capping arenas to 16 prevents 128-thread processes from
            //   accumulating multi-GiB dead heap across 100+ arenas.
            const M_ARENA_MAX: libc::c_int = -8;
            unsafe {
                let _ = libc::mallopt(libc::M_MMAP_THRESHOLD, 2 << 20);
                let _ = libc::mallopt(libc::M_TRIM_THRESHOLD, 2 << 20);
                let _ = libc::mallopt(libc::M_TOP_PAD, 512 << 10);
                if std::env::var_os("MALLOC_ARENA_MAX").is_none() {
                    let _ = libc::mallopt(M_ARENA_MAX, 16);
                }
            }
        }
    }
    #[cfg(target_os = "linux")]
    {
        // Optional opt-in (`SDPX_DISABLE_THP=1`) to disable Transparent Huge Pages
        // on kernels with `transparent_hugepage/defrag=[always]`. Off by default
        // because 2 MiB hugepages substantially accelerate 50-150 GiB persistent
        // KKT / Arrow leaf matrices once transient RNS buffers are pooled.
        if std::env::var_os("SDPX_DISABLE_THP").is_some() {
            const PR_SET_THP_DISABLE: libc::c_int = 41;
            unsafe {
                let _ = libc::prctl(PR_SET_THP_DISABLE, 1, 0, 0, 0);
            }
        }
    }
}

macro_rules! precision_runner {
    ([] $(($bits:literal, $variant:ident, $scalar:ty),)*) => {
        fn run_precision(
            precision: usize,
            options: Options,
            opened: OpenedInput,
            mpi: MpiContext,
        ) -> CliResult<u8> {
            match precision {
                $($bits => run::<$scalar>(options, opened, mpi),)*
                other => Err(format!(
                    "unsupported precision {other}; compiled choices: {FRONTEND_PRECISION_HELP}"
                )
                .into()),
            }
        }
    };
}
with_frontend_precisions!(precision_runner);

fn main() -> ExitCode {
    tune_allocator();
    let mpi = MpiContext::initialize();
    if mpi.size() > 1 {
        let previous = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            previous(info);
            mpi.abort("panic in native MPI application");
        }));
    }
    let backend_threads: Vec<_> = [
        "RAYON_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
    ]
    .map(|name| (name, env::var(name).ok()))
    .into_iter()
    .collect();
    let result = agree(
        mpi,
        &(env::args().skip(1).collect::<Vec<_>>(), backend_threads),
    )
    .and_then(|_| stage(mpi, options(mpi)))
    .and_then(|options| match options {
        None => Ok(0),
        Some(options) => {
            let (precision, opened) = resolve_precision(&options, mpi)?;
            run_precision(precision, options, opened, mpi)
        }
    });
    mpi.finish();
    match result {
        Ok(code) => ExitCode::from(code),
        Err(error) => {
            eprintln!("sdpx (rank {}): {error}", mpi.rank());
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(values: &[&str]) -> Vec<String> {
        values.iter().map(|value| (*value).to_owned()).collect()
    }

    #[test]
    fn parses_core_flags_and_rejects_unknown_options() {
        let options = parse_options(
            args(&[
                "base.sdpxb",
                "--precision",
                "512",
                "--threads",
                "8",
                "--progressive-precision",
                "-q",
            ]),
            0,
        )
        .unwrap()
        .unwrap();
        assert_eq!(options.precision, Some(512));
        assert_eq!(options.threads, Some(8));
        assert!(options.progressive_precision);
        assert!(options.quiet);
        assert!(parse_options(args(&["input.json", "--unknown"]), 0).is_err());
    }
}
