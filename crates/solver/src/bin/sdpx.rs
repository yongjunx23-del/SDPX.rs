//! Native entry point; all numerical work stays in the shared solver.
use sdpx_arithmetic::{with_frontend_precisions, FRONTEND_PRECISION_HELP};
use sdpx_solver::{io::ConfigurablePrintTarget, solver::*, MpiContext};
use serde::{de::DeserializeOwned, Serialize};
use sha2::{Digest, Sha256};
use std::{
    env,
    error::Error,
    fs::File,
    io::{self, BufReader, BufWriter, Write},
    path::PathBuf,
    process::ExitCode,
    str::FromStr,
    time::Instant,
};

const USAGE: &str = "SDPX — native conic solver\n\
Usage: sdpx INPUT [--precision BITS] [--settings FILE] [--output FILE]\n\
                     [--threads N] [--quiet]\n\
                     [--checkpoint FILE [--checkpoint-every N]] [--warm-checkpoint FILE]\n\
                     [--restart FILE]\n\
BITS defaults to 53 (Float64); see the compiled precision list below.\n\
INPUT is conic JSON, compact binary (.sdpxb), an SDPB sampled JSON directory,\n\
or '-' for stdin (auto-detected). MPFR JSON coefficients use decimal strings,\n\
never fractional JSON numbers. --settings replaces input settings; unspecified\n\
settings use core defaults. Progress goes to stderr, one JSON result to stdout\n\
or --output.\n\
Under MPI (`mpirun -np R sdpx INPUT --threads T`), all ranks share the unified\n\
hybrid MPI+Rayon solver path.\n\
--checkpoint writes the accepted iterate every N (default 10) iterations and\n\
on solve completion;\n\
--restart starts from such a file: an exact continuation for the same input,\n\
a hot start for a nearby input (e.g. rotated q), or an append-cone warm start\n\
when new cones/rows are appended (cutting-plane / active-set).\n\
The iteration counter restarts from zero.\n\
Exit: 0 fully solved/infeasible; 2 incomplete/reduced accuracy; 1 input/I/O error.";

#[derive(Default)]
struct Options {
    input: Option<PathBuf>,
    output: Option<PathBuf>,
    settings: Option<PathBuf>,
    precision: Option<usize>,
    threads: Option<u32>,
    checkpoint: Option<PathBuf>,
    checkpoint_every: Option<u32>,
    warm_checkpoint: Option<PathBuf>,
    restart: Option<PathBuf>,
    quiet: bool,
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
    Ok(match threads.filter(|&t| t > 1) {
        Some(threads) => rayon::ThreadPoolBuilder::new()
            .num_threads(threads as usize)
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
            "--precision" | "--threads" | "--settings" | "--output" | "--checkpoint"
            | "--checkpoint-every" | "--warm-checkpoint" | "--restart" => {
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
                    "--restart" => out.restart = Some(value.into()),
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

fn run<T: PrecompiledSolver + Serialize + DeserializeOwned + FromStr>(
    options: Options,
    mpi: MpiContext,
) -> CliResult<u8> {
    let start = Instant::now();
    let path = options.input.as_ref().unwrap();
    let mut objective_constant = T::zero();
    let mut sampled_metadata = None::<serde_json::Value>;
    let mut equalities = 0;
    let load_threads = options.threads.or_else(|| {
        let path = options.settings.as_ref()?;
        #[derive(serde::Deserialize)]
        struct SettingsThreads {
            max_threads: Option<u32>,
        }
        let file = File::open(path).ok()?;
        let parsed: SettingsThreads = serde_json::from_reader(BufReader::new(file)).ok()?;
        parsed.max_threads.filter(|&t| t > 0)
    });
    let problem = stage(
        mpi,
        (|| -> CliResult<JsonProblem<T>> {
            let (mut problem, bin_meta_json) = if path.is_dir() {
                // Block files parse in parallel; keep that within --threads
                // (the batch also bounds how many parsed blocks are alive).
                let sampled = within_threads(load_threads, || read_sdpb_sampled::<T>(path))??;
                sdpx_solver::receipt::memory_mark("input read");
                objective_constant = sampled.objective_constant;
                equalities = sampled.num_equalities;
                sampled_metadata = Some(serde_json::json!({
                    "objective_constant": objective_constant,
                    "num_equalities": equalities, "grams": sampled.grams,
                }));
                (sampled.problem, Vec::new())
            } else if path.as_os_str() == "-" {
                if mpi.size() > 1 {
                    return Err("MPI stdin is not supported; use a shared input file".into());
                }
                within_threads(load_threads, || {
                    JsonProblem::<T>::read_auto_with_meta(BufReader::with_capacity(
                        4 << 20,
                        io::stdin().lock(),
                    ))
                })??
            } else {
                // High-precision arrays decode on the pool after the read.
                // A 4 MiB buffer avoids tens of thousands of 8 KiB reads on parallel filesystems.
                let file = BufReader::with_capacity(4 << 20, File::open(path)?);
                within_threads(load_threads, move || {
                    JsonProblem::<T>::read_auto_with_meta(file)
                })??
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
                objective_constant = meta
                    .objective_constant
                    .parse::<T>()
                    .map_err(|_| "invalid objective_constant in .sdpxb sampled metadata")?;
                equalities = meta.num_equalities;
                sampled_metadata = Some(serde_json::json!({
                    "objective_constant": objective_constant,
                    "num_equalities": equalities,
                    "grams": meta.grams,
                }));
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
    let mut solver = stage(mpi, T::precompiled_into_solver(problem).map_err(Into::into))?;
    if let Some(path) = &options.checkpoint {
        solver.set_checkpoint(path, options.checkpoint_every.unwrap_or(10));
    }
    if let Some(path) = &options.restart {
        solver.set_restart(path);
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
            if let Some(ref warm_path) = options.warm_checkpoint {
                solver.write_warm_checkpoint(warm_path)?;
            }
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
                x: &s.x,
                s: &s.s,
                z: &s.z,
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
            };
            let mut output: Box<dyn Write> = match options.output {
                Some(path) => Box::new(BufWriter::with_capacity(1 << 20, File::create(path)?)),
                None => Box::new(BufWriter::with_capacity(1 << 20, io::stdout().lock())),
            };
            serde_json::to_writer(&mut output, &result)?;
            writeln!(output)?;
            output.flush()?;
            Ok(())
        })(),
    )?;
    Ok(if complete { 0 } else { 2 })
}

/// Keep the exact kernels' multi-megabyte scratch buffers on the heap: with
/// glibc's default threshold each is an `mmap`/`munmap` pair, and every unmap
/// in a many-threaded process costs a TLB shootdown (about 5% of an MPFR SDP
/// solve at 32 threads). Explicit threshold or padding environment settings
/// leave allocator tuning to glibc.
fn tune_allocator() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        let configured = [
            "MALLOC_MMAP_THRESHOLD_",
            "MALLOC_TRIM_THRESHOLD_",
            "MALLOC_TOP_PAD_",
        ]
        .iter()
        .any(|name| std::env::var_os(name).is_some());
        if !configured {
            // SAFETY: mallopt only adjusts allocator parameters; it is called
            // once, before any worker threads exist.
            unsafe {
                libc::mallopt(libc::M_MMAP_THRESHOLD, 32 << 20);
                libc::mallopt(libc::M_TRIM_THRESHOLD, 256 << 20);
                libc::mallopt(libc::M_TOP_PAD, 64 << 20);
            }
        }
    }
}

macro_rules! precision_runner {
    ([] $(($bits:literal, $variant:ident, $scalar:ty),)*) => {
        fn run_precision(options: Options, mpi: MpiContext) -> CliResult<u8> {
            match options.precision.unwrap_or(53) {
                $($bits => run::<$scalar>(options, mpi),)*
                _ => Err(format!("unsupported precision; use {FRONTEND_PRECISION_HELP}").into()),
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
        Some(options) => run_precision(options, mpi),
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
            args(&["input.json", "--precision", "128", "--threads", "8", "-q"]),
            0,
        )
        .unwrap()
        .unwrap();
        assert_eq!(options.precision, Some(128));
        assert_eq!(options.threads, Some(8));
        assert!(options.quiet);
        assert!(parse_options(args(&["input.json", "--partitions", "2"]), 0).is_err());
    }
}
