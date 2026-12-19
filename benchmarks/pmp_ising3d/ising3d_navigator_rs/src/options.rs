use crate::{scalar, NavConfig, Number, Result};
use sdpx_solver::solver::DefaultSettings;
use std::{path::PathBuf, str::FromStr};

const HELP: &str = "ising3d_navigator --lambda 11|19|27 [--precision 256|512] [--threads N]
  --mode trace|point|sanity|check|replay    default trace
  --start-ds D --start-de D               point or --trace-only start
  --result FILE                           JSON metrics and trajectory (--out alias)
  --export FILE.json --export FILE.sdpxb  repeatable, point mode
  --point FILE                            save original x, s, z in point mode
  --settings FILE                         SDPX JSON overrides, before CLI overrides
  --solve                                 solve after export (implicit without export)
  --tol-gap G --tol-feas F --max-iter N   target solve tolerances
  --no-cascade --cruise-precision 256       search precision defaults to target
  --cheb-nodes N                           0 selects direct recursion
  --trace-only --dir -1|1 --max-ds D --max-steps N --nav-tol E
  --certify                                prove opposite signs on the two normal offsets
  --check-gradient                         check the fixed-solution derivative
  --check-optimum                          also re-solve four perturbed points
  --replay FILE                            previous navigator JSON, ordered coordinates
  --cold-compare                           additional cold solves, excluded from warm_s

ising3d_navigator --generate-mixed --help    generate mixed XML
ising3d_navigator --generate-single --help   generate a single-correlator PMP";

#[derive(Clone)]
pub struct Options {
    pub cfg: NavConfig,
    pub threads: usize,
    pub bits: usize,
    pub cruise: usize,
    pub gap: String,
    pub feas: String,
    pub mode: String,
    pub out: Option<PathBuf>,
    pub point: Option<PathBuf>,
    pub settings: serde_json::Value,
    pub gap_rel: String,
    pub export: Vec<PathBuf>,
    pub solve: bool,
    pub cascade: bool,
    pub nodes: usize,
    pub trace_only: bool,
    pub dir: f64,
    pub start: [String; 2],
    pub max_ds: f64,
    pub max_steps: usize,
    pub nav_tol: f64,
    pub certify: bool,
    pub check_optimum: bool,
    pub compare: bool,
    pub replay: Option<PathBuf>,
    pub max_iter: u32,
    pub verbose: bool,
}
impl Options {
    pub fn parse() -> Result<Self> {
        let mut a = std::env::args().skip(1);
        let mut lambda = 11;
        let (mut point, mut settings_file) = (None, None);
        let mut mode = "trace".to_owned();
        let (mut threads, mut bits, mut cruise) = (
            std::thread::available_parallelism().map_or(1, usize::from),
            512,
            0,
        );
        let (mut gap, mut feas, mut out, mut ds, mut de, mut nav_tol, mut nodes) =
            (None, None, None, None, None, None, None);
        let (
            mut export,
            mut solve,
            mut cascade,
            mut trace_only,
            mut dir,
            mut max_ds,
            mut max_steps,
        ) = (vec![], false, true, false, 1.0, 0.535f64, 96);
        let (mut certify, mut compare, mut check_optimum, mut replay, mut max_iter, mut verbose) =
            (false, false, false, None, None, false);
        while let Some(key) = a.next() {
            let mut arg = || a.next().ok_or_else(|| format!("missing value for {key}"));
            match key.as_str() {
                "-h" | "--help" => {
                    println!("{HELP}");
                    std::process::exit(0)
                }
                "--lambda" => lambda = arg()?.parse()?,
                "--precision" => bits = arg()?.parse()?,
                "--cruise-precision" => cruise = arg()?.parse()?,
                "--threads" => threads = arg()?.parse()?,
                "--mode" => mode = arg()?,
                "--tol-gap" => gap = Some(arg()?),
                "--tol-feas" => feas = Some(arg()?),
                "--max-iter" => max_iter = Some(arg()?.parse()?),
                "--point" => point = Some(PathBuf::from(arg()?)),
                "--settings" => settings_file = Some(PathBuf::from(arg()?)),
                "--result" | "--out" => out = Some(PathBuf::from(arg()?)),
                "--export" => export.push(PathBuf::from(arg()?)),
                "--solve" => solve = true,
                "--cheb-nodes" => nodes = Some(arg()?.parse()?),
                "--no-cascade" => cascade = false,
                "--trace-only" => trace_only = true,
                "--dir" => dir = arg()?.parse()?,
                "--max-ds" => max_ds = arg()?.parse()?,
                "--max-steps" => max_steps = arg()?.parse()?,
                "--nav-tol" => nav_tol = Some(f64::from_str(&arg()?)?),
                "--start-ds" => ds = Some(arg()?),
                "--start-de" => de = Some(arg()?),
                "--certify" => certify = true,
                "--cold-compare" => compare = true,
                "--warm-only" => compare = false,
                "--sanity-only" => mode = "sanity".into(),
                "--check-gradient" => mode = "check".into(),
                "--check-optimum" => {
                    mode = "check".into();
                    check_optimum = true;
                }
                "--replay" => {
                    mode = "replay".into();
                    replay = Some(PathBuf::from(arg()?));
                }
                "--verbose" => verbose = true,
                _ => return Err(format!("unknown option {key}").into()),
            }
        }
        let mut settings = if let Some(path) = &settings_file {
            serde_json::from_reader(std::fs::File::open(path)?)?
        } else {
            serde_json::json!({})
        };
        let fields = settings
            .as_object_mut()
            .ok_or("settings must be a JSON object")?;
        let configured = fields
            .remove("max_iter")
            .map(serde_json::from_value::<u32>)
            .transpose()?;
        let max_iter = max_iter.or(configured).unwrap_or(350);
        if !matches!(lambda, 11 | 19 | 27)
            || !matches!(bits, 256 | 512)
            || threads == 0
            || threads > u32::MAX as usize
            || max_iter == 0
        {
            return Err("invalid lambda, precision, threads or iteration limit".into());
        }
        let cfg = NavConfig::from_lambda(lambda);
        if cruise == 0 || !cascade {
            cruise = bits;
        }
        if !matches!(cruise, 256 | 512) || cruise > bits {
            return Err("invalid cruise precision".into());
        }
        if !matches!(
            mode.as_str(),
            "trace" | "point" | "check" | "sanity" | "replay"
        ) || (mode == "replay" && replay.is_none())
        {
            return Err("expected trace, point, check, sanity or --replay FILE".into());
        }
        let mut paths = std::collections::HashSet::new();
        for path in out
            .iter()
            .chain(&point)
            .chain(&settings_file)
            .chain(&replay)
            .chain(&export)
            .cloned()
            .chain(export.iter().map(|p| crate::audit::companion(p)))
        {
            let resolved = path
                .canonicalize()
                .or_else(|_| std::path::absolute(&path))?;
            if !paths.insert(resolved) {
                return Err(
                    "input, settings, problem, metadata, point and result need distinct paths"
                        .into(),
                );
            }
        }
        if !export.is_empty() {
            if mode == "trace" {
                mode = "point".into();
            }
            if mode != "point"
                || export.iter().any(|p| {
                    !matches!(
                        p.extension().and_then(|s| s.to_str()),
                        Some("json" | "sdpxb")
                    )
                })
            {
                return Err("export needs a separate .json or .sdpxb file in point mode".into());
            }
        }
        let nodes = nodes.unwrap_or(if mode == "trace" || mode == "check" || mode == "replay" {
            32
        } else {
            0
        });
        if nodes == 1 || nodes > 512 {
            return Err("choose 0 or 2..512 Chebyshev nodes".into());
        }
        let nav_tol = nav_tol.unwrap_or(if lambda == 11 { 1e-8 } else { 1e-10 });
        if !nav_tol.is_finite()
            || nav_tol <= 0.
            || !max_ds.is_finite()
            || !matches!(dir, -1.0 | 1.0)
            || max_steps == 0
        {
            return Err("invalid trace parameters".into());
        }
        let (outside, inside, _) = cfg.probes();
        let init = if mode == "check" {
            outside
        } else if trace_only {
            [0.51835, 1.41263]
        } else {
            inside
        };
        if ds.is_some() != de.is_some() {
            return Err("specify both --start-ds and --start-de".into());
        }
        let start = [
            ds.unwrap_or_else(|| init[0].to_string()),
            de.unwrap_or_else(|| init[1].to_string()),
        ];
        let mut tol = |key: &str| {
            fields.remove(key).map(|v| {
                v.as_str()
                    .map(str::to_owned)
                    .unwrap_or_else(|| v.to_string())
            })
        };
        let gap_rel = gap.clone().or_else(|| tol("tol_gap_rel"));
        let gap = gap
            .or_else(|| tol("tol_gap_abs"))
            .unwrap_or_else(|| if lambda == 11 { "1e-11" } else { "1e-16" }.into());
        let gap_rel = gap_rel.unwrap_or_else(|| gap.clone());
        let feas = feas
            .or_else(|| tol("tol_feas"))
            .unwrap_or_else(|| if lambda == 11 { "1e-16" } else { "1e-26" }.into());
        solve |= export.is_empty();
        if point.is_some() && (!solve || mode != "point") {
            return Err("--point requires a point solve".into());
        }
        if !solve && certify {
            return Err("certification requires --solve".into());
        }
        Ok(Self {
            cfg,
            threads,
            bits,
            cruise,
            gap,
            gap_rel,
            point,
            settings,
            feas,
            mode,
            out,
            export,
            solve,
            cascade,
            nodes,
            trace_only,
            dir,
            start,
            max_ds,
            max_steps,
            nav_tol,
            certify,
            check_optimum,
            compare,
            replay,
            max_iter,
            verbose,
        })
    }
    pub fn settings<S: Number>(&self, fast: bool) -> Result<DefaultSettings<S>> {
        let mut s: DefaultSettings<S> = serde_json::from_value(self.settings.clone())?;
        s.verbose = false;
        s.max_threads = self.threads as u32;
        s.max_iter = self.max_iter;
        if s.time_limit.is_infinite() {
            s.time_limit = f64::MAX;
        }
        s.tol_gap_abs = scalar(&self.gap)?;
        s.tol_feas = scalar(&self.feas)?;
        s.tol_gap_rel = scalar(&self.gap_rel)?;
        if s.tol_gap_abs <= S::zero() || s.tol_gap_rel <= S::zero() || s.tol_feas <= S::zero() {
            return Err("positive tolerances required".into());
        }
        if fast && self.cascade {
            s.tol_gap_abs = s.tol_gap_abs.max(scalar(if self.cfg.lambda == 11 {
                "1e-8"
            } else {
                "1e-12"
            })?);
            s.tol_gap_rel = s.tol_gap_rel.max(s.tol_gap_abs);
            s.tol_feas = s.tol_feas.max(scalar(if self.cfg.lambda == 11 {
                "1e-12"
            } else {
                "1e-18"
            })?);
        }
        s.validate()?;
        Ok(s)
    }
}
type Point = [f64; 2];
impl NavConfig {
    pub fn probes(&self) -> (Point, Point, Point) {
        match self.lambda {
            11 => ([0.5145, 1.39], [0.51815, 1.41263], [0.526, 1.47]),
            19 => ([0.51775, 1.4094], [0.51818, 1.4128], [0.5205, 1.432]),
            _ => ([0.5172, 1.4045], [0.51815, 1.41263], [0.5192, 1.421]),
        }
    }
}
