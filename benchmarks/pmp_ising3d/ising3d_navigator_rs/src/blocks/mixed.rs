//! Mixed Ising feasibility PMP in SDPB XML. The isolated OPE direction is free.
use super::{build_ising_blocks, radial_seeds, table, NavBlock};
use crate::{cache, scalar, NavConfig, Number, Result};
use num_traits::Zero;
use sdpx_arithmetic::Bits1216;
use sdpx_pmp::Normalization;
use std::{
    fs::OpenOptions,
    io::{BufWriter, Write},
    path::PathBuf,
    time::Instant,
};

const HELP: &str = "ising3d_navigator --generate-mixed --lambda 11|27|35|43|51 --output FILE.xml
    [--precision 1216] [--threads N] [--delta-sigma 0.5181489] [--delta-epsilon 1.412625]
Free OPE ratio, k_max=40, scalar gaps at 3. The isolated block has size 2.";

fn generate<T: Number>(
    cfg: NavConfig,
    spins: &[usize],
    ds: T,
    de: T,
) -> (Vec<T>, Vec<NavBlock<T>>) {
    let zero = T::zero();
    let delta = de - ds;
    let g1 = table(
        cfg,
        zero,
        zero,
        false,
        &radial_seeds(cfg, zero, zero, false),
    );
    let [r2, r3] = cache::direct(cfg, delta);
    let (g2, g3) = rayon::join(
        || table(cfg, delta, -delta, true, &r2),
        || table(cfg, -delta, -delta, true, &r3),
    );
    let (unit, mut blocks) = build_ising_blocks(ds, de, &g1, &g2, &g3, cfg);
    drop((g1, g2, g3, r2, r3));
    let ne = cfg.l_max / 2 + 1;
    let iso = blocks.pop().expect("missing isolated sector");
    // build_ising_blocks orders sectors as even/even, odd/even, odd/odd.
    let mut kept: Vec<_> = blocks
        .into_iter()
        .enumerate()
        .filter_map(|(i, b)| {
            let spin = if i < 2 * ne {
                2 * (i % ne)
            } else {
                2 * (i - 2 * ne) + 1
            };
            spins.contains(&spin).then_some(b)
        })
        .collect();
    kept.push(iso);
    (unit, kept)
}

pub(crate) fn run(mut args: impl Iterator<Item = String>) -> Result<()> {
    let (mut lambda, mut threads, mut bits) = (27usize, 0usize, 1216usize);
    let (mut ds, mut de) = ("0.5181489".to_owned(), "1.412625".to_owned());
    let mut dest = PathBuf::new();
    while let Some(key) = args.next() {
        if matches!(key.as_str(), "--help" | "-h") {
            println!("{HELP}");
            return Ok(());
        }
        let v = args
            .next()
            .ok_or_else(|| format!("missing value for {key}"))?;
        match key.as_str() {
            "--lambda" => lambda = v.parse()?,
            "--threads" => {
                threads = v.parse()?;
                if threads == 0 {
                    return Err("threads must be positive".into());
                }
            }
            "--precision" => bits = v.parse()?,
            "--delta-sigma" => ds = v,
            "--delta-epsilon" => de = v,
            "--output" => dest = PathBuf::from(v),
            _ => return Err(format!("unknown option {key}").into()),
        }
    }
    if !matches!(lambda, 11 | 27 | 35 | 43 | 51)
        || bits != 1216
        || dest.extension().and_then(|x| x.to_str()) != Some("xml")
    {
        return Err(HELP.into());
    }
    let (s, e) = (scalar::<Bits1216>(&ds)?, scalar::<Bits1216>(&de)?);
    if s <= scalar("0.5")? || e <= s || e >= scalar("3")? {
        return Err("expected 1/2 < Δσ < Δε < 3".into());
    }
    if dest.exists() {
        return Err("output already exists".into());
    }
    let spins: Vec<usize> = if lambda == 11 {
        (0..=8).collect()
    } else {
        (0..=64)
            .chain([67, 68, 71, 72, 75, 76, 79, 80, 83, 84, 87, 88])
            .collect()
    };
    let cfg = NavConfig::with_cutoffs(lambda, 40, *spins.last().unwrap());
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build_global()?;
    let t = Instant::now();
    let (unit, blocks) = generate(cfg, &spins, s, e);
    let nblocks = blocks.len();
    let objective = Normalization::new(&vec![Bits1216::zero(); unit.len()], unit, None)?;
    let gen = t.elapsed().as_secs_f64();
    let mut w = BufWriter::with_capacity(
        4 << 20,
        OpenOptions::new().write(true).create_new(true).open(dest)?,
    );
    super::xml::write(&mut w, &blocks, &objective)?;
    w.flush()?;
    println!(
        "{}",
        serde_json::json!({"lambda":lambda,"k_max":cfg.k_max,"spins":spins,
        "delta_sigma":ds,"delta_epsilon":de,"ope_ratio":"free","isolated_dim":blocks.last().unwrap().size,"precision":bits,
        "threads":rayon::current_num_threads(),"blocks":nblocks,"components":objective.norm.len(),
        "generation_s":gen,"total_s":t.elapsed().as_secs_f64(),"bytes":w.get_ref().metadata()?.len()})
    );
    Ok(())
}
