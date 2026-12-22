//! Structural `{σ, ε, T_{μν}}` Λ=43-scale stress-tensor PMP benchmark generator.
//!
//! Produces a strictly primal- and dual-feasible sampled polynomial matrix program
//! written directly to compact binary `.sdpxb` v2 (`FLAG_HAS_SAMPLED_META`) with
//! authentic Laguerre-type damped rational bilinear bases and matrix-channel/border
//! dimensions matching Chang et al. (JHEP 2025, arXiv:2411.15300) at Λ=43:
//!   - `eq_rows` dense equality constraints (default 8192, configurable)
//!   - 1×1, 2×2, 3×3, 5×5, 8×8, and 10×10 polynomial matrix channels
//!     producing PSD cones up to 180×180 (200+ PSD blocks total)
//!
//! Real `blocks_3d` XML/JSON inputs use the identical `sdpx-pmp2sdp --output ...sdpxb`
//! -> `sdpx` solver pipeline.

use crate::Result;
use rayon::prelude::*;
use sdpx_arithmetic::{Bits1024, Bits256, Bits512, Scalar};
use sdpx_pmp::{write_sdpxb, Normalization, SampledColumns, SamplingGrid};
use std::{collections::BTreeMap, path::PathBuf, str::FromStr, time::Instant};

const HELP: &str = "ising3d_navigator --generate-stress-bench --output FILE.sdpxb
    [--eq-rows 8192] [--density 0.25] [--precision 256|512|1024] [--threads N] [--scale full|medium|small]
Generates a strictly feasible {σ, ε, T_μν} Λ=43-scale structural sampled PMP in .sdpxb v2 format.";

#[derive(Clone, Copy)]
struct ChannelSpec {
    dim: usize,
    points: usize,
    count: usize,
}

fn channel_specs(scale: &str) -> Result<Vec<ChannelSpec>> {
    match scale {
        // Matches {σ, ε, T_μν} Λ=43 solver scale: 102 matrix blocks (204 PSD cones,
        // max PSD side 180x180, ~24k primal columns).
        "full" => Ok(vec![
            ChannelSpec { dim: 10, points: 36, count: 2 },  // PSD 180x180
            ChannelSpec { dim: 8, points: 36, count: 4 },   // PSD 144x144
            ChannelSpec { dim: 5, points: 36, count: 12 },  // PSD 90x90
            ChannelSpec { dim: 3, points: 32, count: 24 },  // PSD 48x48
            ChannelSpec { dim: 2, points: 32, count: 30 },  // PSD 32x32
            ChannelSpec { dim: 1, points: 32, count: 30 },  // PSD 16x16
        ]),
        // Medium multi-node stress test (~10k cols, max PSD side 144x144).
        "medium" => Ok(vec![
            ChannelSpec { dim: 8, points: 36, count: 2 },   // PSD 144x144
            ChannelSpec { dim: 5, points: 36, count: 6 },   // PSD 90x90
            ChannelSpec { dim: 3, points: 28, count: 12 },  // PSD 42x42
            ChannelSpec { dim: 2, points: 28, count: 16 },  // PSD 28x28
            ChannelSpec { dim: 1, points: 28, count: 16 },  // PSD 14x14
        ]),
        // Compact CI/validation test (~1.5k cols, max PSD side 40x40).
        "small" => Ok(vec![
            ChannelSpec { dim: 5, points: 16, count: 2 },   // PSD 40x40
            ChannelSpec { dim: 3, points: 14, count: 4 },   // PSD 21x21
            ChannelSpec { dim: 2, points: 12, count: 6 },   // PSD 12x12
            ChannelSpec { dim: 1, points: 12, count: 6 },   // PSD 6x6
        ]),
        _ => Err(format!("unknown --scale {scale}; expected full, medium, or small").into()),
    }
}

#[inline(always)]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[inline(always)]
fn pseudo_entry(seed: u64) -> f64 {
    // Deterministic well-conditioned entry in [-1, 1] \ {0}
    let h = splitmix64(seed);
    let u = ((h >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)); // [0, 1)
    let v = 2.0 * u - 1.0;
    if v.abs() < 0.05 {
        if v >= 0.0 { 0.05 } else { -0.05 }
    } else {
        v
    }
}

fn generate_and_write<T: Scalar + FromStr>(
    dest: &PathBuf,
    eq_rows: usize,
    density: f64,
    scale: &str,
) -> Result<()> {
    let t0 = Instant::now();
    let specs = channel_specs(scale)?;

    // Expand specs into per-block `(block_id, dim, points)`.
    let mut jobs: Vec<(usize, usize, usize)> = Vec::new();
    for s in &specs {
        for _ in 0..s.count {
            let id = jobs.len();
            jobs.push((id, s.dim, s.points));
        }
    }

    // Build genuine damped-rational sampling grids once per distinct `points`.
    let mut unique_points: Vec<usize> = specs.iter().map(|s| s.points).collect();
    unique_points.sort_unstable();
    unique_points.dedup();

    let mut grids: BTreeMap<usize, SamplingGrid<T>> = BTreeMap::new();
    let one = T::one();
    let base = T::from_f64(0.36787944117144233).unwrap(); // 1/e
    for &pts in &unique_points {
        let n_poles = (pts / 4).clamp(1, 8);
        let poles: Vec<T> = (1..=n_poles)
            .map(|k| -T::from_f64(0.5 * (k as f64)).unwrap())
            .collect();
        let grid = SamplingGrid::<T>::new(pts, one, base, poles)?;
        grids.insert(pts, grid);
    }
    let grid_s = t0.elapsed().as_secs_f64();

    let active_per_block = ((eq_rows as f64) * density.clamp(0.05, 1.0)).round() as usize;
    let active_per_block = active_per_block.clamp(1, eq_rows);
    let n_blocks = jobs.len();
    let global_band = (active_per_block / 4).min(eq_rows);
    let local_count = active_per_block - global_band;

    // Build all sampled blocks in parallel. Each block also returns its contribution
    // to `rhs = B^T x*`, where `x*` has 1 on diagonal `(r, r, k)` entries and 0 off-diagonal,
    // guaranteeing strict primal feasibility (`X_j* = sum_k B_j(x_k) I B_j(x_k)^T > 0`).
    // Setting `c_(r,r,k) = sum_parity ||b_parity(x_k)||_2^2` guarantees strict dual feasibility
    // at `y* = 0, Y_j* = I > 0`.
    let results: Result<Vec<(SampledColumns<T>, Vec<(usize, T)>)>> = jobs
        .par_iter()
        .map(|&(block_id, dim, points)| {
            let grid = &grids[&points];
            let tri = dim * (dim + 1) / 2;
            let n_cols = tri * points;

            // Choose sorted unique equality rows active in this block:
            // shared global rows [0..global_band) + block-shifted overlapping window
            // so the border Schur complement is 100% dense and full rank.
            let mut active_rows = Vec::with_capacity(active_per_block);
            for r in 0..global_band {
                active_rows.push(r);
            }
            if local_count > 0 && eq_rows > global_band {
                let span = eq_rows - global_band;
                let start = (block_id * span) / n_blocks.max(1);
                for j in 0..local_count {
                    active_rows.push(global_band + (start + j) % span);
                }
                active_rows.sort_unstable();
                active_rows.dedup();
            }

            // Build `bases` directly from `SamplingGrid` via a tiny dummy sample
            // or extract the exact column-major basis arrays from `SamplingGrid`.
            // Calling `grid.sample` on a 1x1 zero dummy would touch `eq_rows`, so instead
            // we extract `bases` via a 1-eq dummy Normalization.
            let dummy_norm = Normalization::new(&[T::zero(), T::zero()], vec![T::one(), T::zero()], Some(0))?;
            let dummy_poly = [T::zero()];
            let dummy = grid.sample(1, &dummy_norm, |_, _, _| &dummy_poly)?;
            let bases = dummy.bases;

            // Precompute `basis_norm_sq[k] = sum_parity ||basis_parity[:, k]||_2^2`
            let mut basis_norm_sq = vec![T::zero(); points];
            for basis in &bases {
                if basis.is_empty() {
                    continue;
                }
                let h = basis.len() / points;
                for k in 0..points {
                    let col = &basis[k * h..(k + 1) * h];
                    basis_norm_sq[k] += T::dot_slices(col, col);
                }
            }

            let mut c = Vec::with_capacity(n_cols);
            let mut b_cols = Vec::with_capacity(n_cols);
            let mut rhs_accum: Vec<T> = vec![T::zero(); active_rows.len()];

            let col_scale = 1.0 / ((active_rows.len() as f64).sqrt() * (dim as f64));
            let mut col_idx = 0usize;
            for col in 0..dim {
                for row in 0..=col {
                    let is_diag = row == col;
                    for k in 0..points {
                        if is_diag {
                            c.push(basis_norm_sq[k]);
                        } else {
                            c.push(T::zero());
                        }
                        let mut col_entries = Vec::with_capacity(active_rows.len());
                        let base_seed = ((block_id as u64) << 40)
                            ^ ((col_idx as u64) << 20)
                            ^ 0x517c_c1b7_2722_0a95;
                        for (pos, &eq_r) in active_rows.iter().enumerate() {
                            let val_f = pseudo_entry(base_seed ^ (eq_r as u64)) * col_scale;
                            let val = T::from_f64(val_f).unwrap();
                            col_entries.push((eq_r, val));
                            if is_diag {
                                rhs_accum[pos] += val;
                            }
                        }
                        b_cols.push(col_entries);
                        col_idx += 1;
                    }
                }
            }

            let rhs_pairs: Vec<(usize, T)> = active_rows
                .into_iter()
                .zip(rhs_accum)
                .collect();
            Ok((
                SampledColumns {
                    dim,
                    points,
                    width: eq_rows,
                    c,
                    b: b_cols,
                    bases,
                },
                rhs_pairs,
            ))
        })
        .collect();

    let pairs = results?;
    let mut blocks = Vec::with_capacity(pairs.len());
    let mut rhs = vec![T::zero(); eq_rows];
    let mut total_cols = 0usize;
    let mut total_nnz = 0usize;
    let mut total_psd_cones = 0usize;
    let mut max_psd_side = 0usize;
    for (blk, contrib) in pairs {
        total_cols += blk.c.len();
        total_nnz += blk.b.iter().map(Vec::len).sum::<usize>();
        for basis in &blk.bases {
            if !basis.is_empty() {
                total_psd_cones += 1;
                max_psd_side = max_psd_side.max(blk.dim * (basis.len() / blk.points));
            }
        }
        for (r, v) in contrib {
            rhs[r] += v;
        }
        blocks.push(blk);
    }

    let gen_s = t0.elapsed().as_secs_f64();
    let norm = Normalization {
        constant: T::from_f64(1.25).unwrap(),
        rhs,
        pivot: 0,
        norm: vec![T::one(); eq_rows + 1],
    };

    write_sdpxb(&norm, &blocks, dest)?;
    let bytes = std::fs::metadata(dest)?.len();
    println!(
        "{}",
        serde_json::json!({
            "benchmark": "stress_tensor_l43_scale",
            "scale": scale,
            "precision_bits": T::precision_bits(),
            "eq_rows": eq_rows,
            "density": density,
            "blocks": blocks.len(),
            "psd_cones": total_psd_cones,
            "max_psd_side": max_psd_side,
            "primal_cols": total_cols,
            "nnz_a": total_nnz,
            "threads": rayon::current_num_threads(),
            "grid_s": grid_s,
            "gen_s": gen_s,
            "total_s": t0.elapsed().as_secs_f64(),
            "bytes": bytes,
            "output": dest,
        })
    );
    Ok(())
}

pub(crate) fn run(mut args: impl Iterator<Item = String>) -> Result<()> {
    let mut eq_rows = 8192usize;
    let mut density = 0.25f64;
    let mut bits = 512usize;
    let mut threads = 0usize;
    let mut scale = "full".to_owned();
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
            "--eq-rows" => eq_rows = v.parse()?,
            "--density" => density = v.parse()?,
            "--precision" => bits = v.parse()?,
            "--threads" => {
                threads = v.parse()?;
                if threads == 0 {
                    return Err("threads must be positive".into());
                }
            }
            "--scale" => scale = v,
            "--output" => dest = PathBuf::from(v),
            _ => return Err(format!("unknown option {key}").into()),
        }
    }

    if eq_rows == 0 || dest.extension().and_then(|x| x.to_str()) != Some("sdpxb") {
        return Err(HELP.into());
    }
    if dest.exists() {
        return Err("output already exists".into());
    }
    if threads > 0 {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build_global()?;
    }

    match bits {
        256 => generate_and_write::<Bits256>(&dest, eq_rows, density, &scale),
        512 => generate_and_write::<Bits512>(&dest, eq_rows, density, &scale),
        1024 => generate_and_write::<Bits1024>(&dest, eq_rows, density, &scale),
        _ => Err(format!("unsupported --precision {bits}; use 256, 512, or 1024").into()),
    }
}
