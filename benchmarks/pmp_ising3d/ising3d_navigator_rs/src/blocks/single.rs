//! Single-correlator PMP for the stress-tensor OPE bound.
use super::{
    convolve_entry, identity_convolved_vec, r_cross, radial_seeds, shifted_prefactor, table,
    NavBlock,
};
use crate::{scalar, NavConfig, Number, Result};
use rayon::prelude::*;
use sdpx_arithmetic::{Bits1024, Bits1216, Bits768, Scalar};
use sdpx_pmp::{Normalization, PolynomialMatrix, PolynomialMatrixProgram, Prefactor};
use std::{
    fs::OpenOptions,
    io::{BufWriter, Write},
    path::PathBuf,
    time::Instant,
};

const HELP: &str =
    "ising3d_navigator --generate-single --lambda L --l-max J --output FILE.json|FILE.xml
    [--k-max 60] [--precision 768|1024|1216] [--threads N]
    [--delta-sigma 0.5181489] [--scalar-gap 1.412625]
L is odd. J is the last even spin included, not a half-open upper limit.";

fn decimal<T: Scalar>(v: &[T]) -> Vec<String> {
    v.iter().map(Scalar::decimal_string).collect()
}

struct Single<T> {
    objective: Vec<T>,
    norm: Vec<T>,
    blocks: Vec<NavBlock<T>>,
}

fn generate<T: Number>(cfg: NavConfig, ds: T, gap: T) -> Single<T> {
    let zero = T::zero();
    let seeds = radial_seeds(cfg, zero, zero, false);
    let cb = table(cfg, zero, zero, false, &seeds);
    let stress = &cb.table[1];
    // The stress tensor is at the unitarity threshold Δ=3, spin 2.
    let three = T::from_f64(3.).unwrap();
    let weight = shifted_prefactor(&stress.poles, three, zero);
    let norm: Vec<T> = convolve_entry(&cb, stress, false, ds, cfg)
        .iter()
        .map(|p| p.eval(three) * weight)
        .collect();
    let objective = identity_convolved_vec(false, ds, cfg);
    let blocks = cb
        .table
        .par_iter()
        .enumerate()
        .map(|(i, e)| {
            let spin = 2 * i;
            let shift = if i == 0 {
                gap
            } else {
                T::from_usize(spin + 1).unwrap()
            };
            NavBlock {
                size: 1,
                poles: e.poles.clone(),
                delta_min: shift,
                is_point: false,
                mat: vec![vec![convolve_entry(&cb, e, false, ds, cfg)]],
            }
        })
        .collect();
    Single {
        objective,
        norm,
        blocks,
    }
}

impl<T: Number> Single<T> {
    fn json(&self) -> PolynomialMatrixProgram {
        let rc = r_cross::<T>();
        let matrices = self
            .blocks
            .par_iter()
            .map(|e| {
                let shift = e.delta_min;
                // x = Δ - Δ_min. Shift both numerator and positive prefactor.
                let polynomials = e.mat[0][0]
                    .iter()
                    .map(|p| {
                        let q = p.shift(shift);
                        if q.0.is_empty() {
                            vec![String::from("0")]
                        } else {
                            decimal(&q.0)
                        }
                    })
                    .collect();
                let poles = e
                    .poles
                    .iter()
                    .map(|&p| (p - shift).decimal_string())
                    .collect();
                let prefactor = Prefactor {
                    constant: rc.powf(shift).decimal_string(),
                    base: rc.decimal_string(),
                    poles,
                };
                PolynomialMatrix {
                    polynomials: vec![vec![polynomials]],
                    prefactor: Some(prefactor),
                    ..Default::default()
                }
            })
            .collect();
        PolynomialMatrixProgram {
            objective: decimal(&self.objective),
            normalization: Some(decimal(&self.norm)),
            matrices,
        }
    }
    fn save(
        self,
        dest: &std::path::Path,
        xml: bool,
        start: Instant,
    ) -> Result<(usize, usize, f64, u64)> {
        let (blocks, components, gen) = (
            self.blocks.len(),
            self.objective.len(),
            start.elapsed().as_secs_f64(),
        );
        let mut w = BufWriter::with_capacity(
            4 << 20,
            OpenOptions::new().write(true).create_new(true).open(dest)?,
        );
        self.write(&mut w, xml)?;
        w.flush()?;
        Ok((blocks, components, gen, w.get_ref().metadata()?.len()))
    }

    fn write(self, w: &mut impl Write, xml: bool) -> Result<()> {
        if xml {
            let norm = Normalization::new(&self.objective, self.norm, None)?;
            super::xml::write(w, &self.blocks, &norm)?;
        } else {
            serde_json::to_writer(w, &self.json())?;
        }
        Ok(())
    }
}
fn parsed<T: Number>(cfg: NavConfig, ds: &str, gap: &str) -> Result<Single<T>> {
    let (ds, gap) = (scalar::<T>(ds)?, scalar::<T>(gap)?);
    let half = T::from_f64(0.5).unwrap();
    if ds < half || gap <= half {
        return Err("expected Δσ >= 1/2 and scalar gap > 1/2".into());
    }
    Ok(generate(cfg, ds, gap))
}
pub(crate) fn run(mut args: impl Iterator<Item = String>) -> Result<()> {
    let (mut lambda, mut l_max, mut k_max, mut bits, mut threads) =
        (0usize, 0usize, 60usize, 768usize, 0usize);
    let mut dest = PathBuf::new();
    let (mut ds, mut gap) = ("0.5181489".to_string(), "1.412625".to_string());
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
            "--l-max" => l_max = v.parse()?,
            "--k-max" => k_max = v.parse()?,
            "--precision" => bits = v.parse()?,
            "--threads" => {
                threads = v.parse()?;
                if threads == 0 {
                    return Err("threads must be positive".into());
                }
            }
            "--delta-sigma" => ds = v,
            "--scalar-gap" => gap = v,
            "--output" => dest = PathBuf::from(v),
            _ => return Err(format!("unknown option {key}").into()),
        }
    }
    if !(3..=127).contains(&lambda)
        || lambda % 2 == 0
        || l_max < 2
        || l_max % 2 != 0
        || k_max < 2
        || l_max
            .checked_add(k_max)
            .and_then(|n| n.checked_add(1))
            .is_none()
        || !matches!(
            dest.extension().and_then(|s| s.to_str()),
            Some("json" | "xml")
        )
    {
        return Err(HELP.into());
    }
    let cfg = NavConfig::with_cutoffs(lambda, k_max, l_max);
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build_global()?;
    let t = Instant::now();
    let xml = dest.extension().is_some_and(|ext| ext == "xml");
    let (blocks, components, gen, bytes) = match bits {
        768 => parsed::<Bits768>(cfg, &ds, &gap)?.save(&dest, xml, t)?,
        1024 => parsed::<Bits1024>(cfg, &ds, &gap)?.save(&dest, xml, t)?,
        1216 => parsed::<Bits1216>(cfg, &ds, &gap)?.save(&dest, xml, t)?,
        _ => return Err("use --precision 768, 1024 or 1216".into()),
    };
    println!(
        "{}",
        serde_json::json!({"lambda":lambda,"l_max":l_max,"k_max":k_max,"delta_sigma":ds,
        "scalar_gap":gap,"precision":bits,"threads":rayon::current_num_threads(),
        "blocks":blocks,"components":components,"generation_s":gen,
        "total_s":t.elapsed().as_secs_f64(),"bytes":bytes})
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_traits::{One, Zero};
    use rayon::ThreadPoolBuilder;

    #[test]
    fn xml_eliminates_stress_normalization() -> Result<()> {
        let cfg = NavConfig::with_cutoffs(7, 8, 6);
        let p = parsed::<Bits1216>(cfg, "0.5181489", "1.412625")?;
        let norm = p.json().normalization::<Bits1216>()?;
        let mut data = Vec::new();
        p.write(&mut data, true)?;
        let xml = String::from_utf8(data)?;
        let obj = xml
            .split_once("<objective>")
            .unwrap()
            .1
            .split_once("</objective>")
            .unwrap()
            .0;
        let got = obj
            .split("<elt>")
            .skip(1)
            .map(|s| scalar::<Bits1216>(s.split_once("</elt>").unwrap().0))
            .collect::<Result<Vec<_>>>()?;
        assert_eq!(got.len(), 10);
        assert_eq!(got[0], norm.constant);
        assert_eq!(&got[1..], norm.rhs.as_slice());
        assert_eq!(xml.matches("<polynomialVectorMatrix>").count(), 4);
        assert_eq!(xml.matches("<polynomialVector>").count(), 4);
        Ok(())
    }

    #[test]
    fn stress_tensor_and_thread_invariance() -> Result<()> {
        let small = |l_max, threads| {
            let cfg = NavConfig::with_cutoffs(7, 8, l_max);
            ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| parsed::<Bits768>(cfg, "0.5181489", "1.412625").map(|p| p.json()))
        };
        let a = small(6, 1)?;
        let b = small(6, 4)?;
        assert_eq!(a.objective.len(), 10);
        assert_eq!(a.matrices.len(), 4);
        assert_eq!(b.matrices.len(), 4);
        assert_eq!(a.objective, b.objective);
        assert_eq!(a.normalization, b.normalization);
        assert_eq!(
            serde_json::to_vec(&a.matrices)?,
            serde_json::to_vec(&b.matrices)?
        );
        let stress = &a.matrices[1];
        let pf = stress.prefactor.as_ref().unwrap();
        let mut weight = scalar::<Bits768>(&pf.constant)?;
        for pole in &pf.poles {
            let x = scalar::<Bits768>(pole)?;
            assert!(x < Bits768::zero());
            weight /= -x;
        }
        for (p, norm) in stress.polynomials[0][0]
            .iter()
            .zip(a.normalization.as_ref().unwrap())
        {
            let expected = scalar::<Bits768>(norm)?;
            let value = scalar::<Bits768>(&p[0])? * weight;
            assert!(
                (expected - value).abs()
                    < scalar::<Bits768>("1e-190")? * (Bits768::one() + expected.abs())
            );
        }
        let norm = a.normalization::<Bits768>()?;
        for m in &a.matrices {
            m.sample(&norm, false)?;
        }
        Ok(())
    }
}
