//! SDPB XML with the normalization coordinate eliminated in working precision.
use super::{r_cross, NavBlock, Poly};
use crate::{Number, Result};
use rayon::prelude::*;
use sdpx_arithmetic::Scalar;
use sdpx_pmp::{Normalization, SamplingGrid};
use std::io::Write;

fn polynomial<T: Scalar>(dst: &mut Vec<u8>, v: &[T]) -> Result<()> {
    write!(dst, "<polynomial>")?;
    if v.is_empty() {
        write!(dst, "<coeff>0</coeff>")?;
    }
    for x in v {
        write!(dst, "<coeff>{}</coeff>", x.decimal_string())?;
    }
    writeln!(dst, "</polynomial>")?;
    Ok(())
}

fn encode<T: Number>(b: &NavBlock<T>, norm: &Normalization<T>) -> Result<Vec<u8>> {
    let mut dst = Vec::new();
    writeln!(
        dst,
        "<polynomialVectorMatrix><rows>{0}</rows><cols>{0}</cols><elements>",
        b.size
    )?;
    let mut count = 1;
    for v in b.mat.iter().flatten() {
        let shifted = |p: &Poly<T>| {
            if b.is_point {
                p.clone()
            } else {
                p.shift(b.delta_min)
            }
        };
        let q = shifted(&v[norm.pivot]).scale(T::one() / norm.norm[norm.pivot]);
        count = count.max(q.0.len());
        writeln!(dst, "<polynomialVector>")?;
        polynomial(&mut dst, &q.0)?;
        for (i, p) in v.iter().enumerate() {
            if i == norm.pivot {
                continue;
            }
            let mut t = shifted(p);
            t.add_scaled(&q, -norm.norm[i]);
            count = count.max(t.0.len());
            polynomial(&mut dst, &t.0)?;
        }
        writeln!(dst, "</polynomialVector>")?;
    }
    let base = if b.is_point { T::one() } else { r_cross::<T>() };
    let poles = b.poles.iter().map(|&x| x - b.delta_min).collect();
    let (rule, polys) = SamplingGrid::with_polynomials(count, base.powf(b.delta_min), base, poles)?;
    writeln!(dst, "</elements><samplePoints>")?;
    for (x, _) in rule.nodes() {
        writeln!(dst, "<elt>{}</elt>", x.decimal_string())?;
    }
    writeln!(dst, "</samplePoints><sampleScalings>")?;
    for (_, w) in rule.nodes() {
        writeln!(dst, "<elt>{}</elt>", w.decimal_string())?;
    }
    // Legacy XML supplies a single polynomial basis for both Gram factors.
    writeln!(dst, "</sampleScalings><bilinearBasis>")?;
    for p in &polys[0] {
        polynomial(&mut dst, p)?;
    }
    writeln!(dst, "</bilinearBasis></polynomialVectorMatrix>")?;
    Ok(dst)
}

pub(super) fn write<T: Number>(
    w: &mut impl Write,
    blocks: &[NavBlock<T>],
    objective: &Normalization<T>,
) -> Result<()> {
    write!(w, "<sdp><objective>")?;
    for x in std::iter::once(&objective.constant).chain(&objective.rhs) {
        if x.is_zero() {
            write!(w, "<elt>0</elt>")?;
        } else {
            write!(w, "<elt>{}</elt>", x.decimal_string())?;
        }
    }
    write!(w, "</objective><polynomialVectorMatrices>")?;
    // Bound additional serialization memory. Each batch is written in spin order.
    for chunk in blocks.chunks(rayon::current_num_threads().clamp(1, 16)) {
        let encoded = chunk
            .par_iter()
            .map(|b| encode(b, objective))
            .collect::<Result<Vec<_>>>()?;
        for x in encoded {
            w.write_all(&x)?;
        }
    }
    writeln!(w, "</polynomialVectorMatrices></sdp>")?;
    Ok(())
}
