use sdpx_pmp::{ConvertOptions, EncodingRule, Result};
use std::path::PathBuf;

fn usage() {
    println!(
        "sdpx-pmp2sdp --input PMP.pmpb|PMP.json|PMP.xml --output FILE.sdpxb [OPTIONS]\n\n\
         OPTIONS:\n\
         --precision BITS                 MPFR width from {} (default 512)\n\
         --threads N                      Concurrent blocks (default: available cores)\n\
         --keep-samples                   Preserve supplied sample points instead of resampling\n\
         --encoding-points RULE           samplePoints (default) or poleQuadrature\n\
         --encoding-extra-precision BITS  Extra cancellation guard bits for poleQuadrature (default 128)\n\
         --working-basis-precision BITS   Enable working-basis framing with Gram precision >= BITS\n\
         --working-basis-from FILE        Reuse an existing .basis.json working basis sidecar\n\
         --working-basis-extra-precision B Extra cancellation guard bits for basis change (default 128)\n\
         --start-measure-exponent A       Feasibility start-measure balancing exponent in [0,1] (default 0.5)\n\
         --pmp-precision BITS             Known accurate bits of input PMP for cancellation checks\n\n\
         Reads binary .pmpb (v1.0) or external SDPB .json / .xml inputs and writes canonical binary .sdpxb (v1.0) directly. Existing output paths are refused.",
        sdpx_arithmetic::FRONTEND_PRECISION_HELP
    );
}

macro_rules! dispatch {
    ( [] (53,$variant:ident,$scalar:ty), $(($bits:literal,$name:ident,$ty:ty),)* ) => {
        fn convert(bits: usize, input: &std::path::Path, output: &std::path::Path, opts: &ConvertOptions) -> Result<(usize, usize)> {
            match bits {
                $($bits => sdpx_pmp::convert_file_with_options::<$ty>(input, output, opts),)*
                _ => Err(format!("unsupported precision; use an MPFR width from: {}", sdpx_arithmetic::FRONTEND_PRECISION_HELP).into()),
            }
        }
    }
}
sdpx_arithmetic::with_frontend_precisions!(dispatch);

fn run() -> Result<()> {
    let mut input = None;
    let mut output = None;
    let mut bits = 512;
    let mut opts = ConvertOptions::default();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--help" | "-h" => {
                usage();
                return Ok(());
            }
            "--version" => {
                println!("sdpx-pmp2sdp {}", env!("CARGO_PKG_VERSION"));
                return Ok(());
            }
            "--input" | "-i" => {
                if input.is_some() {
                    return Err("duplicate --input".into());
                }
                input = Some(PathBuf::from(args.next().ok_or("missing input path")?));
            }
            "--output" | "-o" => {
                if output.is_some() {
                    return Err("duplicate --output".into());
                }
                output = Some(PathBuf::from(args.next().ok_or("missing output path")?));
            }
            "--precision" | "-p" => bits = args.next().ok_or("missing precision")?.parse()?,
            "--threads" | "-t" => opts.threads = args.next().ok_or("missing thread count")?.parse()?,
            "--keep-samples" => opts.resample = false,
            "--encoding-points" => {
                let val = args.next().ok_or("missing --encoding-points value")?;
                opts.encoding_rule = val.parse::<EncodingRule>()?;
            }
            "--encoding-extra-precision" => {
                opts.encoding_extra_precision = args
                    .next()
                    .ok_or("missing --encoding-extra-precision")?
                    .parse()?;
            }
            "--working-basis-precision" => {
                opts.working_basis_precision = Some(
                    args.next()
                        .ok_or("missing --working-basis-precision")?
                        .parse()?,
                );
            }
            "--working-basis-from" => {
                opts.working_basis_from = Some(PathBuf::from(
                    args.next().ok_or("missing --working-basis-from path")?,
                ));
            }
            "--working-basis-extra-precision" => {
                opts.working_basis_extra_precision = args
                    .next()
                    .ok_or("missing --working-basis-extra-precision")?
                    .parse()?;
            }
            "--start-measure-exponent" => {
                opts.start_measure_exponent = args
                    .next()
                    .ok_or("missing --start-measure-exponent")?
                    .parse()?;
            }
            "--pmp-precision" => {
                opts.pmp_precision = Some(args.next().ok_or("missing --pmp-precision")?.parse()?);
            }
            _ => return Err(format!("unknown argument: {arg}").into()),
        }
    }
    let input = input.ok_or("--input is required (see --help)")?;
    let output = output.ok_or("--output is required (see --help)")?;
    let (blocks, workers) = convert(bits, &input, &output, &opts)?;
    println!(
        "Converted {blocks} blocks at {bits} bits ({}) with {workers} workers to {}",
        opts.encoding_rule.as_str(),
        output.display()
    );
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("sdpx-pmp2sdp: {error}");
        std::process::exit(1);
    }
}
