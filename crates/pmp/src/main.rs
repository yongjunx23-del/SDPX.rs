use sdpx_pmp::Result;
use std::path::PathBuf;
fn usage() {
    println!("sdpx-pmp2sdp --input PMP.json|PMP.xml --output NEW_DIRECTORY|FILE.sdpxb [--precision BITS] [--threads N] [--keep-samples]\n\nBITS: MPFR widths from {} (default 512).\nN: concurrent blocks (default: the available cores whose largest-block workspace fits in half the memory allocation, capped by cgroups and PBS).\nBlocks with explicit sample points and scalings of the form r^x/prod(x-p), r = 3-2*sqrt(2) (PyCFTBoot, SDPB.m XML), take SDPB 3.1 sample points and bilinear bases; their recovered prefactor must reproduce every given scaling, otherwise the supplied samples are retained.\n--keep-samples: keep the given sample points, scalings and bases instead.\nWrites uncompressed SDPB sampled JSON to a new directory, or canonical binary .sdpxb when --output ends in .sdpxb. Existing output paths are refused.", sdpx_arithmetic::FRONTEND_PRECISION_HELP);
}
macro_rules! dispatch {
    ( [] (53,$variant:ident,$scalar:ty), $(($bits:literal,$name:ident,$ty:ty),)* ) => {
        fn convert(bits:usize,input:&std::path::Path,output:&std::path::Path,threads:usize,resample:bool)->Result<(usize,usize)> {
            match bits { $($bits => sdpx_pmp::convert_file::<$ty>(input,output,threads,resample),)*
                _ => Err(format!("unsupported precision; use an MPFR width from: {}", sdpx_arithmetic::FRONTEND_PRECISION_HELP).into()), }
        }
    }
}
sdpx_arithmetic::with_frontend_precisions!(dispatch);
fn run() -> Result<()> {
    let mut input = None;
    let mut output = None;
    let mut bits = 512;
    let mut threads = 0;
    let mut resample = true;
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
            "--threads" | "-t" => threads = args.next().ok_or("missing thread count")?.parse()?,
            "--keep-samples" => resample = false,
            _ => return Err(format!("unknown argument: {arg}").into()),
        }
    }
    let input = input.ok_or("--input is required (see --help)")?;
    let output = output.ok_or("--output is required (see --help)")?;
    let (blocks, workers) = convert(bits, &input, &output, threads, resample)?;
    println!(
        "Converted {blocks} blocks at {bits} bits with {workers} workers to {}",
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
