# Rust PMP converter

`sdpx-pmp2sdp` converts polynomial matrix programs (`.pmpb`, `.json`, or `.xml`)
directly into canonical binary `.sdpxb` (v1.0) conic inputs for `sdpx`.
It is a standalone Rust library and CLI; it needs GMP/MPFR, but no solver,
MPI, BLAS, Julia, or Python runtime.

```sh
cargo build --locked --release -p sdpx-pmp
./target/release/sdpx-pmp2sdp --input problem.json --output problem.sdpxb --precision 512
./target/release/sdpx problem.sdpxb
```

Use `--threads 8` to sample up to eight independent blocks concurrently
(default `--threads 0` uses all available CPU cores). Output is bitwise
identical across thread counts. Single-block inputs use one worker.

Blocks given as explicit sample points and scalings $r^x / \prod(x-p)$,
$r = 3 - 2\sqrt{2}$, with no prefactor (PyCFTBoot, SDPB.m XML) are resampled by
default: they take SDPB 3.1 sample points and bilinear bases from their
recovered prefactor, which must reproduce every given scaling. If this
prefactor cannot be inferred, the valid supplied samples are retained.
`--keep-samples` keeps the given points, scalings, and bases instead.

Input: canonical binary `.pmpb` (v1.0), SDPB JSON, or legacy XML. Output: a new
canonical binary `.sdpxb` (v1.0) file with embedded sampled recovery metadata
(existing output paths are refused). The CLI supports MPFR at 128, 256, 512, or
1024 bits by default — `all-precisions` builds accept every 64-bit increment
from 128 through 2048. The library accepts `MpFloat<N>` with at least 128 bits.
`sdpx` automatically detects the wire precision recorded in `.sdpxb` headers
when `--precision` is omitted.

## Input

JSON numbers are decimal strings. Polynomial coefficients are ordered from
constant to highest degree. The matrix layout is
`polynomials[row][column][objective_coordinate][degree]`.
For example, maximize `y` subject to `1 - y + x² ≥ 0` for all `x ≥ 0`:

```json
{
  "objective": ["0", "1"],
  "PositiveMatrixWithPrefactorArray": [{
    "polynomials": [[[["1", "0", "1"], ["-1"]]]]
  }]
}
```

Without normalization the first coordinate is fixed to one. With
`normalization`, its dot product with the coordinates is fixed to one; the
largest absolute normalization entry is eliminated, as in SDPB. Remaining
coordinates retain their original order.

Optional block fields:

- `prefactor`: `{ "constant": "1", "base": "0.5", "poles": ["-1"] }`.
  Constants must be positive, bases positive, and poles nonpositive.
- `reducedPrefactor`, `samplePoints`, `sampleScalings`,
  `reducedSampleScalings`.
- `bilinearBasis` for both parities, or `bilinearBasis_0` and
  `bilinearBasis_1` separately. Each contains polynomial coefficient lists;
  polynomial `j` has degree `j`, with optional trailing zeros.

Missing sampling data is generated from the prefactor's integrated density;
missing bases are generated from the sampled moment matrix. Automatic
sampling of nonconstant constraints requires a base below one. The default
prefactor is `exp(-x)` (one for constant constraints). XML uses SDPB's
`<sdp>` / `<polynomialVectorMatrices>` schema. Binary `.pmpb` stores typed
wire-encoded polynomials directly without decimal parsing.

## Library

```rust
use sdpx_arithmetic::Bits512;
use sdpx_pmp::PolynomialMatrixProgram;

fn main() -> sdpx_pmp::Result<()> {
    let pmp = PolynomialMatrixProgram::read("problem.json")?;
    pmp.write_sdpxb::<Bits512>("problem.sdpxb")
}
```

The library also provides `write_sdpxb_with_threads::<Bits512>(path, 8)`,
`BinaryPmp::<T>::sample_blocks(threads)`, `BinaryPmp::<T>::write_sdpxb(path, threads)`,
and `sdpx_pmp::convert_file::<Bits512>(input, output, 8, true)` (returning the
block and worker counts; `threads = 0` uses all available cores, `true`
resamples by default, `false` matches `--keep-samples`).
XML inputs whose `<objective>` precedes `<polynomialVectorMatrices>` stream in
a single parallel pass. Conversion rejects malformed dimensions, asymmetric
matrices, non-finite values, decimal underflow, singular moment matrices, and
recovery metadata exceeding the 16 MiB `.sdpxb` limit.

The algorithms and formats are adapted from SDPB 3.1.0's MIT-licensed
`pmp2sdp`; see [provenance](../../provenance/pmp2sdp.json).
Sampling uses safeguarded Newton iteration, then bisection to neighboring
representable values at full working precision; upstream uses Newton iteration
with a half-precision stopping target. Generated coefficients can therefore
differ in their last digits. Supplied sample data is preserved at the requested
precision.

Mathematica `.m`, `.nsv` lists, compressed output, and MPI conversion are not
supported. Standalone CFT bootstrap PMP generators, Navigator/Skydive search,
and spectrum/certification tools live in
[CFT-bootstrap-play](https://github.com/yongjunx23-del/CFT-bootstrap-play).
