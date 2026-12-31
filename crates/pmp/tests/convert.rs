//! Core binary `.sdpxb` / `.pmpb` PMP conversion smoke test.
use sdpx_arithmetic::Bits128;
use sdpx_pmp::{BinaryPmp, BinaryPmpMatrix};
use std::fs;

const PMP: &str = r#"{
  "objective": ["0", "1"],
  "PositiveMatrixWithPrefactorArray": [
    {
      "prefactor": { "constant": "1", "base": "0.5", "poles": [] },
      "polynomials": [[[ ["1", "0", "1"], ["-1"] ]]]
    }
  ]
}"#;

#[test]
fn pmpb_binary_roundtrip_matches_json_bit_identically() {
    let root = std::env::temp_dir().join(format!("sdpx-pmp-{}-pmpb", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir(&root).unwrap();

    let json_in = root.join("in.json");
    fs::write(&json_in, PMP).unwrap();
    let from_json = root.join("from_json.sdpxb");
    sdpx_pmp::convert_file::<Bits128>(&json_in, &from_json, 1, false).unwrap();

    let pmpb_in = root.join("in.pmpb");
    let zero: Bits128 = "0".parse().unwrap();
    let one: Bits128 = "1".parse().unwrap();
    let half: Bits128 = "0.5".parse().unwrap();
    let bin = BinaryPmp::<Bits128> {
        objective: vec![zero, one],
        normalization: None,
        matrices: vec![BinaryPmpMatrix {
            dim: 1,
            prefactor_constant: one,
            prefactor_base: half,
            poles: vec![],
            upper: vec![vec![vec![one, zero, one], vec![-one]]],
        }],
    };
    bin.write_file(&pmpb_in).unwrap();
    let from_pmpb = root.join("from_pmpb.sdpxb");
    sdpx_pmp::convert_file::<Bits128>(&pmpb_in, &from_pmpb, 2, false).unwrap();

    let bytes = fs::read(&from_json).unwrap();
    assert_eq!(&bytes[..8], b"SDPXB\0\x01\0");
    assert_eq!(bytes, fs::read(&from_pmpb).unwrap());
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn pole_quadrature_closed_interval_sampled_values_and_working_basis_work() {
    use sdpx_arithmetic::{Bits256, Scalar};
    use sdpx_pmp::{
        convert_file_with_options,
        encoding::pole_quadrature_encoding_points,
        ConvertOptions, EncodingRule, WorkingBasis,
    };

    let root = std::env::temp_dir().join(format!("sdpx-pmp-{}-adv", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir(&root).unwrap();

    // 1. poleQuadrature exact quadrature moment identity on positive/small poles.
    let zero: Bits256 = "0".parse().unwrap();
    let one: Bits256 = "1".parse().unwrap();
    let p1: Bits256 = "-1e-9".parse().unwrap();
    let p2: Bits256 = "-2.5".parse().unwrap();
    let (nodes, weights) = pole_quadrature_encoding_points::<Bits256>(6, &[zero, p1, p2]).unwrap();
    assert_eq!(nodes.len(), 6);
    assert!(nodes.windows(2).all(|w| w[0] < w[1]));
    assert!(weights.iter().all(|w| *w > zero && w.is_finite()));
    // Exact 0th moment for 2 poles q1 = 1e-6, q2 = 4 (K = 2 => degree 1, exact for f(x)=1):
    // int_0^inf dx / (sqrt(x) (x+q1)(x+q2)) = pi / (sqrt(q1) sqrt(q2) (sqrt(q1) + sqrt(q2))).
    let q1: Bits256 = "1e-6".parse().unwrap();
    let q2: Bits256 = "4".parse().unwrap();
    let (n2, w2) = pole_quadrature_encoding_points::<Bits256>(2, &[-q1, -q2]).unwrap();
    assert_eq!(n2.len(), 2);
    let quad_m0 = w2[0] + w2[1];
    let pi256: Bits256 =
        "3.141592653589793238462643383279502884197169399375105820974944592307816406286209"
            .parse()
            .unwrap();
    let exact_m0 = pi256 / (q1.sqrt() * q2.sqrt() * (q1.sqrt() + q2.sqrt()));
    let tol40: Bits256 = "1e-40".parse().unwrap();
    assert!((quad_m0 - exact_m0).abs() <= exact_m0 * tol40);

    // 2. Closed-interval Chebyshev + sampledValues + poleQuadrature + WorkingBasis framing.
    let adv_pmp = r#"{
      "objective": ["0", "1", "0.25"],
      "normalization": ["1", "0", "0"],
      "PositiveMatrixWithPrefactorArray": [
        {
          "label": "half_line_small_pole",
          "prefactor": { "constant": "1", "base": "0.36787944117144233", "poles": ["-1.5e-10", "-1.0"] },
          "polynomials": [[[ ["1", "0", "1"], ["-1", "0.5"], ["0", "1"] ]]]
        },
        {
          "label": "closed_interval_cheb",
          "domain": { "interval": ["1.0", "5.0"], "polynomialBasis": "chebyshev" },
          "polynomials": [[[ ["2", "0.5", "0.25"], ["-0.5", "0.25"], ["0.1", "-0.2", "0.3"] ]]]
        },
        {
          "label": "sampled_values_block",
          "domain": { "interval": ["0.0", "2.0"], "polynomialBasis": "monomial" },
          "samplePoints": ["0.2", "1.0", "1.8"],
          "sampledValues": [[[ ["1.5", "2.0", "1.5"], ["-0.5", "-0.5", "-0.5"], ["0.1", "0.2", "0.3"] ]]]
        }
      ]
    }"#;
    let json_in = root.join("adv.json");
    fs::write(&json_in, adv_pmp).unwrap();

    let out_sdpxb = root.join("framed.sdpxb");
    let opts = ConvertOptions {
        threads: 2,
        resample: false,
        encoding_rule: EncodingRule::PoleQuadrature,
        encoding_extra_precision: 128,
        working_basis_precision: Some(256),
        working_basis_from: None,
        working_basis_extra_precision: 128,
        start_measure_exponent: 0.5,
        pmp_precision: None,
    };
    let (nblocks, _) = convert_file_with_options::<Bits256>(&json_in, &out_sdpxb, &opts).unwrap();
    assert_eq!(nblocks, 3);
    assert!(out_sdpxb.exists());
    let basis_path = out_sdpxb.with_extension("basis.json");
    assert!(basis_path.exists());

    // Roundtrip working basis sidecar with nontrivial working dual and verify normalization recovery.
    let wb = WorkingBasis::<Bits256>::read_sidecar(&basis_path, None).unwrap();
    let z_work: Vec<Bits256> = vec!["0.25".parse().unwrap(), "-0.5".parse().unwrap()];
    let alpha_orig = wb.to_original_functional(&z_work).unwrap();
    let dot = Bits256::dot_slices(&wb.original_norm, &alpha_orig);
    assert!((dot - one).abs() <= tol40);

    let _ = fs::remove_dir_all(&root);
}
