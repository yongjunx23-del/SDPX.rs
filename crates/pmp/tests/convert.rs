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
