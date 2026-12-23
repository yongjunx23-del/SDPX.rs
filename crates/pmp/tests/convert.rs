//! Golden checks on binary `.sdpxb` (v1.0) & `.pmpb` (v1.0) PMP conversion.
use sdpx_arithmetic::Bits128;
use sdpx_pmp::{BinaryPmp, BinaryPmpMatrix, PolynomialMatrixProgram};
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
fn omit_unset_sampling_fields_for_sdpb() {
    let program: PolynomialMatrixProgram = serde_json::from_str(PMP).unwrap();
    assert_eq!(
        serde_json::to_value(&program).unwrap(),
        serde_json::from_str::<serde_json::Value>(PMP).unwrap()
    );
}

fn convert_bytes(name: &str, threads: usize) -> Vec<u8> {
    let path = std::env::temp_dir().join(format!("sdpx-pmp-{}-{name}.sdpxb", std::process::id()));
    let _ = fs::remove_file(&path);
    let pmp: PolynomialMatrixProgram = serde_json::from_str(PMP).unwrap();
    pmp.write_sdpxb_with_threads::<Bits128>(&path, threads)
        .unwrap();
    let bytes = fs::read(&path).unwrap();
    fs::remove_file(&path).unwrap();
    bytes
}

#[test]
fn sdpxb_output_has_magic_and_matches_across_thread_counts() {
    let b1 = convert_bytes("t1", 1);
    let b2 = convert_bytes("t2", 2);
    assert_eq!(&b1[..8], b"SDPXB\0\x01\0");
    assert_eq!(b1, b2);
}

#[test]
fn existing_output_path_is_refused() {
    let path = std::env::temp_dir().join(format!("sdpx-pmp-{}-exists.sdpxb", std::process::id()));
    fs::write(&path, b"occupied").unwrap();
    let pmp: PolynomialMatrixProgram = serde_json::from_str(PMP).unwrap();
    assert!(pmp.write_sdpxb::<Bits128>(&path).is_err());
    fs::remove_file(&path).unwrap();
}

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

    assert_eq!(fs::read(&from_json).unwrap(), fs::read(&from_pmpb).unwrap());
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn explicit_samples_survive_default_resampling_and_still_validate() {
    let root = std::env::temp_dir().join(format!("sdpx-pmp-{}-samples", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir(&root).unwrap();
    let mut pmp: serde_json::Value = serde_json::from_str(PMP).unwrap();
    let matrix = &mut pmp["PositiveMatrixWithPrefactorArray"][0];
    matrix.as_object_mut().unwrap().remove("prefactor");
    matrix["samplePoints"] = serde_json::json!(["0", "1", "2"]);
    matrix["sampleScalings"] = serde_json::json!(["1", "1", "1"]);
    let input = root.join("input.json");
    fs::write(&input, serde_json::to_vec(&pmp).unwrap()).unwrap();
    let preserved = root.join("preserved.sdpxb");
    let default = root.join("default.sdpxb");
    sdpx_pmp::convert_file::<Bits128>(&input, &preserved, 1, false).unwrap();
    sdpx_pmp::convert_file::<Bits128>(&input, &default, 1, true).unwrap();
    assert_eq!(fs::read(&preserved).unwrap(), fs::read(&default).unwrap());
    pmp["PositiveMatrixWithPrefactorArray"][0]
        .as_object_mut()
        .unwrap()
        .remove("sampleScalings");
    fs::write(&input, serde_json::to_vec(&pmp).unwrap()).unwrap();
    sdpx_pmp::convert_file::<Bits128>(&input, root.join("implicit_scalings.sdpxb"), 1, true)
        .unwrap();
    pmp["PositiveMatrixWithPrefactorArray"][0]["sampleScalings"] =
        serde_json::json!(["1", "0", "1"]);
    fs::write(&input, serde_json::to_vec(&pmp).unwrap()).unwrap();
    let invalid = root.join("invalid.sdpxb");
    assert!(sdpx_pmp::convert_file::<Bits128>(&input, &invalid, 1, true).is_err());
    assert!(!invalid.exists());
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn xml_single_pass_matches_two_pass_and_handles_reversed_order() {
    let xml_normal = r#"<?xml version="1.0" encoding="UTF-8"?>
<sdp>
  <objective><elt>0</elt><elt>1</elt></objective>
  <polynomialVectorMatrices>
    <polynomialVectorMatrix>
      <rows>1</rows><cols>1</cols>
      <elements>
        <polynomialVector>
          <polynomial><coeff>1</coeff><coeff>0</coeff><coeff>1</coeff></polynomial>
          <polynomial><coeff>-1</coeff></polynomial>
        </polynomialVector>
      </elements>
      <samplePoints><elt>0</elt><elt>1</elt><elt>2</elt></samplePoints>
      <sampleScalings><elt>1</elt><elt>1</elt><elt>1</elt></sampleScalings>
    </polynomialVectorMatrix>
  </polynomialVectorMatrices>
</sdp>"#;
    let xml_reversed = r#"<sdp>
  <polynomialVectorMatrices>
    <polynomialVectorMatrix>
      <rows>1</rows><cols>1</cols>
      <elements>
        <polynomialVector>
          <polynomial><coeff>1</coeff><coeff>0</coeff><coeff>1</coeff></polynomial>
          <polynomial><coeff>-1</coeff></polynomial>
        </polynomialVector>
      </elements>
      <samplePoints><elt>0</elt><elt>1</elt><elt>2</elt></samplePoints>
      <sampleScalings><elt>1</elt><elt>1</elt><elt>1</elt></sampleScalings>
    </polynomialVectorMatrix>
  </polynomialVectorMatrices>
  <objective><elt>0</elt><elt>1</elt></objective>
</sdp>"#;
    let root = std::env::temp_dir().join(format!("sdpx-pmp-{}-xml1p", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir(&root).unwrap();
    let f_norm = root.join("norm.xml");
    let f_rev = root.join("rev.xml");
    fs::write(&f_norm, xml_normal).unwrap();
    fs::write(&f_rev, xml_reversed).unwrap();
    let d0 = root.join("out_t0.sdpxb");
    let d1 = root.join("out_t1.sdpxb");
    let d2 = root.join("out_t2.sdpxb");
    let dr = root.join("out_rev.sdpxb");
    sdpx_pmp::convert_file::<Bits128>(&f_norm, &d0, 0, false).unwrap();
    sdpx_pmp::convert_file::<Bits128>(&f_norm, &d1, 1, false).unwrap();
    sdpx_pmp::convert_file::<Bits128>(&f_norm, &d2, 2, false).unwrap();
    sdpx_pmp::convert_file::<Bits128>(&f_rev, &dr, 2, false).unwrap();
    let b1 = fs::read(&d1).unwrap();
    assert_eq!(b1, fs::read(&d0).unwrap());
    assert_eq!(b1, fs::read(&d2).unwrap());
    assert_eq!(b1, fs::read(&dr).unwrap());
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn xml_single_pass_worker_error_does_not_deadlock_producer() {
    // Emit far more polynomialVectorMatrix elements than the bounded channel
    // capacity so workers fail early while the parser still tries to send.
    // Before relinquishing the producer's receiver Arc, this deadlocked.
    let mut xml = String::from(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<sdp>\n\
         <objective><elt>0</elt><elt>1</elt></objective>\n\
         <polynomialVectorMatrices>\n",
    );
    for idx in 0..64 {
        let scaling = if idx < 4 { "0" } else { "1" };
        xml.push_str(&format!(
            "<polynomialVectorMatrix>\
             <rows>1</rows><cols>1</cols>\
             <elements><polynomialVector>\
               <polynomial><coeff>1</coeff></polynomial>\
               <polynomial><coeff>-1</coeff></polynomial>\
             </polynomialVector></elements>\
             <samplePoints><elt>0</elt></samplePoints>\
             <sampleScalings><elt>{scaling}</elt></sampleScalings>\
             </polynomialVectorMatrix>\n"
        ));
    }
    xml.push_str("</polynomialVectorMatrices>\n</sdp>\n");

    let root = std::env::temp_dir().join(format!("sdpx-pmp-{}-xml-err", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir(&root).unwrap();
    let xml_in = root.join("bad.xml");
    let sdpxb_out = root.join("out.sdpxb");
    fs::write(&xml_in, xml).unwrap();

    let (tx, rx) = std::sync::mpsc::channel();
    let in_clone = xml_in.clone();
    let out_clone = sdpxb_out.clone();
    std::thread::spawn(move || {
        let res = sdpx_pmp::convert_file::<Bits128>(&in_clone, &out_clone, 2, false);
        let _ = tx.send(res.is_err());
    });
    let errored = rx
        .recv_timeout(std::time::Duration::from_secs(10))
        .expect("single-pass XML conversion deadlocked instead of returning Err");
    assert!(errored, "invalid sampleScalings=0 must return Err");
    assert!(!sdpxb_out.exists());
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn json_pmp_rejects_positional_top_level_array_and_binary_pmp_validates_shapes() {
    let root = std::env::temp_dir().join(format!("sdpx-pmp-{}-shapes", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir(&root).unwrap();
    let arr_json = root.join("positional.json");
    let out_sdpxb = root.join("out.sdpxb");
    fs::write(
        &arr_json,
        r#"  [["0","1"], null, [{"prefactor":{"constant":"1","base":"0.5","poles":[]},"polynomials":[[[["1","0","1"],["-1"]]]]}]]"#,
    )
    .unwrap();
    assert!(PolynomialMatrixProgram::read(&arr_json).is_err());
    assert!(sdpx_pmp::convert_file::<Bits128>(&arr_json, &out_sdpxb, 1, false).is_err());
    assert!(!out_sdpxb.exists());
    fs::remove_dir_all(root).unwrap();

    // Malformed BinaryPmp structs must return Err instead of panicking in sample_blocks.
    let one: Bits128 = "1".parse().unwrap();
    let half: Bits128 = "0.5".parse().unwrap();
    let empty_obj = BinaryPmp::<Bits128> {
        objective: vec![],
        normalization: None,
        matrices: vec![BinaryPmpMatrix {
            dim: 1,
            prefactor_constant: one,
            prefactor_base: half,
            poles: vec![],
            upper: vec![vec![]],
        }],
    };
    assert!(empty_obj.sample_blocks(1).is_err());

    let bad_tri = BinaryPmp::<Bits128> {
        objective: vec![one, one],
        normalization: None,
        matrices: vec![BinaryPmpMatrix {
            dim: 2,
            prefactor_constant: one,
            prefactor_base: half,
            poles: vec![],
            upper: vec![vec![vec![one], vec![one]]], // dim=2 expects tri=3
        }],
    };
    assert!(bad_tri.sample_blocks(1).is_err());

    let bad_comp = BinaryPmp::<Bits128> {
        objective: vec![one, one],
        normalization: None,
        matrices: vec![BinaryPmpMatrix {
            dim: 1,
            prefactor_constant: one,
            prefactor_base: half,
            poles: vec![],
            upper: vec![vec![vec![one]]], // 1 component instead of 2
        }],
    };
    assert!(bad_comp.sample_blocks(1).is_err());

    let overflow_dim = BinaryPmp::<Bits128> {
        objective: vec![one, one],
        normalization: None,
        matrices: vec![BinaryPmpMatrix {
            dim: usize::MAX,
            prefactor_constant: one,
            prefactor_base: half,
            poles: vec![],
            upper: vec![],
        }],
    };
    assert!(overflow_dim.sample_blocks(1).is_err());
}
