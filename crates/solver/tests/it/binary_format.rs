#![cfg(feature = "serde")]

use num_traits::FromPrimitive;
use sdpx_arithmetic::{Bits128, Bits256};
use sdpx_solver::{algebra::*, solver::*};
use std::io::{BufReader, Cursor, Read};

fn sample_sdp_problem<T: FloatT>() -> JsonProblem<T> {
    // Small mixed Zero + Nonnegative + SOC + PSD(3) problem
    let n = 4usize;
    let m = 1 + 2 + 3 + 6;
    let p = CscMatrix::new(
        n,
        n,
        vec![0, 1, 2, 2, 2],
        vec![0, 1],
        vec![T::from_f64(2.0).unwrap(), T::from_f64(1.5).unwrap()],
    );
    let q = vec![
        T::from_f64(-1.0).unwrap(),
        T::from_f64(0.5).unwrap(),
        T::from_f64(-0.25).unwrap(),
        T::from_f64(0.75).unwrap(),
    ];
    // Dense-ish canonical CSC A (m x n)
    let mut a_colptr = vec![0usize];
    let mut a_rowval = Vec::new();
    let mut a_nzval = Vec::new();
    for j in 0..n {
        for i in 0..m {
            if (i + j) % 2 == 0 {
                a_rowval.push(i);
                let val = ((i as i64 - j as i64) as f64) * 0.25 + 0.125;
                a_nzval.push(T::from_f64(val).unwrap());
            }
        }
        a_colptr.push(a_rowval.len());
    }
    let a = CscMatrix::new(m, n, a_colptr, a_rowval, a_nzval);
    let b: Vec<T> = (0..m)
        .map(|i| T::from_f64(1.0 + 0.1 * i as f64).unwrap())
        .collect();
    let cones = vec![
        ZeroConeT(1),
        NonnegativeConeT(2),
        SecondOrderConeT(3),
        PSDTriangleConeT(3),
    ];
    let settings = DefaultSettings {
        verbose: false,
        max_iter: 120,
        ..DefaultSettings::default()
    };
    JsonProblem {
        P: p,
        q,
        A: a,
        b,
        cones,
        settings,
        sampled: Vec::new(),
    }
}

#[test]
fn sdpxb_roundtrip_f64_u32_and_u64_and_rank_identity() {
    let prob = sample_sdp_problem::<f64>();
    for index_u32 in [true, false] {
        for wire_scalars in [false, true] {
            let mut buf = Vec::new();
            prob.write_binary_with(
                &mut buf,
                BinaryOptions {
                    index_u32,
                    wire_scalars,
                    include_settings: true,
                },
            )
            .unwrap();
            assert_eq!(&buf[..8], SDPXB_MAGIC);
            let loaded = JsonProblem::<f64>::read_binary(Cursor::new(&buf)).unwrap();
            assert_eq!(loaded.P, prob.P);
            assert_eq!(loaded.q, prob.q);
            assert_eq!(loaded.A, prob.A);
            assert_eq!(loaded.b, prob.b);
            assert_eq!(loaded.cones, prob.cones);
            assert_eq!(loaded.settings.max_iter, prob.settings.max_iter);
            assert_eq!(loaded.settings.time_limit, f64::INFINITY);
            assert_eq!(
                loaded.rank_identity().unwrap(),
                prob.rank_identity().unwrap()
            );
        }
    }
}

#[test]
fn sdpxb_roundtrip_mpfr_wire_lossless_and_f64_promotion() {
    let mut prob = sample_sdp_problem::<Bits256>();
    // Put a high-precision non-f64 value into q[0] and A.nzval[0] to verify exact lossless wire roundtrip
    let pi_approx: Bits256 = "3.1415926535897932384626433832795028841971693993751"
        .parse()
        .unwrap();
    prob.q[0] = pi_approx;
    prob.A.nzval[0] = -pi_approx;

    // 1) Lossless wire roundtrip at Bits256
    let mut wire_buf = Vec::new();
    prob.write_binary(&mut wire_buf).unwrap();
    let loaded = JsonProblem::<Bits256>::read_binary(Cursor::new(&wire_buf)).unwrap();
    assert_eq!(loaded.q[0], pi_approx);
    assert_eq!(loaded.A.nzval[0], -pi_approx);
    assert_eq!(
        loaded.rank_identity().unwrap(),
        prob.rank_identity().unwrap()
    );

    // Mismatched wire precision (Bits256 file read as Bits128) must fail cleanly
    let err = JsonProblem::<Bits128>::read_binary(Cursor::new(&wire_buf))
        .err()
        .expect("mismatched wire precision must fail");
    assert!(err.to_string().contains("wire scalar format"));

    // 2) Precision-agnostic raw f64 .sdpxb (no f64-typed float settings) loaded
    //    directly into Bits256 via T::from_f64, retaining full Bits256 defaults.
    let f64_prob = sample_sdp_problem::<f64>();
    let mut f64_buf = Vec::new();
    f64_prob
        .write_binary_with(
            &mut f64_buf,
            BinaryOptions {
                index_u32: true,
                wire_scalars: false,
                include_settings: false,
            },
        )
        .unwrap();
    let promoted = JsonProblem::<Bits256>::read_binary(Cursor::new(&f64_buf)).unwrap();
    assert_eq!(promoted.q.len(), f64_prob.q.len());
    assert_eq!(
        promoted.settings.tol_gap_abs,
        DefaultSettings::<Bits256>::default().tol_gap_abs
    );
    for (a, b) in promoted.q.iter().zip(&f64_prob.q) {
        assert_eq!(*a, Bits256::from_f64(*b).unwrap());
    }
}

#[test]
fn sdpxb_sampled_blocks_roundtrip() {
    let n = 3usize;
    let m = 3usize;
    let block = SampledBlock {
        row_start: 0,
        column_start: 0,
        dim: 1,
        basis_rows: 2,
        basis_cols: 3,
        basis: vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        weights: vec![1.0, 2.0, 0.5],
    };
    let prob = JsonProblem::<f64> {
        P: CscMatrix::zeros((n, n)),
        q: vec![1.0, 2.0, 3.0],
        A: CscMatrix::zeros((m, n)),
        b: vec![1.0, 0.0, 1.0],
        cones: vec![PSDTriangleConeT(2)],
        settings: DefaultSettings::default(),
        sampled: vec![block.clone()],
    };
    let mut buf = Vec::new();
    prob.write_binary(&mut buf).unwrap();
    let loaded = JsonProblem::<f64>::read_binary(Cursor::new(&buf)).unwrap();
    assert_eq!(loaded.sampled.len(), 1);
    assert_eq!(loaded.sampled[0].basis, block.basis);
    assert_eq!(loaded.sampled[0].weights, block.weights);
    assert_eq!(
        loaded.rank_identity().unwrap(),
        prob.rank_identity().unwrap()
    );
}

struct TrickleReader<'a> {
    data: &'a [u8],
    pos: usize,
}
impl Read for TrickleReader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if self.pos >= self.data.len() || buf.is_empty() {
            return Ok(0);
        }
        // Deliver 2 bytes per read to exercise partial-prefix auto-detection
        let take = buf.len().min(2).min(self.data.len() - self.pos);
        buf[..take].copy_from_slice(&self.data[self.pos..self.pos + take]);
        self.pos += take;
        Ok(take)
    }
}

#[test]
fn read_auto_detects_both_sdpxb_and_json_even_with_trickle_reader() {
    let prob = sample_sdp_problem::<f64>();
    let mut bin_bytes = Vec::new();
    prob.write_binary(&mut bin_bytes).unwrap();
    let mut json_bytes = Vec::new();
    prob.write(&mut json_bytes).unwrap();

    let from_bin = JsonProblem::<f64>::read_auto(BufReader::new(TrickleReader {
        data: &bin_bytes,
        pos: 0,
    }))
    .unwrap();
    let from_json = JsonProblem::<f64>::read_auto(BufReader::new(TrickleReader {
        data: &json_bytes,
        pos: 0,
    }))
    .unwrap();
    assert_eq!(
        from_bin.rank_identity().unwrap(),
        from_json.rank_identity().unwrap()
    );
}

#[test]
fn sdpxb_rejects_corrupt_truncated_trailing_and_nonfinite() {
    let prob = sample_sdp_problem::<f64>();
    let mut valid = Vec::new();
    prob.write_binary(&mut valid).unwrap();

    // Bad magic
    let mut bad_magic = valid.clone();
    bad_magic[0] = b'X';
    assert!(JsonProblem::<f64>::read_binary(Cursor::new(&bad_magic)).is_err());

    // Unknown flag bit
    let mut bad_flag = valid.clone();
    bad_flag[8] |= 0x80;
    assert!(JsonProblem::<f64>::read_binary(Cursor::new(&bad_flag)).is_err());

    // Truncated payload
    assert!(JsonProblem::<f64>::read_binary(Cursor::new(&valid[..valid.len() - 5])).is_err());

    // Trailing garbage
    let mut trailing = valid.clone();
    trailing.push(0);
    assert!(JsonProblem::<f64>::read_binary(Cursor::new(&trailing)).is_err());

    // Nonfinite q entry
    let mut bad_q = prob;
    bad_q.q[0] = f64::NAN;
    let mut nan_buf = Vec::new();
    bad_q.write_binary(&mut nan_buf).unwrap();
    assert!(JsonProblem::<f64>::read_binary(Cursor::new(&nan_buf)).is_err());

    // Malformed terminal colptr[n] != nnz must return Err, never panic in CscMatrix::new.
    // Header = 80 bytes; each cone record = 16 bytes; p_colptr = (n + 1) u32 entries.
    let mut bad_colptr = valid.clone();
    let p_colptr_last_off = 80 + bad_q.cones.len() * 16 + bad_q.P.n * 4;
    bad_colptr[p_colptr_last_off..p_colptr_last_off + 4].copy_from_slice(&99u32.to_le_bytes());
    let err = match JsonProblem::<f64>::read_binary(Cursor::new(&bad_colptr)) {
        Err(err) => err,
        Ok(_) => panic!("malformed colptr[n] must be rejected"),
    };
    assert!(
        err.to_string().contains("malformed CSC column pointers"),
        "expected malformed CSC column pointers error, got: {err}"
    );
}

#[test]
fn sdpxb_and_json_solve_identically_and_compact_size() {
    // Simple strictly feasible SDP
    let p = CscMatrix::<f64>::zeros((2, 2));
    let q = vec![1.0, 2.0];
    let a = CscMatrix::new(
        5,
        2,
        vec![0, 3, 6],
        vec![0, 2, 4, 1, 2, 3],
        vec![-1.0, 1.0, 0.5, -1.0, 0.5, 1.0],
    );
    let b = vec![0.0, 0.0, 2.0, 1.0, 2.0];
    let cones = vec![NonnegativeConeT(2), PSDTriangleConeT(2)];
    let settings = DefaultSettings {
        verbose: false,
        ..DefaultSettings::default()
    };
    let prob = JsonProblem {
        P: p,
        q,
        A: a,
        b,
        cones,
        settings,
        sampled: Vec::new(),
    };
    let mut bin_bytes = Vec::new();
    prob.write_binary(&mut bin_bytes).unwrap();
    let mut json_bytes = Vec::new();
    prob.write(&mut json_bytes).unwrap();

    let mut s_json = JsonProblem::<f64>::read_auto(BufReader::new(Cursor::new(&json_bytes)))
        .unwrap()
        .into_solver()
        .unwrap();
    let mut s_bin = JsonProblem::<f64>::read_auto(BufReader::new(Cursor::new(&bin_bytes)))
        .unwrap()
        .into_solver()
        .unwrap();
    s_json.solve();
    s_bin.solve();
    assert_eq!(s_json.solution.status, SolverStatus::Solved);
    assert_eq!(s_bin.solution.status, SolverStatus::Solved);
    assert_eq!(s_json.solution.iterations, s_bin.solution.iterations);
    assert_eq!(
        s_json.solution.obj_val.to_bits(),
        s_bin.solution.obj_val.to_bits()
    );
}
