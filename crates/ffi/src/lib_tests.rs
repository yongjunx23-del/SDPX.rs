use super::*;
fn arr(v: &[f64]) -> Scalars {
    Scalars {
        kind: 0,
        reserved: 0,
        count: v.len() as u64,
        f64: v.as_ptr(),
        decimal: ptr::null(),
    }
}
#[test]
fn ffi_preserves_core_ktratio_defaults() {
    fn check<T: Scalar>(bits: u32) {
        let mut input = defaults();
        input.precision_bits = bits;
        let core = DefaultSettings::<T>::default();
        let parsed = unsafe { settings::<T>(&input).unwrap() };
        assert_eq!(parsed.tol_ktratio, core.tol_ktratio);
        assert_eq!(parsed.reduced_tol_ktratio, core.reduced_tol_ktratio);
        let custom = std::ffi::CString::new("1e-5").unwrap();
        input.tol_feas = custom.as_ptr();
        let parsed = unsafe { settings::<T>(&input).unwrap() };
        assert_eq!(parsed.tol_feas, T::decimal("1e-5").unwrap());
        assert_eq!(parsed.tol_ktratio, core.tol_ktratio);
    }
    check::<f64>(53);
    check::<MpFloat<2>>(128);
    check::<MpFloat<4>>(256);
    check::<MpFloat<8>>(512);
    #[cfg(feature = "all-precisions")]
    check::<MpFloat<12>>(768);
    check::<MpFloat<16>>(1024);
    #[cfg(feature = "all-precisions")]
    check::<MpFloat<19>>(1216);
    #[cfg(feature = "all-precisions")]
    check::<MpFloat<32>>(2048);
}
fn lp() -> *mut Handle {
    lp_settings(defaults())
}
fn lp_settings(settings: Settings) -> *mut Handle {
    unsafe {
        let p = Csc {
            rows: 1,
            cols: 1,
            nnz: 0,
            colptr: [0, 0].as_ptr(),
            rowval: ptr::null(),
            values: arr(&[]),
        };
        let a = Csc {
            rows: 1,
            cols: 1,
            nnz: 1,
            colptr: [0, 1].as_ptr(),
            rowval: [0].as_ptr(),
            values: arr(&[-1.0]),
        };
        let c = Cone {
            kind: 1,
            reserved: 0,
            dim: 1,
            alpha: arr(&[]),
        };
        let mut h = ptr::null_mut();
        assert_eq!(
            sdpx_prepare(
                &p,
                &arr(&[1.0]),
                &a,
                &arr(&[-1.0]),
                &c,
                1,
                &settings,
                &mut h
            ),
            0
        );
        h
    }
}
#[test]
fn sampled_descriptor_validation() {
    unsafe {
        assert_eq!(std::mem::size_of::<SampledBlock>(), 104);
        let mut block = SampledBlock {
            row_start: 0,
            column_start: 0,
            dim: 1,
            basis_rows: 1,
            basis_cols: 1,
            basis: arr(&[1.0]),
            weights: arr(&[-1.0]),
        };
        let parsed = sampled_blocks::<f64>(std::slice::from_ref(&block)).unwrap();
        assert_eq!(parsed[0].basis, vec![1.0]);
        assert_eq!(parsed[0].weights, vec![-1.0]);
        block.weights.count = 2;
        assert!(sampled_blocks::<f64>(std::slice::from_ref(&block)).is_err());
        block.weights.count = 1;
        block.dim = u64::MAX;
        assert!(sampled_blocks::<f64>(std::slice::from_ref(&block)).is_err());
        block.dim = 1;
        block.basis_cols = 0;
        block.basis = arr(&[]);
        block.weights = arr(&[]);
        let empty = sampled_blocks::<f64>(std::slice::from_ref(&block)).unwrap();
        assert!(empty[0].basis.is_empty());
        assert!(empty[0].weights.is_empty());
        let mut out = 1usize as *mut Handle;
        assert_eq!(
            sdpx_prepare_sampled(
                ptr::null(),
                ptr::null(),
                ptr::null(),
                ptr::null(),
                ptr::null(),
                0,
                ptr::null(),
                ptr::null(),
                1,
                &mut out
            ),
            1
        );
        assert!(out.is_null());
    }
}
#[test]
fn sampled_public_abi_scalar_psd() {
    unsafe {
        for bits in [
            53,
            512,
            1024,
            #[cfg(feature = "all-precisions")]
            1216,
        ] {
            let mut settings = defaults();
            settings.precision_bits = bits;
            let p = Csc {
                rows: 1,
                cols: 1,
                nnz: 0,
                colptr: [0, 0].as_ptr(),
                rowval: ptr::null(),
                values: arr(&[]),
            };
            let a = Csc {
                rows: 1,
                cols: 1,
                nnz: 0,
                colptr: [0, 0].as_ptr(),
                rowval: ptr::null(),
                values: arr(&[]),
            };
            let cone = Cone {
                kind: 3,
                reserved: 0,
                dim: 1,
                alpha: arr(&[]),
            };
            let block = SampledBlock {
                row_start: 0,
                column_start: 0,
                dim: 1,
                basis_rows: 1,
                basis_cols: 1,
                basis: arr(&[1.0]),
                weights: arr(&[-1.0]),
            };
            let mut h = ptr::null_mut();
            assert_eq!(
                sdpx_prepare_sampled(
                    &p,
                    &arr(&[1.0]),
                    &a,
                    &arr(&[-1.0]),
                    &cone,
                    1,
                    &settings,
                    &block,
                    1,
                    &mut h
                ),
                0
            );
            assert!(!h.is_null());
            assert_eq!(sdpx_solve(h), 0);
            let mut info = std::mem::MaybeUninit::<Info>::uninit();
            assert_eq!(sdpx_get_info(h, info.as_mut_ptr()), 0);
            let info = info.assume_init();
            assert_eq!(info.status, 1);
            assert_eq!(info.working_bits, bits);
            // High precision is checked without f64 conversion in Julia tests.
            assert!((info.objective - 1.0).abs() <= 2e-8);
            assert_eq!(sdpx_destroy(h), 0);
        }
    }
}
#[test]
fn null_and_settings_errors() {
    unsafe {
        assert_eq!(sdpx_solve(ptr::null_mut()), 1);
        assert_eq!(sdpx_default_settings(ptr::null_mut()), 1);
        assert_eq!(sdpx_destroy(ptr::null_mut()), 0);
        let mut s = std::mem::MaybeUninit::<Settings>::uninit();
        assert_eq!(sdpx_default_settings(s.as_mut_ptr()), 0);
        let s = s.assume_init();
        assert_eq!(s.abi_version, 4);
        assert_eq!(s.preprocessing_flags, 7);
        assert_eq!(s.kkt_form, 0);
        assert_eq!(std::mem::size_of::<Settings>(), 88);
        assert_eq!(std::mem::size_of::<Info>(), 112);
    }
}
#[test]
fn abi_version_and_kkt_form_validation() {
    unsafe {
        let mut s = defaults();
        for version in [0, 1, 2, 3, 5] {
            s.abi_version = version;
            let error = settings::<f64>(&s).err().unwrap();
            assert_eq!(error.0, 1);
            assert!(error.1.contains("requires ABI 4"));
        }
        s.abi_version = ABI_VERSION;
        s.kkt_form = 3;
        assert!(settings::<f64>(&s).is_err());
        for (code, name) in [(0, "auto"), (1, "augmented"), (2, "condensed")] {
            s.kkt_form = code;
            assert_eq!(settings::<f64>(&s).unwrap().kkt_form, name);
        }
        s.reserved_0 = 2;
        assert!(settings::<f64>(&s).is_err());
        s.reserved_0 = 1;
        assert!(settings::<f64>(&s).is_err());
        s.reserved_0 = 0;
        s.max_threads = 4;
        let f64_settings = settings::<f64>(&s).unwrap();
        assert_eq!(f64_settings.max_threads, 4);
        assert_eq!(f64_settings.direct_solve_method, "auto");
        s.precision_bits = 128;
        let hp_settings = settings::<MpFloat<2>>(&s).unwrap();
        assert_eq!(hp_settings.max_threads, 4);
        assert_eq!(hp_settings.direct_solve_method, "auto");
    }
}
fn preprocessing_mapping<T: Scalar>(bits: u32) {
    let core = DefaultSettings::<T>::default();
    assert!(core.equilibrate_enable);
    assert!(core.presolve_enable);
    unsafe {
        for flags in 0..=PREPROCESS_ALL {
            let mut s = defaults();
            s.precision_bits = bits;
            s.preprocessing_flags = flags;
            let mapped = settings::<T>(&s).unwrap();
            assert_eq!(mapped.equilibrate_enable, flags & PREPROCESS_RUIZ != 0);
            assert_eq!(mapped.presolve_enable, flags & PREPROCESS_PRESOLVE != 0);
            assert!(!mapped.input_sparse_dropzeros);
            assert_eq!(mapped.tol_feas, core.tol_feas);
            assert_eq!(
                mapped.static_regularization_constant,
                core.static_regularization_constant
            );
            assert_eq!(mapped.max_threads, 1);
        }
    }
}

#[test]
fn preprocessing_flags_map_all_modes() {
    preprocessing_mapping::<f64>(53);
    preprocessing_mapping::<MpFloat<2>>(128);
    preprocessing_mapping::<MpFloat<4>>(256);
    preprocessing_mapping::<MpFloat<8>>(512);
    #[cfg(feature = "all-precisions")]
    preprocessing_mapping::<MpFloat<12>>(768);
    preprocessing_mapping::<MpFloat<16>>(1024);
    #[cfg(feature = "all-precisions")]
    preprocessing_mapping::<MpFloat<19>>(1216);
    #[cfg(feature = "all-precisions")]
    preprocessing_mapping::<MpFloat<32>>(2048);
}

#[test]
fn preprocessing_unknown_bits_are_rejected() {
    unsafe {
        for flags in [8, PREPROCESS_ALL | 8, 1 << 31, u32::MAX] {
            let mut s = defaults();
            s.preprocessing_flags = flags;
            assert_eq!(settings::<f64>(&s).err().unwrap().0, 1);
            s.precision_bits = 512;
            assert_eq!(settings::<MpFloat<8>>(&s).err().unwrap().0, 1);
        }
    }
}

#[test]
fn prepared_solver_receives_preprocessing_flags() {
    unsafe {
        for bits in [53, 512] {
            for flags in 0..=PREPROCESS_ALL {
                let mut s = defaults();
                s.precision_bits = bits;
                s.preprocessing_flags = flags;
                let h = lp_settings(s);
                operate(h, |engine| {
                    dispatch!(engine, typed, {
                        let actual = typed.solver.settings();
                        assert_eq!(actual.equilibrate_enable, flags & PREPROCESS_RUIZ != 0);
                        assert_eq!(actual.presolve_enable, flags & PREPROCESS_PRESOLVE != 0);
                        assert!(!actual.input_sparse_dropzeros);
                        Ok(())
                    })
                })
                .unwrap();
                assert_eq!(sdpx_destroy(h), 0);
            }
        }
    }
}

#[test]
fn solver_name_query_and_actual_info() {
    unsafe {
        // Presolve would fix this one-row LP outright; keep the KKT backend.
        let mut settings = defaults();
        settings.preprocessing_flags &= !PREPROCESS_PRESOLVE;
        let h = lp_settings(settings);
        let mut n = 0;
        assert_eq!(sdpx_get_solver_name(h, ptr::null_mut(), 0, &mut n), 0);
        assert_eq!(n, 6); // qdldl plus NUL
        let mut short = [0x55_u8; 2];
        assert_eq!(
            sdpx_get_solver_name(h, short.as_mut_ptr().cast(), 2, &mut n),
            6
        );
        assert_eq!(short, [0x55; 2]);
        let mut name = vec![0_u8; n as usize];
        assert_eq!(
            sdpx_get_solver_name(h, name.as_mut_ptr().cast(), n, &mut n),
            0
        );
        assert_eq!(name, b"qdldl\0");
        assert_eq!(
            sdpx_get_solver_name(h, ptr::null_mut(), 0, ptr::null_mut()),
            1
        );
        {
            let _guard = (*h).state.lock().unwrap();
            assert_eq!(sdpx_get_solver_name(h, ptr::null_mut(), 0, &mut n), 3);
        }
        let mut info = std::mem::MaybeUninit::<Info>::uninit();
        assert_eq!(sdpx_get_info(h, info.as_mut_ptr()), 0);
        let info = info.assume_init();
        assert_eq!(info.abi_version, 4);
        assert_eq!(info.kkt_form, 1);
        assert_eq!(info.backend_threads, 1);
        assert_eq!(info.cone_threads, 1);
        assert_eq!(sdpx_destroy(h), 0);
    }
}
#[test]
fn reject_unsorted_csc() {
    unsafe {
        let c = Csc {
            rows: 2,
            cols: 1,
            nnz: 2,
            colptr: [0, 2].as_ptr(),
            rowval: [1, 0].as_ptr(),
            values: arr(&[1.0, 1.0]),
        };
        assert!(matrix::<f64>(&c, false).is_err());
    }
}
#[test]
fn zero_time_limit_returns_max_time() {
    unsafe {
        let mut settings = defaults();
        settings.time_limit = 0.0;
        settings.preprocessing_flags &= !PREPROCESS_PRESOLVE;
        let h = lp_settings(settings);
        assert_eq!(sdpx_solve(h), 0);
        let mut info = std::mem::MaybeUninit::<Info>::uninit();
        assert_eq!(sdpx_get_info(h, info.as_mut_ptr()), 0);
        assert_eq!(info.assume_init().status, 8);
        assert_eq!(sdpx_destroy(h), 0);
    }
}
#[test]
fn ffi_initial_primal_is_copied_checked_and_clearable() {
    unsafe {
        for bits in [53, 256] {
            let mut cfg = defaults();
            cfg.precision_bits = bits;
            let h = lp_settings(cfg);
            let mut guess = [0.0];
            assert_eq!(sdpx_set_initial_primal(h, &arr(&guess)), 0);
            guess[0] = f64::NAN;
            assert_ne!(sdpx_set_initial_primal(h, &arr(&guess)), 0);
            assert_ne!(sdpx_set_initial_primal(h, &arr(&[])), 0);
            assert_ne!(sdpx_set_initial_primal(h, ptr::null()), 0);
            assert_eq!(sdpx_solve(h), 0);
            let mut info = std::mem::MaybeUninit::uninit();
            assert_eq!(sdpx_get_info(h, info.as_mut_ptr()), 0);
            let info = info.assume_init();
            assert_eq!(info.status, 1);
            assert!((info.objective - 1.0).abs() < 1e-7);
            assert_eq!(sdpx_set_restart(h, ptr::null()), 0);
            assert_eq!(sdpx_destroy(h), 0);
        }
    }
}

#[test]
fn corrector_budget_is_updatable_without_rebuilding() {
    unsafe {
        let h = lp_settings(defaults());
        for count in [0, 4, 6, u32::MAX] {
            assert_eq!(sdpx_set_max_correctors(h, count), 0);
            assert_eq!(sdpx_solve(h), 0);
            let mut info = std::mem::MaybeUninit::uninit();
            assert_eq!(sdpx_get_info(h, info.as_mut_ptr()), 0);
            let info = info.assume_init();
            assert_eq!(info.status, 1);
            assert!((info.objective - 1.0).abs() < 1e-7);
        }
        assert_eq!(sdpx_destroy(h), 0);
    }
}

#[test]
fn lifecycle_and_update() {
    unsafe {
        // Structural preprocessing can invalidate reusable updates. Keep
        // Ruiz enabled while explicitly disabling presolve and chordal.
        let mut settings = defaults();
        settings.preprocessing_flags = PREPROCESS_RUIZ;
        let h = lp_settings(settings);
        let mut n = 0;
        assert_eq!(sdpx_result_f64(h, ptr::null_mut(), 0, &mut n), 7);
        assert_eq!(sdpx_solve(h), 0);
        assert_eq!(sdpx_result_f64(h, ptr::null_mut(), 0, &mut n), 0);
        let mut v = vec![0.0; n as usize];
        assert_eq!(sdpx_result_f64(h, v.as_mut_ptr(), n, &mut n), 0);
        assert!((v[0] - 1.0).abs() < 1e-7);
        assert_eq!(sdpx_update(h, &arr(&[f64::NAN]), &arr(&[-2.0])), 1);
        assert_eq!(sdpx_result_f64(h, ptr::null_mut(), 0, &mut n), 0);
        assert_eq!(sdpx_update(h, &arr(&[1.0]), &arr(&[-2.0])), 0);
        assert_eq!(sdpx_result_f64(h, ptr::null_mut(), 0, &mut n), 7);
        assert_eq!(sdpx_solve(h), 0);
        assert_eq!(sdpx_result_f64(h, v.as_mut_ptr(), n, &mut n), 0);
        assert!((v[0] - 2.0).abs() < 1e-7);
        assert_eq!(sdpx_destroy(h), 0);
    }
}

#[cfg(feature = "extra-cones")]
#[test]
fn generalized_power_preparation_uses_constructor_conditions() {
    unsafe {
        let p = Csc {
            rows: 1,
            cols: 1,
            nnz: 0,
            colptr: [0, 0].as_ptr(),
            rowval: ptr::null(),
            values: arr(&[]),
        };
        let mut a = Csc {
            rows: 3,
            cols: 1,
            nnz: 0,
            colptr: [0, 0].as_ptr(),
            rowval: ptr::null(),
            values: arr(&[]),
        };
        let invalid_alpha = [0.5, 0.5 + f64::EPSILON];
        let mut cone = Cone {
            kind: 6,
            reserved: 0,
            dim: 1,
            alpha: arr(&invalid_alpha),
        };
        let error = Typed::<f64>::prepare(
            &p,
            &arr(&[0.0]),
            &a,
            &arr(&[0.0; 3]),
            std::slice::from_ref(&cone),
            &defaults(),
            None,
        )
        .err()
        .unwrap();
        assert_eq!(error.0, 1);
        // A single alpha of one is accepted by the generalized constructor.
        a.rows = 2;
        cone.alpha = arr(&[1.0]);
        assert!(Typed::<f64>::prepare(
            &p,
            &arr(&[0.0]),
            &a,
            &arr(&[0.0; 2]),
            std::slice::from_ref(&cone),
            &defaults(),
            None,
        )
        .is_ok());
    }
}

#[test]
fn rejected_structural_update_keeps_result_readable() {
    let solver = DefaultSolver::new(
        &CscMatrix::identity(1),
        &[0.0],
        &CscMatrix::identity(1),
        &[1e30],
        &[SupportedConeT::NonnegativeConeT(1)],
        DefaultSettings {
            verbose: false,
            ..DefaultSettings::default()
        },
    )
    .unwrap();
    assert!(!solver.is_data_update_allowed());
    let mut typed = Typed {
        solver,
        bits: 53,
        solved: false,
    };
    typed.solve().unwrap();
    let before = typed.result().unwrap();
    let status = typed.info().status;
    assert!(unsafe { typed.update(&arr(&[0.0]), &arr(&[1.0])) }.is_err());
    assert_eq!(typed.info().status, status);
    assert_eq!(typed.result().unwrap(), before);
}

#[test]
fn panic_poisons_and_busy_rejects() {
    unsafe {
        let h = lp();
        {
            let _guard = (*h).state.lock().unwrap();
            assert_eq!(sdpx_solve(h), 3);
        }
        assert_eq!(boundary(|| operate(h, |_| panic!("test"))), 5);
        assert_eq!(sdpx_solve(h), 4);
        assert_eq!(sdpx_destroy(h), 0);
    }
}

#[test]
fn limit_cone_kind_carries_rank_in_reserved() {
    let cone = |kind, reserved, dim| Cone {
        kind,
        reserved,
        dim,
        alpha: arr(&[]),
    };
    unsafe {
        assert_eq!(
            cones::<f64>(&[cone(8, 1, 2)]).unwrap(),
            vec![SupportedConeT::OpRelEntropyLimitConeT(2, 1)]
        );
        assert!(cones::<f64>(&[cone(7, 1, 2)]).is_err());
        // min tr T − b over K(2, 1) with a = 2, c = 1: 1 + N − 1/(4N),
        // N = 2 ln 2 − 1; x = svec T | b | a | c, rows a, c, then −x + s = 0
        let p = Csc {
            rows: 6,
            cols: 6,
            nnz: 0,
            colptr: [0; 7].as_ptr(),
            rowval: ptr::null(),
            values: arr(&[]),
        };
        let a = Csc {
            rows: 8,
            cols: 6,
            nnz: 8,
            colptr: [0, 1, 2, 3, 4, 6, 8].as_ptr(),
            rowval: [2, 3, 4, 5, 0, 6, 1, 7].as_ptr(),
            values: arr(&[-1.0, -1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0]),
        };
        let b = [2.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let q = [1.0, 0.0, 1.0, -1.0, 0.0, 0.0];
        let mut settings = defaults();
        settings.precision_bits = 128;
        // rank 2 = n is rejected
        for rank in [2, 1] {
            let cs = [cone(0, 0, 2), cone(8, rank, 2)];
            let mut h = ptr::null_mut();
            let code = sdpx_prepare(
                &p,
                &arr(&q),
                &a,
                &arr(&b),
                cs.as_ptr(),
                2,
                &settings,
                &mut h,
            );
            if rank == 2 {
                assert!(code != 0 && h.is_null());
                continue;
            }
            assert_eq!(code, 0);
            assert_eq!(sdpx_solve(h), 0);
            let mut info = std::mem::MaybeUninit::<Info>::uninit();
            assert_eq!(sdpx_get_info(h, info.as_mut_ptr()), 0);
            let info = info.assume_init();
            assert_eq!(info.status, 1);
            let n = 2.0 * 2f64.ln() - 1.0;
            assert!((info.objective - (1.0 + n - 0.25 / n)).abs() <= 1e-8);
            assert_eq!(sdpx_destroy(h), 0);
        }
        assert_eq!(sdpx_mpi_world_size(), 1);
        assert_eq!(sdpx_mpi_finalize(), 0);
    }
}

#[test]
fn ffi_wire_scalars_prepare_file_and_warm_start() {
    use sdpx_arithmetic::Scalar as _;
    use sdpx_solver::solver::{BinaryOptions, BinaryProblem};
    use std::ffi::CString;

    unsafe {
        // 1) sdpx_wire_info
        let (mut tag53, mut sz53) = (0u64, 0u32);
        assert_eq!(sdpx_wire_info(53, &mut tag53, &mut sz53), 0);
        assert_eq!(sz53, 8);
        assert_eq!(tag53, f64::wire_tag());

        let (mut tag128, mut sz128) = (0u64, 0u32);
        assert_eq!(sdpx_wire_info(128, &mut tag128, &mut sz128), 0);
        assert_eq!(sz128, 28);
        assert_eq!(tag128, MpFloat::<2>::wire_tag());
        assert_eq!(sdpx_wire_info(999, &mut tag128, &mut sz128), 2);

        // 2) Binary wire scalar input (kind = 2) + sdpx_result_wire at 128 bits
        let encode_mp128 = |vals: &[&str]| -> Vec<u8> {
            let mut out = vec![0u8; vals.len() * 28];
            for (k, s) in vals.iter().enumerate() {
                let v: MpFloat<2> = s.parse().unwrap();
                assert!(v.write_wire(&mut out[k * 28..(k + 1) * 28]));
            }
            out
        };
        let wire_scalars = |bytes: &[u8], count: u64| Scalars {
            kind: 2,
            reserved: 28,
            count,
            f64: ptr::null(),
            decimal: bytes.as_ptr().cast(),
        };

        let a_vals = encode_mp128(&["-1", "1"]);
        let q_vals = encode_mp128(&["1"]);
        let b_vals = encode_mp128(&["-2", "5"]);
        let p = Csc {
            rows: 1,
            cols: 1,
            nnz: 0,
            colptr: [0, 0].as_ptr(),
            rowval: ptr::null(),
            values: wire_scalars(&[], 0),
        };
        let a = Csc {
            rows: 2,
            cols: 1,
            nnz: 2,
            colptr: [0, 2].as_ptr(),
            rowval: [0, 1].as_ptr(),
            values: wire_scalars(&a_vals, 2),
        };
        let c = Cone {
            kind: 1,
            reserved: 0,
            dim: 2,
            alpha: arr(&[]),
        };
        let mut s128 = defaults();
        s128.precision_bits = 128;
        s128.preprocessing_flags = PREPROCESS_RUIZ; // presolve off for update + append warm start
        let mut h1 = ptr::null_mut();
        assert_eq!(
            sdpx_prepare(
                &p,
                &wire_scalars(&q_vals, 1),
                &a,
                &wire_scalars(&b_vals, 2),
                &c,
                1,
                &s128,
                &mut h1
            ),
            0
        );
        assert_eq!(sdpx_solve(h1), 0);

        let mut req_bytes = 0u64;
        assert_eq!(sdpx_result_wire(h1, ptr::null_mut(), 0, &mut req_bytes), 0);
        // n=1, m=2 => 1 + 4 + 6 = 11 scalars * 28 bytes = 308 bytes
        assert_eq!(req_bytes, 11 * 28);
        let mut out_wire = vec![0u8; req_bytes as usize];
        assert_eq!(
            sdpx_result_wire(h1, out_wire.as_mut_ptr(), req_bytes, &mut req_bytes),
            0
        );
        let x0 = MpFloat::<2>::read_wire(&out_wire[0..28]).unwrap();
        let obj = MpFloat::<2>::read_wire(&out_wire[5 * 28..6 * 28]).unwrap();
        assert!((x0.to_string().parse::<f64>().unwrap() - 2.0).abs() <= 1e-12);
        assert!((obj.to_string().parse::<f64>().unwrap() - 2.0).abs() <= 1e-12);

        // 3) Same-handle warm start after sdpx_update (2D angle scan pattern)
        let q_new = encode_mp128(&["-1"]);
        assert_eq!(
            sdpx_update(h1, &wire_scalars(&q_new, 1), &wire_scalars(&b_vals, 2)),
            0
        );
        assert_eq!(sdpx_warm_start_from(h1, h1), 0);
        assert_eq!(sdpx_solve(h1), 0);
        let mut info = std::mem::MaybeUninit::<Info>::uninit();
        assert_eq!(sdpx_get_info(h1, info.as_mut_ptr()), 0);
        let info = info.assume_init();
        assert_eq!(info.status, 1);
        assert!((info.objective + 5.0).abs() <= 1e-8);

        // 4) Cross-handle append-cone warm start (append x <= 3 cut to h1!)
        let a2_vals = encode_mp128(&["-1", "1", "1"]);
        let b2_vals = encode_mp128(&["-2", "5", "3"]);
        let a2 = Csc {
            rows: 3,
            cols: 1,
            nnz: 3,
            colptr: [0, 3].as_ptr(),
            rowval: [0, 1, 2].as_ptr(),
            values: wire_scalars(&a2_vals, 3),
        };
        let c2 = [
            Cone {
                kind: 1,
                reserved: 0,
                dim: 2,
                alpha: arr(&[]),
            },
            Cone {
                kind: 1,
                reserved: 0,
                dim: 1,
                alpha: arr(&[]),
            },
        ];
        let mut h2 = ptr::null_mut();
        assert_eq!(
            sdpx_prepare(
                &p,
                &wire_scalars(&q_new, 1),
                &a2,
                &wire_scalars(&b2_vals, 3),
                c2.as_ptr(),
                2,
                &s128,
                &mut h2
            ),
            0
        );
        assert_eq!(sdpx_warm_start_from(h2, h1), 0);
        assert_eq!(sdpx_solve(h2), 0);
        let mut info2 = std::mem::MaybeUninit::<Info>::uninit();
        assert_eq!(sdpx_get_info(h2, info2.as_mut_ptr()), 0);
        let info2 = info2.assume_init();
        assert_eq!(info2.status, 1);
        assert!((info2.objective + 3.0).abs() <= 1e-8);

        // 5) sdpx_prepare_file (.sdpxb) + sdpx_set_checkpoint / sdpx_set_restart
        let tmp_dir = std::env::temp_dir().join(format!(
            "sdpx_ffi_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&tmp_dir).unwrap();
        let sdpxb_path = tmp_dir.join("lp.sdpxb");
        let ckpt_path = tmp_dir.join("lp.ckpt");
        let mut bin_file = std::fs::File::create(&sdpxb_path).unwrap();
        BinaryProblem::<f64>::write_parts(
            &mut bin_file,
            &CscMatrix::zeros((1, 1)),
            &[1.0],
            &CscMatrix::new(2, 1, vec![0, 2], vec![0, 1], vec![-1.0, 1.0]),
            &[-2.0, 5.0],
            &[SupportedConeT::NonnegativeConeT(2)],
            &[],
            &[],
            BinaryOptions::default(),
        )
        .unwrap();
        drop(bin_file);

        let c_sdpxb = CString::new(sdpxb_path.to_str().unwrap()).unwrap();
        let c_ckpt = CString::new(ckpt_path.to_str().unwrap()).unwrap();
        let mut s53 = defaults();
        s53.preprocessing_flags = PREPROCESS_RUIZ;
        let mut hf = ptr::null_mut();
        assert_eq!(sdpx_prepare_file(c_sdpxb.as_ptr(), &s53, &mut hf), 0);
        assert_eq!(sdpx_set_checkpoint(hf, c_ckpt.as_ptr(), 100), 0);
        assert_eq!(sdpx_solve(hf), 0);
        assert!(ckpt_path.exists());

        let mut hf2 = ptr::null_mut();
        assert_eq!(sdpx_prepare_file(c_sdpxb.as_ptr(), &s53, &mut hf2), 0);
        assert_eq!(sdpx_set_restart(hf2, c_ckpt.as_ptr()), 0);
        assert_eq!(sdpx_solve(hf2), 0);
        let mut infof = std::mem::MaybeUninit::<Info>::uninit();
        assert_eq!(sdpx_get_info(hf2, infof.as_mut_ptr()), 0);
        let infof = infof.assume_init();
        assert_eq!(infof.status, 1);
        assert_eq!(infof.iterations, 0);
        assert!((infof.objective - 2.0).abs() <= 1e-8);

        assert_eq!(sdpx_destroy(h1), 0);
        assert_eq!(sdpx_destroy(h2), 0);
        assert_eq!(sdpx_destroy(hf), 0);
        assert_eq!(sdpx_destroy(hf2), 0);
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }
}

#[test]
fn ffi_qr_factor_wire_serial_and_threaded_roundtrip() {
    use sdpx_arithmetic::{MpFloat, Scalar};
    type F = MpFloat<4>;
    let (m, n) = (75usize, 68usize);
    let size = F::wire_size().unwrap();
    let zero: F = "0".parse().unwrap();
    let one: F = "1".parse().unwrap();
    let tol_orth = one.scale_pow2(-230);
    let tol_rec = one.scale_pow2(-225);
    let mut orig = Vec::with_capacity(m * n);
    let mut orig_wire = vec![0u8; m * n * size];
    for j in 0..n {
        for i in 0..m {
            let base = ((i * 17 + j * 31 + 5) % 97) as i64 - 45;
            let v: F = (base + if i == j { 120 } else { 0 })
                .to_string()
                .parse()
                .unwrap();
            assert!(v.write_wire(&mut orig_wire[(j * m + i) * size..(j * m + i + 1) * size]));
            orig.push(v);
        }
    }
    for threads in [1u32, 4u32] {
        let mut q_wire = orig_wire.clone();
        let mut r_wire = vec![0u8; n * n * size];
        let rc = unsafe {
            sdpx_qr_factor_wire(
                256,
                threads,
                m as u64,
                n as u64,
                q_wire.as_mut_ptr(),
                r_wire.as_mut_ptr(),
            )
        };
        assert_eq!(rc, 0);
        let q: Vec<F> = q_wire
            .chunks_exact(size)
            .map(|c| F::read_wire(c).unwrap())
            .collect();
        let r: Vec<F> = r_wire
            .chunks_exact(size)
            .map(|c| F::read_wire(c).unwrap())
            .collect();
        for j in 0..n {
            assert!(r[j + j * n] > zero);
            let d = F::dot_slices(&q[j * m..(j + 1) * m], &q[j * m..(j + 1) * m]) - one;
            assert!(d.abs() < tol_orth);
        }
        for j in 0..n {
            for i in 0..m {
                let mut acc = zero;
                for k in 0..=j {
                    acc = acc + q[i + k * m] * r[k + j * n];
                }
                let err = (acc - orig[i + j * m]).abs();
                assert!(err < tol_rec);
            }
        }
    }
}
