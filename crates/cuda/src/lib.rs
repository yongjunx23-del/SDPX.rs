//! Thin safe Rust FFI bridge over the native CUDA C++20 unified INT8 Tensor Core RNS backend.
//!
//! Zero CUDA link-time dependencies: `nvcuda`, `nvrtc`, and `cublas` (CUDA 12 or 13) are
//! dynamically loaded at runtime inside C++ (`cuda_dyn.hpp`). When no compatible GPU is
//! present or `SDPX_GPU=0` is set, every entry point cleanly returns `false` / `None`
//! so `sdpx-solver` transparently falls back to its CPU path.

use sdpx_arithmetic::MpFloat;
use std::ffi::{c_char, c_void, CStr};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

#[repr(C)]
struct SdpxCudaCtx {
    _private: [u8; 0],
}

#[repr(C)]
struct SdpxCudaResidueCache {
    _private: [u8; 0],
}

#[repr(C)]
struct SdpxCudaDenseLdl {
    _private: [u8; 0],
}

#[repr(C)]
struct SdpxCudaDenseBlock {
    _private: [u8; 0],
}

#[repr(C)]
struct SdpxCudaPsdSchur {
    _private: [u8; 0],
}

#[repr(C)]
struct SdpxCudaSocPanel {
    _private: [u8; 0],
}

#[repr(C)]
struct SdpxCudaMpfrMat {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DeviceInfo {
    pub available: i32,
    pub cc_major: i32,
    pub cc_minor: i32,
    pub sm_count: i32,
    pub cublas_version: i32,
    pub total_vram_bytes: u64,
    pub free_vram_bytes: u64,
    pub name: [u8; 128],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Timing {
    pub h2d_ms: f64,
    pub encode_ms: f64,
    pub gemm_ms: f64,
    pub crt_ms: f64,
    pub d2h_ms: f64,
    pub total_ms: f64,
    pub n_mod1: i32,
    pub n_mod2: i32,
    pub total_planes: i32,
}

extern "C" {
    fn sdpx_cuda_create(vram_fraction: f64) -> *mut SdpxCudaCtx;
    fn sdpx_cuda_destroy(ctx: *mut SdpxCudaCtx);
    fn sdpx_cuda_device_info(ctx: *mut SdpxCudaCtx, out: *mut DeviceInfo) -> i32;
    fn sdpx_cuda_trim_scratch(ctx: *mut SdpxCudaCtx);
    fn sdpx_cuda_last_error(ctx: *mut SdpxCudaCtx) -> *const c_char;

    fn sdpx_cuda_cache_create() -> *mut SdpxCudaResidueCache;
    fn sdpx_cuda_cache_destroy(cache: *mut SdpxCudaResidueCache);
    fn sdpx_cuda_cache_clear(cache: *mut SdpxCudaResidueCache);

    fn sdpx_cuda_gemm_f64(
        ctx: *mut SdpxCudaCtx,
        ta: c_char,
        tb: c_char,
        m: i32,
        n: i32,
        k: i32,
        alpha: f64,
        a: *const f64,
        lda: i32,
        b: *const f64,
        ldb: i32,
        beta: f64,
        c: *mut f64,
        ldc: i32,
        upper_only: i32,
        timing_out: *mut Timing,
    ) -> i32;

    fn sdpx_cuda_gemm_mpfr(
        ctx: *mut SdpxCudaCtx,
        n_limbs: i32,
        ta: c_char,
        tb: c_char,
        m: i32,
        n: i32,
        k: i32,
        a: *const c_void,
        lda: i32,
        b: *const c_void,
        ldb: i32,
        c: *mut c_void,
        ldc: i32,
        upper_only: i32,
        packed_upper: i32,
        cache_b: *mut SdpxCudaResidueCache,
        cache_b_hash: u64,
        timing_out: *mut Timing,
    ) -> i32;

    fn sdpx_cuda_diag_congruence_mpfr(
        ctx: *mut SdpxCudaCtx,
        n_limbs: i32,
        d: i32,
        k: i32,
        a_col_major: *const c_void,
        w: *const c_void,
        gram_out: *mut c_void,
        cache_a: *mut SdpxCudaResidueCache,
        cache_a_hash: u64,
        timing_out: *mut Timing,
    ) -> i32;

    fn sdpx_cuda_ldl_f64_create(ctx: *mut SdpxCudaCtx, n: i32) -> *mut SdpxCudaDenseLdl;
    fn sdpx_cuda_ldl_f64_destroy(ldl: *mut SdpxCudaDenseLdl);
    fn sdpx_cuda_ldl_f64_factor(
        ctx: *mut SdpxCudaCtx,
        ldl: *mut SdpxCudaDenseLdl,
        a_lower_col_major: *const f64,
        lda: i32,
        signs: *const i8,
        signs_len: i32,
        has_reg: i32,
        reg_eps: f64,
        reg_delta: f64,
        reg_count_out: *mut u64,
    ) -> i32;
    fn sdpx_cuda_ldl_f64_solve(
        ctx: *mut SdpxCudaCtx,
        ldl: *mut SdpxCudaDenseLdl,
        nrhs: i32,
        b_col_major: *mut f64,
        ldb: i32,
    ) -> i32;
    fn sdpx_cuda_ldl_f64_download(
        ctx: *mut SdpxCudaCtx,
        ldl: *mut SdpxCudaDenseLdl,
        l_out: *mut f64,
        dinv_out: *mut f64,
    ) -> i32;
    fn sdpx_cuda_ldl_f64_trsm(
        ctx: *mut SdpxCudaCtx,
        ldl: *mut SdpxCudaDenseLdl,
        start: i32,
        width: i32,
        cols: i32,
        y_col_major: *mut f64,
    ) -> i32;
    fn sdpx_cuda_weighted_gram_f64(
        ctx: *mut SdpxCudaCtx,
        g: i32,
        q: i32,
        y_col_major: *const f64,
        dinv: *const f64,
        prod_upper_col_major: *mut f64,
    ) -> i32;
    fn sdpx_cuda_ldl_f64_forward(
        ctx: *mut SdpxCudaCtx,
        ldl: *mut SdpxCudaDenseLdl,
        nrhs: i32,
        x_col_major: *mut f64,
        ldx: i32,
    ) -> i32;
    fn sdpx_cuda_ldl_f64_backward(
        ctx: *mut SdpxCudaCtx,
        ldl: *mut SdpxCudaDenseLdl,
        nrhs: i32,
        x_col_major: *mut f64,
        ldx: i32,
    ) -> i32;
    fn sdpx_cuda_db_create(ctx: *mut SdpxCudaCtx, n: i32, m: i32) -> *mut SdpxCudaDenseBlock;
    fn sdpx_cuda_db_destroy(db: *mut SdpxCudaDenseBlock);
    fn sdpx_cuda_db_factor(
        ctx: *mut SdpxCudaCtx,
        db: *mut SdpxCudaDenseBlock,
        h_upper_col_major: *const f64,
        y_col_major: *const f64,
        s_upper_col_major: *const f64,
        has_reg: i32,
        reg_eps: f64,
        reg_delta: f64,
    ) -> i32;
    fn sdpx_cuda_db_solve(
        ctx: *mut SdpxCudaCtx,
        db: *mut SdpxCudaDenseBlock,
        nrhs: i32,
        x_col_major: *mut f64,
        b_col_major: *const f64,
    ) -> i32;
    fn sdpx_cuda_db_residual_h(
        ctx: *mut SdpxCudaCtx,
        db: *mut SdpxCudaDenseBlock,
        k_diag: *const f64,
        point_u: *const f64,
        out_u: *mut f64,
        has_rhs: i32,
    ) -> i32;
    fn sdpx_cuda_db_zero_h(ctx: *mut SdpxCudaCtx, db: *mut SdpxCudaDenseBlock) -> i32;
    fn sdpx_cuda_db_upload_packed_h(
        ctx: *mut SdpxCudaCtx,
        db: *mut SdpxCudaDenseBlock,
        h_packed_upper: *const f64,
    ) -> i32;
    fn sdpx_cuda_db_upload_csc_h(
        ctx: *mut SdpxCudaCtx,
        db: *mut SdpxCudaDenseBlock,
        col_ptr: *const i32,
        row_val: *const i32,
        nz_val: *const f64,
    ) -> i32;
    fn sdpx_cuda_db_get_diag(
        ctx: *mut SdpxCudaCtx,
        db: *mut SdpxCudaDenseBlock,
        diag_out: *mut f64,
    ) -> i32;
    fn sdpx_cuda_db_factor_preloaded(
        ctx: *mut SdpxCudaCtx,
        db: *mut SdpxCudaDenseBlock,
        diag_shift: *const f64,
        y_col_major: *const f64,
        s_upper_col_major: *const f64,
        has_reg: i32,
        reg_eps: f64,
        reg_delta: f64,
    ) -> i32;
    fn sdpx_cuda_db_download_h_upper(
        ctx: *mut SdpxCudaCtx,
        db: *mut SdpxCudaDenseBlock,
        h_upper_col_major: *mut f64,
    ) -> i32;
    fn sdpx_cuda_db_set_c_diag(
        ctx: *mut SdpxCudaCtx,
        db: *mut SdpxCudaDenseBlock,
        c_diag: *const f64,
        has_nonzero_c: i32,
    ) -> i32;
    fn sdpx_cuda_db_set_diag(
        ctx: *mut SdpxCudaCtx,
        db: *mut SdpxCudaDenseBlock,
        k_diag: *const f64,
    ) -> i32;
    fn sdpx_cuda_db_residual_full(
        ctx: *mut SdpxCudaCtx,
        db: *mut SdpxCudaDenseBlock,
        point: *const f64,
        out: *mut f64,
        has_rhs: i32,
    ) -> i32;

    fn sdpx_cuda_psd_schur_create(
        ctx: *mut SdpxCudaCtx,
        n: i32,
        n_cols: i32,
        width: i32,
        ap_ptr: *const i32,
        ap_q: *const u16,
        ap_p: *const u16,
        ap_val: *const f64,
        col_ptr: *const i32,
        col_pos: *const i32,
        col_val: *const f64,
        col_map: *const i32,
        global_col: *const i32,
    ) -> *mut SdpxCudaPsdSchur;
    fn sdpx_cuda_psd_schur_destroy(ps: *mut SdpxCudaPsdSchur);
    fn sdpx_cuda_psd_schur_eval(
        ctx: *mut SdpxCudaCtx,
        ps: *mut SdpxCudaPsdSchur,
        ginv_col_major: *const f64,
        packed_out: *mut f64,
    ) -> i32;
    fn sdpx_cuda_psd_schur_eval_add_db(
        ctx: *mut SdpxCudaCtx,
        ps: *mut SdpxCudaPsdSchur,
        ginv_col_major: *const f64,
        db: *mut SdpxCudaDenseBlock,
        scale: f64,
    ) -> i32;

    fn sdpx_cuda_batched_svd_f64(
        ctx: *mut SdpxCudaCtx,
        n_cones: i32,
        dims: *const i32,
        mat_offsets: *const i32,
        s_offsets: *const i32,
        total_mat_elems: i32,
        total_s_elems: i32,
        a_concat: *const f64,
        vt_concat: *mut f64,
        s_concat: *mut f64,
        ok_out: *mut i32,
    ) -> i32;
    fn sdpx_cuda_dense_block_factor_f64(
        ctx: *mut SdpxCudaCtx,
        n: i32,
        m: i32,
        h_upper_col_major: *mut f64,
        y_col_major: *mut f64,
        s_upper_col_major: *mut f64,
        has_reg: i32,
        reg_eps: f64,
        reg_delta: f64,
        s_factored_out: *mut i32,
    ) -> i32;

    fn sdpx_cuda_soc_panel_create(
        ctx: *mut SdpxCudaCtx,
        n_limbs: i32,
        k: i32,
        d: i32,
        n_blocks: i32,
        row_off: *const i32,
        blk_dim: *const i32,
        mat_off: *const i32,
        total_mat_elems: i32,
        a_rows_host: *const c_void,
    ) -> *mut SdpxCudaSocPanel;
    fn sdpx_cuda_soc_panel_destroy(sp: *mut SdpxCudaSocPanel);
    fn sdpx_cuda_soc_panel_eval_gram(
        ctx: *mut SdpxCudaCtx,
        sp: *mut SdpxCudaSocPanel,
        m_blocks_host: *const c_void,
        gram_upper_col_major: *mut c_void,
    ) -> i32;
    fn sdpx_cuda_soc_panel_gemv(
        ctx: *mut SdpxCudaCtx,
        sp: *mut SdpxCudaSocPanel,
        trans: i32,
        x_host: *const c_void,
        y_host: *mut c_void,
    ) -> i32;

    fn sdpx_cuda_mpfr_cholesky(
        ctx: *mut SdpxCudaCtx,
        n_limbs: i32,
        n: i32,
        a_inout: *mut c_void,
    ) -> i32;
    fn sdpx_cuda_mpfr_lower_inv(
        ctx: *mut SdpxCudaCtx,
        n_limbs: i32,
        n: i32,
        l_host: *const c_void,
        li_out: *mut c_void,
    ) -> i32;
    fn sdpx_cuda_mpfr_spd_inverse(
        ctx: *mut SdpxCudaCtx,
        n_limbs: i32,
        n: i32,
        l_host: *const c_void,
        inv_out: *mut c_void,
    ) -> i32;
    fn sdpx_cuda_mpfr_leaf_ldl_spd(
        ctx: *mut SdpxCudaCtx,
        n_limbs: i32,
        n: i32,
        ld: i32,
        l_inout: *mut c_void,
        dinv_out: *mut c_void,
    ) -> i32;
    fn sdpx_cuda_mpfr_trsm_lower(
        ctx: *mut SdpxCudaCtx,
        n_limbs: i32,
        n: i32,
        nrhs: i32,
        l_host: *const c_void,
        ld_l: i32,
        b_inout: *mut c_void,
        ld_b: i32,
        trans_l: i32,
        unit_diag: i32,
    ) -> i32;

    fn sdpx_cuda_mpfr_mat_create(
        ctx: *mut SdpxCudaCtx,
        n_limbs: i32,
        rows: i32,
        cols: i32,
    ) -> *mut SdpxCudaMpfrMat;
    fn sdpx_cuda_mpfr_mat_destroy(mat: *mut SdpxCudaMpfrMat);
    fn sdpx_cuda_mpfr_mat_upload_rect(
        ctx: *mut SdpxCudaCtx,
        mat: *mut SdpxCudaMpfrMat,
        r0: i32,
        c0: i32,
        mr: i32,
        nc: i32,
        host_src: *const c_void,
        ld_src: i32,
    ) -> i32;
    fn sdpx_cuda_mpfr_mat_download_rect(
        ctx: *mut SdpxCudaCtx,
        mat: *mut SdpxCudaMpfrMat,
        r0: i32,
        c0: i32,
        mr: i32,
        nc: i32,
        host_dst: *mut c_void,
        ld_dst: i32,
    ) -> i32;
    fn sdpx_cuda_mpfr_mat_set_identity(ctx: *mut SdpxCudaCtx, mat: *mut SdpxCudaMpfrMat) -> i32;
    fn sdpx_cuda_mpfr_mat_qr_update(
        ctx: *mut SdpxCudaCtx,
        mat: *mut SdpxCudaMpfrMat,
        r0: i32,
        c0: i32,
        rem_r: i32,
        rem_c: i32,
        nb: i32,
        v_host: *const c_void,
        t_host: *const c_void,
        trans_t: i32,
    ) -> i32;
    fn sdpx_cuda_mpfr_mat_schur_sub_lower(
        ctx: *mut SdpxCudaCtx,
        mat: *mut SdpxCudaMpfrMat,
        pe: i32,
        rem: i32,
        b: i32,
        w21_host: *const c_void,
        ldw: i32,
        l21_host: *const c_void,
        ldl: i32,
    ) -> i32;
    fn sdpx_cuda_mpfr_lower_inv_step(
        ctx: *mut SdpxCudaCtx,
        mat_l: *mut SdpxCudaMpfrMat,
        mat_x: *mut SdpxCudaMpfrMat,
        k0: i32,
        n1: i32,
        n2: i32,
    ) -> i32;
}

struct RawCtx(*mut SdpxCudaCtx);
unsafe impl Send for RawCtx {}
impl Drop for RawCtx {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { sdpx_cuda_destroy(self.0) };
        }
    }
}

static CTX_INITIALIZED: AtomicBool = AtomicBool::new(false);

fn global_ctx() -> Option<&'static Mutex<RawCtx>> {
    static CTX: OnceLock<Option<Mutex<RawCtx>>> = OnceLock::new();
    CTX.get_or_init(|| {
        CTX_INITIALIZED.store(true, Ordering::Release);
        if std::env::var("SDPX_GPU").is_ok_and(|v| v == "0" || v.eq_ignore_ascii_case("off")) {
            return None;
        }
        let frac = std::env::var("SDPX_GPU_VRAM_FRACTION")
            .ok()
            .and_then(|s| s.parse::<f64>().ok())
            .unwrap_or(0.8);
        let ptr = unsafe { sdpx_cuda_create(frac) };
        if ptr.is_null() {
            None
        } else {
            if verbose() {
                let mut info = std::mem::MaybeUninit::<DeviceInfo>::zeroed();
                if unsafe { sdpx_cuda_device_info(ptr, info.as_mut_ptr()) } != 0 {
                    let info = unsafe { info.assume_init() };
                    let end = info.name.iter().position(|&b| b == 0).unwrap_or(128);
                    let name = String::from_utf8_lossy(&info.name[..end]);
                    eprintln!(
                        "sdpx-cuda: active {} (sm_{}{}, {} SMs, cuBLAS {}, {:.1}/{:.1} GiB free)",
                        name,
                        info.cc_major,
                        info.cc_minor,
                        info.sm_count,
                        info.cublas_version,
                        info.free_vram_bytes as f64 / 1073741824.0,
                        info.total_vram_bytes as f64 / 1073741824.0
                    );
                }
            }
            Some(Mutex::new(RawCtx(ptr)))
        }
    })
    .as_ref()
}

fn verbose() -> bool {
    std::env::var("SDPX_GPU_VERBOSE").is_ok_and(|v| v == "1")
}

/// Whether a CUDA INT8 Tensor Core device is available and enabled.
pub fn available() -> bool {
    global_ctx().is_some()
}

/// Release transient GPU scratch arenas (preserving persistent operand caches).
pub fn trim_scratch() {
    if !CTX_INITIALIZED.load(Ordering::Acquire) {
        return;
    }
    if let Some(m) = global_ctx() {
        if let Ok(guard) = m.lock() {
            unsafe { sdpx_cuda_trim_scratch(guard.0) };
        }
    }
}

/// Persistent device-side INT8 residue cache for constant operands (`ub_cache`, `mpfr_a_cache`, `FixedRows`).
#[derive(Debug)]
pub struct GpuResidueCache {
    ptr: *mut SdpxCudaResidueCache,
}
unsafe impl Send for GpuResidueCache {}
unsafe impl Sync for GpuResidueCache {}

impl GpuResidueCache {
    pub fn new() -> Self {
        Self {
            ptr: unsafe { sdpx_cuda_cache_create() },
        }
    }
    pub fn clear(&mut self) {
        if !self.ptr.is_null() {
            unsafe { sdpx_cuda_cache_clear(self.ptr) };
        }
    }
}

impl Default for GpuResidueCache {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for GpuResidueCache {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { sdpx_cuda_cache_destroy(self.ptr) };
            self.ptr = std::ptr::null_mut();
        }
    }
}

/// Minimum `m * n * k` to amortize PCIe H2D/D2H for exact MPFR INT8-RNS products,
/// scaling down with precision since higher limbs do quadratically more arithmetic per element.
pub const fn min_mpfr_work(n_limbs: usize) -> usize {
    match n_limbs {
        0..=2 => 1 << 21,
        3..=4 => 1 << 20,
        5..=8 => 1 << 18,
        9..=16 => 1 << 16,
        _ => 1 << 15,
    }
}
/// Minimum `m * n * k` for host-to-host f64 INT8-RNS GEMM/SYRK.
pub const MIN_F64_WORK: usize = 1 << 23;

/// Exact single-rounding MPFR matrix multiply `op(A) * op(B)` via unified INT8 Tensor Core RNS.
/// Returns `true` if executed on GPU, `false` if caller should keep CPU path.
#[allow(clippy::too_many_arguments)]
pub fn gemm_mpfr<const N: usize>(
    ta: u8,
    tb: u8,
    m: usize,
    n: usize,
    k: usize,
    a: &[MpFloat<N>],
    lda: usize,
    b: &[MpFloat<N>],
    ldb: usize,
    out: &mut [MpFloat<N>],
    ldc: usize,
    upper_only: bool,
    packed_upper: bool,
    mut cache_b: Option<&mut GpuResidueCache>,
    cache_b_hash: u64,
) -> bool {
    let min_work = min_mpfr_work(N);
    let work = m.saturating_mul(n).saturating_mul(k);
    if work < min_work || k > 131_071 || N == 0 || N > 32 {
        return false;
    }
    let Some(lock) = global_ctx() else {
        return false;
    };
    let guard = if work >= min_work.saturating_mul(8) {
        let Ok(g) = lock.lock() else { return false };
        g
    } else {
        let Ok(g) = lock.try_lock() else { return false };
        g
    };
    let mut tm = Timing::default();
    let tm_ptr = if verbose() {
        &mut tm as *mut Timing
    } else {
        std::ptr::null_mut()
    };
    let cb_ptr = cache_b
        .as_deref_mut()
        .map_or(std::ptr::null_mut(), |c| c.ptr);
    let ok = unsafe {
        sdpx_cuda_gemm_mpfr(
            guard.0,
            N as i32,
            ta as c_char,
            tb as c_char,
            m as i32,
            n as i32,
            k as i32,
            a.as_ptr().cast(),
            lda as i32,
            b.as_ptr().cast(),
            ldb as i32,
            out.as_mut_ptr().cast(),
            ldc as i32,
            i32::from(upper_only),
            i32::from(packed_upper),
            cb_ptr,
            cache_b_hash,
            tm_ptr,
        )
    };
    if ok != 0 {
        if verbose() {
            eprintln!(
                "sdpx-cuda: mpfr<{}> {}x{}x{} up={} mods={}+{} total={:.2}ms (h2d={:.2} enc={:.2} gemm={:.2} crt={:.2} d2h={:.2})",
                N * 64, m, n, k, upper_only as u8, tm.n_mod1, tm.n_mod2,
                tm.total_ms, tm.h2d_ms, tm.encode_ms, tm.gemm_ms, tm.crt_ms, tm.d2h_ms
            );
        }
        true
    } else {
        if verbose() {
            let err = unsafe { CStr::from_ptr(sdpx_cuda_last_error(guard.0)) };
            eprintln!("sdpx-cuda: mpfr fallback ({})", err.to_string_lossy());
        }
        false
    }
}

/// Exact single-rounding 3-way weighted Gram `A^T * diag(w) * A` (upper triangle) via INT8-RNS.
#[allow(clippy::too_many_arguments)]
pub fn diag_congruence_mpfr<const N: usize>(
    d: usize,
    k: usize,
    a_col_major: &[MpFloat<N>],
    w: &[MpFloat<N>],
    gram_out: &mut [MpFloat<N>],
    cache_a: Option<&mut GpuResidueCache>,
    cache_a_hash: u64,
) -> bool {
    let min_work = min_mpfr_work(N);
    let work = d.saturating_mul(d).saturating_mul(k);
    if work < min_work || k > 131_071 || N == 0 || N > 32 {
        return false;
    }
    let Some(lock) = global_ctx() else {
        return false;
    };
    let guard = if work >= min_work.saturating_mul(8) {
        let Ok(g) = lock.lock() else { return false };
        g
    } else {
        let Ok(g) = lock.try_lock() else { return false };
        g
    };
    let mut tm = Timing::default();
    let tm_ptr = if verbose() {
        &mut tm as *mut Timing
    } else {
        std::ptr::null_mut()
    };
    let ca_ptr = cache_a.map_or(std::ptr::null_mut(), |c| c.ptr);
    let ok = unsafe {
        sdpx_cuda_diag_congruence_mpfr(
            guard.0,
            N as i32,
            d as i32,
            k as i32,
            a_col_major.as_ptr().cast(),
            w.as_ptr().cast(),
            gram_out.as_mut_ptr().cast(),
            ca_ptr,
            cache_a_hash,
            tm_ptr,
        )
    };
    ok != 0
}

/// Fixed 18-modulus 1-limb INT8-RNS f64 GEMM/SYRK: `C = alpha * op(A) * op(B) + beta * C`.
#[allow(clippy::too_many_arguments)]
pub fn gemm_f64(
    ta: u8,
    tb: u8,
    m: usize,
    n: usize,
    k: usize,
    alpha: f64,
    a: &[f64],
    lda: usize,
    b: &[f64],
    ldb: usize,
    beta: f64,
    c: &mut [f64],
    ldc: usize,
    upper_only: bool,
) -> bool {
    if m.saturating_mul(n).saturating_mul(k) < MIN_F64_WORK || k > 131_071 {
        return false;
    }
    let Some(lock) = global_ctx() else {
        return false;
    };
    let Ok(guard) = lock.try_lock() else {
        return false;
    };
    let ok = unsafe {
        sdpx_cuda_gemm_f64(
            guard.0,
            ta as c_char,
            tb as c_char,
            m as i32,
            n as i32,
            k as i32,
            alpha,
            a.as_ptr(),
            lda as i32,
            b.as_ptr(),
            ldb as i32,
            beta,
            c.as_mut_ptr(),
            ldc as i32,
            i32::from(upper_only),
            std::ptr::null_mut(),
        )
    };
    ok != 0
}

/// Device-resident quasi-definite two-level blocked LDL^T factor for f64 (backed by INT8-RNS).
pub struct GpuDenseLdl {
    ptr: *mut SdpxCudaDenseLdl,
    n: usize,
}
unsafe impl Send for GpuDenseLdl {}
unsafe impl Sync for GpuDenseLdl {}

impl GpuDenseLdl {
    pub fn new(n: usize) -> Option<Self> {
        let lock = global_ctx()?;
        let guard = lock.lock().ok()?;
        let ptr = unsafe { sdpx_cuda_ldl_f64_create(guard.0, n as i32) };
        if ptr.is_null() {
            None
        } else {
            Some(Self { ptr, n })
        }
    }

    pub fn n(&self) -> usize {
        self.n
    }

    pub fn factor(
        &mut self,
        a_lower_col_major: &[f64],
        lda: usize,
        signs: &[i8],
        reg: Option<(f64, f64)>,
        reg_count: &mut usize,
    ) -> bool {
        let Some(lock) = global_ctx() else {
            return false;
        };
        let Ok(guard) = lock.lock() else {
            return false;
        };
        let (has_reg, eps, delta) = match reg {
            Some((e, d)) => (1, e, d),
            None => (0, 0.0, 0.0),
        };
        let mut rcnt = 0u64;
        let ok = unsafe {
            sdpx_cuda_ldl_f64_factor(
                guard.0,
                self.ptr,
                a_lower_col_major.as_ptr(),
                lda as i32,
                signs.as_ptr(),
                signs.len() as i32,
                has_reg,
                eps,
                delta,
                &mut rcnt,
            )
        };
        if ok != 0 {
            *reg_count += rcnt as usize;
            true
        } else {
            false
        }
    }

    pub fn solve(&mut self, nrhs: usize, b_col_major: &mut [f64], ldb: usize) -> bool {
        let Some(lock) = global_ctx() else {
            return false;
        };
        let Ok(guard) = lock.lock() else {
            return false;
        };
        let ok = unsafe {
            sdpx_cuda_ldl_f64_solve(
                guard.0,
                self.ptr,
                nrhs as i32,
                b_col_major.as_mut_ptr(),
                ldb as i32,
            )
        };
        ok != 0
    }

    pub fn download(&mut self, l_out: &mut [f64], dinv_out: &mut [f64]) -> bool {
        let Some(lock) = global_ctx() else {
            return false;
        };
        let Ok(guard) = lock.lock() else {
            return false;
        };
        let ok = unsafe {
            sdpx_cuda_ldl_f64_download(guard.0, self.ptr, l_out.as_mut_ptr(), dinv_out.as_mut_ptr())
        };
        ok != 0
    }

    /// Blocked unit-lower triangular solve `L[start..start+width, start..start+width] * Y = Y`
    /// using the factor `L` already resident on GPU inside this `GpuDenseLdl`.
    pub fn trsm_lower_unit(
        &mut self,
        start: usize,
        width: usize,
        cols: usize,
        y_col_major: &mut [f64],
    ) -> bool {
        if width == 0 || cols == 0 || start + width > self.n {
            return false;
        }
        let Some(lock) = global_ctx() else {
            return false;
        };
        let Ok(guard) = lock.lock() else {
            return false;
        };
        let ok = unsafe {
            sdpx_cuda_ldl_f64_trsm(
                guard.0,
                self.ptr,
                start as i32,
                width as i32,
                cols as i32,
                y_col_major.as_mut_ptr(),
            )
        };
        ok != 0
    }

    pub fn forward(&self, nrhs: usize, x_col_major: &mut [f64], ldx: usize) -> bool {
        let Some(lock) = global_ctx() else {
            return false;
        };
        let Ok(guard) = lock.lock() else {
            return false;
        };
        let ok = unsafe {
            sdpx_cuda_ldl_f64_forward(guard.0, self.ptr, nrhs as i32, x_col_major.as_mut_ptr(), ldx as i32)
        };
        ok != 0
    }

    pub fn backward(&self, nrhs: usize, x_col_major: &mut [f64], ldx: usize) -> bool {
        let Some(lock) = global_ctx() else {
            return false;
        };
        let Ok(guard) = lock.lock() else {
            return false;
        };
        let ok = unsafe {
            sdpx_cuda_ldl_f64_backward(guard.0, self.ptr, nrhs as i32, x_col_major.as_mut_ptr(), ldx as i32)
        };
        ok != 0
    }
}

/// Persistent device-resident `DenseBlockSolver` handle (`H, Y, S` stay in VRAM across factor/solve/residual).
pub struct GpuDenseBlock {
    ptr: *mut SdpxCudaDenseBlock,
    n: usize,
    m: usize,
}
unsafe impl Send for GpuDenseBlock {}
unsafe impl Sync for GpuDenseBlock {}

impl GpuDenseBlock {
    pub fn new(n: usize, m: usize) -> Option<Self> {
        if n < 1024 {
            return None;
        }
        let lock = global_ctx()?;
        let guard = lock.lock().ok()?;
        let ptr = unsafe { sdpx_cuda_db_create(guard.0, n as i32, m as i32) };
        if ptr.is_null() {
            None
        } else {
            Some(Self { ptr, n, m })
        }
    }

    pub fn factor(
        &mut self,
        h_upper: &[f64],
        y_nm: &[f64],
        s_upper: &[f64],
        reg: Option<(f64, f64)>,
    ) -> bool {
        let Some(lock) = global_ctx() else {
            return false;
        };
        let Ok(guard) = lock.lock() else {
            return false;
        };
        let (has_reg, eps, delta) = match reg {
            Some((e, d)) => (1, e, d),
            None => (0, 0.0, 0.0),
        };
        let y_ptr = if self.m > 0 { y_nm.as_ptr() } else { std::ptr::null() };
        let s_ptr = if self.m > 0 { s_upper.as_ptr() } else { std::ptr::null() };
        let ok = unsafe {
            sdpx_cuda_db_factor(
                guard.0,
                self.ptr,
                h_upper.as_ptr(),
                y_ptr,
                s_ptr,
                has_reg,
                eps,
                delta,
            )
        };
        ok != 0
    }

    pub fn solve(&self, nrhs: usize, x_col_major: &mut [f64], b_col_major: &[f64]) -> bool {
        let Some(lock) = global_ctx() else {
            return false;
        };
        let Ok(guard) = lock.lock() else {
            return false;
        };
        let ok = unsafe {
            sdpx_cuda_db_solve(
                guard.0,
                self.ptr,
                nrhs as i32,
                x_col_major.as_mut_ptr(),
                b_col_major.as_ptr(),
            )
        };
        ok != 0
    }

    pub fn residual_h(
        &self,
        k_diag: &[f64],
        point_u: &[f64],
        out_u: &mut [f64],
        has_rhs: bool,
    ) -> bool {
        debug_assert_eq!(k_diag.len(), self.n);
        let Some(lock) = global_ctx() else {
            return false;
        };
        let Ok(guard) = lock.lock() else {
            return false;
        };
        let ok = unsafe {
            sdpx_cuda_db_residual_h(
                guard.0,
                self.ptr,
                k_diag.as_ptr(),
                point_u.as_ptr(),
                out_u.as_mut_ptr(),
                i32::from(has_rhs),
            )
        };
        ok != 0
    }

    pub fn n(&self) -> usize {
        self.n
    }

    pub fn m(&self) -> usize {
        self.m
    }

    pub fn zero_h(&mut self) -> bool {
        let Some(lock) = global_ctx() else {
            return false;
        };
        let Ok(guard) = lock.lock() else {
            return false;
        };
        unsafe { sdpx_cuda_db_zero_h(guard.0, self.ptr) != 0 }
    }

    pub fn upload_packed_h(&mut self, h_packed_upper: &[f64]) -> bool {
        debug_assert!(h_packed_upper.len() >= self.n * (self.n + 1) / 2);
        let Some(lock) = global_ctx() else {
            return false;
        };
        let Ok(guard) = lock.lock() else {
            return false;
        };
        unsafe { sdpx_cuda_db_upload_packed_h(guard.0, self.ptr, h_packed_upper.as_ptr()) != 0 }
    }

    pub fn upload_csc_h(&mut self, col_ptr: &[i32], row_val: &[i32], nz_val: &[f64]) -> bool {
        debug_assert_eq!(col_ptr.len(), self.n + 1);
        let Some(lock) = global_ctx() else {
            return false;
        };
        let Ok(guard) = lock.lock() else {
            return false;
        };
        let rv_ptr = if row_val.is_empty() { std::ptr::null() } else { row_val.as_ptr() };
        let nz_ptr = if nz_val.is_empty() { std::ptr::null() } else { nz_val.as_ptr() };
        unsafe {
            sdpx_cuda_db_upload_csc_h(guard.0, self.ptr, col_ptr.as_ptr(), rv_ptr, nz_ptr) != 0
        }
    }

    pub fn get_diag(&self, diag_out: &mut [f64]) -> bool {
        debug_assert_eq!(diag_out.len(), self.n);
        let Some(lock) = global_ctx() else {
            return false;
        };
        let Ok(guard) = lock.lock() else {
            return false;
        };
        unsafe { sdpx_cuda_db_get_diag(guard.0, self.ptr, diag_out.as_mut_ptr()) != 0 }
    }

    pub fn factor_preloaded(
        &mut self,
        diag_shift: &[f64],
        y_nm: &[f64],
        s_upper: &[f64],
        reg: Option<(f64, f64)>,
    ) -> bool {
        debug_assert_eq!(diag_shift.len(), self.n);
        let Some(lock) = global_ctx() else {
            return false;
        };
        let Ok(guard) = lock.lock() else {
            return false;
        };
        let (has_reg, eps, delta) = match reg {
            Some((e, d)) => (1, e, d),
            None => (0, 0.0, 0.0),
        };
        let y_ptr = if self.m > 0 { y_nm.as_ptr() } else { std::ptr::null() };
        let s_ptr = if self.m > 0 { s_upper.as_ptr() } else { std::ptr::null() };
        let ok = unsafe {
            sdpx_cuda_db_factor_preloaded(
                guard.0,
                self.ptr,
                diag_shift.as_ptr(),
                y_ptr,
                s_ptr,
                has_reg,
                eps,
                delta,
            ) != 0
        };
        if !ok && verbose() {
            let err = unsafe { CStr::from_ptr(sdpx_cuda_last_error(guard.0)) }.to_string_lossy();
            eprintln!("[sdpx-cuda] db.factor_preloaded failed (n={}, m={}): {err}", self.n, self.m);
        }
        ok
    }

    pub fn download_h_upper(&self, h_upper_col_major: &mut [f64]) -> bool {
        debug_assert!(h_upper_col_major.len() >= self.n * self.n);
        let Some(lock) = global_ctx() else {
            return false;
        };
        let Ok(guard) = lock.lock() else {
            return false;
        };
        unsafe {
            sdpx_cuda_db_download_h_upper(guard.0, self.ptr, h_upper_col_major.as_mut_ptr()) != 0
        }
    }

    pub fn set_c_diag(&self, c_diag: &[f64], has_nonzero_c: bool) -> bool {
        let Some(lock) = global_ctx() else {
            return false;
        };
        let Ok(guard) = lock.lock() else {
            return false;
        };
        let ptr = if c_diag.is_empty() {
            std::ptr::null()
        } else {
            c_diag.as_ptr()
        };
        unsafe { sdpx_cuda_db_set_c_diag(guard.0, self.ptr, ptr, i32::from(has_nonzero_c)) != 0 }
    }

    pub fn set_diag(&self, k_diag: &[f64]) -> bool {
        debug_assert_eq!(k_diag.len(), self.n);
        let Some(lock) = global_ctx() else {
            return false;
        };
        let Ok(guard) = lock.lock() else {
            return false;
        };
        unsafe { sdpx_cuda_db_set_diag(guard.0, self.ptr, k_diag.as_ptr()) != 0 }
    }

    pub fn residual_full(&self, point: &[f64], out: &mut [f64], has_rhs: bool) -> bool {
        debug_assert_eq!(point.len(), self.n + self.m);
        debug_assert_eq!(out.len(), self.n + self.m);
        let Some(lock) = global_ctx() else {
            return false;
        };
        let Ok(guard) = lock.lock() else {
            return false;
        };
        unsafe {
            sdpx_cuda_db_residual_full(
                guard.0,
                self.ptr,
                point.as_ptr(),
                out.as_mut_ptr(),
                i32::from(has_rhs),
            ) != 0
        }
    }
}

impl Drop for GpuDenseBlock {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { sdpx_cuda_db_destroy(self.ptr) };
            self.ptr = std::ptr::null_mut();
        }
    }
}

/// Upper triangle of `Y^T * diag(dinv) * Y` (`q x q`, column-major) via INT8-RNS.
pub fn weighted_gram_f64(
    g: usize,
    q: usize,
    y_col_major: &[f64],
    dinv: &[f64],
    prod_upper_col_major: &mut [f64],
) -> bool {
    if g.saturating_mul(q).saturating_mul(q) < MIN_F64_WORK || g > 131_071 {
        return false;
    }
    let Some(lock) = global_ctx() else {
        return false;
    };
    let Ok(guard) = lock.lock() else {
        return false;
    };
    let ok = unsafe {
        sdpx_cuda_weighted_gram_f64(
            guard.0,
            g as i32,
            q as i32,
            y_col_major.as_ptr(),
            dinv.as_ptr(),
            prod_upper_col_major.as_mut_ptr(),
        )
    };
    ok != 0
}

/// Device-resident `DenseBlockSolver` factorization (`H = U_h^T U_h`, `Y = U_h^{-T} Y`,
/// `S += Y^T Y`, and `S = U_s^T U_s` when `m >= 512`) via unified INT8-RNS.
/// Returns `Some(s_factored)` on success, `None` to fall back to CPU.
#[allow(clippy::too_many_arguments)]
pub fn dense_block_factor_f64(
    n: usize,
    m: usize,
    h_upper: &mut [f64],
    y_nm: &mut [f64],
    s_upper: &mut [f64],
    reg: Option<(f64, f64)>,
) -> Option<bool> {
    if n < 1024 {
        return None;
    }
    let lock = global_ctx()?;
    let guard = lock.lock().ok()?;
    let (has_reg, eps, delta) = match reg {
        Some((e, d)) => (1, e, d),
        None => (0, 0.0, 0.0),
    };
    let y_ptr = if m > 0 { y_nm.as_mut_ptr() } else { std::ptr::null_mut() };
    let s_ptr = if m > 0 { s_upper.as_mut_ptr() } else { std::ptr::null_mut() };
    let mut s_factored = 0i32;
    let ok = unsafe {
        sdpx_cuda_dense_block_factor_f64(
            guard.0,
            n as i32,
            m as i32,
            h_upper.as_mut_ptr(),
            y_ptr,
            s_ptr,
            has_reg,
            eps,
            delta,
            &mut s_factored,
        )
    };
    (ok != 0).then_some(s_factored != 0)
}

impl Drop for GpuDenseLdl {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { sdpx_cuda_ldl_f64_destroy(self.ptr) };
            self.ptr = std::ptr::null_mut();
        }
    }
}

/// Persistent GPU PSD Schur assembly handle (`Ginv * A_c * Ginv` + `svec` `dot_scatter` in VRAM).
pub struct GpuPsdSchur {
    ptr: *mut SdpxCudaPsdSchur,
    packed_len: usize,
}
unsafe impl Send for GpuPsdSchur {}
unsafe impl Sync for GpuPsdSchur {}

impl GpuPsdSchur {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        n: usize,
        n_cols: usize,
        width: usize,
        ap_ptr: &[i32],
        ap_q: &[u16],
        ap_p: &[u16],
        ap_val: &[f64],
        col_ptr: &[i32],
        col_pos: &[i32],
        col_val: &[f64],
        col_map: &[i32],
        global_col: &[i32],
    ) -> Option<Self> {
        let lock = global_ctx()?;
        let guard = lock.lock().ok()?;
        let gc_ptr = if global_col.is_empty() {
            std::ptr::null()
        } else {
            global_col.as_ptr()
        };
        let ptr = unsafe {
            sdpx_cuda_psd_schur_create(
                guard.0,
                n as i32,
                n_cols as i32,
                width as i32,
                ap_ptr.as_ptr(),
                ap_q.as_ptr(),
                ap_p.as_ptr(),
                ap_val.as_ptr(),
                col_ptr.as_ptr(),
                col_pos.as_ptr(),
                col_val.as_ptr(),
                col_map.as_ptr(),
                gc_ptr,
            )
        };
        if ptr.is_null() {
            None
        } else {
            Some(Self {
                ptr,
                packed_len: n_cols * (n_cols + 1) / 2,
            })
        }
    }

    pub fn eval(&mut self, ginv_col_major: &[f64], packed_out: &mut [f64]) -> bool {
        debug_assert!(packed_out.len() >= self.packed_len);
        let Some(lock) = global_ctx() else {
            return false;
        };
        let Ok(guard) = lock.lock() else {
            return false;
        };
        let ok = unsafe {
            sdpx_cuda_psd_schur_eval(
                guard.0,
                self.ptr,
                ginv_col_major.as_ptr(),
                packed_out.as_mut_ptr(),
            )
        };
        ok != 0
    }

    pub fn eval_add_db(
        &mut self,
        ginv_col_major: &[f64],
        db: &mut GpuDenseBlock,
        scale: f64,
    ) -> bool {
        let Some(lock) = global_ctx() else {
            return false;
        };
        let Ok(guard) = lock.lock() else {
            return false;
        };
        unsafe {
            sdpx_cuda_psd_schur_eval_add_db(
                guard.0,
                self.ptr,
                ginv_col_major.as_ptr(),
                db.ptr,
                scale,
            ) != 0
        }
    }
}

impl Drop for GpuPsdSchur {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { sdpx_cuda_psd_schur_destroy(self.ptr) };
            self.ptr = std::ptr::null_mut();
        }
    }
}

/// Batched shared-memory cyclic Jacobi SVD for `f64` PSD cones (`dim <= 48`).
#[allow(clippy::too_many_arguments)]
pub fn batched_svd_f64(
    dims: &[i32],
    mat_offsets: &[i32],
    s_offsets: &[i32],
    a_concat: &[f64],
    vt_concat: &mut [f64],
    s_concat: &mut [f64],
    ok_out: &mut [i32],
) -> bool {
    if dims.is_empty() {
        return true;
    }
    let Some(lock) = global_ctx() else {
        return false;
    };
    let Ok(guard) = lock.lock() else {
        return false;
    };
    let ok = unsafe {
        sdpx_cuda_batched_svd_f64(
            guard.0,
            dims.len() as i32,
            dims.as_ptr(),
            mat_offsets.as_ptr(),
            s_offsets.as_ptr(),
            a_concat.len() as i32,
            s_concat.len() as i32,
            a_concat.as_ptr(),
            vt_concat.as_mut_ptr(),
            s_concat.as_mut_ptr(),
            ok_out.as_mut_ptr(),
        )
    };
    ok != 0
}

/// Persistent device-resident GPU SocPanel (`B = M * A` scaling + exponent-bucketed MPFR SYRK in VRAM).
pub struct GpuSocPanel {
    ptr: *mut SdpxCudaSocPanel,
    n_limbs: usize,
    d: usize,
}
unsafe impl Send for GpuSocPanel {}
unsafe impl Sync for GpuSocPanel {}

impl GpuSocPanel {
    /// Generic constructor accepting any `#[repr(C)]` `MpFloat<N>` slice with `n_limbs` 64-bit limbs.
    ///
    /// # Safety
    /// Caller guarantees `T` has the exact `#[repr(C)]` layout of `MpFloat<n_limbs>`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn new_raw<T>(
        n_limbs: usize,
        k: usize,
        d: usize,
        row_off: &[i32],
        blk_dim: &[i32],
        mat_off: &[i32],
        total_mat_elems: usize,
        a_rows: &[T],
    ) -> Option<Self> {
        if n_limbs == 0
            || n_limbs > 16
            || std::mem::size_of::<T>() != n_limbs * 8 + 8
            || k == 0
            || d == 0
            || row_off.is_empty()
        {
            return None;
        }
        let lock = global_ctx()?;
        let guard = lock.lock().ok()?;
        let ptr = sdpx_cuda_soc_panel_create(
            guard.0,
            n_limbs as i32,
            k as i32,
            d as i32,
            row_off.len() as i32,
            row_off.as_ptr(),
            blk_dim.as_ptr(),
            mat_off.as_ptr(),
            total_mat_elems as i32,
            a_rows.as_ptr().cast(),
        );
        if ptr.is_null() {
            None
        } else {
            Some(Self { ptr, n_limbs, d })
        }
    }

    /// # Safety
    /// Caller guarantees `T` has the exact `#[repr(C)]` layout of `MpFloat<self.n_limbs>`.
    pub unsafe fn eval_gram_raw<T>(
        &mut self,
        m_blocks: &[T],
        gram_upper_col_major: &mut [T],
    ) -> bool {
        debug_assert_eq!(std::mem::size_of::<T>(), self.n_limbs * 8 + 8);
        debug_assert!(gram_upper_col_major.len() >= self.d * self.d);
        let Some(lock) = global_ctx() else {
            return false;
        };
        let Ok(guard) = lock.lock() else {
            return false;
        };
        sdpx_cuda_soc_panel_eval_gram(
            guard.0,
            self.ptr,
            m_blocks.as_ptr().cast(),
            gram_upper_col_major.as_mut_ptr().cast(),
        ) != 0
    }

    /// Resident GPU exact-accumulated MPFR GEMV directly on `sp->d_A`:
    /// `trans == false`: `y[0..k] = A * x[0..d]`; `trans == true`: `y[0..d] = A^T * x[0..k]`.
    ///
    /// # Safety
    /// Caller guarantees `T` has the exact `#[repr(C)]` layout of `MpFloat<self.n_limbs>`.
    pub unsafe fn gemv_raw<T>(&self, trans: bool, x: &[T], y: &mut [T]) -> bool {
        debug_assert_eq!(std::mem::size_of::<T>(), self.n_limbs * 8 + 8);
        let Some(lock) = global_ctx() else {
            return false;
        };
        let Ok(guard) = lock.lock() else {
            return false;
        };
        sdpx_cuda_soc_panel_gemv(
            guard.0,
            self.ptr,
            i32::from(trans),
            x.as_ptr().cast(),
            y.as_mut_ptr().cast(),
        ) != 0
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new<const N: usize>(
        k: usize,
        d: usize,
        row_off: &[i32],
        blk_dim: &[i32],
        mat_off: &[i32],
        total_mat_elems: usize,
        a_rows: &[MpFloat<N>],
    ) -> Option<Self> {
        if N == 0 || N > 16 || k == 0 || d == 0 || row_off.is_empty() {
            return None;
        }
        let lock = global_ctx()?;
        let guard = lock.lock().ok()?;
        let ptr = unsafe {
            sdpx_cuda_soc_panel_create(
                guard.0,
                N as i32,
                k as i32,
                d as i32,
                row_off.len() as i32,
                row_off.as_ptr(),
                blk_dim.as_ptr(),
                mat_off.as_ptr(),
                total_mat_elems as i32,
                a_rows.as_ptr().cast(),
            )
        };
        if ptr.is_null() {
            None
        } else {
            Some(Self {
                ptr,
                n_limbs: N,
                d,
            })
        }
    }

    pub fn eval_gram<const N: usize>(
        &mut self,
        m_blocks: &[MpFloat<N>],
        gram_upper_col_major: &mut [MpFloat<N>],
    ) -> bool {
        debug_assert_eq!(N, self.n_limbs);
        debug_assert!(gram_upper_col_major.len() >= self.d * self.d);
        let Some(lock) = global_ctx() else {
            return false;
        };
        let Ok(guard) = lock.lock() else {
            return false;
        };
        unsafe {
            sdpx_cuda_soc_panel_eval_gram(
                guard.0,
                self.ptr,
                m_blocks.as_ptr().cast(),
                gram_upper_col_major.as_mut_ptr().cast(),
            ) != 0
        }
    }
}

impl Drop for GpuSocPanel {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { sdpx_cuda_soc_panel_destroy(self.ptr) };
            self.ptr = std::ptr::null_mut();
        }
    }
}

/// Device-resident column-major `MpFloat<N>` matrix for blocked QR, LDL^T, Cholesky & lower inverse.
pub struct GpuMpfrMat {
    ptr: *mut SdpxCudaMpfrMat,
    n_limbs: usize,
    rows: usize,
    cols: usize,
}
unsafe impl Send for GpuMpfrMat {}
unsafe impl Sync for GpuMpfrMat {}

impl GpuMpfrMat {
    /// # Safety
    /// Caller guarantees `n_limbs` matches `MpFloat<n_limbs>` layout for subsequent raw calls.
    pub unsafe fn new_raw(n_limbs: usize, rows: usize, cols: usize) -> Option<Self> {
        if n_limbs == 0 || n_limbs > 16 || rows == 0 || cols == 0 {
            return None;
        }
        let lock = global_ctx()?;
        let guard = lock.lock().ok()?;
        let ptr = sdpx_cuda_mpfr_mat_create(guard.0, n_limbs as i32, rows as i32, cols as i32);
        if ptr.is_null() {
            None
        } else {
            Some(Self {
                ptr,
                n_limbs,
                rows,
                cols,
            })
        }
    }

    /// # Safety
    /// Caller guarantees `T` has the exact `#[repr(C)]` layout of `MpFloat<self.n_limbs>`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn upload_rect_raw<T>(
        &mut self,
        r0: usize,
        c0: usize,
        mr: usize,
        nc: usize,
        host_src: &[T],
        ld_src: usize,
    ) -> bool {
        debug_assert_eq!(std::mem::size_of::<T>(), self.n_limbs * 8 + 8);
        let Some(lock) = global_ctx() else {
            return false;
        };
        let Ok(guard) = lock.lock() else {
            return false;
        };
        sdpx_cuda_mpfr_mat_upload_rect(
            guard.0,
            self.ptr,
            r0 as i32,
            c0 as i32,
            mr as i32,
            nc as i32,
            host_src.as_ptr().cast(),
            ld_src as i32,
        ) != 0
    }

    /// # Safety
    /// Caller guarantees `T` has the exact `#[repr(C)]` layout of `MpFloat<self.n_limbs>`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn download_rect_raw<T>(
        &self,
        r0: usize,
        c0: usize,
        mr: usize,
        nc: usize,
        host_dst: &mut [T],
        ld_dst: usize,
    ) -> bool {
        debug_assert_eq!(std::mem::size_of::<T>(), self.n_limbs * 8 + 8);
        let Some(lock) = global_ctx() else {
            return false;
        };
        let Ok(guard) = lock.lock() else {
            return false;
        };
        sdpx_cuda_mpfr_mat_download_rect(
            guard.0,
            self.ptr,
            r0 as i32,
            c0 as i32,
            mr as i32,
            nc as i32,
            host_dst.as_mut_ptr().cast(),
            ld_dst as i32,
        ) != 0
    }

    /// # Safety
    /// Caller guarantees `T` has the exact `#[repr(C)]` layout of `MpFloat<self.n_limbs>`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn schur_sub_lower_raw<T>(
        &mut self,
        pe: usize,
        rem: usize,
        b: usize,
        w21_host: &[T],
        ldw: usize,
        l21_host: &[T],
        ldl: usize,
    ) -> bool {
        debug_assert_eq!(std::mem::size_of::<T>(), self.n_limbs * 8 + 8);
        let Some(lock) = global_ctx() else {
            return false;
        };
        let Ok(guard) = lock.lock() else {
            return false;
        };
        sdpx_cuda_mpfr_mat_schur_sub_lower(
            guard.0,
            self.ptr,
            pe as i32,
            rem as i32,
            b as i32,
            w21_host.as_ptr().cast(),
            ldw as i32,
            l21_host.as_ptr().cast(),
            ldl as i32,
        ) != 0
    }

    pub fn new<const N: usize>(rows: usize, cols: usize) -> Option<Self> {
        if N == 0 || N > 16 || rows == 0 || cols == 0 {
            return None;
        }
        let lock = global_ctx()?;
        let guard = lock.lock().ok()?;
        let ptr = unsafe { sdpx_cuda_mpfr_mat_create(guard.0, N as i32, rows as i32, cols as i32) };
        if ptr.is_null() {
            None
        } else {
            Some(Self {
                ptr,
                n_limbs: N,
                rows,
                cols,
            })
        }
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    #[allow(clippy::too_many_arguments)]
    pub fn upload_rect<const N: usize>(
        &mut self,
        r0: usize,
        c0: usize,
        mr: usize,
        nc: usize,
        host_src: &[MpFloat<N>],
        ld_src: usize,
    ) -> bool {
        debug_assert_eq!(N, self.n_limbs);
        let Some(lock) = global_ctx() else {
            return false;
        };
        let Ok(guard) = lock.lock() else {
            return false;
        };
        unsafe {
            sdpx_cuda_mpfr_mat_upload_rect(
                guard.0,
                self.ptr,
                r0 as i32,
                c0 as i32,
                mr as i32,
                nc as i32,
                host_src.as_ptr().cast(),
                ld_src as i32,
            ) != 0
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn download_rect<const N: usize>(
        &self,
        r0: usize,
        c0: usize,
        mr: usize,
        nc: usize,
        host_dst: &mut [MpFloat<N>],
        ld_dst: usize,
    ) -> bool {
        debug_assert_eq!(N, self.n_limbs);
        let Some(lock) = global_ctx() else {
            return false;
        };
        let Ok(guard) = lock.lock() else {
            return false;
        };
        unsafe {
            sdpx_cuda_mpfr_mat_download_rect(
                guard.0,
                self.ptr,
                r0 as i32,
                c0 as i32,
                mr as i32,
                nc as i32,
                host_dst.as_mut_ptr().cast(),
                ld_dst as i32,
            ) != 0
        }
    }

    pub fn set_identity(&mut self) -> bool {
        let Some(lock) = global_ctx() else {
            return false;
        };
        let Ok(guard) = lock.lock() else {
            return false;
        };
        unsafe { sdpx_cuda_mpfr_mat_set_identity(guard.0, self.ptr) != 0 }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn qr_update<const N: usize>(
        &mut self,
        r0: usize,
        c0: usize,
        rem_r: usize,
        rem_c: usize,
        nb: usize,
        v_host: &[MpFloat<N>],
        t_host: &[MpFloat<N>],
        trans_t: bool,
    ) -> bool {
        debug_assert_eq!(N, self.n_limbs);
        let Some(lock) = global_ctx() else {
            return false;
        };
        let Ok(guard) = lock.lock() else {
            return false;
        };
        unsafe {
            sdpx_cuda_mpfr_mat_qr_update(
                guard.0,
                self.ptr,
                r0 as i32,
                c0 as i32,
                rem_r as i32,
                rem_c as i32,
                nb as i32,
                v_host.as_ptr().cast(),
                t_host.as_ptr().cast(),
                i32::from(trans_t),
            ) != 0
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn schur_sub_lower<const N: usize>(
        &mut self,
        pe: usize,
        rem: usize,
        b: usize,
        w21_host: &[MpFloat<N>],
        ldw: usize,
        l21_host: &[MpFloat<N>],
        ldl: usize,
    ) -> bool {
        debug_assert_eq!(N, self.n_limbs);
        let Some(lock) = global_ctx() else {
            return false;
        };
        let Ok(guard) = lock.lock() else {
            return false;
        };
        unsafe {
            sdpx_cuda_mpfr_mat_schur_sub_lower(
                guard.0,
                self.ptr,
                pe as i32,
                rem as i32,
                b as i32,
                w21_host.as_ptr().cast(),
                ldw as i32,
                l21_host.as_ptr().cast(),
                ldl as i32,
            ) != 0
        }
    }

    pub fn lower_inv_step(mat_l: &Self, mat_x: &mut Self, k0: usize, n1: usize, n2: usize) -> bool {
        debug_assert_eq!(mat_l.n_limbs, mat_x.n_limbs);
        let Some(lock) = global_ctx() else {
            return false;
        };
        let Ok(guard) = lock.lock() else {
            return false;
        };
        unsafe {
            sdpx_cuda_mpfr_lower_inv_step(
                guard.0,
                mat_l.ptr,
                mat_x.ptr,
                k0 as i32,
                n1 as i32,
                n2 as i32,
            ) != 0
        }
    }
}

impl Drop for GpuMpfrMat {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            let _guard = global_ctx().and_then(|l| l.lock().ok());
            unsafe { sdpx_cuda_mpfr_mat_destroy(self.ptr) };
            self.ptr = std::ptr::null_mut();
        }
    }
}

/// 100% VRAM-resident recursive GPU MPFR Cholesky `A = L * L^T` (strict upper zeroed).
/// Returns `Some(true)` on SPD success, `Some(false)` if a non-SPD pivot was detected,
/// or `None` if GPU is unavailable/errored (caller falls back to CPU).
///
/// # Safety
/// Caller guarantees `T` has the exact `#[repr(C)]` layout of `MpFloat<n_limbs>`.
pub unsafe fn mpfr_cholesky_raw<T>(n_limbs: usize, n: usize, a_inout: &mut [T]) -> Option<bool> {
    if n_limbs == 0 || n_limbs > 16 || n == 0 || a_inout.len() < n * n {
        return None;
    }
    debug_assert_eq!(std::mem::size_of::<T>(), n_limbs * 8 + 8);
    let lock = global_ctx()?;
    let guard = lock.lock().ok()?;
    let rc = sdpx_cuda_mpfr_cholesky(guard.0, n_limbs as i32, n as i32, a_inout.as_mut_ptr().cast());
    match rc {
        1 => Some(true),
        -1 => Some(false),
        _ => None,
    }
}

/// 100% VRAM-resident recursive GPU MPFR lower-triangular inverse `li = L^{-1}`.
///
/// # Safety
/// Caller guarantees `T` has the exact `#[repr(C)]` layout of `MpFloat<n_limbs>`.
pub unsafe fn mpfr_lower_inv_raw<T>(n_limbs: usize, n: usize, l_host: &[T], li_out: &mut [T]) -> bool {
    if n_limbs == 0 || n_limbs > 16 || n == 0 || l_host.len() < n * n || li_out.len() < n * n {
        return false;
    }
    debug_assert_eq!(std::mem::size_of::<T>(), n_limbs * 8 + 8);
    let Some(lock) = global_ctx() else {
        return false;
    };
    let Ok(guard) = lock.lock() else {
        return false;
    };
    sdpx_cuda_mpfr_lower_inv(
        guard.0,
        n_limbs as i32,
        n as i32,
        l_host.as_ptr().cast(),
        li_out.as_mut_ptr().cast(),
    ) != 0
}

/// Fused 100% VRAM-resident GPU MPFR SPD inverse `inv_out = L^{-T} * L^{-1}` (symmetric mirrored).
///
/// # Safety
/// Caller guarantees `T` has the exact `#[repr(C)]` layout of `MpFloat<n_limbs>`.
pub unsafe fn mpfr_spd_inverse_raw<T>(
    n_limbs: usize,
    n: usize,
    l_host: &[T],
    inv_out: &mut [T],
) -> bool {
    if n_limbs == 0 || n_limbs > 16 || n == 0 || l_host.len() < n * n || inv_out.len() < n * n {
        return false;
    }
    debug_assert_eq!(std::mem::size_of::<T>(), n_limbs * 8 + 8);
    let Some(lock) = global_ctx() else {
        return false;
    };
    let Ok(guard) = lock.lock() else {
        return false;
    };
    sdpx_cuda_mpfr_spd_inverse(
        guard.0,
        n_limbs as i32,
        n as i32,
        l_host.as_ptr().cast(),
        inv_out.as_mut_ptr().cast(),
    ) != 0
}

/// 100% VRAM-resident SPD Arrow DenseLeaf LDL^T (`A = L_u D L_u^T`, strict upper untouched).
///
/// # Safety
/// Caller guarantees `T` has the exact `#[repr(C)]` layout of `MpFloat<n_limbs>`.
pub unsafe fn mpfr_leaf_ldl_spd_raw<T>(
    n_limbs: usize,
    n: usize,
    ld: usize,
    l_inout: &mut [T],
    dinv_out: &mut [T],
) -> bool {
    if n_limbs == 0 || n_limbs > 16 || n == 0 || ld < n || dinv_out.len() < n {
        return false;
    }
    debug_assert_eq!(std::mem::size_of::<T>(), n_limbs * 8 + 8);
    let Some(lock) = global_ctx() else {
        return false;
    };
    let Ok(guard) = lock.lock() else {
        return false;
    };
    sdpx_cuda_mpfr_leaf_ldl_spd(
        guard.0,
        n_limbs as i32,
        n as i32,
        ld as i32,
        l_inout.as_mut_ptr().cast(),
        dinv_out.as_mut_ptr().cast(),
    ) != 0
}

/// 100% VRAM-resident recursive GPU MPFR left lower-triangular solve `op(L) * X = B`.
///
/// # Safety
/// Caller guarantees `T` has the exact `#[repr(C)]` layout of `MpFloat<n_limbs>`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn mpfr_trsm_lower_raw<T>(
    n_limbs: usize,
    n: usize,
    nrhs: usize,
    l_host: &[T],
    ld_l: usize,
    b_inout: &mut [T],
    ld_b: usize,
    trans_l: bool,
    unit_diag: bool,
) -> bool {
    if n_limbs == 0 || n_limbs > 16 || n == 0 || nrhs == 0 || ld_l < n || ld_b < n {
        return false;
    }
    debug_assert_eq!(std::mem::size_of::<T>(), n_limbs * 8 + 8);
    let Some(lock) = global_ctx() else {
        return false;
    };
    let Ok(guard) = lock.lock() else {
        return false;
    };
    sdpx_cuda_mpfr_trsm_lower(
        guard.0,
        n_limbs as i32,
        n as i32,
        nrhs as i32,
        l_host.as_ptr().cast(),
        ld_l as i32,
        b_inout.as_mut_ptr().cast(),
        ld_b as i32,
        i32::from(trans_l),
        i32::from(unit_diag),
    ) != 0
}
