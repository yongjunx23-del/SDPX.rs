//! Thin safe Rust FFI bridge over the native CUDA C++20 unified INT8 Tensor Core RNS backend.
//!
//! Zero CUDA link-time dependencies: `nvcuda`, `nvrtc`, and `cublas` (CUDA 12 or 13) are
//! dynamically loaded at runtime inside C++ (`cuda_dyn.hpp`). When no compatible GPU is
//! present or `SDPX_GPU=0` is set, every entry point cleanly returns `false` / `None`
//! so `sdpx-solver` transparently falls back to its CPU path.

use sdpx_arithmetic::MpFloat;
use std::ffi::{c_char, c_void, CStr};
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

fn global_ctx() -> Option<&'static Mutex<RawCtx>> {
    static CTX: OnceLock<Option<Mutex<RawCtx>>> = OnceLock::new();
    CTX.get_or_init(|| {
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
        0..=2 => 1 << 17,
        3..=4 => 1 << 15,
        _ => 1 << 14,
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
