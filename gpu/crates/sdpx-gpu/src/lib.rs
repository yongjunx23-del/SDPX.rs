//! Safe Rust binding for the independent `gpu/` CUDA C++20 full-GPU engine (ABI v2).
//!
//! Strictly decoupled from the CPU workspace crates (`crates/{arithmetic,solver,pmp,ffi}`).
//! Supports ALL 10 precisions (`53, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048` bits),
//! native `.sdpxb` v1.0 loading, Dual S-Matrix fast path, hot-start `update_q`,
//! Batched Multi-Ray solving, and full-precision binary checkpoints.

use std::ffi::{c_char, c_void, CString};
use std::path::Path;
use std::ptr;

#[repr(C)]
pub struct SdpxgHandle {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SdpxgSettings {
    pub precision_bits: u32,
    pub max_iter: u32,
    pub tol_gap_abs: f64,
    pub tol_gap_rel: f64,
    pub tol_feas: f64,
    pub use_col32_imma: u32,
    pub out_of_core: u32,
    pub verbose: u32,
    pub progressive_precision: u32,
    pub gondzio_max_corr: u32,
    pub ooc_slab_cones: u32,
    pub device_id: u32,
}

impl Default for SdpxgSettings {
    fn default() -> Self {
        Self::for_precision(53)
    }
}

impl SdpxgSettings {
    pub fn for_precision(prec_bits: u32) -> Self {
        let (tol_gap, tol_feas) = if prec_bits == 0 {
            (0.0, 0.0)
        } else if prec_bits >= 512 {
            (1e-22, 1e-44)
        } else if prec_bits >= 256 {
            (1e-16, 1e-24)
        } else {
            (1e-8, 1e-8)
        };
        Self {
            precision_bits: prec_bits,
            max_iter: 100,
            tol_gap_abs: tol_gap,
            tol_gap_rel: tol_gap,
            tol_feas,
            use_col32_imma: 0,
            out_of_core: 0,
            verbose: 0,
            progressive_precision: 0,
            gondzio_max_corr: 2,
            ooc_slab_cones: 0,
            device_id: 0,
        }
    }
}

#[repr(C)]
pub struct SdpxgDualSMatrixDesc {
    pub n_shared: u32,
    pub n_soc: u32,
    pub m_eq: u32,
    pub q: *const f64,
    pub b_eq: *const f64,
    pub b_soc3: *const f64,
    pub a_eq: *const f64,
    pub a_shared_soc3: *const f64,
    pub a_priv_soc3: *const f64,
    pub a_priv_nn: *const f64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SdpxgResult {
    pub status: i32,
    pub iterations: u32,
    pub precision_bits: u32,
    pub active_precond_tier: u32,
    pub obj_primal: f64,
    pub obj_dual: f64,
    pub res_primal: f64,
    pub res_dual: f64,
    pub gap_rel: f64,
    pub solve_time_ms: f64,
    pub imma_time_ms: f64,
    pub effective_tflops: f64,
    pub x_out: *mut f64,
    pub z_out: *mut f64,
    pub x_wire_out: *mut c_void,
    pub z_wire_out: *mut c_void,
}

extern "C" {
    pub fn sdpxg_prepare(
        desc: *const SdpxgDualSMatrixDesc,
        settings: *const SdpxgSettings,
        out_handle: *mut *mut SdpxgHandle,
    ) -> i32;

    pub fn sdpxg_prepare_file(
        sdpxb_path: *const c_char,
        settings: *const SdpxgSettings,
        out_handle: *mut *mut SdpxgHandle,
    ) -> i32;

    pub fn sdpxg_get_dims(
        handle: *const SdpxgHandle,
        out_n: *mut u32,
        out_m: *mut u32,
    ) -> i32;

    pub fn sdpxg_solve(handle: *mut SdpxgHandle, out_result: *mut SdpxgResult) -> i32;

    pub fn sdpxg_update_q(handle: *mut SdpxgHandle, q_new: *const f64, len: u32) -> i32;

    pub fn sdpxg_solve_batched_rays(
        handle: *mut SdpxgHandle,
        n_rays: u32,
        q_rays: *const f64,
        out_results: *mut SdpxgResult,
    ) -> i32;

    pub fn sdpxg_save_checkpoint(handle: *const SdpxgHandle, ckpt_path: *const c_char) -> i32;

    pub fn sdpxg_load_checkpoint(handle: *mut SdpxgHandle, ckpt_path: *const c_char) -> i32;

    pub fn sdpxg_destroy(handle: *mut SdpxgHandle);
}

/// Safe RAII wrapper over an opaque GPU-resident SDPX solver handle.
pub struct GpuSolver {
    raw: *mut SdpxgHandle,
    n_vars: usize,
    m_rows: usize,
}

unsafe impl Send for GpuSolver {}

impl GpuSolver {
    /// Prepare a GPU-resident Dual S-Matrix SOC3+Epigraph solver (any precision 53..2048 bit).
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_dual_smatrix(
        n_shared: usize,
        n_soc: usize,
        m_eq: usize,
        q: &[f64],
        b_eq: Option<&[f64]>,
        b_soc3: &[f64],
        a_eq: Option<&[f64]>,
        a_shared_soc3: &[f64],
        a_priv_soc3: &[f64],
        a_priv_nn: Option<&[f64]>,
        settings: SdpxgSettings,
    ) -> Result<Self, i32> {
        const INVALID_ARG: i32 = 4;
        if n_shared == 0 || n_soc == 0 {
            return Err(INVALID_ARG);
        }
        let n_shared_u32 = u32::try_from(n_shared).map_err(|_| INVALID_ARG)?;
        let n_soc_u32 = u32::try_from(n_soc).map_err(|_| INVALID_ARG)?;
        let m_eq_u32 = u32::try_from(m_eq).map_err(|_| INVALID_ARG)?;
        let n_vars = n_shared.checked_add(n_soc).ok_or(INVALID_ARG)?;
        let soc_rows = n_soc.checked_mul(3).ok_or(INVALID_ARG)?;
        let a_shared_len = soc_rows.checked_mul(n_shared).ok_or(INVALID_ARG)?;
        let a_eq_len = m_eq.checked_mul(n_shared).ok_or(INVALID_ARG)?;
        let nn_rows = if a_priv_nn.is_some() { n_soc } else { 0 };
        let m_rows = m_eq
            .checked_add(soc_rows)
            .and_then(|v| v.checked_add(nn_rows))
            .ok_or(INVALID_ARG)?;

        if q.len() != n_vars
            || b_soc3.len() != soc_rows
            || a_shared_soc3.len() != a_shared_len
            || a_priv_soc3.len() != soc_rows
        {
            return Err(INVALID_ARG);
        }
        if m_eq > 0 {
            let beq = b_eq.ok_or(INVALID_ARG)?;
            let aeq = a_eq.ok_or(INVALID_ARG)?;
            if beq.len() != m_eq || aeq.len() != a_eq_len {
                return Err(INVALID_ARG);
            }
        }
        if let Some(nn) = a_priv_nn {
            if nn.len() != n_soc {
                return Err(INVALID_ARG);
            }
        }

        let desc = SdpxgDualSMatrixDesc {
            n_shared: n_shared_u32,
            n_soc: n_soc_u32,
            m_eq: m_eq_u32,
            q: q.as_ptr(),
            b_eq: if m_eq > 0 { b_eq.unwrap().as_ptr() } else { ptr::null() },
            b_soc3: b_soc3.as_ptr(),
            a_eq: if m_eq > 0 { a_eq.unwrap().as_ptr() } else { ptr::null() },
            a_shared_soc3: a_shared_soc3.as_ptr(),
            a_priv_soc3: a_priv_soc3.as_ptr(),
            a_priv_nn: a_priv_nn.map_or(ptr::null(), |s| s.as_ptr()),
        };
        let mut raw = ptr::null_mut();
        let rc = unsafe { sdpxg_prepare(&desc, &settings, &mut raw) };
        if rc != 0 || raw.is_null() {
            return Err(rc);
        }
        Ok(Self {
            raw,
            n_vars,
            m_rows,
        })
    }

    /// Prepare any general conic problem directly from a native `.sdpxb` v1.0 file.
    pub fn prepare_file(path: &Path, settings: SdpxgSettings) -> Result<Self, i32> {
        let cpath = CString::new(path.to_string_lossy().as_bytes()).map_err(|_| 4)?;
        let mut raw = ptr::null_mut();
        let rc = unsafe { sdpxg_prepare_file(cpath.as_ptr(), &settings, &mut raw) };
        if rc != 0 || raw.is_null() {
            return Err(rc);
        }
        let (mut n_u32, mut m_u32) = (0u32, 0u32);
        let drc = unsafe { sdpxg_get_dims(raw, &mut n_u32, &mut m_u32) };
        if drc != 0 {
            unsafe { sdpxg_destroy(raw) };
            return Err(drc);
        }
        Ok(Self {
            raw,
            n_vars: n_u32 as usize,
            m_rows: m_u32 as usize,
        })
    }

    /// Execute the full GPU-resident HSD interior-point solve and return `(result, x, z)`.
    pub fn solve(&mut self) -> Result<(SdpxgResult, Vec<f64>, Vec<f64>), i32> {
        let mut x = vec![0.0f64; self.n_vars];
        let mut z = vec![0.0f64; self.m_rows];
        let mut res = SdpxgResult {
            status: 0,
            iterations: 0,
            precision_bits: 0,
            active_precond_tier: 0,
            obj_primal: 0.0,
            obj_dual: 0.0,
            res_primal: 0.0,
            res_dual: 0.0,
            gap_rel: 0.0,
            solve_time_ms: 0.0,
            imma_time_ms: 0.0,
            effective_tflops: 0.0,
            x_out: if self.n_vars > 0 { x.as_mut_ptr() } else { ptr::null_mut() },
            z_out: if self.m_rows > 0 { z.as_mut_ptr() } else { ptr::null_mut() },
            x_wire_out: ptr::null_mut(),
            z_wire_out: ptr::null_mut(),
        };
        let rc = unsafe { sdpxg_solve(self.raw, &mut res) };
        if rc != 1 && rc != 0 && rc != 7 && rc != 8 {
            return Err(rc);
        }
        Ok((res, x, z))
    }

    /// Hot-start objective update reusing the GPU-resident constraint matrix A.
    pub fn update_q(&mut self, q_new: &[f64]) -> Result<(), i32> {
        let rc = unsafe { sdpxg_update_q(self.raw, q_new.as_ptr(), q_new.len() as u32) };
        if rc == 0 { Ok(()) } else { Err(rc) }
    }
}

impl Drop for GpuSolver {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { sdpxg_destroy(self.raw) };
            self.raw = ptr::null_mut();
        }
    }
}
