//! Safe Rust binding for the independent `gpu/` CUDA C++20 full-GPU engine.
//!
//! Strictly decoupled from the CPU workspace crates (`crates/{arithmetic,solver,pmp,ffi}`)
//! via the 3-function opaque C-ABI (`sdpxg_prepare`, `sdpxg_solve`, `sdpxg_destroy`).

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
}

impl Default for SdpxgSettings {
    fn default() -> Self {
        Self {
            precision_bits: 53,
            max_iter: 80,
            tol_gap_abs: 1e-10,
            tol_gap_rel: 1e-10,
            tol_feas: 1e-10,
            use_col32_imma: 1,
            out_of_core: 0,
            verbose: 0,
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
}

extern "C" {
    pub fn sdpxg_prepare(
        desc: *const SdpxgDualSMatrixDesc,
        settings: *const SdpxgSettings,
        out_handle: *mut *mut SdpxgHandle,
    ) -> i32;

    pub fn sdpxg_solve(handle: *mut SdpxgHandle, out_result: *mut SdpxgResult) -> i32;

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
    /// Prepare a GPU-resident Dual S-Matrix SOC3+Epigraph solver.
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
        let desc = SdpxgDualSMatrixDesc {
            n_shared: n_shared as u32,
            n_soc: n_soc as u32,
            m_eq: m_eq as u32,
            q: q.as_ptr(),
            b_eq: b_eq.map_or(ptr::null(), |s| s.as_ptr()),
            b_soc3: b_soc3.as_ptr(),
            a_eq: a_eq.map_or(ptr::null(), |s| s.as_ptr()),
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
            n_vars: n_shared + n_soc,
            m_rows: m_eq + 3 * n_soc,
        })
    }

    /// Execute the full GPU-resident HSD interior-point solve and return `(result, x, z)`.
    pub fn solve(&mut self) -> Result<(SdpxgResult, Vec<f64>, Vec<f64>), i32> {
        let mut x = vec![0.0f64; self.n_vars];
        let mut z = vec![0.0f64; self.m_rows];
        let mut res = SdpxgResult {
            status: 0,
            iterations: 0,
            obj_primal: 0.0,
            obj_dual: 0.0,
            res_primal: 0.0,
            res_dual: 0.0,
            gap_rel: 0.0,
            solve_time_ms: 0.0,
            imma_time_ms: 0.0,
            effective_tflops: 0.0,
            x_out: x.as_mut_ptr(),
            z_out: z.as_mut_ptr(),
        };
        let rc = unsafe { sdpxg_solve(self.raw, &mut res) };
        if rc != 0 {
            return Err(rc);
        }
        Ok((res, x, z))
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
