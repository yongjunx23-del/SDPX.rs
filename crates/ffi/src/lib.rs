//! Rust-owned SDPX ABI. See include/sdpx.h for pointer and ownership contracts.
use sdpx_arithmetic::{with_frontend_precisions, MpFloat, FRONTEND_PRECISION_HELP};
use sdpx_solver::{
    algebra::CscMatrix,
    solver::{
        BinaryProblem, DefaultSettings, DefaultSolver, PrecompiledSolver,
        SampledBlock as CoreSampledBlock, SupportedConeT,
    },
};
use std::{
    cell::RefCell,
    ffi::{c_char, CStr},
    fs::File,
    io::BufReader,
    panic::{catch_unwind, AssertUnwindSafe},
    ptr, slice,
    sync::{Mutex, TryLockError},
};

const ABI_VERSION: u32 = 4;
const PREPROCESS_RUIZ: u32 = 1;
const PREPROCESS_PRESOLVE: u32 = 2;
const PREPROCESS_CHORDAL: u32 = 4;
const PREPROCESS_ALL: u32 = PREPROCESS_RUIZ | PREPROCESS_PRESOLVE | PREPROCESS_CHORDAL;

type Result<T> = std::result::Result<T, (i32, String)>;
fn invalid(s: impl Into<String>) -> (i32, String) {
    (1, s.into())
}
thread_local! { static ERROR: RefCell<String> = const { RefCell::new(String::new()) }; }
fn boundary(f: impl FnOnce() -> Result<()>) -> i32 {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => 0,
        Ok(Err((c, s))) => {
            ERROR.with(|e| *e.borrow_mut() = s);
            c
        }
        Err(_) => {
            ERROR.with(|e| *e.borrow_mut() = "Rust panic at ABI boundary".into());
            5
        }
    }
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Scalars {
    pub kind: u32,
    pub reserved: u32,
    pub count: u64,
    pub f64: *const f64,
    pub decimal: *const *const c_char,
}
#[repr(C)]
pub struct Csc {
    pub rows: u64,
    pub cols: u64,
    pub nnz: u64,
    pub colptr: *const u64,
    pub rowval: *const u64,
    pub values: Scalars,
}
#[repr(C)]
pub struct Cone {
    pub kind: u32,
    pub reserved: u32,
    pub dim: u64,
    pub alpha: Scalars,
}
/// Factor-authoritative sampled PSD block. Starts are zero based.
#[repr(C)]
pub struct SampledBlock {
    pub row_start: u64,
    pub column_start: u64,
    pub dim: u64,
    pub basis_rows: u64,
    pub basis_cols: u64,
    pub basis: Scalars,
    pub weights: Scalars,
}
unsafe fn sampled_blocks<T: Scalar>(input: &[SampledBlock]) -> Result<Vec<CoreSampledBlock<T>>> {
    input
        .iter()
        .map(|block| {
            let index = |v| usize::try_from(v).map_err(|_| invalid("sampled dimension overflow"));
            let row_start = index(block.row_start)?;
            let column_start = index(block.column_start)?;
            let dim = index(block.dim)?;
            let basis_rows = index(block.basis_rows)?;
            let basis_cols = index(block.basis_cols)?;
            if dim == 0 || basis_rows == 0 {
                return Err(invalid("sampled dim and basis_rows must be positive"));
            }
            let basis_count = basis_rows
                .checked_mul(basis_cols)
                .ok_or_else(|| invalid("sampled basis length overflow"))?;
            let primitive_count = dim
                .checked_add(1)
                .and_then(|d| dim.checked_mul(d))
                .map(|d| d / 2)
                .and_then(|d| d.checked_mul(basis_cols))
                .ok_or_else(|| invalid("sampled weights length overflow"))?;
            if block.basis.count != basis_count as u64
                || block.weights.count != primitive_count as u64
            {
                return Err(invalid("inconsistent sampled factor lengths"));
            }
            Ok(CoreSampledBlock {
                row_start,
                column_start,
                dim,
                basis_rows,
                basis_cols,
                basis: scalars(&block.basis)?,
                weights: scalars(&block.weights)?,
            })
        })
        .collect()
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Settings {
    pub abi_version: u32,
    pub struct_size: u32,
    pub precision_bits: u32,
    pub max_iter: u32,
    pub verbose: u32,
    pub preprocessing_flags: u32,
    pub max_threads: u32,
    pub kkt_form: u32,
    pub reserved_0: u32,
    pub time_limit: f64,
    pub tol_gap_abs: *const c_char,
    pub tol_gap_rel: *const c_char,
    pub tol_feas: *const c_char,
    pub tol_infeas_abs: *const c_char,
    pub tol_infeas_rel: *const c_char,
}
#[repr(C)]
pub struct Info {
    pub abi_version: u32,
    pub struct_size: u32,
    pub status: u32,
    pub iterations: u32,
    pub working_bits: u32,
    pub backend_threads: u32,
    pub cone_threads: u32,
    pub kkt_form: u32,
    pub reserved_0: u32,
    pub n: u64,
    pub m: u64,
    pub solve_time: f64,
    pub objective: f64,
    pub dual_objective: f64,
    pub primal_residual: f64,
    pub dual_residual: f64,
    pub gap_abs: f64,
    pub gap_rel: f64,
}
fn pointer<T>(p: *const T) -> Result<()> {
    if p.is_null() || (p as usize) % std::mem::align_of::<T>() != 0 {
        Err(invalid("null or misaligned pointer"))
    } else {
        Ok(())
    }
}
unsafe fn reference<'a, T>(p: *const T) -> Result<&'a T> {
    pointer(p)?;
    Ok(&*p)
}
unsafe fn array<'a, T>(p: *const T, n: u64) -> Result<&'a [T]> {
    let n = usize::try_from(n).map_err(|_| invalid("length overflow"))?;
    if n > isize::MAX as usize / std::mem::size_of::<T>() {
        return Err(invalid("array too large"));
    }
    if n == 0 {
        return Ok(&[]);
    };
    reference(p)?;
    Ok(slice::from_raw_parts(p, n))
}
unsafe fn string<'a>(p: *const c_char) -> Result<&'a str> {
    if p.is_null() {
        return Err(invalid("null decimal string"));
    }
    CStr::from_ptr(p)
        .to_str()
        .map_err(|_| invalid("decimal is not UTF-8"))
}
trait Scalar: PrecompiledSolver {
    fn decimal(s: &str) -> Result<Self>;
}
impl Scalar for f64 {
    fn decimal(s: &str) -> Result<Self> {
        s.parse().map_err(|_| invalid("invalid decimal"))
    }
}
impl<const N: usize> Scalar for MpFloat<N>
where
    MpFloat<N>: PrecompiledSolver,
{
    fn decimal(s: &str) -> Result<Self> {
        s.parse().map_err(|_| invalid("invalid decimal"))
    }
}
unsafe fn scalars<T: Scalar>(a: &Scalars) -> Result<Vec<T>> {
    if a.kind != 2 && a.reserved != 0 {
        return Err(invalid("nonzero scalar reserved field"));
    }
    let v: Vec<T> = match a.kind {
        0 => array(a.f64, a.count)?
            .iter()
            .map(|x| T::from_f64(*x).ok_or_else(|| invalid("numeric conversion failed")))
            .collect::<Result<_>>()?,
        1 => array(a.decimal, a.count)?
            .iter()
            .map(|p| T::decimal(string(*p)?))
            .collect::<Result<_>>()?,
        2 => {
            let size =
                T::wire_size().ok_or_else(|| invalid("scalar has no binary wire encoding"))?;
            if a.reserved != 0 && a.reserved as usize != size {
                return Err(invalid(format!(
                    "wire scalar width {} does not match precision width {}",
                    a.reserved, size
                )));
            }
            let total_bytes = a
                .count
                .checked_mul(size as u64)
                .ok_or_else(|| invalid("wire byte length overflow"))?;
            let bytes = array(a.decimal.cast::<u8>(), total_bytes)?;
            bytes
                .chunks_exact(size)
                .map(|chunk| {
                    T::read_wire(chunk).ok_or_else(|| invalid("corrupt binary wire scalar"))
                })
                .collect::<Result<_>>()?
        }
        _ => return Err(invalid("unknown scalar encoding")),
    };
    if v.iter().any(|v| !v.is_finite()) {
        return Err(invalid("nonfinite input"));
    }
    Ok(v)
}
unsafe fn matrix<T: Scalar>(a: &Csc, upper: bool) -> Result<CscMatrix<T>> {
    let m = usize::try_from(a.rows).map_err(|_| invalid("rows overflow"))?;
    let n = usize::try_from(a.cols).map_err(|_| invalid("cols overflow"))?;
    let cp = array(
        a.colptr,
        a.cols
            .checked_add(1)
            .ok_or_else(|| invalid("cols overflow"))?,
    )?;
    let ri = array(a.rowval, a.nnz)?;
    if a.values.count != a.nnz || cp.first() != Some(&0) || cp.last() != Some(&a.nnz) {
        return Err(invalid("inconsistent CSC lengths"));
    }
    for j in 0..n {
        if cp[j] > cp[j + 1] || cp[j + 1] > a.nnz {
            return Err(invalid("invalid CSC column pointers"));
        }
        let rows = &ri[cp[j] as usize..cp[j + 1] as usize];
        if rows
            .iter()
            .any(|r| *r >= a.rows || (upper && *r > j as u64))
            || rows.windows(2).any(|r| r[0] >= r[1])
        {
            return Err(invalid(
                "CSC rows must be sorted unique in range; P upper triangular",
            ));
        }
    }
    Ok(CscMatrix::new(
        m,
        n,
        cp.iter().map(|x| *x as usize).collect(),
        ri.iter().map(|x| *x as usize).collect(),
        scalars(&a.values)?,
    ))
}
unsafe fn cones<T: Scalar>(input: &[Cone]) -> Result<Vec<SupportedConeT<T>>> {
    use SupportedConeT::*;
    let mut out = Vec::new();
    for c in input {
        // the operator relative entropy limit cone's rank m rides in `reserved`
        if c.reserved != 0 && c.kind != 8 {
            return Err(invalid("nonzero cone reserved field"));
        }
        let d = usize::try_from(c.dim).map_err(|_| invalid("cone dimension overflow"))?;
        let _a = scalars::<T>(&c.alpha)?;
        #[cfg(feature = "extra-cones")]
        let a = _a;
        if d == 0 {
            return Err(invalid("cone dimension must be positive"));
        }
        let cone = match c.kind {
            0 => ZeroConeT(d),
            1 => NonnegativeConeT(d),
            2 => SecondOrderConeT(d),
            3 => PSDTriangleConeT(d),
            #[cfg(feature = "extra-cones")]
            4 if d == 3 => ExponentialConeT(),
            #[cfg(feature = "extra-cones")]
            5 if d == 3 && a.len() == 1 => PowerConeT(a[0]),
            #[cfg(feature = "extra-cones")]
            6 => GenPowerConeT(a, d),
            #[cfg(not(feature = "extra-cones"))]
            4 | 5 | 6 => {
                return Err(invalid(
                    "exponential/power cones require the extra-cones feature",
                ))
            }
            7 => OpRelEntropyConeT(d),
            8 => OpRelEntropyLimitConeT(d, c.reserved as usize),
            _ => return Err(invalid("invalid cone kind/dimension/parameters")),
        };
        if c.kind != 5 && c.kind != 6 && c.alpha.count != 0 {
            return Err(invalid("unexpected cone alpha"));
        }
        out.push(cone);
    }
    Ok(out)
}
fn defaults() -> Settings {
    Settings {
        abi_version: ABI_VERSION,
        struct_size: std::mem::size_of::<Settings>() as u32,
        precision_bits: 53,
        max_iter: 200,
        verbose: 0,
        preprocessing_flags: PREPROCESS_ALL,
        max_threads: 1,
        kkt_form: 0,
        reserved_0: 0,
        time_limit: f64::INFINITY,
        tol_gap_abs: ptr::null(),
        tol_gap_rel: ptr::null(),
        tol_feas: ptr::null(),
        tol_infeas_abs: ptr::null(),
        tol_infeas_rel: ptr::null(),
    }
}
fn validate_settings_layout(s: &Settings) -> Result<()> {
    if s.abi_version != ABI_VERSION {
        return Err(invalid(format!(
            "unsupported SDPX ABI version {}; this library requires ABI 4",
            s.abi_version
        )));
    }
    if s.struct_size as usize != std::mem::size_of::<Settings>()
        || s.kkt_form > 2
        || s.reserved_0 != 0
        || s.verbose > 1
        || s.preprocessing_flags & !PREPROCESS_ALL != 0
        || s.time_limit.is_nan()
        || s.time_limit < 0.0
    {
        return Err(invalid("invalid settings layout or values"));
    }
    Ok(())
}
unsafe fn settings<T: Scalar>(s: &Settings) -> Result<DefaultSettings<T>> {
    validate_settings_layout(s)?;
    let mut v = DefaultSettings::<T>::default();
    v.max_iter = s.max_iter;
    v.verbose = s.verbose != 0;
    v.equilibrate_enable = s.preprocessing_flags & PREPROCESS_RUIZ != 0;
    v.time_limit = s.time_limit;
    v.max_threads = s.max_threads;
    // Reuse the core's symbolic fill/work estimate. A thread budget alone
    // does not determine whether supernodal factorization is worthwhile.
    // "auto" keeps QDLDL semantics for MpFloat while allowing the
    // structurally-detected arrow factorization when it applies.
    v.direct_solve_method = "auto".to_string();
    v.kkt_form = match s.kkt_form {
        0 => "auto",
        1 => "augmented",
        2 => "condensed",
        _ => unreachable!("validated KKT form"),
    }
    .into();
    v.presolve_enable = s.preprocessing_flags & PREPROCESS_PRESOLVE != 0;
    v.input_sparse_dropzeros = false;
    // PREPROCESS_CHORDAL bit is accepted for C ABI compatibility (no-op).
    let _ = PREPROCESS_CHORDAL;
    let parse = |p, default: T| -> Result<T> {
        let x = if p == ptr::null() {
            default
        } else {
            T::decimal(string(p)?)?
        };
        if !x.is_finite() || x <= T::zero() {
            Err(invalid("tolerance must be finite positive"))
        } else {
            Ok(x)
        }
    };
    v.tol_gap_abs = parse(s.tol_gap_abs, v.tol_gap_abs)?;
    v.tol_gap_rel = parse(s.tol_gap_rel, v.tol_gap_rel)?;
    v.tol_feas = parse(s.tol_feas, v.tol_feas)?;
    v.tol_infeas_abs = parse(s.tol_infeas_abs, v.tol_infeas_abs)?;
    v.tol_infeas_rel = parse(s.tol_infeas_rel, v.tol_infeas_rel)?;
    // Keep the core's independent kappa/tau default; it is not tol_feas.
    // The reduced ("almost solved") tolerances keep the core defaults: Float64
    // gets upstream Clarabel's 5e-5/1e-4/5e-12 values and MPFR gets the
    // precision-scaled ones. Overwriting them with the strict tolerances made
    // `AlmostSolved` unreachable, so a stalled iterate that already met the
    // strict *external* gate was reported as numerical_failure/stalled.
    v.validate().map_err(|e| invalid(e.to_string()))?;
    Ok(v)
}
struct Typed<T: Scalar> {
    solver: DefaultSolver<T>,
    bits: u32,
    solved: bool,
}
impl<T: Scalar> Typed<T> {
    unsafe fn prepare(
        p: &Csc,
        q: &Scalars,
        a: &Csc,
        b: &Scalars,
        c: &[Cone],
        s: &Settings,
        blocks: Option<&[SampledBlock]>,
    ) -> Result<Self> {
        if p.rows != p.cols || p.cols != a.cols || q.count != a.cols || b.count != a.rows {
            return Err(invalid("inconsistent problem dimensions"));
        }
        let p = matrix(p, true)?;
        let a = matrix(a, false)?;
        let q = scalars(q)?;
        let b = scalars(b)?;
        let cones = cones(c)?;
        let settings = settings(s)?;
        let solver = match blocks {
            Some(blocks) => T::precompiled_new_sampled(
                &p,
                &q,
                &a,
                &b,
                &cones,
                sampled_blocks(blocks)?,
                settings,
            ),
            None => T::precompiled_new(&p, &q, &a, &b, &cones, settings),
        }
        .map_err(|e| invalid(e.to_string()))?;
        Ok(Self {
            solver,
            bits: s.precision_bits,
            solved: false,
        })
    }
    unsafe fn prepare_file(path: &str, s: &Settings) -> Result<Self> {
        let settings = settings(s)?;
        let file = File::open(path).map_err(|e| invalid(format!("open {path}: {e}")))?;
        let reader = BufReader::with_capacity(4 << 20, file);
        let bin = BinaryProblem::<T>::read(reader).map_err(|e| invalid(e.to_string()))?;
        let solver =
            T::precompiled_binary_into_solver(bin, settings).map_err(|e| invalid(e.to_string()))?;
        Ok(Self {
            solver,
            bits: s.precision_bits,
            solved: false,
        })
    }
    unsafe fn set_initial_primal(&mut self, x: &Scalars) -> Result<()> {
        self.solver
            .set_initial_primal(&scalars(x)?)
            .map_err(|e| invalid(e.to_string()))
    }
    fn set_max_correctors(&mut self, limit: u32) -> Result<()> {
        let mut settings = self.solver.settings().clone();
        settings.max_centrality_correctors = (limit != u32::MAX).then_some(limit);
        self.solver
            .update_settings(settings)
            .map_err(|e| invalid(e.to_string()))
    }
    fn set_checkpoint(&mut self, path: Option<&str>, every: u32) -> Result<()> {
        match path {
            Some(p) => self.solver.set_checkpoint(p, every.max(1)),
            None => self.solver.clear_checkpoint(),
        }
        Ok(())
    }
    fn set_restart(&mut self, path: Option<&str>) -> Result<()> {
        match path {
            Some(p) => {
                self.solver.set_restart(p);
                if let Err(e) = self.solver.check_restart() {
                    self.solver.clear_restart();
                    return Err(invalid(format!("restart {p}: {e}")));
                }
            }
            None => self.solver.clear_restart(),
        }
        Ok(())
    }
    fn warm_start_from_self(&mut self) -> Result<()> {
        self.solver
            .warm_start_from_self()
            .map_err(|e| invalid(e.to_string()))
    }
    fn warm_start_from(&mut self, src: &Self) -> Result<()> {
        self.solver
            .warm_start_from(&src.solver)
            .map_err(|e| invalid(e.to_string()))
    }
    fn wire_result(&self) -> Result<Vec<u8>> {
        if !self.solved {
            return Err((7, "solve required before reading result".into()));
        }
        let size = T::wire_size().ok_or_else(|| invalid("scalar has no binary wire encoding"))?;
        let s = &self.solver.solution;
        let tail = self.scalars_tail();
        let total = s.x.len() + s.z.len() + s.s.len() + tail.len();
        let mut bytes = vec![0u8; total * size];
        let mut offset = 0usize;
        for slice in [&s.x[..], &s.z[..], &s.s[..], &tail[..]] {
            for &x in slice {
                if !x.write_wire(&mut bytes[offset..offset + size]) {
                    return Err(invalid("scalar has no binary wire encoding"));
                }
                offset += size;
            }
        }
        Ok(bytes)
    }
    fn solve(&mut self) -> Result<()> {
        self.solved = false;
        T::precompiled_solve(&mut self.solver);
        self.solved = true;
        Ok(())
    }
    unsafe fn update(&mut self, q: &Scalars, b: &Scalars) -> Result<()> {
        if q.count != self.solver.solution.x.len() as u64
            || b.count != self.solver.solution.z.len() as u64
        {
            return Err(invalid("update dimensions differ from prepared problem"));
        }
        let q: Vec<T> = scalars(q)?;
        let b: Vec<T> = scalars(b)?;
        T::precompiled_update_q(&mut self.solver, &q).map_err(|e| invalid(e.to_string()))?;
        self.solved = false;
        T::precompiled_update_b(&mut self.solver, &b).map_err(|e| invalid(e.to_string()))?;
        Ok(())
    }
    fn info(&self) -> Info {
        let s = &self.solver.solution;
        let i = &self.solver.info;
        Info {
            abi_version: ABI_VERSION,
            struct_size: std::mem::size_of::<Info>() as u32,
            status: if self.solved { s.status as u32 } else { 0 },
            iterations: if self.solved { s.iterations } else { 0 },
            working_bits: self.bits,
            backend_threads: i.linsolver.threads as u32,
            cone_threads: self.solver.cones.cone_threads() as u32,
            kkt_form: if i.linsolver.name.starts_with("condensed_") {
                2
            } else {
                1
            },
            reserved_0: 0,
            n: s.x.len() as u64,
            m: s.z.len() as u64,
            solve_time: if self.solved { s.solve_time } else { 0.0 },
            objective: if self.solved {
                s.obj_val.to_f64().unwrap_or(f64::NAN)
            } else {
                f64::NAN
            },
            dual_objective: if self.solved {
                s.obj_val_dual.to_f64().unwrap_or(f64::NAN)
            } else {
                f64::NAN
            },
            primal_residual: if self.solved {
                s.r_prim.to_f64().unwrap_or(f64::NAN)
            } else {
                f64::NAN
            },
            dual_residual: if self.solved {
                s.r_dual.to_f64().unwrap_or(f64::NAN)
            } else {
                f64::NAN
            },
            gap_abs: if self.solved {
                i.gap_abs.to_f64().unwrap_or(f64::NAN)
            } else {
                f64::NAN
            },
            gap_rel: if self.solved {
                i.gap_rel.to_f64().unwrap_or(f64::NAN)
            } else {
                f64::NAN
            },
        }
    }
    fn scalars_tail(&self) -> [T; 6] {
        let s = &self.solver.solution;
        [
            s.obj_val,
            s.obj_val_dual,
            s.r_prim,
            s.r_dual,
            self.solver.info.gap_abs,
            self.solver.info.gap_rel,
        ]
    }
    #[cfg(test)]
    fn result(&self) -> Result<Vec<T>> {
        if !self.solved {
            return Err((7, "solve required before reading result".into()));
        }
        let s = &self.solver.solution;
        let tail = self.scalars_tail();
        let mut r = Vec::with_capacity(s.x.len() + s.z.len() + s.s.len() + tail.len());
        r.extend_from_slice(&s.x);
        r.extend_from_slice(&s.z);
        r.extend_from_slice(&s.s);
        r.extend_from_slice(&tail);
        Ok(r)
    }
    unsafe fn write_f64_result(
        &self,
        out: *mut f64,
        capacity: u64,
        required: *mut u64,
    ) -> Result<()> {
        if !self.solved {
            return Err((7, "solve required before reading result".into()));
        }
        pointer(required)?;
        let s = &self.solver.solution;
        let tail = self.scalars_tail();
        let total = s.x.len() + s.z.len() + s.s.len() + tail.len();
        ptr::write(required, total as u64);
        if out.is_null() && capacity == 0 {
            return Ok(());
        }
        if capacity < total as u64 {
            return Err((6, "insufficient output capacity".into()));
        }
        pointer(out)?;
        let mut cursor = out;
        for slice in [&s.x[..], &s.z[..], &s.s[..], &tail[..]] {
            for v in slice {
                ptr::write(cursor, v.to_f64().unwrap_or(f64::NAN));
                cursor = cursor.add(1);
            }
        }
        Ok(())
    }
    fn decimal_result(&self) -> Result<Vec<u8>> {
        if !self.solved {
            return Err((7, "solve required before reading result".into()));
        }
        let s = &self.solver.solution;
        let tail = self.scalars_tail();
        let digits = (self.bits as usize * 30103 / 100000) + 4;
        let mut bytes = Vec::new();
        // Reuse one formatting buffer instead of allocating per element; the
        // emitted text is identical.
        let mut text = String::new();
        for slice in [&s.x[..], &s.z[..], &s.s[..], &tail[..]] {
            for x in slice {
                use std::fmt::Write as _;
                text.clear();
                write!(text, "{x:.digits$e}").expect("String formatting is infallible");
                bytes.extend_from_slice(text.as_bytes());
                bytes.push(0);
            }
        }
        Ok(bytes)
    }
}
macro_rules! define_engine {
    ([] $(($bits:literal, $variant:ident, $scalar:ty),)*) => {
        enum Engine {
            $($variant(Typed<$scalar>),)*
        }
    };
}
with_frontend_precisions!(define_engine);

macro_rules! dispatch_engine {
    ([($engine:expr, $s:ident, $body:expr)] $(($bits:literal, $variant:ident, $scalar:ty),)*) => {
        match $engine {
            $(Engine::$variant($s) => $body,)*
        }
    };
}
macro_rules! dispatch {
    ($engine:expr, $s:ident, $body:expr) => {
        with_frontend_precisions!(dispatch_engine, ($engine, $s, $body))
    };
}
macro_rules! prepare_engine {
    ([($p:ident, $q:ident, $a:ident, $b:ident, $c:ident, $s:ident, $blocks:ident)]
     $(($bits:literal, $variant:ident, $scalar:ty),)*) => {
        match $s.precision_bits {
            $($bits => Engine::$variant(Typed::prepare($p, $q, $a, $b, $c, $s, $blocks)?),)*
            _ => return Err((2, format!("unsupported precision; use {FRONTEND_PRECISION_HELP}"))),
        }
    };
}
macro_rules! prepare_file_engine {
    ([($path:ident, $s:ident)]
     $(($bits:literal, $variant:ident, $scalar:ty),)*) => {
        match $s.precision_bits {
            $($bits => Engine::$variant(Typed::prepare_file($path, $s)?),)*
            _ => return Err((2, format!("unsupported precision; use {FRONTEND_PRECISION_HELP}"))),
        }
    };
}
macro_rules! wire_info_engine {
    ([($bits_in:ident)]
     $(($bits:literal, $variant:ident, $scalar:ty),)*) => {
        match $bits_in {
            $($bits => (
                <$scalar as sdpx_arithmetic::Scalar>::wire_tag(),
                <$scalar as sdpx_arithmetic::Scalar>::wire_size()
                    .ok_or_else(|| invalid("scalar has no wire encoding"))? as u32,
            ),)*
            _ => return Err((2, format!("unsupported precision; use {FRONTEND_PRECISION_HELP}"))),
        }
    };
}
macro_rules! warm_start_pair {
    ([($dst:ident, $src:ident)]
     $(($bits:literal, $variant:ident, $scalar:ty),)*) => {
        match ($dst, $src) {
            $((Engine::$variant(d), Engine::$variant(s)) => d.warm_start_from(s),)*
            _ => Err(invalid("warm_start_from requires matching solver precisions")),
        }
    };
}
struct State {
    engine: Engine,
    poisoned: bool,
}
#[repr(C)]
pub struct Handle {
    state: Mutex<State>,
}
unsafe fn operate(h: *mut Handle, f: impl FnOnce(&mut Engine) -> Result<()>) -> Result<()> {
    let h = reference(h)?;
    let mut state = match h.state.try_lock() {
        Ok(s) => s,
        Err(TryLockError::WouldBlock) => return Err((3, "handle is busy".into())),
        Err(TryLockError::Poisoned(_)) => return Err((4, "handle is poisoned".into())),
    };
    if state.poisoned {
        return Err((4, "handle is poisoned".into()));
    }
    match catch_unwind(AssertUnwindSafe(|| f(&mut state.engine))) {
        Ok(r) => r,
        Err(_) => {
            state.poisoned = true;
            Err((5, "solver panic; handle poisoned, destroy required".into()))
        }
    }
}
// Version this first handshake: an ABI-3 caller allocated only 80 bytes.
#[export_name = "sdpx_default_settings_v4"]
pub unsafe extern "C" fn sdpx_default_settings(out: *mut Settings) -> i32 {
    boundary(|| {
        pointer(out)?;
        ptr::write(out, defaults());
        Ok(())
    })
}
#[no_mangle]
pub unsafe extern "C" fn sdpx_prepare(
    p: *const Csc,
    q: *const Scalars,
    a: *const Csc,
    b: *const Scalars,
    c: *const Cone,
    nc: u64,
    s: *const Settings,
    out: *mut *mut Handle,
) -> i32 {
    prepare_entry(p, q, a, b, c, nc, s, None, out)
}
#[no_mangle]
pub unsafe extern "C" fn sdpx_prepare_sampled(
    p: *const Csc,
    q: *const Scalars,
    a: *const Csc,
    b: *const Scalars,
    c: *const Cone,
    nc: u64,
    s: *const Settings,
    blocks: *const SampledBlock,
    block_count: u64,
    out: *mut *mut Handle,
) -> i32 {
    prepare_entry(p, q, a, b, c, nc, s, Some((blocks, block_count)), out)
}
unsafe fn prepare_entry(
    p: *const Csc,
    q: *const Scalars,
    a: *const Csc,
    b: *const Scalars,
    c: *const Cone,
    nc: u64,
    s: *const Settings,
    blocks: Option<(*const SampledBlock, u64)>,
    out: *mut *mut Handle,
) -> i32 {
    boundary(|| {
        pointer(out)?;
        ptr::write(out, ptr::null_mut());
        let (p, q, a, b, c, s) = (
            reference(p)?,
            reference(q)?,
            reference(a)?,
            reference(b)?,
            array(c, nc)?,
            reference(s)?,
        );
        validate_settings_layout(s)?;
        let blocks = blocks.map(|(p, n)| array(p, n)).transpose()?;
        let engine = with_frontend_precisions!(prepare_engine, (p, q, a, b, c, s, blocks));
        ptr::write(
            out,
            Box::into_raw(Box::new(Handle {
                state: Mutex::new(State {
                    engine,
                    poisoned: false,
                }),
            })),
        );
        Ok(())
    })
}
#[no_mangle]
pub unsafe extern "C" fn sdpx_prepare_file(
    path: *const c_char,
    s: *const Settings,
    out: *mut *mut Handle,
) -> i32 {
    boundary(|| {
        pointer(out)?;
        ptr::write(out, ptr::null_mut());
        let path = string(path)?;
        let s = reference(s)?;
        validate_settings_layout(s)?;
        let engine = with_frontend_precisions!(prepare_file_engine, (path, s));
        ptr::write(
            out,
            Box::into_raw(Box::new(Handle {
                state: Mutex::new(State {
                    engine,
                    poisoned: false,
                }),
            })),
        );
        Ok(())
    })
}
#[no_mangle]
pub unsafe extern "C" fn sdpx_wire_info(
    precision_bits: u32,
    wire_tag: *mut u64,
    wire_size: *mut u32,
) -> i32 {
    boundary(|| {
        pointer(wire_tag)?;
        pointer(wire_size)?;
        let (tag, size) = with_frontend_precisions!(wire_info_engine, (precision_bits));
        ptr::write(wire_tag, tag);
        ptr::write(wire_size, size);
        Ok(())
    })
}

fn qr_factor_wire_mpfr<const N: usize>(
    max_threads: u32,
    m: usize,
    n: usize,
    a_ptr: *mut u8,
    r_ptr: *mut u8,
) -> Result<()> {
    use sdpx_arithmetic::Scalar;
    let size = MpFloat::<N>::wire_size()
        .ok_or_else(|| invalid("scalar has no binary wire encoding"))?;
    let mn = m
        .checked_mul(n)
        .ok_or_else(|| invalid("QR dimensions overflow"))?;
    let nn = n
        .checked_mul(n)
        .ok_or_else(|| invalid("QR R dimensions overflow"))?;
    let a_bytes_len = mn
        .checked_mul(size)
        .ok_or_else(|| invalid("QR A wire byte length overflow"))?;
    let r_bytes_len = nn
        .checked_mul(size)
        .ok_or_else(|| invalid("QR R wire byte length overflow"))?;
    if mn > 0 && a_ptr.is_null() {
        return Err(invalid("null pointer for QR input/output A"));
    }
    if nn > 0 && r_ptr.is_null() {
        return Err(invalid("null pointer for QR output R"));
    }
    let a_bytes = if a_bytes_len == 0 {
        &mut [][..]
    } else {
        unsafe { slice::from_raw_parts_mut(a_ptr, a_bytes_len) }
    };
    let r_bytes = if r_bytes_len == 0 {
        &mut [][..]
    } else {
        unsafe { slice::from_raw_parts_mut(r_ptr, r_bytes_len) }
    };
    sdpx_solver::algebra::blocked_householder_qr_wire_threaded::<N>(
        m,
        n,
        a_bytes,
        r_bytes,
        max_threads as usize,
    )
    .map_err(|msg| invalid(msg.to_string()))
}

#[no_mangle]
pub unsafe extern "C" fn sdpx_qr_factor_wire(
    precision_bits: u32,
    max_threads: u32,
    m: u64,
    n: u64,
    a_col_major_inout: *mut u8,
    r_col_major_out: *mut u8,
) -> i32 {
    boundary(|| {
        let m = usize::try_from(m).map_err(|_| invalid("QR m overflows usize"))?;
        let n = usize::try_from(n).map_err(|_| invalid("QR n overflows usize"))?;
        if m < n {
            return Err(invalid("QR requires m >= n"));
        }
        match precision_bits {
            128 => qr_factor_wire_mpfr::<2>(max_threads, m, n, a_col_major_inout, r_col_major_out),
            256 => qr_factor_wire_mpfr::<4>(max_threads, m, n, a_col_major_inout, r_col_major_out),
            512 => qr_factor_wire_mpfr::<8>(max_threads, m, n, a_col_major_inout, r_col_major_out),
            768 => qr_factor_wire_mpfr::<12>(max_threads, m, n, a_col_major_inout, r_col_major_out),
            1024 => qr_factor_wire_mpfr::<16>(max_threads, m, n, a_col_major_inout, r_col_major_out),
            _ => Err((2, format!("unsupported QR wire precision {precision_bits} (expected 128, 256, 512, 768, or 1024)"))),
        }
    })
}
#[no_mangle]
pub unsafe extern "C" fn sdpx_set_initial_primal(h: *mut Handle, x: *const Scalars) -> i32 {
    boundary(|| {
        let x = reference(x)?;
        operate(h, |e| dispatch!(e, s, s.set_initial_primal(x)))
    })
}
#[no_mangle]
pub unsafe extern "C" fn sdpx_set_max_correctors(h: *mut Handle, limit: u32) -> i32 {
    boundary(|| operate(h, |e| dispatch!(e, s, s.set_max_correctors(limit))))
}
#[no_mangle]
pub unsafe extern "C" fn sdpx_set_checkpoint(
    h: *mut Handle,
    path: *const c_char,
    every: u32,
) -> i32 {
    boundary(|| {
        let path = if path.is_null() {
            None
        } else {
            Some(string(path)?)
        };
        operate(h, |e| dispatch!(e, s, s.set_checkpoint(path, every)))
    })
}
#[no_mangle]
pub unsafe extern "C" fn sdpx_set_restart(h: *mut Handle, path: *const c_char) -> i32 {
    boundary(|| {
        let path = if path.is_null() {
            None
        } else {
            Some(string(path)?)
        };
        operate(h, |e| dispatch!(e, s, s.set_restart(path)))
    })
}
#[no_mangle]
pub unsafe extern "C" fn sdpx_warm_start_from(dst: *mut Handle, src: *mut Handle) -> i32 {
    boundary(|| {
        if dst == src {
            return operate(dst, |e| dispatch!(e, s, s.warm_start_from_self()));
        }
        let src_ref = reference(src)?;
        let dst_ref = reference(dst)?;
        let src_state = match src_ref.state.try_lock() {
            Ok(s) => s,
            Err(TryLockError::WouldBlock) => return Err((3, "source handle is busy".into())),
            Err(TryLockError::Poisoned(_)) => return Err((4, "source handle is poisoned".into())),
        };
        if src_state.poisoned {
            return Err((4, "source handle is poisoned".into()));
        }
        let mut dst_state = match dst_ref.state.try_lock() {
            Ok(s) => s,
            Err(TryLockError::WouldBlock) => return Err((3, "destination handle is busy".into())),
            Err(TryLockError::Poisoned(_)) => {
                return Err((4, "destination handle is poisoned".into()))
            }
        };
        if dst_state.poisoned {
            return Err((4, "destination handle is poisoned".into()));
        }
        let dst_eng = &mut dst_state.engine;
        let src_eng = &src_state.engine;
        match catch_unwind(AssertUnwindSafe(|| {
            with_frontend_precisions!(warm_start_pair, (dst_eng, src_eng))
        })) {
            Ok(r) => r,
            Err(_) => {
                dst_state.poisoned = true;
                Err((5, "solver panic; handle poisoned, destroy required".into()))
            }
        }
    })
}
#[no_mangle]
pub unsafe extern "C" fn sdpx_solve(h: *mut Handle) -> i32 {
    boundary(|| operate(h, |e| dispatch!(e, s, s.solve())))
}
#[no_mangle]
pub unsafe extern "C" fn sdpx_update(h: *mut Handle, q: *const Scalars, b: *const Scalars) -> i32 {
    boundary(|| {
        let (q, b) = (reference(q)?, reference(b)?);
        operate(h, |e| dispatch!(e, s, s.update(q, b)))
    })
}
#[no_mangle]
pub unsafe extern "C" fn sdpx_get_info(h: *mut Handle, out: *mut Info) -> i32 {
    boundary(|| {
        pointer(out)?;
        operate(h, |e| {
            ptr::write(out, dispatch!(e, s, s.info()));
            Ok(())
        })
    })
}
/// Engaged MPI world size (1 = serial). Under `mpiexec -n N` a value
/// below N means MPI failed to initialize and the run is *not*
/// distributed — callers should treat that as a launch failure.
#[no_mangle]
pub unsafe extern "C" fn sdpx_mpi_world_size() -> i32 {
    catch_unwind(sdpx_solver::mpi_world_size).unwrap_or(-1)
}
/// Finalize MPI if SDPX initialized it (no-op when serial or host-owned).
#[no_mangle]
pub unsafe extern "C" fn sdpx_mpi_finalize() -> i32 {
    boundary(|| {
        sdpx_solver::mpi_finalize();
        Ok(())
    })
}
#[no_mangle]
pub unsafe extern "C" fn sdpx_get_solver_name(
    h: *mut Handle,
    out: *mut c_char,
    capacity: u64,
    required: *mut u64,
) -> i32 {
    boundary(|| {
        operate(h, |e| {
            let mut name = dispatch!(e, s, s.solver.info.linsolver.name.as_bytes().to_vec());
            name.push(0);
            output(&name, out.cast(), capacity, required)
        })
    })
}
unsafe fn output<T: Copy>(
    values: &[T],
    out: *mut T,
    capacity: u64,
    required: *mut u64,
) -> Result<()> {
    pointer(required)?;
    ptr::write(required, values.len() as u64);
    if out.is_null() && capacity == 0 {
        return Ok(());
    }
    if capacity < values.len() as u64 {
        return Err((6, "insufficient output capacity".into()));
    }
    if !values.is_empty() {
        pointer(out)?;
        ptr::copy_nonoverlapping(values.as_ptr(), out, values.len());
    }
    Ok(())
}
#[no_mangle]
pub unsafe extern "C" fn sdpx_result_f64(
    h: *mut Handle,
    out: *mut f64,
    capacity: u64,
    required: *mut u64,
) -> i32 {
    boundary(|| {
        operate(h, |e| {
            dispatch!(e, s, s.write_f64_result(out, capacity, required))
        })
    })
}
#[no_mangle]
pub unsafe extern "C" fn sdpx_result_decimal(
    h: *mut Handle,
    out: *mut c_char,
    capacity: u64,
    required: *mut u64,
) -> i32 {
    boundary(|| {
        operate(h, |e| {
            output(
                &dispatch!(e, s, s.decimal_result())?,
                out.cast(),
                capacity,
                required,
            )
        })
    })
}
#[no_mangle]
pub unsafe extern "C" fn sdpx_result_wire(
    h: *mut Handle,
    out: *mut u8,
    capacity: u64,
    required: *mut u64,
) -> i32 {
    boundary(|| {
        operate(h, |e| {
            output(&dispatch!(e, s, s.wire_result())?, out, capacity, required)
        })
    })
}
#[no_mangle]
pub unsafe extern "C" fn sdpx_last_error(out: *mut c_char, capacity: u64) -> u64 {
    catch_unwind(AssertUnwindSafe(|| {
        ERROR.with(|e| {
            let e = e.borrow();
            let n = e.len() + 1;
            if !out.is_null() && capacity > 0 {
                let k = e.len().min((capacity - 1).min(isize::MAX as u64) as usize);
                ptr::copy_nonoverlapping(e.as_ptr(), out.cast(), k);
                *out.add(k) = 0;
            }
            n as u64
        })
    }))
    .unwrap_or(0)
}
#[no_mangle]
pub unsafe extern "C" fn sdpx_destroy(h: *mut Handle) -> i32 {
    boundary(|| {
        if h.is_null() {
            return Ok(());
        }
        {
            let h = reference(h)?;
            match h.state.try_lock() {
                Ok(_) => (),
                Err(TryLockError::WouldBlock) => return Err((3, "handle is busy".into())),
                Err(TryLockError::Poisoned(_)) => (),
            }
        }
        drop(Box::from_raw(h));
        Ok(())
    })
}

#[cfg(test)]
#[path = "lib_tests.rs"]
mod tests;
