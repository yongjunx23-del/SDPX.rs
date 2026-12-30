//! Optional MPI world for cross-node block sharding.
//!
//! Loaded lazily through `dlopen` so the dependency stays optional. A process
//! with no MPI launch metadata takes the ordinary serial path; an activated
//! multi-rank launch fails closed if MPI cannot initialize or its ABI/thread
//! prerequisites are unavailable, rather than silently solving independently
//! on every rank. A single-process world does not touch MPI unless explicitly
//! requested through `SDPX_MPI`.
//!
//! The shard discipline is rank-ordered block partitioning: every block is
//! owned outputs are exchanged with `MPI_Allgatherv`. Reduction of rounded
//! partial sums is deterministic for a fixed partition only.

#![allow(non_snake_case)]

use sdpx_arithmetic::Scalar;
use std::ffi::{c_char, c_int, c_void, CString};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    OnceLock,
};
use std::thread::ThreadId;

#[derive(Clone, Copy, PartialEq, Eq)]
enum MpiComm {
    Ptr(*mut c_void),
    Int(c_int),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum MpiDatatype {
    Byte,
    Double,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum MpiOp {
    Max,
}

extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
    fn atexit(callback: extern "C" fn()) -> c_int;
}
const RTLD_NOW: c_int = 2;
// RTLD_GLOBAL exposes libmpi/libopen-pal symbols to dynamically loaded MCA
// plugins (openib, ucx, tm, etc.) without breaking plugin symbol resolution.
#[cfg(target_os = "linux")]
const RTLD_GLOBAL: c_int = 0x100;
#[cfg(target_os = "macos")]
const RTLD_GLOBAL: c_int = 0x8;
#[cfg(not(any(target_os = "linux", target_os = "macos")))]
const RTLD_GLOBAL: c_int = 0;
const MPI_THREAD_MULTIPLE: c_int = 3;
const MPI_SUCCESS: c_int = 0;

/// True only when every rank passes `true` (identity in serial runs).
pub(crate) fn all_succeeded(value: bool) -> bool {
    World::get().map_or(value, |world| world.all_true(value))
}

pub(crate) fn agree_signature(signature: [u8; 32]) -> bool {
    World::get().is_none_or(|world| world.agree_signature(signature))
}

/// Whether any rank holds `value` (identity in serial runs).
pub(crate) fn any_true(value: bool) -> bool {
    World::get().map_or(value, |world| !world.all_true(!value))
}

/// Maximum of `v` over all ranks (`v` itself in serial runs).
pub(crate) fn max_all_f64(v: f64) -> f64 {
    World::get().map_or(v, |world| world.allreduce_max_f64(v))
}

/// True on rank zero and in serial runs.
pub(crate) fn is_root() -> bool {
    World::get().is_none_or(|world| world.rank() == 0)
}

#[derive(Clone, Copy)]
struct HandleFns<H: Copy + PartialEq> {
    abort: unsafe extern "C" fn(H, c_int) -> c_int,
    comm_size: unsafe extern "C" fn(H, *mut c_int) -> c_int,
    comm_rank: unsafe extern "C" fn(H, *mut c_int) -> c_int,
    comm_dup: unsafe extern "C" fn(H, *mut H) -> c_int,
    comm_split: unsafe extern "C" fn(H, c_int, c_int, *mut H) -> c_int,
    comm_split_type: unsafe extern "C" fn(H, c_int, c_int, H, *mut H) -> c_int,
    comm_free: unsafe extern "C" fn(*mut H) -> c_int,
    bcast: unsafe extern "C" fn(*mut c_void, c_int, H, c_int, H) -> c_int,
    allgatherv: unsafe extern "C" fn(
        *const c_void,
        c_int,
        H,
        *mut c_void,
        *const c_int,
        *const c_int,
        H,
        H,
    ) -> c_int,
    alltoallv: unsafe extern "C" fn(
        *const c_void,
        *const c_int,
        *const c_int,
        H,
        *mut c_void,
        *const c_int,
        *const c_int,
        H,
        H,
    ) -> c_int,
    allreduce: unsafe extern "C" fn(*const c_void, *mut c_void, c_int, H, H, H) -> c_int,
    comm_world: H,
    comm_null: H,
    byte: H,
    double: H,
    max: H,
    info_null: H,
    shared_type: c_int,
    in_place: *const c_void,
}

impl<H: Copy + PartialEq> HandleFns<H> {
    #[inline]
    fn dt(&self, ty: MpiDatatype) -> H {
        match ty {
            MpiDatatype::Byte => self.byte,
            MpiDatatype::Double => self.double,
        }
    }

    #[inline]
    fn op(&self, op: MpiOp) -> H {
        match op {
            MpiOp::Max => self.max,
        }
    }
}

#[derive(Clone, Copy)]
enum AbiFns {
    Ptr(HandleFns<*mut c_void>),
    Int(HandleFns<c_int>),
}

#[derive(Clone, Copy)]
struct Fns {
    init_thread: unsafe extern "C" fn(*mut c_int, *mut *mut *mut u8, c_int, *mut c_int) -> c_int,
    initialized: unsafe extern "C" fn(*mut c_int) -> c_int,
    query_thread: unsafe extern "C" fn(*mut c_int) -> c_int,
    finalized: unsafe extern "C" fn(*mut c_int) -> c_int,
    finalize: unsafe extern "C" fn() -> c_int,
    abi: AbiFns,
}

impl Fns {
    fn abi_name(&self) -> &'static str {
        match self.abi {
            AbiFns::Ptr(_) => "openmpi-ptr",
            AbiFns::Int(_) => "mpich-int",
        }
    }

    fn comm_world(&self) -> MpiComm {
        match self.abi {
            AbiFns::Ptr(h) => MpiComm::Ptr(h.comm_world),
            AbiFns::Int(h) => MpiComm::Int(h.comm_world),
        }
    }

    fn comm_null(&self) -> MpiComm {
        match self.abi {
            AbiFns::Ptr(h) => MpiComm::Ptr(h.comm_null),
            AbiFns::Int(h) => MpiComm::Int(h.comm_null),
        }
    }

    fn is_comm_null(&self, comm: MpiComm) -> bool {
        match (self.abi, comm) {
            (AbiFns::Ptr(h), MpiComm::Ptr(c)) => c.is_null() || c == h.comm_null,
            (AbiFns::Int(h), MpiComm::Int(c)) => c == h.comm_null,
            _ => true,
        }
    }

    fn in_place(&self) -> *const c_void {
        match self.abi {
            AbiFns::Ptr(h) => h.in_place,
            AbiFns::Int(h) => h.in_place,
        }
    }

    unsafe fn abort(&self, comm: MpiComm, code: c_int) -> c_int {
        match (self.abi, comm) {
            (AbiFns::Ptr(h), MpiComm::Ptr(c)) => unsafe { (h.abort)(c, code) },
            (AbiFns::Int(h), MpiComm::Int(c)) => unsafe { (h.abort)(c, code) },
            _ => unreachable!("MPI handle ABI mismatch"),
        }
    }

    unsafe fn comm_size(&self, comm: MpiComm, size: *mut c_int) -> c_int {
        match (self.abi, comm) {
            (AbiFns::Ptr(h), MpiComm::Ptr(c)) => unsafe { (h.comm_size)(c, size) },
            (AbiFns::Int(h), MpiComm::Int(c)) => unsafe { (h.comm_size)(c, size) },
            _ => unreachable!("MPI handle ABI mismatch"),
        }
    }

    unsafe fn comm_rank(&self, comm: MpiComm, rank: *mut c_int) -> c_int {
        match (self.abi, comm) {
            (AbiFns::Ptr(h), MpiComm::Ptr(c)) => unsafe { (h.comm_rank)(c, rank) },
            (AbiFns::Int(h), MpiComm::Int(c)) => unsafe { (h.comm_rank)(c, rank) },
            _ => unreachable!("MPI handle ABI mismatch"),
        }
    }

    unsafe fn comm_dup(&self, comm: MpiComm) -> (c_int, MpiComm) {
        match (self.abi, comm) {
            (AbiFns::Ptr(h), MpiComm::Ptr(c)) => {
                let mut out = h.comm_null;
                let rc = unsafe { (h.comm_dup)(c, &mut out) };
                (rc, MpiComm::Ptr(out))
            }
            (AbiFns::Int(h), MpiComm::Int(c)) => {
                let mut out = h.comm_null;
                let rc = unsafe { (h.comm_dup)(c, &mut out) };
                (rc, MpiComm::Int(out))
            }
            _ => unreachable!("MPI handle ABI mismatch"),
        }
    }

    unsafe fn comm_split(&self, comm: MpiComm, color: c_int, key: c_int) -> (c_int, MpiComm) {
        match (self.abi, comm) {
            (AbiFns::Ptr(h), MpiComm::Ptr(c)) => {
                let mut out = h.comm_null;
                let rc = unsafe { (h.comm_split)(c, color, key, &mut out) };
                (rc, MpiComm::Ptr(out))
            }
            (AbiFns::Int(h), MpiComm::Int(c)) => {
                let mut out = h.comm_null;
                let rc = unsafe { (h.comm_split)(c, color, key, &mut out) };
                (rc, MpiComm::Int(out))
            }
            _ => unreachable!("MPI handle ABI mismatch"),
        }
    }

    unsafe fn comm_split_shared(&self, comm: MpiComm, key: c_int) -> (c_int, MpiComm) {
        match (self.abi, comm) {
            (AbiFns::Ptr(h), MpiComm::Ptr(c)) => {
                let mut out = h.comm_null;
                let rc = unsafe { (h.comm_split_type)(c, h.shared_type, key, h.info_null, &mut out) };
                (rc, MpiComm::Ptr(out))
            }
            (AbiFns::Int(h), MpiComm::Int(c)) => {
                let mut out = h.comm_null;
                let rc = unsafe { (h.comm_split_type)(c, h.shared_type, key, h.info_null, &mut out) };
                (rc, MpiComm::Int(out))
            }
            _ => unreachable!("MPI handle ABI mismatch"),
        }
    }

    unsafe fn comm_free(&self, comm: &mut MpiComm) -> c_int {
        match (self.abi, comm) {
            (AbiFns::Ptr(h), MpiComm::Ptr(c)) => unsafe { (h.comm_free)(c) },
            (AbiFns::Int(h), MpiComm::Int(c)) => unsafe { (h.comm_free)(c) },
            _ => unreachable!("MPI handle ABI mismatch"),
        }
    }

    unsafe fn bcast(
        &self,
        buf: *mut c_void,
        count: c_int,
        datatype: MpiDatatype,
        root: c_int,
        comm: MpiComm,
    ) -> c_int {
        match (self.abi, comm) {
            (AbiFns::Ptr(h), MpiComm::Ptr(c)) => unsafe { (h.bcast)(buf, count, h.dt(datatype), root, c) },
            (AbiFns::Int(h), MpiComm::Int(c)) => unsafe { (h.bcast)(buf, count, h.dt(datatype), root, c) },
            _ => unreachable!("MPI handle ABI mismatch"),
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn allgatherv(
        &self,
        sendbuf: *const c_void,
        sendcount: c_int,
        sendtype: MpiDatatype,
        recvbuf: *mut c_void,
        recvcounts: *const c_int,
        displs: *const c_int,
        recvtype: MpiDatatype,
        comm: MpiComm,
    ) -> c_int {
        match (self.abi, comm) {
            (AbiFns::Ptr(h), MpiComm::Ptr(c)) => unsafe {
                (h.allgatherv)(
                    sendbuf,
                    sendcount,
                    h.dt(sendtype),
                    recvbuf,
                    recvcounts,
                    displs,
                    h.dt(recvtype),
                    c,
                )
            },
            (AbiFns::Int(h), MpiComm::Int(c)) => unsafe {
                (h.allgatherv)(
                    sendbuf,
                    sendcount,
                    h.dt(sendtype),
                    recvbuf,
                    recvcounts,
                    displs,
                    h.dt(recvtype),
                    c,
                )
            },
            _ => unreachable!("MPI handle ABI mismatch"),
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn alltoallv(
        &self,
        sendbuf: *const c_void,
        sendcounts: *const c_int,
        sdispls: *const c_int,
        sendtype: MpiDatatype,
        recvbuf: *mut c_void,
        recvcounts: *const c_int,
        rdispls: *const c_int,
        recvtype: MpiDatatype,
        comm: MpiComm,
    ) -> c_int {
        match (self.abi, comm) {
            (AbiFns::Ptr(h), MpiComm::Ptr(c)) => unsafe {
                (h.alltoallv)(
                    sendbuf,
                    sendcounts,
                    sdispls,
                    h.dt(sendtype),
                    recvbuf,
                    recvcounts,
                    rdispls,
                    h.dt(recvtype),
                    c,
                )
            },
            (AbiFns::Int(h), MpiComm::Int(c)) => unsafe {
                (h.alltoallv)(
                    sendbuf,
                    sendcounts,
                    sdispls,
                    h.dt(sendtype),
                    recvbuf,
                    recvcounts,
                    rdispls,
                    h.dt(recvtype),
                    c,
                )
            },
            _ => unreachable!("MPI handle ABI mismatch"),
        }
    }

    unsafe fn allreduce(
        &self,
        sendbuf: *const c_void,
        recvbuf: *mut c_void,
        count: c_int,
        datatype: MpiDatatype,
        op: MpiOp,
        comm: MpiComm,
    ) -> c_int {
        match (self.abi, comm) {
            (AbiFns::Ptr(h), MpiComm::Ptr(c)) => unsafe {
                (h.allreduce)(sendbuf, recvbuf, count, h.dt(datatype), h.op(op), c)
            },
            (AbiFns::Int(h), MpiComm::Int(c)) => unsafe {
                (h.allreduce)(sendbuf, recvbuf, count, h.dt(datatype), h.op(op), c)
            },
            _ => unreachable!("MPI handle ABI mismatch"),
        }
    }
}

// OpenMPI handles are pointers to exported objects. Do not guess integer
// constants for another MPI implementation: an incorrectly typed predefined
// handle can crash inside the first collective (as happened with MPI_MAX).
unsafe fn resolve_handle(lib: *mut c_void, variable: &str) -> Option<*mut c_void> {
    let name = CString::new(variable).unwrap();
    let symbol = unsafe { dlsym(lib, name.as_ptr()) };
    (!symbol.is_null()).then_some(symbol)
}

unsafe fn library_version_string(lib: *mut c_void) -> Option<String> {
    let version = unsafe { dlsym(lib, c"MPI_Get_library_version".as_ptr()) };
    if version.is_null() {
        return None;
    }
    let version: unsafe extern "C" fn(*mut c_char, *mut c_int) -> c_int =
        unsafe { std::mem::transmute(version) };
    let mut text = vec![0 as c_char; 8192];
    let mut len = 0;
    if unsafe { version(text.as_mut_ptr(), &mut len) } != MPI_SUCCESS {
        return None;
    }
    Some(
        unsafe { std::ffi::CStr::from_ptr(text.as_ptr()) }
            .to_string_lossy()
            .into_owned(),
    )
}

macro_rules! sym {
    ($lib:expr, $name:literal) => {{
        let p = dlsym($lib, concat!($name, "\0").as_ptr().cast());
        if p.is_null() {
            return None;
        }
        std::mem::transmute::<*mut c_void, _>(p)
    }};
}

unsafe fn resolve_abi_fns(lib: *mut c_void) -> Option<(AbiFns, Option<String>)> {
    let ver = unsafe { library_version_string(lib) };
    let ompi = [
        "ompi_mpi_comm_world",
        "ompi_mpi_comm_null",
        "ompi_mpi_byte",
        "ompi_mpi_double",
        "ompi_mpi_op_max",
        "ompi_mpi_info_null",
    ]
    .map(|name| unsafe { resolve_handle(lib, name) });
    if let [Some(comm_world), Some(comm_null), Some(byte), Some(double), Some(max), Some(info_null)] =
        ompi
    {
        return Some((
            AbiFns::Ptr(HandleFns {
                abort: sym!(lib, "MPI_Abort"),
                comm_size: sym!(lib, "MPI_Comm_size"),
                comm_rank: sym!(lib, "MPI_Comm_rank"),
                comm_dup: sym!(lib, "MPI_Comm_dup"),
                comm_split: sym!(lib, "MPI_Comm_split"),
                comm_split_type: sym!(lib, "MPI_Comm_split_type"),
                comm_free: sym!(lib, "MPI_Comm_free"),
                bcast: sym!(lib, "MPI_Bcast"),
                allgatherv: sym!(lib, "MPI_Allgatherv"),
                alltoallv: sym!(lib, "MPI_Alltoallv"),
                allreduce: sym!(lib, "MPI_Allreduce"),
                comm_world,
                comm_null,
                byte,
                double,
                max,
                info_null,
                shared_type: 0,
                in_place: 1usize as *const c_void,
            }),
            ver,
        ));
    }
    let is_mpich = ver.as_deref().is_some_and(|text| {
        ["MPICH", "Intel(R) MPI", "MVAPICH"]
            .iter()
            .any(|family| text.contains(family))
    });
    if !is_mpich {
        return None;
    }
    Some((
        AbiFns::Int(HandleFns {
            abort: sym!(lib, "MPI_Abort"),
            comm_size: sym!(lib, "MPI_Comm_size"),
            comm_rank: sym!(lib, "MPI_Comm_rank"),
            comm_dup: sym!(lib, "MPI_Comm_dup"),
            comm_split: sym!(lib, "MPI_Comm_split"),
            comm_split_type: sym!(lib, "MPI_Comm_split_type"),
            comm_free: sym!(lib, "MPI_Comm_free"),
            bcast: sym!(lib, "MPI_Bcast"),
            allgatherv: sym!(lib, "MPI_Allgatherv"),
            alltoallv: sym!(lib, "MPI_Alltoallv"),
            allreduce: sym!(lib, "MPI_Allreduce"),
            comm_world: 0x4400_0000,
            comm_null: 0x0400_0000,
            byte: 0x4c00_010d,
            double: 0x4c00_080b,
            max: 0x5800_0001,
            info_null: 0x1c00_0000,
            shared_type: 1,
            in_place: usize::MAX as *const c_void,
        }),
        ver,
    ))
}

fn load() -> Option<(Fns, String, Option<String>)> {
    #[cfg(target_os = "linux")]
    const NAMES: &[&str] = &["libmpi.so.40", "libmpi.so.12", "libmpi.so"];
    #[cfg(target_os = "macos")]
    const NAMES: &[&str] = &["libmpi.dylib", "libmpi.40.dylib"];
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    const NAMES: &[&str] = &[];
    let debug = std::env::var_os("SDPX_MPI_DEBUG").is_some();
    // Prefer the library family of the launcher when several are installed:
    // an OpenMPI library under Hydra (Intel MPI, MPICH) or vice versa aborts.
    let mut names = NAMES.to_vec();
    if std::env::var_os("OMPI_COMM_WORLD_SIZE").is_none() {
        names.sort_by_key(|n| !n.contains(".so.12"));
    }
    // Strict explicit-directory mode: when `SDPX_MPI_LIBDIR` is explicitly set
    // and non-empty, search ONLY that directory so a misconfigured path never
    // silently loads an unrelated system MPI library.
    let mut dirs: Vec<Option<String>> = Vec::new();
    if let Ok(dir) = std::env::var("SDPX_MPI_LIBDIR") {
        if !dir.is_empty() {
            dirs.push(Some(dir));
        }
    }
    if dirs.is_empty() {
        if let Ok(dir) = std::env::var("MPI_LIB") {
            if !dir.is_empty() {
                dirs.push(Some(dir));
            }
        }
        dirs.push(None);
    }
    let mut candidates: Vec<(Option<String>, CString)> = Vec::new();
    for dir in &dirs {
        match dir {
            Some(d) => {
                for n in &names {
                    let path = format!("{d}/{n}");
                    if std::path::Path::new(&path).exists() {
                        if let Ok(p) = CString::new(path) {
                            candidates.push((Some(d.clone()), p));
                        }
                    }
                }
            }
            None => {
                for n in &names {
                    candidates.push((None, CString::new(*n).unwrap()));
                }
            }
        }
    }
    let mut preloaded_dir: Option<String> = None;
    let mut preloaded_handles: Vec<*mut c_void> = Vec::new();
    let close_handles = |handles: &mut Vec<*mut c_void>| {
        for h in handles.drain(..).rev() {
            unsafe {
                let _ = dlclose(h);
            }
        }
    };
    for (dir, name) in &candidates {
        if preloaded_dir.as_deref() != dir.as_deref() {
            close_handles(&mut preloaded_handles);
            preloaded_dir = dir.clone();
            if let Some(d) = dir {
                // OpenMPI's installed libmpi may carry a stale build-host RPATH
                // and need libopen-pal / libopen-rte from its own dir (4.x:
                // .so.40, 5.x: libopen-pal.so.80); preload them with RTLD_GLOBAL
                // so MCA plugins (openib, ucx, tm) resolve symbols cleanly.
                for dep in [
                    "libopen-pal.so.40",
                    "libopen-rte.so.40",
                    "libopen-pal.so.80",
                ] {
                    let dep_path = format!("{d}/{dep}");
                    if std::path::Path::new(&dep_path).exists() {
                        if let Ok(p) = CString::new(dep_path) {
                            let h = unsafe { dlopen(p.as_ptr(), RTLD_NOW | RTLD_GLOBAL) };
                            if !h.is_null() {
                                preloaded_handles.push(h);
                            } else if debug {
                                eprintln!("mpi: dep preload {d}/{dep} skipped");
                            }
                        }
                    }
                }
            }
        }
        let lib = unsafe { dlopen(name.as_ptr(), RTLD_NOW | RTLD_GLOBAL) };
        if lib.is_null() {
            if debug {
                let err = unsafe { dlerror() };
                let msg = if err.is_null() {
                    "unknown".to_string()
                } else {
                    unsafe { std::ffi::CStr::from_ptr(err) }
                        .to_string_lossy()
                        .into_owned()
                };
                eprintln!("mpi: dlopen({}) failed: {msg}", name.to_string_lossy());
            }
            continue;
        }
        unsafe {
            if dlsym(lib, c"MPI_Comm_rank".as_ptr()).is_null() {
                if debug {
                    eprintln!("mpi: {} lacks MPI_Comm_rank", name.to_string_lossy());
                }
                let _ = dlclose(lib);
                continue;
            }
            let Some((abi, ver)) = resolve_abi_fns(lib) else {
                if debug {
                    eprintln!("mpi: {} has an unknown handle ABI", name.to_string_lossy());
                }
                let _ = dlclose(lib);
                continue;
            };
            let resolved = (|| -> Option<Fns> {
                Some(Fns {
                    init_thread: sym!(lib, "MPI_Init_thread"),
                    initialized: sym!(lib, "MPI_Initialized"),
                    query_thread: sym!(lib, "MPI_Query_thread"),
                    finalized: sym!(lib, "MPI_Finalized"),
                    finalize: sym!(lib, "MPI_Finalize"),
                    abi,
                })
            })();
            if let Some(fns) = resolved {
                return Some((fns, name.to_string_lossy().into_owned(), ver));
            }
            if debug {
                eprintln!(
                    "mpi: {} is missing required MPI symbols",
                    name.to_string_lossy()
                );
            }
            let _ = dlclose(lib);
            continue;
        }
    }
    close_handles(&mut preloaded_handles);
    None
}

/// The number of ranks the environment advertises, without loading MPI.
fn advertised_size() -> usize {
    for var in [
        "OMPI_COMM_WORLD_SIZE",
        "PMI_SIZE",
        "PMIX_SIZE",
        "MV2_COMM_WORLD_SIZE",
        "SLURM_NTASKS",
        "SDPX_MPI_SIZE",
    ] {
        if let Ok(v) = std::env::var(var) {
            if let Ok(n) = v.trim().parse::<usize>() {
                if n > 0 {
                    return n;
                }
            }
        }
    }
    1
}

// Only use native storage for the concrete, padding-free types built into
// this executable. Scalar is open to third-party implementations, so neither
// IS_MPFR nor a size comparison suffices. Other types retain the wire codec.
macro_rules! native_mp_types {
    ([] (53, $float:ident, $f:ty), $(($bits:literal, $variant:ident, $scalar:ty),)*) => {
        fn native_mp<T: Scalar>() -> bool {
            use std::any::TypeId;
            $(const _: () = assert!(std::mem::size_of::<$scalar>() == $bits / 8 + 8);)*
            false $(|| TypeId::of::<T>() == TypeId::of::<$scalar>())*
        }
    };
}
sdpx_arithmetic::with_frontend_precisions!(native_mp_types);

/// A live MPI world. The function table and duplicated communicator are
/// process-global and constant after initialization; collectives are invoked
/// sequentially from the control thread.
#[derive(Clone, Copy)]
pub(crate) struct World {
    fns: &'static Fns,
    comm: MpiComm,
    rank: i32,
    size: i32,
    pub(crate) plan_memory: Option<u64>,
    pub(crate) plan_workers: usize,
    native_limbs: bool,
    owns_init: bool,
    init_thread: Option<ThreadId>,
    collective_thread: ThreadId,
}

unsafe impl Send for World {}
unsafe impl Sync for World {}
unsafe impl Sync for Fns {}

static WORLD: OnceLock<Option<World>> = OnceLock::new();
static OWNED_SHUTDOWN: AtomicBool = AtomicBool::new(false);
static IN_COLLECTIVE: AtomicBool = AtomicBool::new(false);

struct CollectiveGuard;
impl CollectiveGuard {
    fn enter(world: &World) -> Self {
        if IN_COLLECTIVE.swap(true, Ordering::AcqRel) {
            world.abort("concurrent MPI collective on shared communicator");
        }
        Self
    }
}
impl Drop for CollectiveGuard {
    fn drop(&mut self) {
        IN_COLLECTIVE.store(false, Ordering::Release);
    }
}

/// Control operations for a replicated MPI application using the solver.
/// Numerical operations remain in the shared solver core. Every rank must
/// enter these operations in the same order, with no outstanding solver work.
#[derive(Clone, Copy)]
pub struct MpiContext(Option<World>);

impl MpiContext {
    pub(crate) fn from_world(world: Option<World>) -> Self {
        Self(world)
    }

    pub(crate) fn world(self) -> Option<World> {
        self.0
    }

    /// Activate optional MPI on the calling thread before reading input.
    /// Without an MPI launch or explicit opt-in, this is a serial context.
    pub fn initialize() -> Self {
        Self(World::get())
    }

    /// Actual rank, or zero in a serial process.
    pub fn rank(self) -> usize {
        self.0.map_or(0, |w| w.rank())
    }

    /// Actual number of ranks, or one in a serial process.
    pub fn size(self) -> usize {
        self.0.map_or(1, |w| w.size())
    }

    /// True only when every rank completed the current application stage.
    pub fn all_succeeded(self, success: bool) -> bool {
        self.0.map_or(success, |w| w.all_true(success))
    }

    /// Compare a caller-computed SHA-256 identity across all ranks. The
    /// digest covers configuration or input, not the local filesystem path.
    pub fn agree_signature(self, signature: [u8; 32]) -> bool {
        self.0.is_none_or(|world| world.agree_signature(signature))
    }

    /// Abort a distributed application after a failure that prevents stage
    /// synchronization, such as a panic during a numerical collective.
    pub fn abort(self, reason: &str) -> ! {
        if let Some(world) = self.0 {
            world.abort(reason);
        }
        std::process::abort()
    }

    /// Shut down only SDPX-owned MPI, on its initialization thread, after
    /// all ranks finish their final application stage. Host-owned MPI stays live.
    pub fn finish(self) {
        finalize_owned();
    }
}

/// Finalize an MPI runtime initialized by this module, without lazily
/// activating MPI. Host-owned MPI is never finalized. Call this after all
/// solver work has joined, from the thread that initialized MPI.
pub(crate) fn finalize_owned() {
    if let Some(Some(world)) = WORLD.get() {
        world.shutdown_owned_inner("explicit shutdown");
    }
}

fn activation_requested() -> (usize, bool) {
    let advertised = advertised_size();
    (
        advertised,
        advertised > 1 || std::env::var_os("SDPX_MPI").is_some(),
    )
}

/// A multi-rank launch must never silently turn into one independent serial
/// solve per rank. If MPI cannot be activated, abort the process when the
/// launcher advertised multiple ranks; this is the only safe action before a
/// communicator exists. Explicit opt-in is a hard request and therefore also
/// fails closed if activation cannot complete.
fn activation_failed(advertised: usize, requested: bool, reason: &str) -> Option<World> {
    if requested {
        eprintln!(
            "mpi: activation failed (advertised ranks={advertised}): {reason}"
        );
    }
    // An explicit SDPX_MPI opt-in is also a hard request. Returning `None`
    // after self-initializing MPI would leave an owned runtime alive and could
    // let one rank continue independently of its peers.
    if advertised > 1 || requested {
        std::process::abort();
    }
    None
}

fn activation_failed_with_abort(
    fns: &Fns,
    comm: MpiComm,
    advertised: usize,
    requested: bool,
    reason: &str,
) -> Option<World> {
    eprintln!(
        "mpi: activation failed (advertised ranks={advertised}): {reason}; aborting MPI world"
    );
    // MPI_Abort is collective at the job/runtime level and prevents peers
    // from entering a later collective after this rank rejects activation.
    let rc = unsafe { fns.abort(comm, 1) };
    if rc != MPI_SUCCESS {
        eprintln!("mpi: MPI_Abort returned error code {rc}");
    }
    if requested || advertised > 1 {
        std::process::abort();
    }
    None
}

extern "C" fn finalize_owned_world() {
    let Some(Some(world)) = WORLD.get() else {
        return;
    };
    world.shutdown_owned_inner("atexit");
}

impl World {
    pub(crate) fn agree_signature(&self, signature: [u8; 32]) -> bool {
        let mut all = vec![0u8; self.size() * 32];
        self.allgather_bytes(&signature, &mut all);
        all.chunks_exact(32).all(|part| part == signature)
    }

    pub(crate) fn all_true(&self, value: bool) -> bool {
        self.allreduce_max_f64(if value { 0.0 } else { 1.0 }) == 0.0
    }

    pub(crate) fn any_true(&self, value: bool) -> bool {
        !self.all_true(!value)
    }

    /// The shared world, initialized once. `None` unless the environment
    /// advertises more than one rank and MPI initializes successfully.
    pub(crate) fn get() -> Option<Self> {
        *WORLD.get_or_init(Self::init)
    }

    fn init() -> Option<Self> {
        let debug = std::env::var_os("SDPX_MPI_DEBUG").is_some();
        let (advertised, requested) = activation_requested();
        if !requested {
            if debug {
                eprintln!("mpi: no advertised size");
            }
            return None;
        }
        let (fns, lib_path, lib_ver) = match load() {
            Some(loaded) => loaded,
            None => {
                if debug {
                    eprintln!("mpi: dlopen/symbol resolution failed");
                }
                return activation_failed(
                    advertised,
                    requested,
                    "MPI library or required MPI symbols unavailable",
                );
            }
        };
        let mut flag = 0;
        if unsafe { (fns.initialized)(&mut flag) } != MPI_SUCCESS {
            return activation_failed(advertised, requested, "MPI_Initialized returned an error");
        }
        let mut owns_init = false;
        if flag == 0 {
            let mut provided = 0;
            let rc = unsafe {
                (fns.init_thread)(
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    MPI_THREAD_MULTIPLE,
                    &mut provided,
                )
            };
            if debug {
                eprintln!("mpi: init_thread rc={rc} provided={provided}");
            }
            if rc != MPI_SUCCESS {
                return activation_failed(advertised, requested, "MPI_Init_thread failed");
            }
            owns_init = true;
        }
        let mut finalized = 0;
        if unsafe { (fns.finalized)(&mut finalized) } != MPI_SUCCESS {
            return activation_failed(advertised, requested, "MPI_Finalized returned an error");
        }
        if finalized != 0 {
            return activation_failed(advertised, requested, "MPI is already finalized");
        }
        let mut provided = 0;
        if unsafe { (fns.query_thread)(&mut provided) } != MPI_SUCCESS {
            return activation_failed(advertised, requested, "MPI_Query_thread returned an error");
        }
        if provided < MPI_THREAD_MULTIPLE {
            return activation_failed(
                advertised,
                requested,
                "MPI thread level is below MPI_THREAD_MULTIPLE",
            );
        }
        let comm_world = fns.comm_world();
        let (mut size, mut rank) = (0, 0);
        unsafe {
            if fns.comm_size(comm_world, &mut size) != MPI_SUCCESS
                || fns.comm_rank(comm_world, &mut rank) != MPI_SUCCESS
            {
                return activation_failed_with_abort(
                    &fns,
                    comm_world,
                    advertised,
                    requested,
                    "MPI_Comm_size/ MPI_Comm_rank returned an error",
                );
            }
        }
        if size < 1 || rank < 0 || rank >= size {
            return activation_failed_with_abort(
                &fns,
                comm_world,
                advertised,
                requested,
                "MPI returned an invalid rank/size",
            );
        }
        if size == 1 {
            if owns_init {
                let rc = unsafe { (fns.finalize)() };
                if rc != MPI_SUCCESS {
                    eprintln!("mpi: MPI_Finalize failed for single-rank owned world (rc={rc})");
                    std::process::abort();
                }
            }
            if advertised > 1 {
                return activation_failed(
                    advertised,
                    requested,
                    "launcher advertised multiple ranks but MPI_COMM_WORLD has size one",
                );
            }
            return None;
        }
        // A node's allocation is shared only by ranks on that node, not by
        // the complete world. Query MPI's shared-memory communicator once.
        let (rc, mut local) = unsafe { fns.comm_split_shared(comm_world, rank) };
        if rc != MPI_SUCCESS || fns.is_comm_null(local) {
            return activation_failed_with_abort(
                &fns,
                comm_world,
                advertised,
                requested,
                "MPI_Comm_split_type returned an error",
            );
        }
        let mut local_size = 0;
        let rc = unsafe { fns.comm_size(local, &mut local_size) };
        if rc != MPI_SUCCESS || !(1..=size).contains(&local_size) {
            return activation_failed_with_abort(
                &fns,
                comm_world,
                advertised,
                requested,
                "MPI returned an invalid node-local size",
            );
        }
        if unsafe { fns.comm_free(&mut local) } != MPI_SUCCESS {
            return activation_failed_with_abort(
                &fns,
                comm_world,
                advertised,
                requested,
                "MPI_Comm_free returned an error",
            );
        }
        if debug && rank == 0 {
            let ver_line = lib_ver
                .as_deref()
                .and_then(|s| s.lines().next())
                .unwrap_or("unknown");
            eprintln!(
                "mpi: loaded={lib_path} abi={} thread_level={provided} size={size} local_size={local_size} version=\"{ver_line}\"",
                fns.abi_name()
            );
        }
        let (rc, comm) = unsafe { fns.comm_dup(comm_world) };
        if rc != MPI_SUCCESS || fns.is_comm_null(comm) {
            return activation_failed_with_abort(
                &fns,
                comm_world,
                advertised,
                requested,
                "MPI_Comm_dup returned an error",
            );
        }
        let mut world = Self {
            native_limbs: false,
            fns: Box::leak(Box::new(fns)),
            comm,
            rank,
            size,
            plan_memory: None,
            plan_workers: 1,
            owns_init,
            init_thread: owns_init.then(|| std::thread::current().id()),
            collective_thread: std::thread::current().id(),
        };
        if owns_init {
            // Register only for MPI initialized by SDPX. A host that owns
            // MPI remains responsible for finalization.
            let rc = unsafe { atexit(finalize_owned_world) };
            if rc != MPI_SUCCESS {
                let abort_rc = unsafe { world.fns.abort(world.fns.comm_world(), 1) };
                if abort_rc != MPI_SUCCESS {
                    eprintln!("mpi: MPI_Abort returned error code {abort_rc}");
                }
                std::process::abort();
            }
        }
        world.agree_resources(
            crate::solver::core::rank_memory_bytes(local_size as u64),
            crate::solver::core::worker_budget(0),
        );
        Some(world)
    }

    pub(crate) fn size(&self) -> usize {
        self.size as usize
    }

    pub(crate) fn rank(&self) -> usize {
        self.rank as usize
    }

    // A replicated KKT needs the same structural plan on every rank. A
    // shared node's limit is already divided by its local rank count.
    // Send both halves separately so even a byte limit above 2^53 is exact.
    fn agree_resources(&mut self, bytes: Option<u64>, workers: usize) {
        let bytes = bytes.unwrap_or(u64::MAX);
        let local = [
            (bytes >> 32) as f64,
            (bytes as u32) as f64,
            workers as f64,
            f64::from(cfg!(target_endian = "little") as u8),
        ];
        let ranges: Vec<_> = (0..self.size()).map(|r| (4 * r, 4)).collect();
        let mut all = vec![0.; 4 * self.size()];
        self.gather_slice(&local, &ranges, &mut all);
        let mut minimum = u64::MAX;
        self.plan_workers = 1;
        self.native_limbs = true;
        for v in all.chunks_exact(4) {
            minimum = minimum.min(((v[0] as u64) << 32) | v[1] as u64);
            self.plan_workers = self.plan_workers.max(v[2] as usize);
            self.native_limbs &= v[3] == 1.;
        }
        self.plan_memory = (minimum != u64::MAX).then_some(minimum);
    }

    fn shutdown_owned_inner(&self, source: &str) {
        if !self.owns_init {
            return;
        }
        if OWNED_SHUTDOWN.load(Ordering::Acquire) {
            return;
        }
        if self.init_thread != Some(std::thread::current().id()) {
            self.abort(
                "call sdpx_solver::mpi_finalize() on the MPI initialization thread before it exits",
            );
        }
        let mut finalized = 0;
        let finalized_rc = unsafe { (self.fns.finalized)(&mut finalized) };
        if finalized_rc != MPI_SUCCESS {
            eprintln!(
                "mpi: MPI_Finalized failed during owned shutdown ({source}, rc={finalized_rc})"
            );
            std::process::abort();
        }
        if finalized != 0 {
            OWNED_SHUTDOWN.store(true, Ordering::Release);
            return;
        }
        let mut owned = self.comm;
        let rc = unsafe { self.fns.comm_free(&mut owned) };
        if rc != MPI_SUCCESS {
            self.abort("MPI_Comm_free failed during owned shutdown");
        }
        let rc = unsafe { (self.fns.finalize)() };
        if rc != MPI_SUCCESS {
            eprintln!("mpi: MPI_Finalize failed during owned shutdown ({source}, rc={rc})");
            std::process::abort();
        }
        OWNED_SHUTDOWN.store(true, Ordering::Release);
    }

    /// Abort the MPI world on a fatal collective error.
    pub(crate) fn abort(&self, reason: &str) -> ! {
        eprintln!(
            "mpi: rank {}/{} fatal collective error: {reason}",
            self.rank, self.size
        );
        // A finalized MPI runtime must not receive MPI_Abort, so query
        // MPI_Finalized before calling it.
        let mut finalized = 0;
        let finalized_rc = unsafe { (self.fns.finalized)(&mut finalized) };
        if finalized_rc != MPI_SUCCESS || finalized == 0 {
            if finalized_rc != MPI_SUCCESS {
                eprintln!(
                    "mpi: cannot query MPI_Finalized while aborting (rc={finalized_rc}); attempting MPI_Abort"
                );
            }
            let rc = unsafe { self.fns.abort(self.fns.comm_world(), 1) };
            if rc != MPI_SUCCESS {
                eprintln!("mpi: MPI_Abort returned error code {rc}");
            }
        } else {
            eprintln!("mpi: MPI_Finalized is already set; skipping MPI_Abort");
        }
        // MPI_Abort is required to terminate the whole job. If an MPI
        // implementation returns from it, do not let this rank continue into
        // a mismatched collective.
        std::process::abort();
    }

    /// Broadcast a single boolean from `root` to all ranks in this communicator.
    pub(crate) fn bcast_bool(&self, root: usize, value: bool) -> bool {
        assert!(root < self.size());
        if self.size == 1 {
            return value;
        }
        debug_assert_eq!(std::thread::current().id(), self.collective_thread);
        let _guard = CollectiveGuard::enter(self);
        let mut byte = u8::from(value);
        let rc = unsafe {
            self.fns.bcast(
                (&mut byte as *mut u8).cast::<c_void>(),
                1,
                MpiDatatype::Byte,
                root as c_int,
                self.comm,
            )
        };
        if rc != MPI_SUCCESS {
            self.abort("MPI_Bcast(bool) failed");
        }
        byte != 0
    }

    /// Split this communicator into a disjoint owned sub-communicator via
    /// `MPI_Comm_split`. Every rank in `self` must call this collectively.
    pub(crate) fn split_comm(&self, color: usize, key: usize) -> SubComm {
        debug_assert_eq!(std::thread::current().id(), self.collective_thread);
        let _guard = CollectiveGuard::enter(self);
        let color_i =
            c_int::try_from(color).unwrap_or_else(|_| self.abort("MPI_Comm_split color overflow"));
        let key_i =
            c_int::try_from(key).unwrap_or_else(|_| self.abort("MPI_Comm_split key overflow"));
        let (rc, sub) = unsafe { self.fns.comm_split(self.comm, color_i, key_i) };
        if rc != MPI_SUCCESS || self.fns.is_comm_null(sub) {
            self.abort("MPI_Comm_split failed");
        }
        let (mut sub_size, mut sub_rank) = (0, 0);
        unsafe {
            if self.fns.comm_size(sub, &mut sub_size) != MPI_SUCCESS
                || self.fns.comm_rank(sub, &mut sub_rank) != MPI_SUCCESS
            {
                self.abort("MPI_Comm_size/rank failed on split communicator");
            }
        }
        if sub_size < 1 || sub_rank < 0 || sub_rank >= sub_size {
            self.abort("MPI_Comm_split returned invalid rank/size");
        }
        SubComm(World {
            fns: self.fns,
            comm: sub,
            rank: sub_rank,
            size: sub_size,
            plan_memory: self.plan_memory,
            plan_workers: self.plan_workers,
            native_limbs: self.native_limbs,
            owns_init: false,
            init_thread: None,
            collective_thread: self.collective_thread,
        })
    }

    /// Gather a fixed-length byte slice from every rank onto every rank (`recv.len() == send.len() * size`).
    pub(crate) fn allgather_bytes(&self, send: &[u8], recv: &mut [u8]) {
        debug_assert_eq!(std::thread::current().id(), self.collective_thread);
        let size = self.size();
        let n = send.len();
        let expected = n
            .checked_mul(size)
            .unwrap_or_else(|| self.abort("allgather_bytes recv length overflow"));
        assert_eq!(recv.len(), expected);
        let n_i32 = c_int::try_from(n)
            .unwrap_or_else(|_| self.abort("allgather_bytes count > INT_MAX"));
        let mut counts = Vec::with_capacity(size);
        let mut displs = Vec::with_capacity(size);
        for r in 0..size {
            let off = r
                .checked_mul(n)
                .unwrap_or_else(|| self.abort("allgather_bytes displ overflow"));
            counts.push(n_i32);
            displs.push(
                c_int::try_from(off)
                    .unwrap_or_else(|_| self.abort("allgather_bytes displ > INT_MAX")),
            );
        }
        let empty_s = 0u8;
        let mut empty_r = 0u8;
        let sptr = if send.is_empty() {
            (&empty_s as *const u8).cast::<c_void>()
        } else {
            send.as_ptr().cast::<c_void>()
        };
        let rptr = if recv.is_empty() {
            (&mut empty_r as *mut u8).cast::<c_void>()
        } else {
            recv.as_mut_ptr().cast::<c_void>()
        };
        let _guard = CollectiveGuard::enter(self);
        let rc = unsafe {
            self.fns.allgatherv(
                sptr,
                n_i32,
                MpiDatatype::Byte,
                rptr,
                counts.as_ptr(),
                displs.as_ptr(),
                MpiDatatype::Byte,
                self.comm,
            )
        };
        if rc != MPI_SUCCESS {
            self.abort("MPI_Allgatherv (bytes) failed");
        }
    }

    /// Shared guarded, timed `MPI_Alltoallv` invocation.
    #[allow(clippy::too_many_arguments)]
    unsafe fn alltoallv_raw(
        &self,
        send_ptr: *const c_void,
        sendcounts: &[c_int],
        sdispls: &[c_int],
        recv_ptr: *mut c_void,
        recvcounts: &[c_int],
        rdispls: &[c_int],
        datatype: MpiDatatype,
        err_msg: &str,
    ) {
        let _guard = CollectiveGuard::enter(self);
        let timer = crate::receipt::start();
        let rc = self.fns.alltoallv(
            send_ptr,
            sendcounts.as_ptr(),
            sdispls.as_ptr(),
            datatype,
            recv_ptr,
            recvcounts.as_ptr(),
            rdispls.as_ptr(),
            datatype,
            self.comm,
        );
        crate::receipt::finish("mpi.alltoallv", timer);
        if rc != MPI_SUCCESS {
            self.abort(err_msg);
        }
    }

    /// Personalized all-to-all exchange of `T` elements (direct native limbs or
    /// portable wire encoding), used by 1-stage 2D block-cyclic border assembly.
    pub(crate) fn alltoall_tiles<T: Scalar>(
        &self,
        send_buf: &[T],
        send_counts: &[usize],
        recv_counts: &[usize],
        recv_buf: &mut [T],
    ) {
        debug_assert_eq!(std::thread::current().id(), self.collective_thread);
        let size = self.size();
        assert_eq!(send_counts.len(), size);
        assert_eq!(recv_counts.len(), size);
        let total_send: usize = send_counts.iter().sum();
        let total_recv: usize = recv_counts.iter().sum();
        assert_eq!(send_buf.len(), total_send);
        assert_eq!(recv_buf.len(), total_recv);
        let build_counts = |scale: usize, label: &str| {
            let mut sc = Vec::with_capacity(size);
            let mut sd = Vec::with_capacity(size);
            let mut rc_v = Vec::with_capacity(size);
            let mut rd = Vec::with_capacity(size);
            let (mut s_off, mut r_off) = (0usize, 0usize);
            for r in 0..size {
                let s_units = send_counts[r]
                    .checked_mul(scale)
                    .unwrap_or_else(|| self.abort(&format!("{label} send count overflow")));
                let r_units = recv_counts[r]
                    .checked_mul(scale)
                    .unwrap_or_else(|| self.abort(&format!("{label} recv count overflow")));
                sc.push(
                    c_int::try_from(s_units)
                        .unwrap_or_else(|_| self.abort(&format!("{label} send count > INT_MAX"))),
                );
                sd.push(
                    c_int::try_from(s_off)
                        .unwrap_or_else(|_| self.abort(&format!("{label} send displ > INT_MAX"))),
                );
                rc_v.push(
                    c_int::try_from(r_units)
                        .unwrap_or_else(|_| self.abort(&format!("{label} recv count > INT_MAX"))),
                );
                rd.push(
                    c_int::try_from(r_off)
                        .unwrap_or_else(|_| self.abort(&format!("{label} recv displ > INT_MAX"))),
                );
                s_off = s_off
                    .checked_add(s_units)
                    .unwrap_or_else(|| self.abort(&format!("{label} send offset overflow")));
                r_off = r_off
                    .checked_add(r_units)
                    .unwrap_or_else(|| self.abort(&format!("{label} recv offset overflow")));
            }
            (sc, sd, rc_v, rd)
        };
        if let Some((datatype, units)) = self.direct_type::<T>() {
            let (sc, sd, rc_v, rd) = build_counts(units, "alltoall_tiles");
            let empty_send = 0u64;
            let mut empty_recv = 0u64;
            let send_ptr = if send_buf.is_empty() {
                (&empty_send as *const u64).cast::<c_void>()
            } else {
                send_buf.as_ptr().cast::<c_void>()
            };
            let recv_ptr = if recv_buf.is_empty() {
                (&mut empty_recv as *mut u64).cast::<c_void>()
            } else {
                recv_buf.as_mut_ptr().cast::<c_void>()
            };
            unsafe {
                self.alltoallv_raw(
                    send_ptr,
                    &sc,
                    &sd,
                    recv_ptr,
                    &rc_v,
                    &rd,
                    datatype,
                    "MPI_Alltoallv (tiles) failed",
                );
            }
            return;
        }
        let width = T::wire_size().expect("MPI scalar type must have a wire encoding");
        let total_send_bytes = total_send
            .checked_mul(width)
            .unwrap_or_else(|| self.abort("alltoall_tiles wire send bytes overflow"));
        let total_recv_bytes = total_recv
            .checked_mul(width)
            .unwrap_or_else(|| self.abort("alltoall_tiles wire recv bytes overflow"));
        let mut send_bytes = vec![0u8; total_send_bytes];
        for (dst, v) in send_bytes.chunks_exact_mut(width).zip(send_buf) {
            if !v.write_wire(dst) {
                self.abort("wire encoding failed");
            }
        }
        let mut recv_bytes = vec![0u8; total_recv_bytes];
        let (sc, sd, rc_v, rd) = build_counts(width, "alltoall_tiles wire");
        let empty_send = 0u8;
        let mut empty_recv = 0u8;
        let send_ptr = if send_bytes.is_empty() {
            (&empty_send as *const u8).cast::<c_void>()
        } else {
            send_bytes.as_ptr().cast::<c_void>()
        };
        let recv_ptr = if recv_bytes.is_empty() {
            (&mut empty_recv as *mut u8).cast::<c_void>()
        } else {
            recv_bytes.as_mut_ptr().cast::<c_void>()
        };
        unsafe {
            self.alltoallv_raw(
                send_ptr,
                &sc,
                &sd,
                recv_ptr,
                &rc_v,
                &rd,
                MpiDatatype::Byte,
                "MPI_Alltoallv (tiles wire) failed",
            );
        }
        for (dst, chunk) in recv_buf.iter_mut().zip(recv_bytes.chunks_exact(width)) {
            *dst = T::read_wire(chunk).unwrap_or_else(|| self.abort("wire decoding failed"));
        }
    }

    /// Peak temporary heap scratch (in bytes) allocated by `broadcast(root, slice)`
    /// for a slice of `chunk_elems` elements of type `T`: zero for native MPI
    /// transfers, or `2 * chunk_elems * wire_size` for the portable wire path
    /// (`local_bytes` + `output_bytes`).
    pub(crate) fn broadcast_scratch_bytes<T: Scalar>(&self, chunk_elems: usize) -> usize {
        if self.direct_type::<T>().is_some() {
            0
        } else {
            let width = T::wire_size().unwrap_or(std::mem::size_of::<T>());
            chunk_elems.saturating_mul(width).saturating_mul(2)
        }
    }

    /// Maximum chunk length (at most `max_elems`) whose `broadcast` temporary
    /// scratch fits within `budget_bytes`. Always returns at least 1.
    pub(crate) fn broadcast_chunk_elems<T: Scalar>(
        &self,
        budget_bytes: usize,
        max_elems: usize,
    ) -> usize {
        if self.direct_type::<T>().is_some() {
            max_elems.max(1)
        } else {
            let width2 = T::wire_size()
                .unwrap_or(std::mem::size_of::<T>())
                .saturating_mul(2)
                .max(1);
            (budget_bytes / width2).clamp(1, max_elems.max(1))
        }
    }

    /// Distribute a running sum without rounding a separate partial on each
    /// rank. Use the portable gather for non-native arithmetic layouts.
    pub(crate) fn broadcast<T: Scalar>(&self, root: usize, values: &mut [T]) {
        assert!(root < self.size());
        let Some((datatype, units)) = self.direct_type::<T>() else {
            let mut ranges = vec![(0, 0); self.size()];
            ranges[root].1 = values.len();
            return self.gather_subslice(values, 0..ranges[self.rank()].1, &ranges);
        };
        debug_assert_eq!(std::thread::current().id(), self.collective_thread);
        let _guard = CollectiveGuard::enter(self);
        let timer = crate::receipt::start();
        for part in values.chunks_mut(c_int::MAX as usize / units) {
            // SAFETY: same native types and integer bounds as gather_direct.
            // MPI completes before this slice can be accessed again.
            let rc = unsafe {
                self.fns.bcast(
                    part.as_mut_ptr().cast(),
                    (part.len() * units) as c_int,
                    datatype,
                    root as c_int,
                    self.comm,
                )
            };
            if rc != MPI_SUCCESS {
                self.abort("MPI_Bcast failed");
            }
        }
        if crate::receipt::profile_requested() {
            eprintln!("MPI_BYTES bcast {}", std::mem::size_of_val(values));
        }
        crate::receipt::finish("mpi.bcast", timer);
    }

    /// Pack into the local rank's slots of a reusable, fully initialized
    /// staging buffer. A smaller exchange leaves the unused tail untouched.
    pub(crate) fn gather_blocks<T: Scalar>(
        &self,
        blocks: &[(usize, usize)],
        offsets: &[usize],
        storage: &mut Vec<T>,
        pack: impl FnOnce(&mut [T]),
    ) {
        let ranges: Vec<_> = blocks
            .iter()
            .map(|&(first, n)| (offsets[first], offsets[first + n] - offsets[first]))
            .collect();
        let (lo, len) = ranges[self.rank()];
        let total = *offsets.last().unwrap();
        if storage.len() < total {
            storage.reserve_exact(total - storage.len());
            storage.resize(total, T::zero());
        }
        let out = &mut storage[..total];
        pack(out);
        self.gather_subslice(out, lo..lo + len, &ranges);
    }

    /// Block-ordered allgather for compact `i64` payloads (e.g. extreme-range
    /// exponent shifts), transmitted as raw little-endian bytes (`8 B/entry`)
    /// rather than widening each integer to a full MPFR scalar.
    pub(crate) fn gather_i64_blocks(
        &self,
        blocks: &[(usize, usize)],
        offsets: &[usize],
        storage: &mut Vec<i64>,
        pack: impl FnOnce(&mut [i64]),
    ) {
        debug_assert_eq!(std::thread::current().id(), self.collective_thread);
        let _guard = CollectiveGuard::enter(self);
        let ranges: Vec<_> = blocks
            .iter()
            .map(|&(first, n)| (offsets[first], offsets[first + n] - offsets[first]))
            .collect();
        let total = *offsets.last().unwrap();
        if storage.len() < total {
            storage.reserve_exact(total - storage.len());
            storage.resize(total, 0i64);
        }
        let out = &mut storage[..total];
        pack(out);
        if total == 0 {
            return;
        }
        let rank = self.rank();
        let mut lens = vec![0 as c_int; self.size()];
        let mut displs = vec![0 as c_int; self.size()];
        let units = std::mem::size_of::<i64>();
        let capacity = c_int::MAX as usize / units;
        // Convert local slice to little-endian on big-endian targets (no-op on LE).
        let (lo, len) = ranges[rank];
        if cfg!(target_endian = "big") {
            for v in &mut out[lo..lo + len] {
                *v = v.to_le();
            }
        }
        for (k, dst) in out.chunks_mut(capacity).enumerate() {
            let start = k * capacity;
            for (r, &(off, length)) in ranges.iter().enumerate() {
                let a = off.saturating_sub(start).min(dst.len());
                let b = (off + length).saturating_sub(start).min(dst.len());
                lens[r] = ((b - a) * units) as c_int;
                displs[r] = (a * units) as c_int;
            }
            let timer = crate::receipt::start();
            // SAFETY: `out` is a contiguous initialized `[i64]`, `MPI_IN_PLACE`
            // reads this rank's already-packed segment and delivers every other
            // rank's disjoint segment into `dst`.
            let rc = unsafe {
                self.fns.allgatherv(
                    self.fns.in_place(),
                    lens[rank],
                    MpiDatatype::Byte,
                    dst.as_mut_ptr().cast(),
                    lens.as_ptr(),
                    displs.as_ptr(),
                    MpiDatatype::Byte,
                    self.comm,
                )
            };
            crate::receipt::finish("mpi.gather", timer);
            if rc != MPI_SUCCESS {
                self.abort("MPI_Allgatherv (i64) failed");
            }
        }
        if cfg!(target_endian = "big") {
            for v in out.iter_mut() {
                *v = i64::from_le(*v);
            }
        }
    }

    /// Gather `segment` in rank order, leaving gaps in `out` untouched.
    pub(crate) fn gather_slice<T: Scalar>(
        &self,
        segment: &[T],
        ranges: &[(usize, usize)],
        out: &mut [T],
    ) {
        if let Some(ty) = self.direct_type::<T>() {
            self.gather_direct(Some(segment), ranges, out, ty);
            return;
        }
        let rank = self.rank as usize;
        if !out.is_empty() && !segment.is_empty() {
            let (off, len) = ranges[rank];
            out[off..off + len].copy_from_slice(segment);
        }
        self.gather_with(
            segment.len(),
            true,
            |_out, buf, width| {
                for (i, value) in segment.iter().copied().enumerate() {
                    if !value.write_wire(&mut buf[i * width..(i + 1) * width]) {
                        self.abort("wire encoding failed");
                    }
                }
            },
            ranges,
            out,
        );
    }

    /// In-place [`Self::gather_slice`] where this rank's segment already lives
    /// at `buf[local]`, avoiding a temporary `Vec<T>` clone before packing and
    /// skipping self-rank decoding on receive.
    pub(crate) fn gather_subslice<T: Scalar>(
        &self,
        buf: &mut [T],
        local: std::ops::Range<usize>,
        ranges: &[(usize, usize)],
    ) {
        let (dst, n) = ranges[self.rank()];
        assert_eq!(local.len(), n);
        if n != 0 && dst != local.start {
            buf.copy_within(local, dst);
        }
        if let Some(ty) = self.direct_type::<T>() {
            self.gather_direct(None, ranges, buf, ty);
            return;
        }
        self.gather_with(
            n,
            true,
            |out, bytes, width| {
                for (i, value) in out[dst..dst + n].iter().copied().enumerate() {
                    if !value.write_wire(&mut bytes[i * width..(i + 1) * width]) {
                        self.abort("wire encoding failed");
                    }
                }
            },
            ranges,
            buf,
        );
    }

    /// True when MPI can receive directly into the result without a wire
    /// buffer. Only homogeneous jobs on the same ABI send native MP limbs.
    fn direct_type<T: Scalar>(&self) -> Option<(MpiDatatype, usize)> {
        if std::any::TypeId::of::<T>() == std::any::TypeId::of::<f64>() {
            Some((MpiDatatype::Double, 1))
        } else if self.native_limbs && native_mp::<T>() {
            Some((MpiDatatype::Byte, std::mem::size_of::<T>()))
        } else {
            None
        }
    }

    fn gather_direct<T: Scalar>(
        &self,
        segment: Option<&[T]>,
        ranges: &[(usize, usize)],
        out: &mut [T],
        (datatype, units): (MpiDatatype, usize),
    ) {
        debug_assert_eq!(std::thread::current().id(), self.collective_thread);
        let _guard = CollectiveGuard::enter(self);
        assert_eq!(ranges.len(), self.size());
        let rank = self.rank();
        let (mine, count) = ranges[rank];
        if let Some(segment) = segment {
            assert_eq!(segment.len(), count);
        }
        for &(offset, length) in ranges {
            assert!(offset <= out.len() && length <= out.len() - offset);
        }
        let mut lens = vec![0; self.size()];
        let mut displs = vec![0; self.size()];
        // Keep every collective within the MPI-3 count/displacement limit.
        let capacity = c_int::MAX as usize / units;
        for (k, dst) in out.chunks_mut(capacity).enumerate() {
            let start = k * capacity;
            for (r, &(off, len)) in ranges.iter().enumerate() {
                let lo = off.saturating_sub(start).min(dst.len());
                let hi = (off + len).saturating_sub(start).min(dst.len());
                lens[r] = ((hi - lo) * units) as c_int;
                displs[r] = (lo * units) as c_int;
            }
            let empty = 0.0f64;
            let send = match segment {
                None => self.fns.in_place(),
                Some(_) if lens[rank] == 0 => (&empty as *const f64).cast(),
                Some(src) => src[start.saturating_sub(mine)..].as_ptr().cast(),
            };
            if crate::receipt::profile_requested() {
                let bytes = lens.iter().map(|&v| v as usize).sum::<usize>()
                    * (std::mem::size_of::<T>() / units);
                eprintln!("MPI_BYTES gather {bytes}");
            }
            let timer = crate::receipt::start();
            // SAFETY: Only f64 and repr(C) MpFloat<N> (N initialized u64
            // limbs, then two i32, no padding) enter here. The send slice is
            // disjoint or the local result is already in its exact receive
            // slot. Each disjoint intersection is inside dst. Allgatherv
            // blocks until the original typed values have been delivered.
            let rc = unsafe {
                self.fns.allgatherv(
                    send,
                    lens[rank],
                    datatype,
                    dst.as_mut_ptr().cast(),
                    lens.as_ptr(),
                    displs.as_ptr(),
                    datatype,
                    self.comm,
                )
            };
            crate::receipt::finish("mpi.gather", timer);
            if rc != MPI_SUCCESS {
                self.abort("MPI_Allgatherv failed");
            }
        }
    }

    fn gather_with<T: Scalar>(
        &self,
        local_elems: usize,
        skip_self_decode: bool,
        pack_local: impl FnOnce(&[T], &mut [u8], usize),
        ranges: &[(usize, usize)],
        out: &mut [T],
    ) {
        #[derive(Default)]
        struct GatherScratch {
            local_bytes: Vec<u8>,
            output_bytes: Vec<u8>,
            lens: Vec<c_int>,
            displs: Vec<c_int>,
        }
        thread_local! {
            static GATHER_SCRATCH: std::cell::RefCell<GatherScratch> =
                std::cell::RefCell::new(GatherScratch::default());
        }

        debug_assert_eq!(
            std::thread::current().id(),
            self.collective_thread,
            "MPI collective called from a non-control thread"
        );
        let _guard = CollectiveGuard::enter(self);
        let size = self.size as usize;
        let rank = self.rank as usize;
        debug_assert_eq!(ranges.len(), size);
        debug_assert_eq!(local_elems, ranges[rank].1);
        if out.is_empty() {
            return;
        }
        let width = T::wire_size().expect("MPI scalar type must have a wire encoding");
        let local_len = local_elems * width;
        let max_len = ranges.iter().map(|&(_, l)| l).max().unwrap_or(0);
        let total_packed_bytes: usize = ranges
            .iter()
            .try_fold(0usize, |acc, &(_, l)| {
                acc.checked_add(l.checked_mul(width)?)
            })
            .unwrap_or(usize::MAX);
        // Keep every MPI_Allgatherv byte count and displacement well below
        // INT_MAX (1 GiB slab cap) so large portable wire payloads never overflow.
        const MAX_SLAB_BYTES: usize = 1 << 30;

        GATHER_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            scratch.local_bytes.resize(local_len, 0);
            pack_local(out, &mut scratch.local_bytes, width);
            let step = if total_packed_bytes <= MAX_SLAB_BYTES {
                max_len.max(1)
            } else {
                (MAX_SLAB_BYTES / (size.max(1) * width.max(1))).max(1)
            };
            let mut elem_off = 0usize;
            while elem_off < max_len || (max_len == 0 && elem_off == 0) {
                scratch.lens.clear();
                scratch.displs.clear();
                scratch.lens.reserve(size);
                scratch.displs.reserve(size);
                let mut packed_bytes = 0usize;
                for &(offset, length) in ranges {
                    debug_assert!(offset + length <= out.len());
                    let take = length.saturating_sub(elem_off).min(step);
                    let blen = take * width;
                    scratch.lens.push(
                        c_int::try_from(blen)
                            .unwrap_or_else(|_| self.abort("MPI gather length exceeds INT_MAX")),
                    );
                    scratch.displs.push(
                        c_int::try_from(packed_bytes)
                            .unwrap_or_else(|_| self.abort("MPI gather offset exceeds INT_MAX")),
                    );
                    packed_bytes += blen;
                }
                let my_take = local_elems.saturating_sub(elem_off).min(step);
                let my_send_bytes = my_take * width;
                let send_count = c_int::try_from(my_send_bytes)
                    .unwrap_or_else(|_| self.abort("local MPI byte count exceeds INT_MAX"));
                scratch.output_bytes.resize(packed_bytes, 0);
                // OpenMPI treats address 1 (dangling empty Vec ptr) as MPI_IN_PLACE.
                let empty_send = 0u8;
                let send_buffer = if my_send_bytes == 0 {
                    &empty_send as *const u8
                } else {
                    scratch.local_bytes[elem_off * width..].as_ptr()
                };
                let mut empty_recv = 0u8;
                let recv_buffer = if scratch.output_bytes.is_empty() {
                    &mut empty_recv as *mut u8
                } else {
                    scratch.output_bytes.as_mut_ptr()
                };
                let timer = crate::receipt::start();
                let rc = unsafe {
                    self.fns.allgatherv(
                        send_buffer.cast(),
                        send_count,
                        MpiDatatype::Byte,
                        recv_buffer.cast(),
                        scratch.lens.as_ptr(),
                        scratch.displs.as_ptr(),
                        MpiDatatype::Byte,
                        self.comm,
                    )
                };
                crate::receipt::finish("mpi.gather", timer);
                if rc != MPI_SUCCESS {
                    self.abort("MPI_Allgatherv failed");
                }
                let mut packed_off = 0usize;
                for (r, &(offset, length)) in ranges.iter().enumerate() {
                    let take = length.saturating_sub(elem_off).min(step);
                    let blen = take * width;
                    if !(skip_self_decode && r == rank) && take > 0 {
                        let bytes = &scratch.output_bytes[packed_off..packed_off + blen];
                        for (dst, chunk) in out[offset + elem_off..offset + elem_off + take]
                            .iter_mut()
                            .zip(bytes.chunks_exact(width))
                        {
                            *dst = T::read_wire(chunk)
                                .unwrap_or_else(|| self.abort("wire decoding failed"));
                        }
                    }
                    packed_off += blen;
                }
                if max_len == 0 {
                    break;
                }
                elem_off += step;
            }
            // Release transient oversized buffers (> 64 MiB) so peak RSS does
            // not stay pinned across subsequent iterations.
            const CAP_LIMIT: usize = 64 << 20;
            if scratch.local_bytes.capacity() > CAP_LIMIT {
                scratch.local_bytes = Vec::new();
            }
            if scratch.output_bytes.capacity() > CAP_LIMIT {
                scratch.output_bytes = Vec::new();
            }
        });
    }

    /// Deterministic rank-order sum `out[i] = Σ_{r=0..size} local_r[i]` using
    /// reduce-scatter (`MPI_Alltoallv`) + rank-order sum + `MPI_Allgatherv`.
    /// Cuts communication volume from `O(P·N)` to `O(2·N)` and peak memory
    /// from `P·N` to `N`, while producing bitwise-identical sums to gathering
    /// every rank and adding in rank order `0..size`.
    pub(crate) fn allreduce_sum_ordered<T: crate::algebra::FloatT>(
        &self,
        local: &[T],
        out: &mut [T],
        pool: Option<&rayon::ThreadPool>,
    ) {
        use rayon::prelude::*;
        let len = local.len();
        assert_eq!(out.len(), len);
        if len == 0 {
            return;
        }
        let size = self.size as usize;
        if size <= 1 {
            out.copy_from_slice(local);
            return;
        }
        let direct = self.direct_type::<T>();
        let width = match direct {
            Some((_, _)) => std::mem::size_of::<T>(),
            None => T::wire_size().expect("MPI scalar type must have a wire encoding"),
        };
        #[derive(Default)]
        struct ReduceScratch {
            sendcounts: Vec<c_int>,
            sdispls: Vec<c_int>,
            recvcounts: Vec<c_int>,
            rdispls: Vec<c_int>,
            send_bytes: Vec<u8>,
            recv_bytes: Vec<u8>,
        }
        thread_local! {
            static REDUCE_SCRATCH: std::cell::RefCell<ReduceScratch> =
                std::cell::RefCell::new(ReduceScratch::default());
        }
        let to_cint = |v: usize, label: &str| -> c_int {
            c_int::try_from(v).unwrap_or_else(|_| self.abort(label))
        };
        // Slab so per-rank alltoallv send (`slab * width`) and recv
        // (`size * my_len * width ≈ slab * width`) byte counts stay well below
        // INT_MAX (at most ~256 MiB per slab). Reuse typed scratch across calls
        // to avoid 256 MiB mmap/munmap + page-fault churn on every iteration.
        let max_slab_elems = ((256usize << 20) / width).max(1);
        crate::algebra::scratch::with_scratch(|(recv_direct, my_sum): &mut (Vec<T>, Vec<T>)| {
        let mut start = 0usize;
        while start < len {
            let slab = (len - start).min(max_slab_elems);
            let local_slab = &local[start..start + slab];
            let out_slab = &mut out[start..start + slab];
            let slices = ranges(slab, size);
            let my_len = slices[self.rank as usize].1;

            my_sum.resize(my_len, T::zero());
            REDUCE_SCRATCH.with(|cell| {
                let mut sc = cell.borrow_mut();
                let elem_scale = match direct {
                    Some((_, units)) => units,
                    None => width,
                };
                sc.sendcounts.clear();
                sc.sdispls.clear();
                sc.recvcounts.clear();
                sc.rdispls.clear();
                for &(off, cnt) in &slices {
                    sc.sendcounts.push(to_cint(
                        cnt * elem_scale,
                        "MPI alltoallv send count exceeds INT_MAX",
                    ));
                    sc.sdispls.push(to_cint(
                        off * elem_scale,
                        "MPI alltoallv send offset exceeds INT_MAX",
                    ));
                }
                let my_units = my_len * elem_scale;
                let my_cnt = to_cint(my_units, "MPI alltoallv recv count exceeds INT_MAX");
                for r in 0..size {
                    sc.recvcounts.push(my_cnt);
                    sc.rdispls.push(to_cint(
                        r * my_units,
                        "MPI alltoallv recv offset exceeds INT_MAX",
                    ));
                }

                let mut empty_t = T::zero();
                let mut empty_u8 = 0u8;
                let (send_ptr, recv_ptr, mpi_ty) = if let Some((dt, _)) = direct {
                    recv_direct.resize(size * my_len, T::zero());
                    let send = if local_slab.is_empty() {
                        (&empty_t as *const T).cast::<c_void>()
                    } else {
                        local_slab.as_ptr().cast::<c_void>()
                    };
                    let recv = if recv_direct.is_empty() {
                        (&mut empty_t as *mut T).cast::<c_void>()
                    } else {
                        recv_direct.as_mut_ptr().cast::<c_void>()
                    };
                    (send, recv, dt)
                } else {
                    sc.send_bytes.resize(slab * width, 0);
                    let send_bytes: &mut [u8] = &mut sc.send_bytes;
                    let encode_failed = std::sync::atomic::AtomicBool::new(false);
                    match pool.filter(|p| p.current_num_threads() > 1 && slab >= 1024) {
                        Some(pool) => pool.install(|| {
                            send_bytes
                                .par_chunks_exact_mut(width)
                                .zip(local_slab.par_iter())
                                .for_each(|(dst, &val)| {
                                    if !val.write_wire(dst) {
                                        encode_failed
                                            .store(true, std::sync::atomic::Ordering::Relaxed);
                                    }
                                });
                        }),
                        None => {
                            for (i, &val) in local_slab.iter().enumerate() {
                                if !val.write_wire(&mut send_bytes[i * width..(i + 1) * width]) {
                                    encode_failed
                                        .store(true, std::sync::atomic::Ordering::Relaxed);
                                }
                            }
                        }
                    }
                    if encode_failed.load(std::sync::atomic::Ordering::Relaxed) {
                        self.abort("wire encoding failed");
                    }
                    sc.recv_bytes.resize(size * my_units, 0);
                    let send = if sc.send_bytes.is_empty() {
                        (&empty_u8 as *const u8).cast::<c_void>()
                    } else {
                        sc.send_bytes.as_ptr().cast::<c_void>()
                    };
                    let recv = if sc.recv_bytes.is_empty() {
                        (&mut empty_u8 as *mut u8).cast::<c_void>()
                    } else {
                        sc.recv_bytes.as_mut_ptr().cast::<c_void>()
                    };
                    (send, recv, MpiDatatype::Byte)
                };
                unsafe {
                    self.alltoallv_raw(
                        send_ptr,
                        &sc.sendcounts,
                        &sc.sdispls,
                        recv_ptr,
                        &sc.recvcounts,
                        &sc.rdispls,
                        mpi_ty,
                        "MPI_Alltoallv failed",
                    );
                }
                if direct.is_some() {
                    // Cache-blocked reduction (TILE=64): streams sequentially through
                    // each rank's slice while preserving exact rank order `0..size`
                    // (bitwise identical to per-element accumulation).
                    const TILE: usize = 64;
                    let recv_slice: &[T] = &recv_direct[..size * my_len];
                    let sum_tile = |(blk, dst_blk): (usize, &mut [T])| {
                        let base = blk * TILE;
                        let count = dst_blk.len();
                        dst_blk.copy_from_slice(&recv_slice[base..base + count]);
                        for r in 1..size {
                            let src = &recv_slice[r * my_len + base..r * my_len + base + count];
                            for (d, &s) in dst_blk.iter_mut().zip(src) {
                                *d += s;
                            }
                        }
                    };
                    let min_par = if T::IS_MPFR { 512 } else { 4096 };
                    match pool.filter(|p| p.current_num_threads() > 1 && my_len >= min_par) {
                        Some(pool) => pool.install(|| {
                            my_sum.par_chunks_mut(TILE).enumerate().for_each(sum_tile);
                        }),
                        None => my_sum.chunks_mut(TILE).enumerate().for_each(sum_tile),
                    }
                } else {
                    const TILE: usize = 64;
                    let recv_bytes: &[u8] = &sc.recv_bytes;
                    let decode_failed = std::sync::atomic::AtomicBool::new(false);
                    let sum_tile = |(blk, dst_blk): (usize, &mut [T])| {
                        let base = blk * TILE;
                        let count = dst_blk.len();
                        for j in 0..count {
                            let off = (base + j) * width;
                            match T::read_wire(&recv_bytes[off..off + width]) {
                                Some(v) => dst_blk[j] = v,
                                None => {
                                    decode_failed
                                        .store(true, std::sync::atomic::Ordering::Relaxed);
                                    return;
                                }
                            }
                        }
                        for r in 1..size {
                            let rbase = (r * my_len + base) * width;
                            for j in 0..count {
                                let off = rbase + j * width;
                                match T::read_wire(&recv_bytes[off..off + width]) {
                                    Some(v) => dst_blk[j] += v,
                                    None => {
                                        decode_failed
                                            .store(true, std::sync::atomic::Ordering::Relaxed);
                                        return;
                                    }
                                }
                            }
                        }
                    };
                    match pool.filter(|p| p.current_num_threads() > 1 && my_len >= 512) {
                        Some(pool) => pool.install(|| {
                            my_sum.par_chunks_mut(TILE).enumerate().for_each(sum_tile);
                        }),
                        None => my_sum.chunks_mut(TILE).enumerate().for_each(sum_tile),
                    }
                    // Abort on the collective thread (never from a Rayon worker).
                    if decode_failed.load(std::sync::atomic::Ordering::Relaxed) {
                        self.abort("wire decoding failed");
                    }
                }
            });
            self.gather_slice(&my_sum[..my_len], &slices, out_slab);
            start += slab;
        }
        // Release oversized typed scratch buffers (> 64 MiB) so peak RSS does
        // not remain elevated during subsequent border factorization.
        const TYPED_CAP_LIMIT: usize = 64 << 20;
        let elem_bytes = std::mem::size_of::<T>().max(1);
        if recv_direct.capacity() * elem_bytes > TYPED_CAP_LIMIT {
            *recv_direct = Vec::new();
        }
        if my_sum.capacity() * elem_bytes > TYPED_CAP_LIMIT {
            *my_sum = Vec::new();
        }
        });
        REDUCE_SCRATCH.with(|cell| {
            let mut sc = cell.borrow_mut();
            const CAP_LIMIT: usize = 64 << 20;
            if sc.send_bytes.capacity() > CAP_LIMIT {
                sc.send_bytes = Vec::new();
            }
            if sc.recv_bytes.capacity() > CAP_LIMIT {
                sc.recv_bytes = Vec::new();
            }
        });
    }

    pub(crate) fn allreduce_max_f64(&self, v: f64) -> f64 {
        debug_assert_eq!(
            std::thread::current().id(),
            self.collective_thread,
            "MPI collective called from a non-control thread"
        );
        let _guard = CollectiveGuard::enter(self);
        let mut out = 0.0f64;
        let timer = crate::receipt::start();
        let rc = unsafe {
            self.fns.allreduce(
                (&v as *const f64).cast::<c_void>(),
                (&mut out as *mut f64).cast::<c_void>(),
                1,
                MpiDatatype::Double,
                MpiOp::Max,
                self.comm,
            )
        };
        crate::receipt::finish("mpi.allreduce", timer);
        if rc != MPI_SUCCESS {
            self.abort("MPI_Allreduce failed");
        }
        out
    }
}

/// Partition `count` items into `size` contiguous `(offset, len)` ranges.
pub(crate) fn ranges(count: usize, size: usize) -> Vec<(usize, usize)> {
    let base = count / size.max(1);
    let rem = count % size.max(1);
    (0..size)
        .map(|rank| {
            let begin = rank * base + rank.min(rem);
            (begin, base + usize::from(rank < rem))
        })
        .collect()
}

/// Partition `costs` into `size` contiguous `(offset, len)` ranges minimizing
/// the maximum rank cost (exact 1D bottleneck partitioning via binary search).
/// Never leaves a rank empty when `costs.len() >= size`. Deterministic for a
/// fixed cost array — every rank computes the identical partition.
pub(crate) fn cost_ranges(costs: &[u64], size: usize) -> Vec<(usize, usize)> {
    cost_ranges_with_prefix(costs, size, 0)
}

/// Consecutive owners may have to read every input up to their last
/// output. The cost of `[a, b)` is `sum(costs[a..b]) + b * prefix`.
/// Extending a range can only increase the cost, so the same greedy
/// feasibility test finds the minimum possible maximum over all owners.
pub(crate) fn cost_ranges_with_prefix(
    costs: &[u64],
    size: usize,
    prefix: u64,
) -> Vec<(usize, usize)> {
    let n = costs.len();
    let size = size.max(1);
    if size == 1 || n <= size {
        return ranges(n, size);
    }
    let prefix = prefix as u128;
    let start = |i: usize| i as u128 * prefix;
    let item = |i: usize| costs[i] as u128 + prefix;
    let total = (0..n).fold(0u128, |s, i| s.saturating_add(item(i)));
    if total == 0 {
        return ranges(n, size);
    }
    let max_item = (0..n)
        .map(|i| start(i).saturating_add(item(i)))
        .max()
        .unwrap_or(0);
    let avg = total.div_ceil(size as u128);
    let mut lo = max_item.max(avg);
    let mut hi = total;
    let feasible = |cap: u128| -> bool {
        let mut parts = 1usize;
        let mut acc = 0u128;
        for i in 0..n {
            let c = item(i);
            if acc.saturating_add(c) > cap {
                parts += 1;
                if parts > size {
                    return false;
                }
                acc = start(i).saturating_add(c);
            } else {
                acc = acc.saturating_add(c);
            }
        }
        true
    };
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if feasible(mid) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    let cap = lo;
    let mut out = Vec::with_capacity(size);
    let mut begin = 0usize;
    for rank in 0..size - 1 {
        let remaining_ranks = size - 1 - rank;
        let max_end = n - remaining_ranks;
        let mut end = begin + 1;
        let mut acc = start(begin).saturating_add(item(begin));
        while end < max_end && acc.saturating_add(item(end)) <= cap {
            acc = acc.saturating_add(item(end));
            end += 1;
        }
        out.push((begin, end - begin));
        begin = end;
    }
    out.push((begin, n - begin));
    out
}

/// An owned MPI sub-communicator produced by `World::split_comm`.
/// Frees its underlying `MPI_Comm` on drop (if MPI is not yet finalized).
/// Collective methods borrow `&self` so the underlying communicator handle
/// cannot outlive the owning `SubComm`.
pub(crate) struct SubComm(World);

impl SubComm {
    #[inline]
    pub(crate) fn size(&self) -> usize {
        self.0.size()
    }

    #[inline]
    pub(crate) fn rank(&self) -> usize {
        self.0.rank()
    }

    #[inline]
    pub(crate) fn broadcast<T: Scalar>(&self, root: usize, values: &mut [T]) {
        self.0.broadcast(root, values);
    }

    #[inline]
    pub(crate) fn gather_slice<T: Scalar>(
        &self,
        local: &[T],
        ranges: &[(usize, usize)],
        out: &mut [T],
    ) {
        self.0.gather_slice(local, ranges, out);
    }

    #[inline]
    pub(crate) fn allreduce_sum_ordered<T: crate::algebra::FloatT>(
        &self,
        local: &[T],
        out: &mut [T],
        pool: Option<&rayon::ThreadPool>,
    ) {
        self.0.allreduce_sum_ordered(local, out, pool);
    }
}

impl Drop for SubComm {
    fn drop(&mut self) {
        if OWNED_SHUTDOWN.load(Ordering::Acquire) {
            return;
        }
        let mut finalized = 0;
        let rc = unsafe { (self.0.fns.finalized)(&mut finalized) };
        if rc == MPI_SUCCESS && finalized == 0 && !self.0.fns.is_comm_null(self.0.comm) {
            let mut comm = self.0.comm;
            let _ = unsafe { self.0.fns.comm_free(&mut comm) };
            self.0.comm = self.0.fns.comm_null();
        }
    }
}

/// 2D process grid `(pr, pc)` with `pr * pc == world.size()`, owning dedicated
/// row and column sub-communicators for `O(1/sqrt(P))` block-cyclic collectives.
pub(crate) struct Grid2D {
    pub(crate) pr: usize,
    pub(crate) pc: usize,
    pub(crate) my_r: usize,
    pub(crate) my_c: usize,
    pub(crate) world: World,
    pub(crate) row_comm: SubComm,
    pub(crate) col_comm: SubComm,
}

impl Grid2D {
    /// Choose the most square `(pr, pc)` with `pr * pc == size` and `pr <= pc`.
    pub(crate) fn dims(size: usize) -> (usize, usize) {
        assert!(size >= 1);
        let mut r = (size as f64).sqrt() as usize;
        while r > 1 && size % r != 0 {
            r -= 1;
        }
        (r.max(1), size / r.max(1))
    }

    pub(crate) fn new(world: World) -> Self {
        let (pr, pc) = Self::dims(world.size());
        let rank = world.rank();
        let my_r = rank / pc;
        let my_c = rank % pc;
        let row_comm = world.split_comm(my_r, my_c);
        let col_comm = world.split_comm(my_c, my_r);
        debug_assert_eq!(row_comm.size(), pc);
        debug_assert_eq!(row_comm.rank(), my_c);
        debug_assert_eq!(col_comm.size(), pr);
        debug_assert_eq!(col_comm.rank(), my_r);
        Self {
            pr,
            pc,
            my_r,
            my_c,
            world,
            row_comm,
            col_comm,
        }
    }

    #[inline]
    pub(crate) fn owner(&self, br: usize, bc: usize) -> usize {
        (br % self.pr) * self.pc + (bc % self.pc)
    }

    #[inline]
    pub(crate) fn row_owner(&self, br: usize) -> usize {
        br % self.pr
    }

    #[inline]
    pub(crate) fn col_owner(&self, bc: usize) -> usize {
        bc % self.pc
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid2d_dims_factors_squarest() {
        assert_eq!(Grid2D::dims(1), (1, 1));
        assert_eq!(Grid2D::dims(2), (1, 2));
        assert_eq!(Grid2D::dims(4), (2, 2));
        assert_eq!(Grid2D::dims(6), (2, 3));
        assert_eq!(Grid2D::dims(8), (2, 4));
        assert_eq!(Grid2D::dims(12), (3, 4));
        assert_eq!(Grid2D::dims(16), (4, 4));
        for p in 1..=64usize {
            let (r, c) = Grid2D::dims(p);
            assert_eq!(r * c, p);
            assert!(r <= c);
        }
    }

    #[test]
    fn partition_covers_once() {
        for count in [0, 1, 5, 27, 28, 100] {
            for size in 1..=8usize {
                let mut seen = 0usize;
                for (begin, len) in ranges(count, size) {
                    assert_eq!(begin, seen, "count={count} size={size}");
                    seen += len;
                }
                assert_eq!(seen, count, "count={count} size={size}");
            }
        }
        assert_eq!(
            ranges(28, 8),
            [
                (0, 4),
                (4, 4),
                (8, 4),
                (12, 4),
                (16, 3),
                (19, 3),
                (22, 3),
                (25, 3)
            ]
        );
    }

    #[test]
    fn cost_partition_covers_once_and_balances() {
        for count in [0, 1, 5, 27, 28, 100] {
            for size in 1..=8usize {
                let costs = vec![1u64; count];
                let mut seen = 0usize;
                for (begin, len) in cost_ranges(&costs, size) {
                    assert_eq!(begin, seen, "count={count} size={size}");
                    seen += len;
                }
                assert_eq!(seen, count);
            }
        }
        // Prefix boundary closest to total/2: [100,1,1]=102 vs [1,1,100]=102.
        let costs = [100u64, 1, 1, 1, 1, 100];
        let r = cost_ranges(&costs, 2);
        assert_eq!(r, [(0, 3), (3, 3)]);
        // Degenerate: all-zero costs split by count.
        assert_eq!(cost_ranges(&[0; 6], 3), [(0, 2), (2, 2), (4, 2)]);
    }

    #[test]
    fn column_owners_minimize_work_including_the_input_prefix() {
        // Enumerate every cut of short panels, including flat, highly
        // unbalanced and overflow-prone costs.
        for costs in [
            (1..=12).collect::<Vec<_>>(),
            vec![0; 8],
            vec![0, 2, 1000, 1, 0, 1, 8, 9],
            vec![u64::MAX, 1, 3, u64::MAX, 8],
        ] {
            let n = costs.len();
            for prefix in [0, 1, 128, u64::MAX] {
                let cost = |a: usize, b: usize| {
                    costs[a..b].iter().map(|&x| x as u128).sum::<u128>()
                        + b as u128 * prefix as u128
                };
                let mut best = vec![u128::MAX; n + 1];
                for mask in 0..1usize << (n - 1) {
                    let (mut a, mut peak) = (0, 0);
                    for b in 1..=n {
                        if b == n || mask & (1 << (b - 1)) != 0 {
                            peak = peak.max(cost(a, b));
                            a = b;
                        }
                    }
                    let i = mask.count_ones() as usize + 1;
                    best[i] = best[i].min(peak);
                }
                for (owners, &expected) in best.iter().enumerate().skip(1) {
                    let parts = cost_ranges_with_prefix(&costs, owners, prefix);
                    assert_eq!(parts.len(), owners);
                    let (mut pos, mut peak) = (0, 0);
                    for (begin, len) in parts {
                        assert_eq!(begin, pos);
                        assert!(len > 0);
                        pos += len;
                        peak = peak.max(cost(begin, pos));
                    }
                    assert_eq!((pos, peak), (n, expected));
                }
            }
        }
        assert_eq!(cost_ranges_with_prefix(&[], 2, 128), [(0, 0), (0, 0)]);
        assert_eq!(cost_ranges_with_prefix(&[1], 2, 8), [(0, 1), (1, 0)]);
    }

    #[test]
    fn single_process_world() {
        // No MPI environment: the world is absent and callers take the serial
        // path.
        assert!(World::get().is_none());
    }
}
