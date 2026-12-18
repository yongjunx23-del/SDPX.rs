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

type MpiComm = *mut c_void;
type MpiDatatype = *mut c_void;
type MpiOp = *mut c_void;
type MpiInfo = *mut c_void;

extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
    fn atexit(callback: extern "C" fn()) -> c_int;
}
const RTLD_NOW: c_int = 2;
// RTLD_LOCAL is 0 on Linux/macOS; the value 4 is RTLD_NOLOAD, which returns
// null for not-yet-loaded libraries without setting dlerror.
const RTLD_LOCAL: c_int = 0;
const MPI_THREAD_MULTIPLE: c_int = 3;
const MPI_SUCCESS: c_int = 0;

/// True only when every rank passes `true` (identity in serial runs).
pub(crate) fn all_succeeded(value: bool) -> bool {
    World::get().map_or(value, |world| world.all_true(value))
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
struct Fns {
    init_thread: unsafe extern "C" fn(*mut c_int, *mut *mut *mut u8, c_int, *mut c_int) -> c_int,
    initialized: unsafe extern "C" fn(*mut c_int) -> c_int,
    query_thread: unsafe extern "C" fn(*mut c_int) -> c_int,
    finalized: unsafe extern "C" fn(*mut c_int) -> c_int,
    finalize: unsafe extern "C" fn() -> c_int,
    abort: unsafe extern "C" fn(MpiComm, c_int) -> c_int,
    comm_size: unsafe extern "C" fn(MpiComm, *mut c_int) -> c_int,
    comm_rank: unsafe extern "C" fn(MpiComm, *mut c_int) -> c_int,
    comm_dup: unsafe extern "C" fn(MpiComm, *mut MpiComm) -> c_int,
    comm_split_type: unsafe extern "C" fn(MpiComm, c_int, c_int, MpiInfo, *mut MpiComm) -> c_int,
    comm_free: unsafe extern "C" fn(*mut MpiComm) -> c_int,
    bcast: unsafe extern "C" fn(*mut c_void, c_int, MpiDatatype, c_int, MpiComm) -> c_int,
    allgatherv: unsafe extern "C" fn(
        *const c_void,
        c_int,
        MpiDatatype,
        *mut c_void,
        *const c_int,
        *const c_int,
        MpiDatatype,
        MpiComm,
    ) -> c_int,
    alltoallv: unsafe extern "C" fn(
        *const c_void,
        *const c_int,
        *const c_int,
        MpiDatatype,
        *mut c_void,
        *const c_int,
        *const c_int,
        MpiDatatype,
        MpiComm,
    ) -> c_int,
    allreduce: unsafe extern "C" fn(
        *const c_void,
        *mut c_void,
        c_int,
        MpiDatatype,
        MpiOp,
        MpiComm,
    ) -> c_int,
    comm_world: MpiComm,
    byte: MpiDatatype,
    double: MpiDatatype,
    max: MpiOp,
    info_null: MpiInfo,
    shared_type: c_int,
    in_place: *const c_void,
}

// OpenMPI handles are pointers to exported objects. Do not guess integer
// constants for another MPI implementation: an incorrectly typed predefined
// handle can crash inside the first collective (as happened with MPI_MAX).
unsafe fn resolve_handle(lib: *mut c_void, variable: &str) -> Option<*mut c_void> {
    let name = CString::new(variable).unwrap();
    let symbol = unsafe { dlsym(lib, name.as_ptr()) };
    (!symbol.is_null()).then_some(symbol)
}

/// `MPI_COMM_WORLD`, `MPI_BYTE`, `MPI_DOUBLE`, `MPI_MAX`, `MPI_INFO_NULL` and
/// `MPI_COMM_TYPE_SHARED` for the library's
/// handle ABI. OpenMPI exports handles as global objects. The MPICH ABI
/// (MPICH, Intel MPI, MVAPICH) uses fixed integer handles, carried here in the
/// pointer-sized slot: x86_64 and AArch64 pass `int` arguments in the low half
/// of a register, and handle outputs land in zero-initialized slots.
unsafe fn handle_abi(lib: *mut c_void) -> Option<([*mut c_void; 5], c_int)> {
    let ompi = [
        "ompi_mpi_comm_world",
        "ompi_mpi_byte",
        "ompi_mpi_double",
        "ompi_mpi_op_max",
        "ompi_mpi_info_null",
    ]
    .map(|name| unsafe { resolve_handle(lib, name) });
    if let [Some(comm), Some(byte), Some(double), Some(max), Some(info)] = ompi {
        return Some(([comm, byte, double, max, info], 0));
    }
    // MPI_Get_library_version may be called before MPI_Init.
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
    let text = unsafe { std::ffi::CStr::from_ptr(text.as_ptr()) }.to_string_lossy();
    ["MPICH", "Intel(R) MPI", "MVAPICH"]
        .iter()
        .any(|family| text.contains(family))
        .then(|| {
            (
                [
                    0x4400_0000usize,
                    0x4c00_010d,
                    0x4c00_080b,
                    0x5800_0001,
                    0x1c00_0000,
                ]
                .map(|h| h as *mut c_void),
                1,
            )
        })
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

fn load() -> Option<Fns> {
    #[cfg(target_os = "linux")]
    const NAMES: &[&str] = &["libmpi.so.40", "libmpi.so.12", "libmpi.so"];
    #[cfg(target_os = "macos")]
    const NAMES: &[&str] = &["libmpi.dylib", "libmpi.40.dylib"];
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    const NAMES: &[&str] = &[];
    let debug = std::env::var_os("SDPX_MPI_DEBUG").is_some();
    // Ranks launched via orted may not inherit the submitter's
    // LD_LIBRARY_PATH, so plain sonames can fail to resolve even when the
    // library exists. MPI_LIB (or SDPX_MPI_LIBDIR) gives an absolute dir to
    // fall back to.
    // Prefer the library family of the launcher when several are installed:
    // an OpenMPI library under Hydra (Intel MPI, MPICH) or vice versa aborts.
    let mut names = NAMES.to_vec();
    if std::env::var_os("OMPI_COMM_WORLD_SIZE").is_none() {
        names.sort_by_key(|n| !n.contains(".so.12"));
    }
    let mut candidates: Vec<CString> = names.iter().map(|n| CString::new(*n).unwrap()).collect();
    for var in ["SDPX_MPI_LIBDIR", "MPI_LIB"] {
        if let Ok(dir) = std::env::var(var) {
            // OpenMPI's installed libmpi carries a dead build-host RPATH and
            // needs libopen-pal/libopen-rte from its own dir; preload them by
            // absolute path so the later soname lookup hits loaded objects.
            for dep in ["libopen-pal.so.40", "libopen-rte.so.40"] {
                if let Ok(p) = CString::new(format!("{dir}/{dep}")) {
                    let h = unsafe { dlopen(p.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
                    if debug && h.is_null() {
                        eprintln!("mpi: dep preload {dep} failed");
                    }
                }
            }
            for n in &names {
                if let Ok(p) = CString::new(format!("{dir}/{n}")) {
                    candidates.push(p);
                }
            }
        }
    }
    for name in &candidates {
        let lib = unsafe { dlopen(name.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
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
                continue;
            }
            let Some((handles, shared_type)) = handle_abi(lib) else {
                if debug {
                    eprintln!("mpi: {} has an unknown handle ABI", name.to_string_lossy());
                }
                continue;
            };
            return Some(Fns {
                init_thread: sym!(lib, "MPI_Init_thread"),
                initialized: sym!(lib, "MPI_Initialized"),
                query_thread: sym!(lib, "MPI_Query_thread"),
                finalized: sym!(lib, "MPI_Finalized"),
                finalize: sym!(lib, "MPI_Finalize"),
                abort: sym!(lib, "MPI_Abort"),
                comm_size: sym!(lib, "MPI_Comm_size"),
                comm_rank: sym!(lib, "MPI_Comm_rank"),
                comm_dup: sym!(lib, "MPI_Comm_dup"),
                comm_split_type: sym!(lib, "MPI_Comm_split_type"),
                comm_free: sym!(lib, "MPI_Comm_free"),
                bcast: sym!(lib, "MPI_Bcast"),
                allgatherv: sym!(lib, "MPI_Allgatherv"),
                alltoallv: sym!(lib, "MPI_Alltoallv"),
                allreduce: sym!(lib, "MPI_Allreduce"),
                comm_world: handles[0],
                byte: handles[1],
                double: handles[2],
                max: handles[3],
                info_null: handles[4],
                shared_type,
                // The two handle ABIs identified above use different MPI_IN_PLACE sentinels.
                in_place: if shared_type == 0 { 1usize } else { usize::MAX } as *const c_void,
            });
        }
    }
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
        let Some(world) = self.0 else { return true };
        let local = signature.map(f64::from);
        let ranges: Vec<_> = (0..world.size()).map(|r| (r * 32, 32)).collect();
        let mut all = vec![0.0; world.size() * 32];
        world.gather_slice(&local, &ranges, &mut all);
        all.chunks_exact(32).all(|part| part == local)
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
            "mpi: activation failed (advertised ranks={advertised}): {reason}; only OpenMPI's exported-handle ABI is supported"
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
    let rc = unsafe { (fns.abort)(comm, 1) };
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
    pub(crate) fn all_true(&self, value: bool) -> bool {
        self.allreduce_max_f64(if value { 0.0 } else { 1.0 }) == 0.0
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
        let fns = match load() {
            Some(f) => f,
            None => {
                if debug {
                    eprintln!("mpi: dlopen/symbol resolution failed");
                }
                return activation_failed(
                    advertised,
                    requested,
                    "MPI library or required OpenMPI symbols unavailable",
                );
            }
        };
        if debug {
            eprintln!("mpi: library loaded");
        }
        let mut flag = 0;
        if unsafe { (fns.initialized)(&mut flag) } != MPI_SUCCESS {
            return activation_failed(advertised, requested, "MPI_Initialized returned an error");
        }
        let mut owns_init = false;
        if flag == 0 {
            // MPI_THREAD_MULTIPLE: gathers may be issued from rayon worker
            // threads on their dedicated per-site communicators.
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
        let (mut size, mut rank) = (0, 0);
        unsafe {
            if (fns.comm_size)(fns.comm_world, &mut size) != MPI_SUCCESS
                || (fns.comm_rank)(fns.comm_world, &mut rank) != MPI_SUCCESS
            {
                return activation_failed_with_abort(
                    &fns,
                    fns.comm_world,
                    advertised,
                    requested,
                    "MPI_Comm_size/ MPI_Comm_rank returned an error",
                );
            }
        }
        if debug {
            eprintln!("mpi: size={size} rank={rank}");
        }
        if size < 1 || rank < 0 || rank >= size {
            return activation_failed_with_abort(
                &fns,
                fns.comm_world,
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
        let mut local = std::ptr::null_mut();
        if unsafe {
            (fns.comm_split_type)(
                fns.comm_world,
                fns.shared_type,
                rank,
                fns.info_null,
                &mut local,
            )
        } != MPI_SUCCESS
        {
            return activation_failed_with_abort(
                &fns,
                fns.comm_world,
                advertised,
                requested,
                "MPI_Comm_split_type returned an error",
            );
        }
        let mut local_size = 0;
        let rc = unsafe { (fns.comm_size)(local, &mut local_size) };
        if rc != MPI_SUCCESS || !(1..=size).contains(&local_size) {
            return activation_failed_with_abort(
                &fns,
                fns.comm_world,
                advertised,
                requested,
                "MPI returned an invalid node-local size",
            );
        }
        if unsafe { (fns.comm_free)(&mut local) } != MPI_SUCCESS {
            return activation_failed_with_abort(
                &fns,
                fns.comm_world,
                advertised,
                requested,
                "MPI_Comm_free returned an error",
            );
        }
        if debug {
            eprintln!("mpi: local_size={local_size}");
        }
        let mut comm = std::ptr::null_mut();
        if unsafe { (fns.comm_dup)(fns.comm_world, &mut comm) } != MPI_SUCCESS {
            return activation_failed_with_abort(
                &fns,
                fns.comm_world,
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
                let abort_rc = unsafe { (world.fns.abort)(world.fns.comm_world, 1) };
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
        if self.init_thread != Some(std::thread::current().id()) {
            self.abort(
                "call sdpx_solver::mpi_finalize() on the MPI initialization thread before it exits",
            );
        }
        let mut owned = self.comm;
        let rc = unsafe { (self.fns.comm_free)(&mut owned) };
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

    /// The `[begin, end)` range of `count` items owned by this rank.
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
            let rc = unsafe { (self.fns.abort)(self.fns.comm_world, 1) };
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
                (self.fns.bcast)(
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
        if let Some(ty) = self.direct_type::<T>() {
            let (dst, n) = ranges[self.rank()];
            assert_eq!(local.len(), n);
            if n != 0 && dst != local.start {
                buf.copy_within(local, dst);
            }
            self.gather_direct(None, ranges, buf, ty);
            return;
        }
        let len = local.len();
        self.gather_with(
            len,
            true,
            |out, bytes, width| {
                for (i, value) in out[local.clone()].iter().copied().enumerate() {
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
            Some((self.fns.double, 1))
        } else if self.native_limbs && native_mp::<T>() {
            Some((self.fns.byte, std::mem::size_of::<T>()))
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
                None => self.fns.in_place,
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
                (self.fns.allgatherv)(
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
        let send_count = c_int::try_from(local_len)
            .unwrap_or_else(|_| self.abort("local MPI byte count exceeds INT_MAX"));

        GATHER_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            scratch.local_bytes.resize(local_len, 0);
            pack_local(out, &mut scratch.local_bytes, width);
            scratch.lens.clear();
            scratch.displs.clear();
            scratch.lens.reserve(size);
            scratch.displs.reserve(size);
            let mut packed_bytes = 0usize;
            for &(offset, length) in ranges {
                debug_assert!(offset + length <= out.len());
                let blen = length * width;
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
            scratch.output_bytes.resize(packed_bytes, 0);
            // OpenMPI treats address 1 (dangling empty Vec ptr) as MPI_IN_PLACE.
            let empty_send = 0u8;
            let send_buffer = if scratch.local_bytes.is_empty() {
                &empty_send as *const u8
            } else {
                scratch.local_bytes.as_ptr()
            };
            let mut empty_recv = 0u8;
            let recv_buffer = if scratch.output_bytes.is_empty() {
                &mut empty_recv as *mut u8
            } else {
                scratch.output_bytes.as_mut_ptr()
            };
            let timer = crate::receipt::start();
            let rc = unsafe {
                (self.fns.allgatherv)(
                    send_buffer.cast(),
                    send_count,
                    self.fns.byte,
                    recv_buffer.cast(),
                    scratch.lens.as_ptr(),
                    scratch.displs.as_ptr(),
                    self.fns.byte,
                    self.comm,
                )
            };
            crate::receipt::finish("mpi.gather", timer);
            if rc != MPI_SUCCESS {
                self.abort("MPI_Allgatherv failed");
            }
            let mut packed_off = 0usize;
            for (r, &(offset, length)) in ranges.iter().enumerate() {
                let blen = length * width;
                if !(skip_self_decode && r == rank) && length > 0 {
                    let bytes = &scratch.output_bytes[packed_off..packed_off + blen];
                    for (dst, chunk) in out[offset..offset + length]
                        .iter_mut()
                        .zip(bytes.chunks_exact(width))
                    {
                        *dst = T::read_wire(chunk)
                            .unwrap_or_else(|| self.abort("wire decoding failed"));
                    }
                }
                packed_off += blen;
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
        let is_f64 = std::any::TypeId::of::<T>() == std::any::TypeId::of::<f64>();
        let width = if is_f64 {
            std::mem::size_of::<f64>()
        } else {
            T::wire_size().expect("MPI scalar type must have a wire encoding")
        };
        #[derive(Default)]
        struct ReduceScratch {
            sendcounts: Vec<c_int>,
            sdispls: Vec<c_int>,
            recvcounts: Vec<c_int>,
            rdispls: Vec<c_int>,
            recv_f64: Vec<f64>,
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
        // INT_MAX (at most ~256 MiB per slab).
        let max_slab_elems = ((256usize << 20) / width).max(1);
        let mut start = 0usize;
        while start < len {
            let slab = (len - start).min(max_slab_elems);
            let local_slab = &local[start..start + slab];
            let out_slab = &mut out[start..start + slab];
            let slices = ranges(slab, size);
            let my_len = slices[self.rank as usize].1;

            let mut my_sum = vec![T::zero(); my_len];
            REDUCE_SCRATCH.with(|cell| {
                let mut sc = cell.borrow_mut();
                let elem_scale = if is_f64 { 1 } else { width };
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

                let mut empty_f64 = 0.0f64;
                let mut empty_u8 = 0u8;
                let (send_ptr, recv_ptr, mpi_ty) = if is_f64 {
                    sc.recv_f64.resize(size * my_len, 0.0);
                    let send = if local_slab.is_empty() {
                        (&empty_f64 as *const f64).cast::<c_void>()
                    } else {
                        local_slab.as_ptr().cast::<c_void>()
                    };
                    let recv = if sc.recv_f64.is_empty() {
                        (&mut empty_f64 as *mut f64).cast::<c_void>()
                    } else {
                        sc.recv_f64.as_mut_ptr().cast::<c_void>()
                    };
                    (send, recv, self.fns.double)
                } else {
                    sc.send_bytes.resize(slab * width, 0);
                    for (i, &val) in local_slab.iter().enumerate() {
                        if !val.write_wire(&mut sc.send_bytes[i * width..(i + 1) * width]) {
                            self.abort("wire encoding failed");
                        }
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
                    (send, recv, self.fns.byte)
                };
                {
                    let _guard = CollectiveGuard::enter(self);
                    let timer = crate::receipt::start();
                    let rc = unsafe {
                        (self.fns.alltoallv)(
                            send_ptr,
                            sc.sendcounts.as_ptr(),
                            sc.sdispls.as_ptr(),
                            mpi_ty,
                            recv_ptr,
                            sc.recvcounts.as_ptr(),
                            sc.rdispls.as_ptr(),
                            mpi_ty,
                            self.comm,
                        )
                    };
                    crate::receipt::finish("mpi.alltoallv", timer);
                    if rc != MPI_SUCCESS {
                        self.abort("MPI_Alltoallv failed");
                    }
                }
                if is_f64 {
                    let recv_f64: &[f64] = &sc.recv_f64;
                    // SAFETY: checked `T == f64`.
                    let sum_f64 = unsafe {
                        std::slice::from_raw_parts_mut(my_sum.as_mut_ptr().cast::<f64>(), my_len)
                    };
                    let sum_slice = |(i, dst): (usize, &mut f64)| {
                        let mut acc = recv_f64[i];
                        for r in 1..size {
                            acc += recv_f64[r * my_len + i];
                        }
                        *dst = acc;
                    };
                    match pool.filter(|p| p.current_num_threads() > 1 && my_len >= 4096) {
                        Some(pool) => pool.install(|| {
                            sum_f64.par_iter_mut().enumerate().for_each(sum_slice);
                        }),
                        None => sum_f64.iter_mut().enumerate().for_each(sum_slice),
                    }
                } else {
                    let recv_bytes: &[u8] = &sc.recv_bytes;
                    let decode_failed = std::sync::atomic::AtomicBool::new(false);
                    let sum_slice = |(i, dst): (usize, &mut T)| {
                        let b0 = &recv_bytes[i * width..(i + 1) * width];
                        let Some(mut acc) = T::read_wire(b0) else {
                            decode_failed.store(true, std::sync::atomic::Ordering::Relaxed);
                            return;
                        };
                        for r in 1..size {
                            let off = (r * my_len + i) * width;
                            let Some(v) = T::read_wire(&recv_bytes[off..off + width]) else {
                                decode_failed.store(true, std::sync::atomic::Ordering::Relaxed);
                                return;
                            };
                            acc += v;
                        }
                        *dst = acc;
                    };
                    match pool.filter(|p| p.current_num_threads() > 1 && my_len >= 512) {
                        Some(pool) => pool.install(|| {
                            my_sum.par_iter_mut().enumerate().for_each(sum_slice);
                        }),
                        None => my_sum.iter_mut().enumerate().for_each(sum_slice),
                    }
                    // Abort on the collective thread (never from a Rayon worker).
                    if decode_failed.load(std::sync::atomic::Ordering::Relaxed) {
                        self.abort("wire decoding failed");
                    }
                }
                const CAP_LIMIT: usize = 64 << 20;
                if sc.recv_f64.capacity() * std::mem::size_of::<f64>() > CAP_LIMIT {
                    sc.recv_f64 = Vec::new();
                }
                if sc.send_bytes.capacity() > CAP_LIMIT {
                    sc.send_bytes = Vec::new();
                }
                if sc.recv_bytes.capacity() > CAP_LIMIT {
                    sc.recv_bytes = Vec::new();
                }
            });
            self.gather_slice(&my_sum, &slices, out_slab);
            start += slab;
        }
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
            (self.fns.allreduce)(
                (&v as *const f64).cast::<c_void>(),
                (&mut out as *mut f64).cast::<c_void>(),
                1,
                self.fns.double,
                self.fns.max,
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

#[cfg(test)]
mod tests {
    use super::*;
    use num_traits::Zero;
    use sdpx_arithmetic::Bits768;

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

    /// Run with `mpiexec -n 2 cargo test -p sdpx-solver --lib
    /// mpi::tests::mpi_probe_two_rank_wire_roundtrip -- --ignored --exact`.
    /// The ordinary test suite never starts MPI because this probe is ignored.
    #[test]
    #[ignore]
    fn mpi_probe_two_rank_wire_roundtrip() {
        let world = World::get().expect("MPI probe requires an active MPI world");
        assert_eq!(world.size(), 2, "probe requires exactly two MPI ranks");
        let context = MpiContext::initialize();
        assert!(context.agree_signature([7; 32]));
        // Mixed per-process limits, including the low bits of a large
        // finite limit and a rank for which the OS provides no limit.
        let mut probe = world;
        let cap = (1u64 << 56) + 3;
        let r = world.rank();
        probe.agree_resources(Some(cap + (1 - r) as u64), 1 + r);
        assert_eq!(probe.plan_memory, Some(cap));
        assert_eq!(probe.plan_workers, 2);
        probe.agree_resources((r == 0).then_some(99), 1);
        assert_eq!(probe.plan_memory, Some(99));
        probe.agree_resources(None, 1);
        assert_eq!(probe.plan_memory, None);
        assert!(!context.agree_signature([world.rank() as u8; 32]));
        assert!(!context.all_succeeded(world.rank() == 0));
        assert!(context.all_succeeded(true));

        // Uneven non-empty ownership exercises byte displacements and keeps
        // the two-rank probe small enough to run directly on a test binary.
        let f64_layout = [(0usize, 1usize), (1usize, 2usize)];
        let local_f64: Vec<f64> = if world.rank() == 0 {
            vec![1.25]
        } else {
            vec![-3.5, 8.75]
        };
        let mut all_f64 = [0.0f64; 3];
        world.gather_slice(&local_f64, &f64_layout, &mut all_f64);
        assert_eq!(all_f64, [1.25, -3.5, 8.75]);

        // The MPFR wire path must preserve decimal values and tiny exponents
        // that do not round through Float64. Rank zero intentionally owns an
        // empty segment for this gather.
        let expected_mpfr = [
            "1.234567890123456789012345678901234567890123456789e-123"
                .parse::<Bits768>()
                .unwrap(),
            "-9.876543210987654321098765432109876543210987654321e+77"
                .parse::<Bits768>()
                .unwrap(),
            "3.1415926535897932384626433832795028841971693993751e-222"
                .parse::<Bits768>()
                .unwrap(),
        ];
        let mpfr_layout = [(0usize, 0usize), (0usize, 3usize)];
        let local_mpfr: Vec<Bits768> = if world.rank() == 0 {
            Vec::new()
        } else {
            expected_mpfr.to_vec()
        };
        let mut all_mpfr = vec![Bits768::zero(); 3];
        world.gather_slice(&local_mpfr, &mpfr_layout, &mut all_mpfr);
        assert_eq!(all_mpfr, expected_mpfr);
        // Exercise native receives, gaps, an empty sender, and the same
        // operation in place. Also force the portable codec for comparison.
        use sdpx_arithmetic::Bits1024 as F;
        let pair = [
            "1.25".parse::<F>().unwrap(),
            "3.4567890123456789e-231".parse().unwrap(),
        ];
        let layout = [(1, 0), (2, 2)];
        let (off, len) = layout[world.rank()];
        let mut received = [F::zero(); 5];
        let segment = &pair[..len];
        world.gather_slice(segment, &layout, &mut received);
        let mut portable = world;
        portable.native_limbs = false;
        let mut reference = [F::zero(); 5];
        portable.gather_slice(segment, &layout, &mut reference);
        assert_eq!(received, reference);
        assert_eq!(&received[2..4], &pair);
        assert_eq!(received[4], F::zero());
        let mut in_place = [F::zero(); 5];
        in_place[off..off + len].copy_from_slice(segment);
        world.gather_subslice(&mut in_place, off..off + len, &layout);
        assert_eq!(in_place, reference);
        for w in [world, portable] {
            // Reuse the same backing storage as the owner and total field
            // widths change, including a completely empty round.
            let parts = [(0, 1), (1, 1)];
            let mut fields = Vec::new();
            for offsets in [[0, 1, 2], [0, 0, 1], [0, 0, 0], [0, 2, 2]] {
                let i = w.rank();
                w.gather_blocks(&parts, &offsets, &mut fields, |out| {
                    out[offsets[i]..offsets[i + 1]].fill(pair[i]);
                });
                assert_eq!(fields.len(), 2);
                assert!(fields[..offsets[1]].iter().all(|&v| v == pair[0]));
                assert!(fields[offsets[1]..offsets[2]].iter().all(|&v| v == pair[1]));
            }
            let mut values = all_mpfr.clone();
            if w.rank() == 0 {
                values.fill(Default::default());
            }
            w.broadcast(1, &mut values);
            assert_eq!(values, all_mpfr);
            w.broadcast::<Bits768>(0, &mut []);
        }
        world.gather_slice::<f64>(&[], &[(0, 0), (0, 0)], &mut []);
        world.gather_slice::<Bits768>(&[], &[(0, 0), (0, 0)], &mut []);
        finalize_owned();
    }

    /// A rank-local elapsed clock or callback must stop every rank before
    /// any peer enters another numerical collective.
    #[test]
    #[ignore]
    fn mpi_probe_two_rank_stopping() {
        use crate::algebra::CscMatrix;
        use crate::solver::*;
        let context = MpiContext::initialize();
        assert_eq!(context.size(), 2);
        let p = CscMatrix::<f64>::zeros((2, 2));
        let a = CscMatrix::from(&[[-1.0, -1.0], [-1.0, 0.0], [0.0, -1.0]]);
        let q = [1.0, 1.0];
        let b = [-1.0, 0.0, 0.0];
        let cones = [NonnegativeConeT(3)];
        let mut settings = DefaultSettings::default();
        settings.verbose = false;
        settings.max_threads = 1;
        settings.time_limit = 0.25;
        let mut solver = DefaultSolver::new(&p, &q, &a, &b, &cones, settings).unwrap();
        let timers = solver.timers.as_mut().unwrap();
        *timers = crate::timers::Timers::default();
        if context.rank() == 0 {
            timers.start_setup();
            std::thread::sleep(std::time::Duration::from_millis(500));
            timers.stop_setup();
        }
        assert!(context
            .all_succeeded((timers.total_time().as_secs_f64() > 0.25) == (context.rank() == 0)));
        solver.solve();
        assert_eq!(solver.solution.status, SolverStatus::MaxTime);
        assert_eq!(solver.solution.iterations, 0);
        assert!(solver.solution.solve_time >= 0.5);

        let mut settings = DefaultSettings::default();
        settings.verbose = false;
        settings.max_threads = 1;
        let mut solver = DefaultSolver::new(&p, &q, &a, &b, &cones, settings).unwrap();
        solver.set_termination_callback(move |_: &DefaultInfo<f64>| context.rank() == 0);
        solver.solve();
        assert_eq!(solver.solution.status, SolverStatus::CallbackTerminated);
        assert_eq!(solver.solution.iterations, 0);
        context.finish();
    }
}
