//! Lightweight runtime profiling (`SDPX_PROFILE`) and Linux heap trimming.

use std::sync::OnceLock;
use std::time::{Duration, Instant};

/// Cached `SDPX_PROFILE` flag; disabled instrumentation does no env lookup.
pub fn profile_requested() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SDPX_PROFILE").is_some())
}

/// Start a wall-clock timer only when `SDPX_PROFILE` is enabled.
pub fn start() -> Option<Instant> {
    profile_requested().then(Instant::now)
}

/// Finish an optional timer started by [`start`].
pub fn finish(name: &'static str, timer: Option<Instant>) {
    if let Some(started) = timer {
        phase(name, started.elapsed());
    }
}

/// Print one `PHASE <name> <dur>` line under `SDPX_PROFILE`.
pub fn phase(name: &'static str, dur: Duration) {
    if profile_requested() {
        eprintln!("PHASE {name} {dur:?}");
    }
}

/// Process peak resident set size in bytes (`getrusage` high-water mark).
#[cfg(unix)]
pub fn peak_rss_bytes() -> Option<u64> {
    #[repr(C)]
    struct Rusage {
        utime: [i64; 2],
        stime: [i64; 2],
        maxrss: i64,
        rest: [i64; 13],
    }
    extern "C" {
        fn getrusage(who: i32, usage: *mut Rusage) -> i32;
    }
    let mut usage = std::mem::MaybeUninit::<Rusage>::zeroed();
    // SAFETY: RUSAGE_SELF (0) fills the caller-owned struct; the layout
    // matches Linux x86_64/aarch64 and macOS (two 16-byte timevals, then longs).
    if unsafe { getrusage(0, usage.as_mut_ptr()) } != 0 {
        return None;
    }
    let maxrss = unsafe { usage.assume_init() }.maxrss.max(0) as u64;
    // Linux reports kilobytes, macOS bytes.
    Some(if cfg!(target_os = "macos") {
        maxrss
    } else {
        maxrss * 1024
    })
}

/// Process peak resident set size in bytes (unavailable on non-Unix targets).
#[cfg(not(unix))]
pub fn peak_rss_bytes() -> Option<u64> {
    None
}

/// Under `SDPX_PROFILE`, print peak (and current, on Linux) RSS at `label`.
pub fn memory_mark(label: &str) {
    if profile_requested() {
        if let Some(bytes) = peak_rss_bytes() {
            let mib = |b: u64| b as f64 / (1u64 << 20) as f64;
            match current_rss_bytes() {
                Some(now) => eprintln!(
                    "MEMORY {label} peak_rss={:.0} MiB rss={:.0} MiB",
                    mib(bytes),
                    mib(now)
                ),
                None => eprintln!("MEMORY {label} peak_rss={:.0} MiB", mib(bytes)),
            }
        }
    }
}

/// Return free arena pages to the system (glibc `malloc_trim(0)`; Linux
/// only) at an iteration start once RSS is 256 MiB above the last trim, or
/// above zero at a solve's `first` iteration. When RSS has risen by at least
/// 512 MiB since the previous trim (not on `first`), `drop_caches` runs first
/// to release idle thread-local scratch pools before trimming the heap.
pub fn trim_heap_with_caches(first: bool, drop_caches: impl FnOnce()) {
    #[cfg(not(all(target_os = "linux", target_env = "gnu")))]
    {
        let _ = (first, drop_caches);
    }
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
        extern "C" {
            fn malloc_trim(pad: usize) -> std::os::raw::c_int;
        }
        static TRIMMED: AtomicU64 = AtomicU64::new(0);
        let Some(rss) = current_rss_bytes() else {
            return;
        };
        let mark = if first { 0 } else { TRIMMED.load(Relaxed) };
        if rss < mark + (256 << 20) {
            return;
        }
        if !first && rss >= mark.saturating_add(512 << 20) {
            drop_caches();
        }
        // SAFETY: malloc_trim only releases free memory.
        unsafe {
            malloc_trim(0);
        }
        TRIMMED.store(current_rss_bytes().unwrap_or(rss), Relaxed);
    }
}

/// Resident set size now (Linux `/proc/self/statm`).
fn current_rss_bytes() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        extern "C" {
            fn getpagesize() -> i32;
        }
        let statm = std::fs::read_to_string("/proc/self/statm").ok()?;
        let pages: u64 = statm.split_whitespace().nth(1)?.parse().ok()?;
        Some(pages * unsafe { getpagesize() } as u64)
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}
