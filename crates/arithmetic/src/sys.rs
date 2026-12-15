//! Shared OS memory-limit queries and strict decimal string parsing used by
//! both `sdpx-pmp` and `sdpx-solver`.

use crate::Scalar;
use std::str::FromStr;

/// Physical RAM in bytes (0 if unavailable on the target OS).
pub fn physical_memory_bytes() -> u64 {
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    {
        extern "C" {
            fn sysconf(name: std::ffi::c_int) -> std::ffi::c_long;
        }
        #[cfg(target_os = "macos")]
        const NAMES: [std::ffi::c_int; 2] = [200, 29]; // _SC_PHYS_PAGES, _SC_PAGESIZE
        #[cfg(target_os = "linux")]
        const NAMES: [std::ffi::c_int; 2] = [85, 30]; // _SC_PHYS_PAGES, _SC_PAGESIZE
                                                      // SAFETY: sysconf reads a system constant.
        let [pages, size] = NAMES.map(|name| unsafe { sysconf(name) }.max(0) as u64);
        pages.saturating_mul(size)
    }
    #[cfg(target_os = "windows")]
    {
        #[repr(C)]
        struct MemoryStatusEx {
            dw_length: u32,
            dw_memory_load: u32,
            ull_total_phys: u64,
            ull_avail_phys: u64,
            ull_total_page_file: u64,
            ull_avail_page_file: u64,
            ull_total_virtual: u64,
            ull_avail_virtual: u64,
            ull_avail_extended_virtual: u64,
        }
        extern "system" {
            fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
        }
        let mut st = MemoryStatusEx {
            dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
            dw_memory_load: 0,
            ull_total_phys: 0,
            ull_avail_phys: 0,
            ull_total_page_file: 0,
            ull_avail_page_file: 0,
            ull_total_virtual: 0,
            ull_avail_virtual: 0,
            ull_avail_extended_virtual: 0,
        };
        if unsafe { GlobalMemoryStatusEx(&mut st) } != 0 {
            st.ull_total_phys
        } else {
            0
        }
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
    {
        0
    }
}

/// Finite Linux cgroup v1/v2 memory limit in bytes, ignoring page-aligned
/// `i64::MAX` "unlimited" sentinel values in cgroup v1.
#[cfg(target_os = "linux")]
pub fn cgroup_memory_limit_bytes() -> Option<u64> {
    use std::path::Path;
    extern "C" {
        fn getpagesize() -> i32;
    }
    let page = unsafe { getpagesize() }.max(1) as u64;
    let unlimited = (i64::MAX as u64 / page) * page;
    let groups = std::fs::read_to_string("/proc/self/cgroup").ok()?;
    let mounts = std::fs::read_to_string("/proc/self/mountinfo").ok()?;
    let decode = |s: &str| {
        s.replace("\\040", " ")
            .replace("\\011", "\t")
            .replace("\\012", "\n")
            .replace("\\134", "\\")
    };
    let mut limit: Option<u64> = None;
    for group in groups.lines() {
        let mut fields = group.splitn(3, ':');
        fields.next();
        let (Some(controllers), Some(group)) = (fields.next(), fields.next()) else {
            continue;
        };
        let (kind, file) = if controllers.is_empty() {
            ("cgroup2", "memory.max")
        } else if controllers.split(',').any(|c| c == "memory") {
            ("cgroup", "memory.limit_in_bytes")
        } else {
            continue;
        };
        for mount in mounts.lines() {
            let Some((fields, options)) = mount.split_once(" - ") else {
                continue;
            };
            let mut options = options.split_whitespace();
            if options.next() != Some(kind) {
                continue;
            }
            options.next();
            if kind == "cgroup"
                && !options
                    .next()
                    .is_some_and(|opts| opts.split(',').any(|c| c == "memory"))
            {
                continue;
            }
            let mut fields = fields.split_whitespace();
            let (Some(root_raw), Some(mount_raw)) = (fields.nth(3), fields.next()) else {
                continue;
            };
            let root = decode(root_raw);
            let mount = decode(mount_raw);
            let Ok(relative) = Path::new(group).strip_prefix(&root) else {
                continue;
            };
            let mount = Path::new(&mount);
            let mut path = mount.join(relative);
            loop {
                if let Some(bytes) = std::fs::read_to_string(path.join(file))
                    .ok()
                    .and_then(|s| s.trim().parse::<u64>().ok())
                    .filter(|&bytes| bytes < unlimited)
                {
                    limit = Some(limit.map_or(bytes, |old| old.min(bytes)));
                }
                if path == mount || !path.pop() {
                    break;
                }
            }
        }
    }
    limit
}

/// Physical memory capped by any finite exposed cgroup allocation.
pub fn node_memory_bytes() -> Option<u64> {
    let physical = physical_memory_bytes();
    if physical == 0 {
        return None;
    }
    #[cfg(target_os = "linux")]
    {
        Some(cgroup_memory_limit_bytes().map_or(physical, |limit| physical.min(limit)))
    }
    #[cfg(not(target_os = "linux"))]
    {
        Some(physical)
    }
}

/// Finite `RLIMIT_DATA` / `RLIMIT_AS` process memory limit in bytes.
pub fn process_memory_limit_bytes() -> Option<u64> {
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    {
        #[repr(C)]
        struct Rlimit {
            soft: u64,
            hard: u64,
        }
        extern "C" {
            fn getrlimit(resource: i32, limit: *mut Rlimit) -> i32;
        }
        let address = if cfg!(target_os = "macos") { 5 } else { 9 };
        let infinity = if cfg!(target_os = "macos") {
            i64::MAX as u64
        } else {
            u64::MAX
        };
        let mut limit: Option<u64> = None;
        for resource in [2, address] {
            // RLIMIT_DATA, RLIMIT_AS on 64-bit Linux/macOS.
            let mut value = Rlimit { soft: 0, hard: 0 };
            if unsafe { getrlimit(resource, &mut value) } == 0 && value.soft < infinity {
                limit = Some(limit.map_or(value.soft, |old| old.min(value.soft)));
            }
        }
        limit
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        None
    }
}

/// Parse a strict finite decimal string directly at `T`'s working precision,
/// rejecting non-decimal syntax, overflow, and nonzero underflow.
pub fn parse_finite_decimal<T: Scalar + FromStr>(s: &str, trim: bool) -> Result<T, &'static str> {
    let text = if trim { s.trim() } else { s };
    match text {
        "0" | "+0" | "-0" => return Ok(T::zero()),
        "1" | "+1" => return Ok(T::one()),
        "-1" => return Ok(-T::one()),
        _ => {}
    }
    let bytes = text.as_bytes();
    let mantissa = match bytes.iter().position(|&b| b == b'e' || b == b'E') {
        Some(pos) => &bytes[..pos],
        None => bytes,
    };
    if bytes.is_empty()
        || !mantissa.iter().any(u8::is_ascii_digit)
        || !bytes
            .iter()
            .all(|b| b.is_ascii_digit() || matches!(b, b'+' | b'-' | b'.' | b'e' | b'E'))
    {
        return Err("expected a finite decimal string");
    }
    let v: T = text.parse().map_err(|_| "invalid decimal string")?;
    if !v.is_finite() {
        return Err("decimal overflows working precision");
    }
    if v == T::zero() && mantissa.iter().any(|b| matches!(b, b'1'..=b'9')) {
        return Err("nonzero decimal underflows working precision");
    }
    Ok(v)
}
