//! Internal utility functions and helpers.

// assorted other functionality missing from std

// a drop-in replacement for the julia "findall" function,
// which serves as a vectorized version of the std::iter::position
// returning indices of *all* elements satisfying a predicate

use std::cmp::Ordering;
use std::iter::zip;

// permutation and inverse permutation
// functions that require no allocation
// p must be a valid permutation vector
// in both cases for safety

/// Minimum worker thread stack size for solver Rayon pools (`>= 16 MiB`),
/// respecting any larger `RUST_MIN_STACK` setting. Deep recursive high-precision
/// LDL / SVD kernels overflow default 2 MiB stacks on CentOS/Linux.
pub fn min_worker_stack_bytes() -> usize {
    std::env::var("RUST_MIN_STACK")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(0)
        .max(16 << 20)
}

/// Cached runtime check for AVX2 on x86_64 (always `false` on other targets).
#[inline(always)]
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
pub(crate) fn has_avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static HAS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *HAS.get_or_init(|| std::arch::is_x86_feature_detected!("avx2"))
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Cached runtime check for AVX2 + FMA on x86_64 (always `false` on other targets).
#[inline(always)]
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
pub(crate) fn has_avx2_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static HAS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *HAS.get_or_init(|| {
            std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
        })
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Cached runtime check for AVX-512F on x86_64 (always `false` on other targets).
#[inline(always)]
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
pub(crate) fn has_avx512f() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static HAS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *HAS.get_or_init(|| std::arch::is_x86_feature_detected!("avx512f"))
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Cached runtime check for BMI2 on x86_64 (always `false` on other targets).
#[inline(always)]
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
pub(crate) fn has_bmi2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static HAS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *HAS.get_or_init(|| std::arch::is_x86_feature_detected!("bmi2"))
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Cached runtime check for AVX-512F + AVX-512DQ + BMI2 on x86_64.
#[inline(always)]
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
pub(crate) fn has_avx512dq_bmi2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static HAS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *HAS.get_or_init(|| {
            std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx512dq")
                && std::arch::is_x86_feature_detected!("bmi2")
        })
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

pub(crate) fn permute<T: Copy>(x: &mut [T], b: &[T], p: &[usize]) {
    debug_assert_eq!(x.len(), p.len());
    debug_assert!(p.is_empty() || *p.iter().max().unwrap() < b.len());
    unsafe {
        zip(p, x).for_each(|(p, x)| *x = *b.get_unchecked(*p));
    }
}

pub(crate) fn ipermute<T: Copy>(x: &mut [T], b: &[T], p: &[usize]) {
    debug_assert_eq!(b.len(), p.len());
    debug_assert!(p.is_empty() || *p.iter().max().unwrap() < x.len());
    unsafe {
        zip(p, b).for_each(|(p, b)| *x.get_unchecked_mut(*p) = *b);
    }
}

pub(crate) fn sortperm_by<T, F>(p: &mut [usize], v: &[T], compare: F)
where
    F: FnMut(&T, &T) -> Ordering,
{
    assert_eq!(p.len(), v.len());
    p.iter_mut().enumerate().for_each(|(i, p)| *p = i);
    let mut f = compare;
    p.sort_by(|&i, &j| f(&v[i], &v[j]));
}

// -------------
// testing

#[test]
fn test_permute() {
    let mut x = vec![0; 5];
    let b = [6, 7, 8, 9, 10];
    let p = [2, 4, 1, 3, 0];

    permute(&mut x, &b, &p);

    assert_eq!(x, [8, 10, 7, 9, 6]);
}

#[test]
fn test_ipermute() {
    let mut x = vec![0; 5];
    let b = [8, 10, 7, 9, 6];
    let p = [2, 4, 1, 3, 0];

    ipermute(&mut x, &b, &p);

    assert_eq!(x, [6, 7, 8, 9, 10]);
}

#[test]
fn test_sortperm_by() {
    let mut p = vec![0usize; 6];
    let v: Vec<isize> = vec![3, 1, 1, 5, 0, 6];
    let ptarg: Vec<usize> = vec![5, 3, 0, 1, 2, 4];

    // sort in descending order should preserve the
    // order of the 1's.   This is different from applying
    // sortperm and then reversing the result.
    sortperm_by(&mut p, &v, |&a, &b| b.cmp(&a));

    for i in 0..v.len() {
        assert_eq!(p[i], ptarg[i]);
    }
}

std::thread_local! {
    /// The [`run_queue`] whose item this thread runs (its address), or 0.
    static QUEUE_ITEM: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Shared base of a buffer whose parallel writers touch disjoint entries.
pub(crate) struct Base<T>(pub(crate) *mut T);
// SAFETY: every user writes disjoint entries (see each use).
unsafe impl<T: Send> Sync for Base<T> {}

impl<T> Base<T> {
    /// SAFETY: `i` is in bounds and no other writer touches it meanwhile.
    pub(crate) unsafe fn put(&self, i: usize, v: T) {
        *self.0.add(i) = v;
    }

    /// SAFETY: `i` is in bounds and callers synchronize disjoint element access.
    #[inline]
    pub(crate) unsafe fn ptr(&self, i: usize) -> *mut T {
        self.0.add(i)
    }
}

/// Rows per task when an elementwise pass over `n` independent rows splits
/// over the current pool, or `None` to keep it one task: off a pool, on one
/// thread, or too short to pay for the tasks (an MPFR row costs tens of
/// nanoseconds, a binary64 row about one). The one splitting rule for
/// row-separable work: orthant cones, orthant scalings, eliminated orthant
/// rows. Splitting rows never changes a value.
/// Number of threads in the currently active Rayon pool, or `1` when called off
/// a Rayon worker thread (avoiding implicit initialization of Rayon's global pool).
#[inline]
pub(crate) fn active_pool_threads() -> usize {
    if rayon::current_thread_index().is_some() {
        rayon::current_num_threads().max(1)
    } else {
        1
    }
}

pub(crate) fn row_chunk<T: crate::algebra::FloatT>(n: usize) -> Option<usize> {
    let min = if T::IS_MPFR { 1024 } else { 16384 };
    // Off a worker, `current_num_threads` would start rayon's global pool.
    let threads = active_pool_threads();
    if n < 2 * min || threads <= 1 {
        return None;
    }
    Some(n.div_ceil(threads).max(min))
}

/// A queued job: estimated seconds, size (tie break) and the work.
pub(crate) type Job<'a> = (f64, usize, Box<dyn FnOnce() + Send + 'a>);

/// Run `jobs` on the current pool as a queue: each of `workers` items takes
/// the largest remaining job (estimated seconds, then size), so the longest
/// jobs start first and the shortest fill the tail. An item started nested
/// in an item of the same queue (stolen by a thread waiting inside a split
/// job's inner join) returns at once instead of taking a whole job onto
/// that job's critical path; the outer item still drains the queue. Items
/// of another queue (owner kernels sharing one pool) run normally, or that
/// queue's jobs could be left unrun.
pub(crate) fn run_queue(mut jobs: Vec<Job<'_>>, workers: usize) {
    use rayon::prelude::*;
    // Ascending, so `pop` takes the largest.
    jobs.sort_by(|p, q| p.0.total_cmp(&q.0).then(p.1.cmp(&q.1)));
    let jobs = std::sync::Mutex::new(jobs);
    let queue = &jobs as *const _ as usize;
    (0..workers.max(1)).into_par_iter().for_each(|_| {
        let outer = QUEUE_ITEM.with(|c| c.get());
        if outer == queue {
            return;
        }
        QUEUE_ITEM.with(|c| c.set(queue));
        struct Leave(usize);
        impl Drop for Leave {
            fn drop(&mut self) {
                QUEUE_ITEM.with(|c| c.set(self.0));
            }
        }
        let _leave = Leave(outer);
        loop {
            let Some((_, _, job)) = jobs.lock().unwrap().pop() else {
                break;
            };
            job();
        }
    });
}

/// Independent jobs that another phase's idle workers take, largest first
/// (as [`run_queue`] orders them); [`TailJobs::finish`] runs any left over.
pub(crate) struct TailJobs<'a> {
    jobs: std::sync::Mutex<Vec<Job<'a>>>,
}

impl<'a> TailJobs<'a> {
    pub(crate) fn new(mut jobs: Vec<Job<'a>>) -> Self {
        jobs.sort_by(|p, q| p.0.total_cmp(&q.0).then(p.1.cmp(&q.1)));
        Self {
            jobs: std::sync::Mutex::new(jobs),
        }
    }

    /// Run the largest remaining job; false when none is left.
    pub(crate) fn run_one(&self) -> bool {
        let job = self.jobs.lock().unwrap().pop();
        job.map(|(_, _, job)| job()).is_some()
    }

    /// Run the remaining jobs as a queue on the current pool.
    pub(crate) fn finish(self, workers: usize) {
        let jobs = self.jobs.into_inner().unwrap();
        if !jobs.is_empty() {
            run_queue(jobs, workers);
        }
    }
}

#[test]
fn test_run_queue_nested_queue_runs_its_jobs() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    // One worker: the outer item's thread also runs every inner item, as an
    // owner kernel's queue does when started inside another owner's job.
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let ran = AtomicUsize::new(0);
    pool.install(|| {
        let outer: Vec<Job<'_>> = (0..2)
            .map(|i| {
                let ran = &ran;
                let job = move || {
                    let inner: Vec<Job<'_>> = (0..3)
                        .map(|j| {
                            let job = move || {
                                ran.fetch_add(1, Ordering::Relaxed);
                            };
                            (j as f64, j, Box::new(job) as Box<dyn FnOnce() + Send + '_>)
                        })
                        .collect();
                    run_queue(inner, 4);
                };
                (i as f64, i, Box::new(job) as Box<dyn FnOnce() + Send + '_>)
            })
            .collect();
        run_queue(outer, 4);
    });
    assert_eq!(ran.load(Ordering::Relaxed), 6);
}
