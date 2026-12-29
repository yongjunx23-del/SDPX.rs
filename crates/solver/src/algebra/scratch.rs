thread_local! {
    static SCRATCH: std::cell::RefCell<Vec<Box<dyn std::any::Any>>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

#[inline(never)]
fn take_any(id: std::any::TypeId) -> Option<Box<dyn std::any::Any>> {
    SCRATCH.with(|slot| {
        let mut slot = slot.borrow_mut();
        slot.iter()
            .position(|b| (**b).type_id() == id)
            .map(|i| slot.swap_remove(i))
    })
}

#[inline(never)]
fn put_any(boxed: Box<dyn std::any::Any>) {
    SCRATCH.with(|slot| slot.borrow_mut().push(boxed));
}

/// Per-thread reusable scratch, keyed by type: taken out for one call and put
/// back, so repeated calls of one shape make no Rust allocations (the
/// caller-owned-workspace contract) and reentrant calls stay safe: a nested
/// call, e.g. from a task stolen during `rayon::join`, gets its own value.
#[inline(always)]
pub fn with_scratch<V: Default + 'static, R>(f: impl FnOnce(&mut V) -> R) -> R {
    let mut boxed: Box<V> = match take_any(std::any::TypeId::of::<V>()).map(|b| b.downcast::<V>()) {
        Some(Ok(v)) => v,
        _ => Box::default(),
    };
    let result = f(&mut boxed);
    put_any(boxed);
    result
}

/// Release all idle thread-local scratch buffers on the calling thread.
pub(crate) fn trim_scratch() {
    SCRATCH.with(|slot| {
        if let Ok(mut s) = slot.try_borrow_mut() {
            s.clear();
            s.shrink_to_fit();
        }
    });
}

/// Release idle thread-local scratch and RNS buffer pools across the calling
/// thread and every worker in `pool` (if present).
pub(crate) fn trim_all_caches(pool: Option<&rayon::ThreadPool>) {
    let trim_one = || {
        trim_scratch();
        crate::algebra::trim_rns_buffers();
        sdpx_arithmetic::trim_exactdot_scratch();
    };
    trim_one();
    if let Some(pool) = pool {
        pool.broadcast(|_| trim_one());
    }
}

/// Allocations from this size up are fresh mappings (the CLI's
/// `M_MMAP_THRESHOLD`): the first write places each of their pages.
const FIRST_TOUCH_BYTES: usize = 32 << 20;

/// `(0..len).map(f)` written by `pool`'s workers when the vector is a fresh
/// mapping (`None` otherwise). Pages land on the NUMA node of the worker
/// that first writes them, so an array the whole pool works on spreads over
/// the pool's nodes instead of the node of the thread that built it.
pub(crate) fn spread_vec<T: Send>(
    len: usize,
    f: impl Fn(usize) -> T + Sync + Send,
    pool: &rayon::ThreadPool,
) -> Option<Vec<T>> {
    use rayon::prelude::*;
    (pool.current_num_threads() > 1 && len * std::mem::size_of::<T>() >= FIRST_TOUCH_BYTES)
        .then(|| pool.install(|| (0..len).into_par_iter().map(f).collect()))
}

/// [`spread_vec`] on the current pool when `spread`; otherwise the calling
/// thread writes it.
pub(crate) fn spread_here<T: Send>(
    len: usize,
    f: impl Fn(usize) -> T + Sync + Send,
    spread: bool,
) -> Vec<T> {
    use rayon::prelude::*;
    if spread
        && rayon::current_num_threads() > 1
        && len * std::mem::size_of::<T>() >= FIRST_TOUCH_BYTES
    {
        (0..len).into_par_iter().map(f).collect()
    } else {
        (0..len).map(f).collect()
    }
}
