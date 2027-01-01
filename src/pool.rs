//! Worker threads for matrix products and attention.

#[cfg(all(feature = "threads", not(target_arch = "wasm32")))]
use crate::Error;
use crate::Result;

pub struct Pool {
    #[cfg(all(feature = "threads", not(target_arch = "wasm32")))]
    pool: Option<rayon::ThreadPool>,
    threads: usize,
}

impl Pool {
    /// `threads == 0` picks up to four, which on phones keeps the work on the fast cores.
    pub fn new(threads: usize) -> Result<Self> {
        #[cfg(all(feature = "threads", not(target_arch = "wasm32")))]
        {
            let threads = match threads {
                0 => std::thread::available_parallelism().map_or(1, |n| n.get().min(4)),
                n => n.min(64),
            };
            let pool = (threads > 1)
                .then(|| rayon::ThreadPoolBuilder::new().num_threads(threads).build())
                .transpose()
                .map_err(|e| Error::new(format!("cannot start worker threads: {e}")))?;
            Ok(Pool { pool, threads })
        }
        #[cfg(not(all(feature = "threads", not(target_arch = "wasm32"))))]
        {
            let _ = threads;
            Ok(Pool { threads: 1 })
        }
    }

    pub fn threads(&self) -> usize {
        self.threads
    }

    /// Calls `f(start, end)` over disjoint ranges covering `0..n`, each at least `grain` long
    /// (except the last), possibly in parallel.
    pub fn for_ranges(&self, n: usize, grain: usize, f: impl Fn(usize, usize) + Sync) {
        #[cfg(all(feature = "threads", not(target_arch = "wasm32")))]
        if let Some(pool) = &self.pool
            && n > grain.max(1)
        {
            use rayon::prelude::*;
            let size = grain.max(n.div_ceil(self.threads * 4)).max(1);
            pool.install(|| {
                (0..n.div_ceil(size)).into_par_iter().for_each(|i| f(i * size, ((i + 1) * size).min(n)));
            });
            return;
        }
        let _ = grain;
        f(0, n);
    }
}

/// An output buffer written by several workers, each at its own indices.
pub struct Shared<T>(*mut T, usize);

// SAFETY: `write` requires callers to use disjoint indices.
unsafe impl<T: Send> Send for Shared<T> {}
// SAFETY: as above.
unsafe impl<T: Send> Sync for Shared<T> {}

impl<T: Copy> Shared<T> {
    pub fn new(slice: &mut [T]) -> Self {
        Shared(slice.as_mut_ptr(), slice.len())
    }

    /// # Safety
    /// No other thread may write index `i` while the borrow that created `self` is in use.
    #[inline(always)]
    pub unsafe fn write(&self, i: usize, value: T) {
        assert!(i < self.1);
        // SAFETY: in bounds, and the caller guarantees exclusive access to this index.
        unsafe { self.0.add(i).write(value) }
    }
}
