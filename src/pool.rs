//! Worker threads for matrix products and attention.

#[cfg(all(feature = "threads", not(target_arch = "wasm32")))]
use crate::Error;
use crate::Result;

/// Cheap to clone: a clone hands work to the same threads.
#[derive(Clone)]
pub struct Pool {
    #[cfg(all(feature = "threads", not(target_arch = "wasm32")))]
    pool: Option<std::sync::Arc<rayon::ThreadPool>>,
    threads: usize,
}

impl Pool {
    /// `threads == 0` picks up to four. Some phones are faster with more, some slower: see the README.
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
                .map_err(|e| Error::new(format!("cannot start worker threads: {e}")))?
                .map(std::sync::Arc::new);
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

    /// Runs `f` on a worker, so that the matrix products inside it hand work out from a thread that is
    /// already awake, instead of putting the caller to sleep and waking it for each one.
    pub fn enter<R: Send>(&self, f: impl FnOnce() -> R + Send) -> R {
        #[cfg(all(feature = "threads", not(target_arch = "wasm32")))]
        if let Some(pool) = &self.pool {
            return pool.install(f);
        }
        f()
    }

    /// Calls `f(start, end)` over disjoint ranges covering `0..n`, each at least `grain` long
    /// (except the last), possibly in parallel.
    pub fn for_ranges(&self, n: usize, grain: usize, f: impl Fn(usize, usize) + Sync) {
        #[cfg(all(feature = "threads", not(target_arch = "wasm32")))]
        if let Some(pool) = &self.pool
            && n > grain.max(1)
        {
            use rayon::prelude::*;
            // Small chunks, each a job of its own, so that a core several times slower than the others, as
            // on a phone, holds the rest up by one small chunk at most.
            let size = grain.max(n.div_ceil(self.threads * 16)).max(1);
            pool.install(|| {
                let chunks = (0..n.div_ceil(size)).into_par_iter().with_max_len(1);
                chunks.for_each(|i| f(i * size, ((i + 1) * size).min(n)));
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

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU32, Ordering};

    use super::Pool;

    #[test]
    fn ranges_cover_every_index_once() {
        for threads in [1, 2, 4, 7] {
            let pool = Pool::new(threads).unwrap();
            for (n, grain) in [(0, 1), (1, 1), (5, 8), (64, 1), (1000, 3), (6912, 56)] {
                let hits: Vec<AtomicU32> = (0..n).map(|_| AtomicU32::new(0)).collect();
                // From inside the pool, as requests run.
                pool.enter(|| {
                    pool.for_ranges(n, grain, |start, end| {
                        hits[start..end].iter().for_each(|hit| {
                            hit.fetch_add(1, Ordering::Relaxed);
                        });
                    });
                });
                assert!(
                    hits.iter().all(|hit| hit.load(Ordering::Relaxed) == 1),
                    "threads {threads}, n {n}, grain {grain}"
                );
            }
        }
    }
}
