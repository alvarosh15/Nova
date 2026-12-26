//! Zero-`unsafe` scoped parallel execution helper for banded rendering and parallel workloads.
//! Every worker thread joins before returning, so none outlives the data that it borrows nor keeps
//! using the processor afterwards.

use std::sync::atomic::{AtomicUsize, Ordering};

/// Recommended worker count capped to available parallelism.
pub fn default_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .max(1)
}

/// Splits `slice` into chunks of `chunk_size` and processes them in parallel across up to
/// `max_threads` scoped threads. Always joins all threads before returning.
pub fn par_chunks_mut<T, F>(slice: &mut [T], chunk_size: usize, max_threads: usize, f: F)
where
    T: Send,
    F: Fn(usize, &mut [T]) + Sync,
{
    if slice.is_empty() || chunk_size == 0 {
        return;
    }
    let total_chunks = slice.len().div_ceil(chunk_size);
    let threads = max_threads.min(total_chunks).max(1);
    if threads == 1 {
        for (idx, chunk) in slice.chunks_mut(chunk_size).enumerate() {
            f(idx, chunk);
        }
        return;
    }

    let chunks_per_thread = total_chunks.div_ceil(threads);
    let elems_per_thread = chunks_per_thread * chunk_size;
    std::thread::scope(|scope| {
        let mut base_chunk = 0usize;
        for part in slice.chunks_mut(elems_per_thread) {
            let start_chunk = base_chunk;
            let f_ref = &f;
            scope.spawn(move || {
                for (offset, chunk) in part.chunks_mut(chunk_size).enumerate() {
                    f_ref(start_chunk + offset, chunk);
                }
            });
            base_chunk += chunks_per_thread;
        }
    });
}

/// Runs `count` indexed work items dynamically across `max_threads` scoped threads.
/// Useful when item work varies across bands/tiles.
pub fn par_for_range<F>(count: usize, max_threads: usize, f: F)
where
    F: Fn(usize) + Sync,
{
    if count == 0 {
        return;
    }
    let threads = max_threads.min(count).max(1);
    if threads == 1 {
        for i in 0..count {
            f(i);
        }
        return;
    }
    let next = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..threads {
            let next_ref = &next;
            let f_ref = &f;
            scope.spawn(move || {
                loop {
                    let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                    if idx >= count {
                        break;
                    }
                    f_ref(idx);
                }
            });
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn par_chunks_mut_covers_all_elements() {
        let mut data = vec![0usize; 1025];
        par_chunks_mut(&mut data, 64, 4, |chunk_idx, chunk| {
            for (j, slot) in chunk.iter_mut().enumerate() {
                *slot = chunk_idx * 64 + j + 1;
            }
        });
        for (i, &v) in data.iter().enumerate() {
            assert_eq!(v, i + 1);
        }
    }
}
