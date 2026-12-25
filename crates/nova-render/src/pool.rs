//! Parallel work of uneven cost. Every thread joins before the functions return.

use crate::raster::IRect;
use crate::scan::{BAND_ROWS, band_of};
use std::sync::{Condvar, Mutex, PoisonError};

/// Parts of `rect` in each band of rows, from top to bottom.
pub(crate) fn bands(rect: IRect) -> impl Iterator<Item = IRect> {
    let last = if rect.is_empty() {
        band_of(rect.y0) - 1
    } else {
        band_of(rect.y1 - 1)
    };
    (band_of(rect.y0)..=last).map(move |band| IRect {
        y0: rect.y0.max(band * BAND_ROWS),
        y1: rect.y1.min((band + 1) * BAND_ROWS),
        ..rect
    })
}

/// Takes the first `n` elements of `rest`, or all of them if there are fewer.
pub(crate) fn take<'a, T>(rest: &mut &'a mut [T], n: usize) -> &'a mut [T] {
    let n = n.min(rest.len());
    let (head, tail) = std::mem::take(rest).split_at_mut(n);
    *rest = tail;
    head
}

/// Runs `f` on every job. Each thread takes the next one as soon as it finishes the previous one,
/// and keeps a state of its own.
pub(crate) fn par_jobs<J: Send, S>(
    jobs: Vec<J>,
    threads: usize,
    state: impl Fn() -> S + Sync,
    f: impl Fn(&mut S, J) + Sync,
) {
    let threads = threads.min(jobs.len());
    if threads <= 1 {
        let mut state = state();
        jobs.into_iter().for_each(|job| f(&mut state, job));
        return;
    }
    let queue = Mutex::new(jobs.into_iter());
    let work = || {
        let mut state = state();
        loop {
            // The guard is released before running the job.
            let job = queue.lock().unwrap_or_else(PoisonError::into_inner).next();
            match job {
                Some(job) => f(&mut state, job),
                None => return,
            }
        }
    };
    std::thread::scope(|scope| {
        for _ in 1..threads {
            scope.spawn(work);
        }
        work();
    });
}

/// Where the threads of [`par_phases`] take their jobs from.
struct Phases<A, B> {
    first: std::vec::IntoIter<A>,
    /// Jobs of the first phase that are running.
    running: usize,
    /// `None` until the first phase ends.
    second: Option<std::vec::IntoIter<B>>,
}

/// Counts a job of the first phase as done even if it panics, so that nobody waits for it forever.
struct Running<'a, A, B>(&'a Mutex<Phases<A, B>>, &'a Condvar);

impl<A, B> Drop for Running<'_, A, B> {
    fn drop(&mut self) {
        let mut phases = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        phases.running -= 1;
        if phases.running == 0 && phases.first.len() == 0 {
            self.1.notify_all();
        }
    }
}

/// Starts the second phase without jobs if they could not be obtained.
struct Opening<'a, A, B>(&'a Mutex<Phases<A, B>>, &'a Condvar);

impl<A, B> Drop for Opening<'_, A, B> {
    fn drop(&mut self) {
        let mut phases = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        phases.second.get_or_insert_default();
        self.1.notify_all();
    }
}

/// Runs `f` on every job of `first`, then `between`, and then `g` on every job that it returns.
/// The same threads take care of both phases, because starting them takes time.
pub(crate) fn par_phases<A: Send, B: Send, S>(
    first: Vec<A>,
    threads: usize,
    f: impl Fn(A) + Sync,
    between: impl FnOnce() -> Vec<B>,
    state: impl Fn() -> S + Sync,
    g: impl Fn(&mut S, B) + Sync,
) {
    let phases = Mutex::new(Phases {
        first: first.into_iter(),
        running: 0,
        second: None,
    });
    let turn = Condvar::new();
    let lock = || phases.lock().unwrap_or_else(PoisonError::into_inner);
    let run_first = || {
        loop {
            let mut taken = lock();
            let Some(job) = taken.first.next() else {
                return;
            };
            taken.running += 1;
            drop(taken);
            let _running = Running(&phases, &turn);
            f(job);
        }
    };
    let run_second = || {
        let mut state = state();
        loop {
            let job = lock().second.as_mut().and_then(Iterator::next);
            match job {
                Some(job) => g(&mut state, job),
                None => return,
            }
        }
    };
    let wait = |until: &dyn Fn(&Phases<A, B>) -> bool| {
        let guard = turn.wait_while(lock(), |p| !until(p));
        drop(guard.unwrap_or_else(PoisonError::into_inner));
    };
    std::thread::scope(|scope| {
        for _ in 1..threads {
            scope.spawn(|| {
                run_first();
                wait(&|p| p.second.is_some());
                run_second();
            });
        }
        let opening = Opening(&phases, &turn);
        run_first();
        wait(&|p| p.running == 0);
        let second = between();
        lock().second = Some(second.into_iter());
        drop(opening);
        run_second();
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn bands_are_aligned_and_cover_the_area() {
        let rect = IRect::new(3, -5, 9, 35);
        let rows: Vec<(i32, i32)> = bands(rect).map(|b| (b.y0, b.y1)).collect();
        assert_eq!(rows, [(-5, 0), (0, 16), (16, 32), (32, 35)]);
        assert_eq!(bands(IRect::new(0, 4, 5, 4)).count(), 0);
    }

    #[test]
    fn every_job_runs_once() {
        let expected: Vec<usize> = (0..=100).flat_map(|i| vec![i; i % 21]).collect();
        let mut data = vec![0usize; expected.len()];
        let mut rest = &mut data[..];
        let mut jobs = Vec::new();
        for i in 0..=100 {
            jobs.push((i, take(&mut rest, i % 21)));
        }
        par_jobs(jobs, 7, || (), |(), (i, part)| part.fill(i));
        assert_eq!(data, expected);
    }

    #[test]
    fn the_second_phase_starts_after_the_first() {
        for threads in [1, 2, 7] {
            let done = AtomicUsize::new(0);
            let sum = AtomicUsize::new(0);
            par_phases(
                (0..50).collect(),
                threads,
                |i: usize| {
                    std::hint::black_box((0..i * 200).sum::<usize>());
                    done.fetch_add(1, Ordering::SeqCst);
                },
                || {
                    assert_eq!(done.load(Ordering::SeqCst), 50);
                    (1..=30).collect()
                },
                || (),
                |(), i: usize| {
                    sum.fetch_add(i, Ordering::SeqCst);
                },
            );
            assert_eq!(sum.into_inner(), 465, "with {threads} threads");
        }
        // Without jobs.
        par_phases(
            Vec::<()>::new(),
            4,
            |()| (),
            Vec::<()>::new,
            || (),
            |(), ()| (),
        );
    }

    #[test]
    fn a_failure_in_any_phase_does_not_block_the_rest() {
        for phase in 0..3 {
            for threads in [1, 4] {
                let fail = |now: usize| assert_ne!(now, phase, "expected by the test");
                let run = || {
                    par_phases(
                        (0..20).collect(),
                        threads,
                        |i: usize| fail(if i == 7 { 0 } else { 9 }),
                        || {
                            fail(1);
                            (0..20).collect()
                        },
                        || (),
                        |(), i: usize| fail(if i == 7 { 2 } else { 9 }),
                    );
                };
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(run));
                assert!(result.is_err(), "phase {phase} with {threads} threads");
            }
        }
    }
}
