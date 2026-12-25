//! Parallel work of uneven cost. Every thread joins before the functions return.

use crate::raster::IRect;
use crate::scan::{BAND_ROWS, band_of};
use std::sync::{Mutex, PoisonError};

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

#[cfg(test)]
mod tests {
    use super::*;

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
}
