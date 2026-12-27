//! Painting in another thread while the content of the page is still being interpreted.

use crate::batch::{Batch, Chunk, Target};
use crate::mosaic::{self, Mosaic};
use crate::raster::IRect;
use crate::work::WorkMeter;
use nova_core::pool::default_threads;
use nova_core::{Budget, NovaResult};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, SyncSender, channel, sync_channel};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::{Builder, JoinHandle};

/// Batches that can wait for their turn.
const BATCHES_AHEAD: usize = 4;

/// Threads that compute outlines ahead, if there are twice as many processors.
const OUTLINERS: usize = 4;

/// Threads that compute the outlines of chunks and their coverage while the next ones are being
/// filled. They end when this is dropped, at the latest.
pub(crate) struct Outliner {
    chunks: Option<Sender<Arc<Chunk>>>,
    is_closed: Arc<AtomicBool>,
    threads: Vec<JoinHandle<()>>,
}

impl Outliner {
    pub(crate) fn start(budget: Budget) -> Option<Self> {
        let count = OUTLINERS.min(default_threads() / 2);
        let (chunks, queue) = channel();
        let queue: Arc<Mutex<Receiver<Arc<Chunk>>>> = Arc::new(Mutex::new(queue));
        let is_closed = Arc::new(AtomicBool::new(false));
        let spawn = |_| {
            let (queue, is_closed) = (Arc::clone(&queue), Arc::clone(&is_closed));
            let prepare = move || {
                loop {
                    // The guard is released before starting to work.
                    let next = queue.lock().unwrap_or_else(PoisonError::into_inner).recv();
                    match next {
                        Ok(chunk) => chunk.trace(&budget, || is_closed.load(Ordering::Relaxed)),
                        Err(_) => return,
                    }
                }
            };
            let thread = Builder::new().name("nova-outline".into());
            thread.spawn(prepare).ok()
        };
        let threads: Vec<_> = (0..count).map_while(spawn).collect();
        (!threads.is_empty()).then_some(Self {
            chunks: Some(chunks),
            is_closed,
            threads,
        })
    }

    pub(crate) fn send(&self, chunk: &Arc<Chunk>) {
        if let Some(chunks) = &self.chunks {
            // Whoever needs it later does what is left.
            let _ = chunks.send(Arc::clone(chunk));
        }
    }

    /// Lets the threads end, once there are outlines for everything they were sent.
    pub(crate) fn close(&mut self) {
        self.is_closed.store(true, Ordering::Relaxed);
        self.chunks = None;
    }
}

impl Drop for Outliner {
    fn drop(&mut self) {
        self.close();
        for thread in self.threads.drain(..) {
            // If it failed, the chunk is not ready and the failure repeats where it is used.
            let _ = thread.join();
        }
    }
}

/// Pixels that batches are painted on.
pub(crate) struct Surface {
    pub(crate) rect: IRect,
    pub(crate) colors: Vec<f32>,
    pub(crate) group_alpha: Vec<f32>,
    /// Where the next batch may go on, for each row. It is empty before the first one.
    pub(crate) mosaics: Vec<Mosaic>,
}

impl Surface {
    pub(crate) fn paint(
        &mut self,
        batch: &mut Batch,
        budget: &Budget,
        work: &WorkMeter,
    ) -> NovaResult<()> {
        if self.mosaics.is_empty() {
            self.mosaics = mosaic::for_rows(self.rect);
        }
        let target = Target::Canvas {
            colors: &mut self.colors,
            group_alpha: &mut self.group_alpha,
            mosaics: &mut self.mosaics,
        };
        batch.paint(self.rect, target, budget, work)
    }
}

/// Thread that paints batches in the order in which they are sent. It ends when this is dropped,
/// at the latest.
pub(crate) struct Background {
    batches: Option<SyncSender<Batch>>,
    thread: Option<JoinHandle<(Surface, NovaResult<()>)>>,
}

impl Background {
    /// Gives the surface back if there is no other thread to paint on it.
    pub(crate) fn start(
        surface: Surface,
        budget: Budget,
        work: Arc<WorkMeter>,
    ) -> Result<Self, Surface> {
        if default_threads() < 2 {
            return Err(surface);
        }
        // The surface follows the thread, which may not start.
        let (lend, borrowed) = sync_channel::<Surface>(1);
        let (batches, queue) = sync_channel::<Batch>(BATCHES_AHEAD);
        let paint = move || {
            let mut surface = borrowed.recv().unwrap_or(Surface {
                rect: IRect::EMPTY,
                colors: Vec::new(),
                group_alpha: Vec::new(),
                mosaics: Vec::new(),
            });
            let mut result = Ok(());
            // After an error nothing else can be sent.
            while let Ok(mut batch) = queue.recv() {
                result = surface.paint(&mut batch, &budget, &work);
                if result.is_err() {
                    break;
                }
            }
            (surface, result)
        };
        let thread = Builder::new().name("nova-paint".into()).spawn(paint);
        let Ok(thread) = thread else {
            return Err(surface);
        };
        match lend.send(surface) {
            Ok(()) => Ok(Self {
                batches: Some(batches),
                thread: Some(thread),
            }),
            Err(e) => Err(e.0),
        }
    }

    /// Adds a batch to paint. Returns false if a previous one failed.
    pub(crate) fn send(&self, batch: Batch) -> bool {
        let batches = self.batches.as_ref();
        batches.is_some_and(|batches| batches.send(batch).is_ok())
    }

    /// Waits until everything is painted.
    pub(crate) fn finish(mut self) -> Option<(Surface, NovaResult<()>)> {
        self.batches = None;
        match self.thread.take()?.join() {
            Ok(done) => Some(done),
            Err(panic) => std::panic::resume_unwind(panic),
        }
    }
}

impl Drop for Background {
    fn drop(&mut self) {
        self.batches = None;
        if let Some(thread) = self.thread.take() {
            // What it has painted is not wanted any more.
            let _ = thread.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::batch::Paint;
    use crate::state::Clip;
    use nova_color::BlendMode;
    use nova_core::path::{FillRule, Path};
    use nova_core::{Matrix, NovaError};
    use std::borrow::Cow;

    const RECT: IRect = IRect {
        x0: 0,
        y0: 0,
        x1: 40,
        y1: 30,
    };

    fn surface() -> Surface {
        Surface {
            rect: RECT,
            colors: vec![0.0; RECT.area() * 4],
            group_alpha: Vec::new(),
            mosaics: Vec::new(),
        }
    }

    /// Squares that lie over the ones of the previous batches.
    fn batch(i: usize) -> Batch {
        let mut batch = Batch::default();
        for j in 0..20 {
            let mut path = Path::new();
            let at = (i * 7 + j * 3) as f64;
            path.push_rect(at % 31.0, at % 23.0, 6.5, 4.5);
            let paint = Paint {
                rgb: [i as f32 / 9.0, j as f32 / 20.0, 0.5],
                alpha: 0.7,
                mode: BlendMode::Normal,
            };
            let (m, rule) = (Matrix::IDENTITY, FillRule::NonZero);
            let verbs = Cow::Borrowed(&path.verbs[..]);
            batch.fill(verbs, m, rule, &Clip::rect(RECT), RECT, paint);
        }
        batch
    }

    #[test]
    fn batches_are_painted_in_order() {
        let budget = Budget::default();
        let (mut here, work) = (surface(), WorkMeter::default());
        for i in 0..9 {
            here.paint(&mut batch(i), &budget, &work).unwrap();
        }
        let counted = Arc::new(WorkMeter::default());
        let Ok(thread) = Background::start(surface(), budget, Arc::clone(&counted)) else {
            return; // there is only one processor
        };
        for i in 0..9 {
            assert!(thread.send(batch(i)));
        }
        let (there, result) = thread.finish().unwrap();
        result.unwrap();
        assert!(there.colors == here.colors);
        assert_eq!(counted.used(), work.used());
    }

    #[test]
    fn limits_reach_who_waits() {
        let work = Arc::new(WorkMeter::new(100));
        let Ok(thread) = Background::start(surface(), Budget::default(), work) else {
            return;
        };
        // Nobody is left to receive them after the first one, and this must not wait for ever.
        let sent = (0..50).filter(|i| thread.send(batch(*i))).count();
        assert!(sent < 50);
        let (surface, result) = thread.finish().unwrap();
        assert!(matches!(result, Err(NovaError::LimitExceeded(_))));
        assert_eq!(surface.colors.len(), RECT.area() * 4);
    }

    #[test]
    fn threads_end_when_nobody_waits() {
        let work = Arc::new(WorkMeter::default());
        if let Ok(thread) = Background::start(surface(), Budget::default(), Arc::clone(&work)) {
            thread.send(batch(0));
            drop(thread);
        }
        // The thread had the other one.
        assert_eq!(Arc::strong_count(&work), 1);
        // The same for the ones that prepare chunks, with some of them still in the queue.
        let budget = Budget::default();
        if let Some(threads) = Outliner::start(budget) {
            let mut batch = batch(0);
            let chunks = batch.since(0);
            for _ in 0..100 {
                threads.send(&chunks[0]);
            }
            drop(threads);
            assert!(chunks.iter().all(|c| Arc::strong_count(c) == 2));
        }
    }
}
