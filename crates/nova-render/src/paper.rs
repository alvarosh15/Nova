//! White paper that is made in another thread while the content of the page is interpreted.

use nova_core::pool::default_threads;
use nova_core::{NovaError, NovaResult, Pixmap};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{Builder, JoinHandle};

/// Bytes for which another thread is worth it.
const MIN_BYTES: usize = 1 << 20;

/// Bytes that are whitened before checking whether somebody waits for them.
const STEP: usize = 1 << 18;

/// Image on which a page will be printed. Its thread ends when this is dropped, at the latest.
pub(crate) struct Paper {
    width: usize,
    height: usize,
    is_wanted: Arc<AtomicBool>,
    thread: Option<JoinHandle<(Vec<u8>, usize)>>,
    /// Recycled RGB buffer from a previous page in the same session, avoiding `mmap`/page-faults
    /// and thread spawning.
    recycled: Option<Vec<u8>>,
}

impl Paper {
    #[cfg(test)]
    pub(crate) fn new(width: usize, height: usize, max_bytes: usize) -> Self {
        Self::with_recycled(width, height, max_bytes, None)
    }

    pub(crate) fn with_recycled(
        width: usize,
        height: usize,
        max_bytes: usize,
        recycled: Option<Vec<u8>>,
    ) -> Self {
        let bytes = width.saturating_mul(height).saturating_mul(3);
        let is_wanted = Arc::new(AtomicBool::new(false));
        if let Some(mut rgb) = recycled
            && bytes <= max_bytes
        {
            rgb.resize(bytes, 0);
            return Self {
                width,
                height,
                is_wanted,
                thread: None,
                recycled: Some(rgb),
            };
        }
        let is_worth = (MIN_BYTES..=max_bytes).contains(&bytes) && default_threads() > 1;
        let thread = is_worth.then(|| {
            let is_wanted = Arc::clone(&is_wanted);
            let whiten = move || {
                let mut rgb = vec![0; bytes];
                let mut white = 0;
                for part in rgb.chunks_mut(STEP) {
                    if is_wanted.load(Ordering::Relaxed) {
                        break;
                    }
                    part.fill(u8::MAX);
                    white += part.len();
                }
                (rgb, white)
            };
            let thread = Builder::new().name("nova-paper".into());
            thread.spawn(whiten).ok()
        });
        Self {
            width,
            height,
            is_wanted,
            thread: thread.flatten(),
            recycled: None,
        }
    }

    #[cfg(test)]
    pub(crate) fn made(width: usize, height: usize, white: usize) -> Self {
        let mut rgb = vec![0; width * height * 3];
        rgb[..white].fill(u8::MAX);
        Self {
            width,
            height,
            is_wanted: Arc::default(),
            thread: Some(std::thread::spawn(move || (rgb, white))),
            recycled: None,
        }
    }

    /// The image, and how many of its bytes are already white. The rest are zero.
    pub(crate) fn take(mut self, max_bytes: usize) -> NovaResult<(Pixmap, usize)> {
        let bytes = self.width.saturating_mul(self.height).saturating_mul(3);
        if bytes > max_bytes {
            return Err(NovaError::LimitExceeded("page image too large".into()));
        }
        if let Some(rgb) = self.recycled.take() {
            return Ok((
                Pixmap {
                    width: self.width as u32,
                    height: self.height as u32,
                    rgb,
                },
                0,
            ));
        }
        self.is_wanted.store(true, Ordering::Relaxed);
        let made = self.thread.take().and_then(|thread| thread.join().ok());
        // Zeroed memory is only touched when it is written, which many threads can do at a time.
        let (rgb, white) = made.unwrap_or_else(|| (vec![0; bytes], 0));
        let pixmap = Pixmap {
            width: self.width as u32,
            height: self.height as u32,
            rgb,
        };
        Ok((pixmap, white))
    }
}

impl Drop for Paper {
    fn drop(&mut self) {
        self.is_wanted.store(true, Ordering::Relaxed);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn white_bytes_come_first() {
        for (width, height) in [(0, 0), (30, 20), (1000, 700), (3000, 2000)] {
            let paper = Paper::new(width, height, usize::MAX);
            let (pixmap, white) = paper.take(usize::MAX).unwrap();
            assert_eq!((pixmap.width, pixmap.height), (width as u32, height as u32));
            assert_eq!(pixmap.rgb.len(), width * height * 3);
            let (done, rest) = pixmap.rgb.split_at(white);
            assert!(done.iter().all(|b| *b == u8::MAX));
            assert!(rest.iter().all(|b| *b == 0));
        }
    }

    #[test]
    fn it_does_not_exceed_the_limit() {
        let paper = Paper::new(3000, 2000, 1 << 20);
        assert!(paper.thread.is_none());
        assert!(matches!(
            paper.take(1 << 20),
            Err(NovaError::LimitExceeded(_))
        ));
    }

    #[test]
    fn its_thread_ends_with_it() {
        let paper = Paper::new(3000, 2000, usize::MAX);
        let is_wanted = Arc::clone(&paper.is_wanted);
        drop(paper);
        assert_eq!(Arc::strong_count(&is_wanted), 1);
    }
}
