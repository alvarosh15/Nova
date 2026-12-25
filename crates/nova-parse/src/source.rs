//! Random-access byte source. Opening a file only queries its length: data is read on demand.

use nova_core::{Budget, NovaError, NovaResult};
use std::fs::File;
use std::io::{self, Read};
use std::ops::Deref;
use std::path::Path;
use std::sync::{Arc, Mutex, PoisonError};

const BLOCK_SIZE: u64 = 64 * 1024;
const CACHE_SETS: u64 = 64;

/// A PDF file, either fully in memory or on disk.
pub struct PdfSource {
    inner: Inner,
    len: u64,
    max_read: usize,
}

enum Inner {
    InMemory(Arc<[u8]>),
    File {
        file: RandomFile,
        blocks: BlockCache,
    },
}

impl PdfSource {
    pub fn open(path: impl AsRef<Path>, budget: &Budget) -> NovaResult<Self> {
        Self::from_file(File::open(path)?, budget)
    }

    pub fn from_file(file: File, budget: &Budget) -> NovaResult<Self> {
        let len = file.metadata()?.len();
        Ok(Self {
            inner: Inner::File {
                file: RandomFile::new(file),
                blocks: BlockCache::default(),
            },
            len,
            max_read: budget.max_memory_bytes,
        })
    }

    pub fn from_bytes(bytes: impl Into<Arc<[u8]>>, budget: &Budget) -> Self {
        let bytes = bytes.into();
        Self {
            len: bytes.len() as u64,
            inner: Inner::InMemory(bytes),
            max_read: budget.max_memory_bytes,
        }
    }

    pub fn len(&self) -> u64 {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Reads exactly `len` bytes at `offset`.
    ///
    /// Fails without allocating when `len` exceeds the memory budget or the range is not fully
    /// inside the file.
    pub fn read_range(&self, offset: u64, len: usize) -> NovaResult<Vec<u8>> {
        self.check_read(len)?;
        if offset
            .checked_add(len as u64)
            .is_none_or(|end| end > self.len)
        {
            return Err(NovaError::Parse(format!(
                "read of {len} bytes at offset {offset} is outside the file ({} bytes)",
                self.len
            )));
        }
        match &self.inner {
            Inner::InMemory(bytes) => {
                let start = offset as usize;
                Ok(bytes[start..start + len].to_vec())
            }
            Inner::File { file, .. } => {
                let mut out = vec![0u8; len];
                file.read_exact_at(&mut out, offset)?;
                Ok(out)
            }
        }
    }

    fn check_read(&self, len: usize) -> NovaResult<()> {
        if len > self.max_read {
            return Err(NovaError::LimitExceeded(format!(
                "read of {len} bytes exceeds memory budget of {}",
                self.max_read
            )));
        }
        Ok(())
    }

    /// Bytes starting at `offset`: at least `min_len` of them, or everything up to the end of the
    /// file when fewer remain. May return more than requested, whatever is available for free.
    pub(crate) fn window(&self, offset: u64, min_len: usize) -> NovaResult<Window<'_>> {
        if offset >= self.len {
            return Ok(Window {
                repr: Repr::Borrowed(&[]),
                at_eof: true,
            });
        }
        match &self.inner {
            Inner::InMemory(bytes) => Ok(Window {
                repr: Repr::Borrowed(&bytes[offset as usize..]),
                at_eof: true,
            }),
            Inner::File { file, blocks } => {
                let need = (min_len.max(1) as u64).min(self.len - offset);
                let index = offset / BLOCK_SIZE;
                let block_start = index * BLOCK_SIZE;
                let block_end = (block_start + BLOCK_SIZE).min(self.len);
                if offset + need <= block_end {
                    let block = blocks.get(index, || {
                        let mut data = vec![0u8; (block_end - block_start) as usize];
                        file.read_exact_at(&mut data, block_start)?;
                        Ok(data)
                    })?;
                    return Ok(Window {
                        repr: Repr::Block(block, (offset - block_start) as usize),
                        at_eof: block_end == self.len,
                    });
                }
                let need_len = usize::try_from(need)
                    .map_err(|_| NovaError::LimitExceeded("read window too large".into()))?;
                self.check_read(need_len)?;
                let mut data = vec![0u8; need_len];
                file.read_exact_at(&mut data, offset)?;
                Ok(Window {
                    repr: Repr::Owned(data),
                    at_eof: offset + need == self.len,
                })
            }
        }
    }

    /// Offset of the first occurrence of `needle` in `[from, limit)`, reading in bounded chunks.
    pub(crate) fn find(&self, needle: &[u8], from: u64, limit: u64) -> NovaResult<Option<u64>> {
        const CHUNK: usize = 1024 * 1024;
        let limit = limit.min(self.len);
        let overlap = needle.len().saturating_sub(1);
        let mut pos = from;
        while pos + (needle.len() as u64) <= limit {
            let window = self.window(pos, CHUNK + overlap)?;
            let usable = window
                .len()
                .min(usize::try_from(limit - pos).unwrap_or(usize::MAX));
            if let Some(i) = find_bytes(&window[..usable], needle) {
                return Ok(Some(pos + i as u64));
            }
            pos += (usable - overlap.min(usable - 1)) as u64;
        }
        Ok(None)
    }
}

impl std::fmt::Debug for PdfSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let kind = match self.inner {
            Inner::InMemory(_) => "memory",
            Inner::File { .. } => "file",
        };
        write!(f, "PdfSource({kind}, {} bytes)", self.len)
    }
}

/// Borrowed or cached view of part of a [`PdfSource`].
pub(crate) struct Window<'a> {
    repr: Repr<'a>,
    at_eof: bool,
}

enum Repr<'a> {
    Borrowed(&'a [u8]),
    Block(Arc<Vec<u8>>, usize),
    Owned(Vec<u8>),
}

impl Window<'_> {
    /// Whether the view reaches the end of the file.
    pub(crate) fn at_eof(&self) -> bool {
        self.at_eof
    }
}

impl Deref for Window<'_> {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        match &self.repr {
            Repr::Borrowed(b) => b,
            Repr::Block(b, start) => &b[*start..],
            Repr::Owned(b) => b,
        }
    }
}

type BlockSlot = Option<(u64, Arc<Vec<u8>>)>;

/// Two-way set-associative cache of aligned file blocks (at most 8 MiB).
#[derive(Default)]
struct BlockCache {
    sets: Mutex<Vec<[BlockSlot; 2]>>,
}

impl BlockCache {
    fn get(
        &self,
        index: u64,
        load: impl FnOnce() -> NovaResult<Vec<u8>>,
    ) -> NovaResult<Arc<Vec<u8>>> {
        let set = (index % CACHE_SETS) as usize;
        {
            let mut sets = self.sets.lock().unwrap_or_else(PoisonError::into_inner);
            if sets.is_empty() {
                sets.resize_with(CACHE_SETS as usize, Default::default);
            }
            let ways = &mut sets[set];
            if let Some((i, block)) = &ways[0]
                && *i == index
            {
                return Ok(Arc::clone(block));
            }
            if let Some((i, block)) = &ways[1]
                && *i == index
            {
                let block = Arc::clone(block);
                ways.swap(0, 1); // way 0 is the most recently used
                return Ok(block);
            }
        }
        // Read outside the lock so other threads are not serialized behind the disk.
        let block = Arc::new(load()?);
        let mut sets = self.sets.lock().unwrap_or_else(PoisonError::into_inner);
        let ways = &mut sets[set];
        ways.swap(0, 1);
        ways[0] = Some((index, Arc::clone(&block)));
        Ok(block)
    }
}

#[cfg(unix)]
struct RandomFile(File);

#[cfg(unix)]
impl RandomFile {
    fn new(file: File) -> Self {
        Self(file)
    }

    fn read_exact_at(&self, buf: &mut [u8], offset: u64) -> io::Result<()> {
        use std::os::unix::fs::FileExt;
        self.0.read_exact_at(buf, offset)
    }
}

#[cfg(not(unix))]
struct RandomFile(Mutex<File>);

#[cfg(not(unix))]
impl RandomFile {
    fn new(file: File) -> Self {
        Self(Mutex::new(file))
    }

    fn read_exact_at(&self, buf: &mut [u8], offset: u64) -> io::Result<()> {
        use std::io::{Seek, SeekFrom};
        let mut file = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        file.seek(SeekFrom::Start(offset))?;
        file.read_exact(buf)
    }
}

/// Incremental reader over a byte range, for streams too large to hold in memory.
pub struct StreamReader<'a> {
    source: &'a PdfSource,
    pos: u64,
    end: u64,
}

impl<'a> StreamReader<'a> {
    pub(crate) fn new(source: &'a PdfSource, offset: u64, len: u64) -> Self {
        let end = offset.saturating_add(len).min(source.len);
        Self {
            source,
            pos: offset.min(end),
            end,
        }
    }

    /// Bytes not yet read.
    pub fn remaining(&self) -> u64 {
        self.end - self.pos
    }
}

impl Read for StreamReader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = usize::try_from(self.remaining())
            .unwrap_or(usize::MAX)
            .min(buf.len());
        match &self.source.inner {
            Inner::InMemory(bytes) => {
                let start = self.pos as usize;
                buf[..n].copy_from_slice(&bytes[start..start + n]);
            }
            Inner::File { file, .. } => file.read_exact_at(&mut buf[..n], self.pos)?,
        }
        self.pos += n as u64;
        Ok(n)
    }
}

/// First occurrence of `needle` in `haystack` (Boyer-Moore-Horspool).
pub(crate) fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    let m = needle.len();
    if m == 0 || m > 255 || haystack.len() < m {
        return None;
    }
    let mut shift = [m as u8; 256];
    for (i, &b) in needle[..m - 1].iter().enumerate() {
        shift[b as usize] = (m - 1 - i) as u8;
    }
    let last = needle[m - 1];
    let mut end = m - 1;
    while let Some(&b) = haystack.get(end) {
        if b == last && &haystack[end + 1 - m..=end] == needle {
            return Some(end + 1 - m);
        }
        end += shift[b as usize] as usize;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Temporary file removed on drop.
    struct TempFile(std::path::PathBuf);

    impl TempFile {
        fn new(tag: &str, bytes: &[u8]) -> Self {
            let path = std::env::temp_dir().join(format!("nova-src-{}-{tag}", std::process::id()));
            std::fs::write(&path, bytes).unwrap();
            Self(path)
        }
    }

    impl Drop for TempFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    #[test]
    fn file_and_memory_agree() {
        let data: Vec<u8> = (0..300_000u32).map(|i| (i * 7 % 251) as u8).collect();
        let tmp = TempFile::new("agree", &data);
        let budget = Budget::default();
        let file = PdfSource::open(&tmp.0, &budget).unwrap();
        let mem = PdfSource::from_bytes(data.clone(), &budget);
        assert_eq!(file.len(), mem.len());
        for (off, len) in [
            (0u64, 10usize),
            (65_530, 20),
            (100, 200_000),
            (299_999, 1),
            (300_000, 0),
        ] {
            let want = &data[off as usize..off as usize + len];
            assert_eq!(file.read_range(off, len).unwrap(), want);
            assert_eq!(mem.read_range(off, len).unwrap(), want);
            for src in [&file, &mem] {
                let w = src.window(off, len).unwrap();
                assert!(w.len() >= len);
                assert_eq!(&w[..len], want);
            }
        }
        let mut all = Vec::new();
        StreamReader::new(&file, 5, 250_000)
            .read_to_end(&mut all)
            .unwrap();
        assert_eq!(all, &data[5..250_005]);
    }

    #[test]
    fn read_range_rejects_out_of_bounds_and_budget() {
        let budget = Budget {
            max_memory_bytes: 8,
            ..Budget::default()
        };
        let src = PdfSource::from_bytes(vec![0u8; 32], &budget);
        assert!(matches!(
            src.read_range(0, 9),
            Err(NovaError::LimitExceeded(_))
        ));
        assert!(matches!(src.read_range(30, 4), Err(NovaError::Parse(_))));
        assert!(matches!(
            src.read_range(u64::MAX, 4),
            Err(NovaError::Parse(_))
        ));
        assert_eq!(src.read_range(24, 8).unwrap().len(), 8);
    }

    #[test]
    fn find_crosses_chunk_boundaries() {
        for at in [0usize, 1_048_570, 1_048_576, 2_097_150, 2_200_000 - 9] {
            let mut data = vec![b'e'; 2_200_000];
            data[at..at + 9].copy_from_slice(b"endstream");
            let tmp = TempFile::new("find", &data);
            let file = PdfSource::open(&tmp.0, &Budget::default()).unwrap();
            assert_eq!(
                file.find(b"endstream", 0, u64::MAX).unwrap(),
                Some(at as u64)
            );
            assert_eq!(
                file.find(b"endstream", at as u64 + 1, u64::MAX).unwrap(),
                None
            );
            assert_eq!(file.find(b"endstream", 0, at as u64 + 8).unwrap(), None);
        }
    }

    #[test]
    fn find_bytes_matches_naive_search() {
        let hay = b"abababcababcababd";
        for needle in [&b"ababd"[..], b"a", b"abc", b"zz", b"cababc"] {
            let naive = hay.windows(needle.len()).position(|w| w == needle);
            assert_eq!(find_bytes(hay, needle), naive);
        }
    }
}
