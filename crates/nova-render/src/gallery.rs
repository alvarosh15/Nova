//! Images of a content stream decoded in other threads before they are drawn.
//!
//! What the operator `Do` is going to receive is looked for in the content, and in that of the forms
//! among them, together with the size that it will have. Nothing depends on finding everything, or
//! on being right: whoever needs an image that nobody has started, or not that way, loads it.

use crate::content::{Operand, Scanned, scan};
use crate::image::{Image, ImageData};
use crate::resources::ResourceLoader;
use nova_core::{Budget, Matrix, pool::default_threads};
use nova_parse::lexer::{is_regular, is_whitespace};
use nova_parse::{ObjRef, PdfDict, PdfDoc, PdfObj, PdfStream};
use std::collections::{HashMap, HashSet, VecDeque};
use std::io::{self, Read};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::{Builder, Scope};

/// Threads that decode images, if there are twice as many processors.
const LOADERS: usize = 4;
/// Bytes of images that may be waiting to be drawn before another one is started.
const MAX_WAITING_BYTES: usize = 96 << 20;
/// Stored bytes of the forms that are looked at, how many of them, and how deep.
const MAX_FORM_BYTES: u64 = 256 << 10;
const MAX_FORMS: usize = 64;
const MAX_FORM_DEPTH: usize = 4;
/// Bytes of a content that is read by pieces that are looked at.
const MAX_BYTES: usize = 4 << 20;
/// Saved graphics states that are followed.
const MAX_SAVED: usize = 1 << 10;
/// Bytes from which a token that has no end yet is not waited for.
const MAX_TOKEN: usize = 256;

/// An image and how many times its resolution has been halved.
pub(crate) type ImageKey = (ObjRef, u8);

/// Image that has been loaded, and the bytes that it was decoded from.
pub(crate) struct Loaded {
    pub(crate) image: Arc<Image>,
    pub(crate) decoded: usize,
}

enum Slot {
    Loading,
    /// `None` if it has to be loaded again by whoever needs it, or it already has it.
    Done(Option<Loaded>),
}

#[derive(Default)]
struct State {
    slots: HashMap<ImageKey, Slot>,
    queue: VecDeque<ImageKey>,
    /// Of the images that nobody has asked for yet.
    waiting_bytes: usize,
    loaders: usize,
    /// Whether nothing else will be added to the queue.
    is_complete: bool,
    /// Whether nobody will ask for any other image.
    is_closed: bool,
}

/// Images of the content stream that is running.
#[derive(Default)]
pub(crate) struct Gallery {
    state: Mutex<State>,
    changed: Condvar,
}

/// Where the images of a content stream are looked for.
#[derive(Clone, Copy)]
pub(crate) struct Search<'a> {
    pub(crate) doc: &'a PdfDoc,
    pub(crate) resources: &'a PdfDict,
    /// Matrix at the start of the content.
    pub(crate) ctm: Matrix,
    pub(crate) budget: Budget,
}

impl Search<'_> {
    /// Whether the content may draw images at all, and there is who loads them.
    fn is_worthwhile(&self) -> bool {
        let objects = self.doc.dict_get(self.resources, "XObject");
        let objects = objects.as_ref().ok().and_then(PdfObj::as_dict);
        objects.is_some_and(|objects| !objects.is_empty()) && default_threads() > 1
    }
}

/// Content stream to look at.
pub(crate) enum Content<'a> {
    Whole(&'a [u8]),
    /// Copied by a `Watched` while somebody else reads it.
    Pieces(Receiver<Vec<u8>>),
}

impl Gallery {
    /// Starts to load the images that `content` draws, except those in `known`. It has to be closed
    /// for the threads of `scope` to end soon.
    pub(crate) fn open<'scope, 'env: 'scope>(
        scope: &'scope Scope<'scope, 'env>,
        search: Search<'env>,
        content: Content<'env>,
        known: impl Iterator<Item = ImageKey>,
    ) -> Option<Arc<Self>> {
        if !search.is_worthwhile() {
            return None;
        }
        let gallery = Arc::new(Self::default());
        let known = known.map(|key| (key, Slot::Done(None)));
        gallery.lock().slots.extend(known);
        let looking = Arc::clone(&gallery);
        let look = move || {
            let mut look = Look {
                gallery: &looking,
                scope,
                search,
                loader: ResourceLoader::new(search.doc, search.budget),
                forms: HashSet::new(),
            };
            look.look(content, search.resources, search.ctm, 0);
            looking.lock().is_complete = true;
            looking.changed.notify_all();
        };
        let thread = Builder::new().name("nova-look".into());
        thread.spawn_scoped(scope, look).ok()?;
        Some(gallery)
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn wait<'a>(&self, state: MutexGuard<'a, State>) -> MutexGuard<'a, State> {
        let state = self.changed.wait(state);
        state.unwrap_or_else(PoisonError::into_inner)
    }

    /// Puts an image in the queue. `true` if there should be another thread for it.
    fn push(&self, key: ImageKey) -> bool {
        let mut state = self.lock();
        if state.slots.contains_key(&key) || state.queue.contains(&key) {
            return false;
        }
        state.queue.push_back(key);
        let is_short = state.loaders < LOADERS.min(default_threads() / 2).max(1);
        state.loaders += usize::from(is_short);
        drop(state);
        self.changed.notify_all();
        is_short
    }

    /// Loads images until there are no more.
    fn load(&self, search: Search<'_>) {
        /// Marks an image as done, also if loading it fails in any way.
        struct Loading<'a>(&'a Gallery, ImageKey, Option<Loaded>);
        impl Drop for Loading<'_> {
            fn drop(&mut self) {
                let loaded = self.2.take();
                let mut state = self.0.lock();
                state.waiting_bytes += loaded.as_ref().map_or(0, |l| l.image.byte_size());
                state.slots.insert(self.1, Slot::Done(loaded));
                drop(state);
                self.0.changed.notify_all();
            }
        }
        let doc = search.doc;
        let loader = ResourceLoader::new(doc, search.budget);
        while let Some(key) = self.next() {
            let mut loading = Loading(self, key, None);
            let before = loader.decoded();
            let object = doc.resolve_ref(key.0);
            let stream = object.as_ref().ok().and_then(|o| o.as_stream());
            let data = stream.map(ImageData::Stream);
            let image = data.and_then(|data| Image::load(&loader, data, None, key.1).ok());
            // The names of colour spaces are only known where it is drawn.
            let image = image.filter(|image| !image.needs_resources);
            loading.2 = image.map(|image| Loaded {
                image: Arc::new(image),
                decoded: loader.decoded() - before,
            });
        }
    }

    fn next(&self) -> Option<ImageKey> {
        let mut state = self.lock();
        loop {
            if state.is_closed || state.queue.is_empty() && state.is_complete {
                return None;
            }
            if state.waiting_bytes < MAX_WAITING_BYTES
                && let Some(key) = state.queue.pop_front()
            {
                state.slots.insert(key, Slot::Loading);
                return Some(key);
            }
            state = self.wait(state);
        }
    }

    /// The image `key`, as soon as it is loaded. `None` if the caller has to load it.
    pub(crate) fn take(&self, key: ImageKey) -> Option<Loaded> {
        let mut state = self.lock();
        while matches!(state.slots.get(&key), Some(Slot::Loading)) {
            state = self.wait(state);
        }
        // Nobody has to load it again.
        state.queue.retain(|k| *k != key);
        let Some(Slot::Done(loaded)) = state.slots.insert(key, Slot::Done(None)) else {
            return None;
        };
        state.waiting_bytes -= loaded.as_ref().map_or(0, |l| l.image.byte_size());
        drop(state);
        self.changed.notify_all();
        loaded
    }

    /// Lets the threads end.
    pub(crate) fn close(&self) {
        let mut state = self.lock();
        state.is_closed = true;
        state.queue.clear();
        drop(state);
        self.changed.notify_all();
    }
}

/// Search for the images of a content stream.
struct Look<'a, 'scope, 'env> {
    gallery: &'a Arc<Gallery>,
    scope: &'scope Scope<'scope, 'env>,
    search: Search<'env>,
    loader: ResourceLoader<'env>,
    /// Those that have been looked at.
    forms: HashSet<ObjRef>,
}

impl<'scope, 'env: 'scope> Look<'_, 'scope, 'env> {
    /// Puts the images that a content draws in the queue, and those of the forms among them.
    fn look(&mut self, content: Content<'_>, resources: &PdfDict, ctm: Matrix, depth: usize) {
        let Ok(objects) = self.search.doc.dict_get(resources, "XObject") else {
            return;
        };
        let mut tracker = Tracker::new(ctm);
        // The same object may be drawn in many places.
        let mut last = None;
        let mut draw = |name: &[u8], m: Matrix| {
            let object = objects.as_dict().and_then(|o| o.get(name));
            if let Some(key) = object.and_then(PdfObj::as_ref)
                && last.replace((key, [m.a, m.b, m.c, m.d])) != Some((key, [m.a, m.b, m.c, m.d]))
            {
                self.draw(key, resources, m, depth);
            }
            !self.gallery.lock().is_closed
        };
        match content {
            Content::Whole(text) => {
                tracker.read(text, false, &mut draw);
            }
            Content::Pieces(pieces) => {
                let mut text = Vec::new();
                for piece in pieces {
                    text.extend(piece);
                    match tracker.read(&text, true, &mut draw) {
                        Some(read) => text.drain(..read),
                        None => return,
                    };
                }
                tracker.read(&text, false, &mut draw);
            }
        }
    }

    fn draw(&mut self, key: ObjRef, resources: &PdfDict, ctm: Matrix, depth: usize) {
        let doc = self.search.doc;
        let Ok(object) = doc.resolve_ref(key) else {
            return;
        };
        // It may be hidden.
        let stream = object.as_stream().filter(|s| s.dict.get("OC").is_none());
        let Some(stream) = stream else {
            return;
        };
        let kind = doc.dict_get(&stream.dict, "Subtype").ok();
        match kind.as_ref().and_then(PdfObj::as_name) {
            Some(b"Image") => {
                self.push((key, Image::halvings(&self.loader, &stream.dict, ctm)));
            }
            Some(b"Form") if depth < MAX_FORM_DEPTH => {
                let ctm = self.loader.matrix(&stream.dict, "Matrix").concat(ctm);
                self.enter(key, stream, resources, ctm, depth);
            }
            _ => {}
        }
    }

    fn enter(
        &mut self,
        key: ObjRef,
        form: &PdfStream,
        resources: &PdfDict,
        ctm: Matrix,
        depth: usize,
    ) {
        if form.data_len > MAX_FORM_BYTES
            || self.forms.len() >= MAX_FORMS
            || !self.forms.insert(key)
        {
            return;
        }
        let doc = self.search.doc;
        let own = doc.dict_get(&form.dict, "Resources").ok();
        let resources = own.as_ref().and_then(PdfObj::as_dict).unwrap_or(resources);
        if let Ok(content) = doc.stream_decoded_bytes(form) {
            self.look(Content::Whole(&content), resources, ctm, depth + 1);
        }
    }

    fn push(&self, key: ImageKey) {
        if self.gallery.push(key) {
            let (gallery, search) = (Arc::clone(self.gallery), self.search);
            let thread = Builder::new().name("nova-image".into());
            // Without it, whoever needs the images loads them.
            let _ = thread.spawn_scoped(self.scope, move || gallery.load(search));
        }
    }
}

/// The only operators of a content stream that tell where external objects are drawn.
struct Tracker {
    ctm: Matrix,
    saved: Vec<Matrix>,
}

impl Tracker {
    fn new(ctm: Matrix) -> Self {
        Self {
            ctm,
            saved: Vec::new(),
        }
    }

    /// Calls `draw` with the name of each object that `text` draws, and the matrix that it does it
    /// with, for as long as it returns `true`. With `more`, the text goes on. Returns how much has
    /// been read of it, up to the last operator, or `None` if it has been stopped.
    ///
    /// Anything out of the ordinary is skipped as if it was not there.
    fn read(
        &mut self,
        text: &[u8],
        more: bool,
        mut draw: impl FnMut(&[u8], Matrix) -> bool,
    ) -> Option<usize> {
        let (mut at, mut read) = (0, 0);
        let (mut numbers, mut count) = ([0.0; 6], 0);
        let mut name = None;
        loop {
            let Some((scanned, next)) = scan(text, at) else {
                let rest = &text[at..];
                let start = rest.iter().position(|b| !is_whitespace(*b));
                let rest = &rest[start.unwrap_or(rest.len())..];
                if rest.is_empty() || more && rest.len() < MAX_TOKEN {
                    return Some(read);
                }
                at = text.len() - rest.len();
                let length = rest.iter().take_while(|b| is_regular(**b)).count();
                // A content may end with an operator.
                if !more && length == rest.len() && rest == b"Do" {
                    let _ = name.is_none_or(|name| draw(name, self.ctm));
                }
                at += length.max(1);
                continue;
            };
            at = next;
            match scanned {
                Scanned::Operand(Operand::Number(v)) => {
                    numbers.rotate_left(1);
                    numbers[5] = v;
                    count += 1;
                    continue;
                }
                Scanned::Operand(Operand::Name(n)) => {
                    name = Some(n);
                    continue;
                }
                Scanned::Operand(_) => continue,
                Scanned::Operator(b"q") if self.saved.len() < MAX_SAVED => {
                    self.saved.push(self.ctm);
                }
                Scanned::Operator(b"Q") => self.ctm = self.saved.pop().unwrap_or(self.ctm),
                Scanned::Operator(b"cm") if count >= 6 => {
                    let [a, b, c, d, e, f] = numbers;
                    self.ctm = Matrix::new(a, b, c, d, e, f).concat(self.ctm);
                }
                Scanned::Operator(b"Do") => {
                    if name.is_some_and(|name| !draw(name, self.ctm)) {
                        return None;
                    }
                }
                Scanned::Operator(_) => {}
            }
            (name, count, read) = (None, 0, at);
        }
    }
}

/// Reader of a content stream that copies what it reads for a `Gallery`.
pub(crate) struct Watched<R> {
    source: R,
    /// Who wants it, and how much more.
    copy: Option<(Sender<Vec<u8>>, usize)>,
}

impl<R: Read> Watched<R> {
    /// Without a copy if nothing in the `search` would be loaded.
    pub(crate) fn new<'a>(source: R, search: &Search<'_>) -> (Self, Content<'a>) {
        if !search.is_worthwhile() {
            return (Self { source, copy: None }, Content::Whole(&[]));
        }
        let (copy, pieces) = channel();
        let copy = Some((copy, MAX_BYTES));
        (Self { source, copy }, Content::Pieces(pieces))
    }
}

impl<R: Read> Read for Watched<R> {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        let n = self.source.read(out)?;
        if let Some((copy, wanted)) = &mut self.copy {
            let piece = &out[..n.min(*wanted)];
            *wanted -= piece.len();
            let is_lost = !piece.is_empty() && copy.send(piece.to_vec()).is_err();
            if is_lost || *wanted == 0 {
                self.copy = None;
            }
        }
        Ok(n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What a content draws, read in pieces of some size.
    fn drawn(content: &str, size: usize) -> Vec<(String, [f64; 6])> {
        let mut tracker = Tracker::new(Matrix::new(2.0, 0.0, 0.0, -2.0, 0.0, 100.0));
        let mut found = Vec::new();
        let mut draw = |name: &[u8], m: Matrix| {
            let name = String::from_utf8(name.to_vec()).unwrap();
            found.push((name, [m.a, m.b, m.c, m.d, m.e, m.f]));
            true
        };
        let mut text = Vec::new();
        for piece in content.as_bytes().chunks(size) {
            text.extend(piece);
            let read = tracker.read(&text, true, &mut draw).unwrap();
            text.drain(..read);
        }
        tracker.read(&text, false, &mut draw);
        found
    }

    #[test]
    fn objects_are_found_with_their_matrix() {
        let content = "/Im0 Do q 3 0 0 4 5 6 cm/Im1 Do q 1 1 1 0 0 0 cm /Im2 Do Q\r\n/G gs/Im3  Do\n\
                       Q /Im4 Do(/A Do)Tj [(/B) 3]TJ <</C /D>> /E Dot /F DoX Do /Im#35 Do Q /Im6 Do";
        let page = [2.0, 0.0, 0.0, -2.0, 0.0, 100.0];
        let inner = [6.0, 0.0, 0.0, -8.0, 10.0, 88.0];
        let expected = [
            ("Im0", page),
            ("Im1", inner),
            ("Im2", [6.0, -8.0, 6.0, 0.0, 10.0, 88.0]),
            ("Im3", inner),
            ("Im4", page),
            ("Im6", page),
        ]
        .map(|(name, m)| (name.to_owned(), m));
        for size in [1, 2, 7, 64, 1000] {
            let found = drawn(content, size);
            assert_eq!(found, expected, "{size} bytes at a time");
        }
        assert!(drawn("", 1).is_empty() && drawn("Do", 1).is_empty());
    }

    #[test]
    fn nonsense_takes_little_time() {
        for text in ["1", "(", "/", "/a", "<", "q ", "q(", "\\", "x", "[/A Do"] {
            let start = std::time::Instant::now();
            drawn(&text.repeat(1 << 18), 1 << 13);
            assert!(start.elapsed().as_secs() < 5, "{text}");
        }
    }

    #[test]
    fn a_watched_reader_reads_the_same() {
        let content: Vec<u8> = (0..MAX_BYTES + 1000).map(|i| (i % 251) as u8).collect();
        let (copy, pieces) = channel();
        let mut watched = Watched {
            source: &content[..],
            copy: Some((copy, MAX_BYTES)),
        };
        // Reading nothing is not the end.
        assert_eq!(watched.read(&mut []).unwrap(), 0);
        let mut read = Vec::new();
        watched.read_to_end(&mut read).unwrap();
        assert!(read == content);
        let copied: Vec<u8> = pieces.try_iter().flatten().collect();
        assert!(copied == content[..MAX_BYTES]);
    }
}
