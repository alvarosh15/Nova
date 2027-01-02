//! Document access: opening, object resolution and stream data.

use crate::cache::GenCache;
use crate::crypt::{DocSecurity, SecurityState};
use crate::decode::StreamDecoder;
use crate::lexer::{Lexer, parse_error};
use crate::loader::{Loader, Located, Miss};
use crate::object::{ObjRef, PdfDict, PdfObj, PdfStream};
use crate::pages::PageTree;
use crate::source::{PdfSource, StreamReader};
use crate::xref::XrefTable;
use nova_core::{Budget, NovaError, NovaResult};
use std::collections::HashSet;
use std::io;
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

const MAX_OBJECT_CACHE: usize = 128 * 1024 * 1024;

/// An open PDF document. All methods take `&self` and may be called from several threads.
///
/// Opening reads only the cross-reference information, the catalog and the page tree root.
pub struct PdfDoc {
    pub(crate) loader: Loader,
    table: XrefTable,
    /// Table rebuilt by scanning the file, created the first time `table` proves wrong.
    /// `Some(None)` when there is nothing better than `table`.
    rebuilt: OnceLock<Option<XrefTable>>,
    objects: Mutex<GenCache<ObjRef, Cached>>,
    catalog: PdfDict,
    pub(crate) pages: Mutex<PageTree>,
}

#[derive(Clone)]
enum Cached {
    Object(Arc<PdfObj>),
    /// Failures are remembered too, so hostile files cannot make us retry them forever.
    Failed(Arc<NovaError>),
}

impl PdfDoc {
    /// Opens a file without loading it into memory.
    pub fn open(
        path: impl AsRef<Path>,
        decoder: Arc<dyn StreamDecoder>,
        budget: Budget,
    ) -> NovaResult<Self> {
        Self::from_source(PdfSource::open(path, &budget)?, decoder, budget)
    }

    pub fn from_bytes(
        bytes: impl Into<Arc<[u8]>>,
        decoder: Arc<dyn StreamDecoder>,
        budget: Budget,
    ) -> NovaResult<Self> {
        Self::from_source(PdfSource::from_bytes(bytes, &budget), decoder, budget)
    }

    pub fn from_source(
        source: PdfSource,
        decoder: Arc<dyn StreamDecoder>,
        budget: Budget,
    ) -> NovaResult<Self> {
        let mut doc = Self {
            loader: Loader::new(source, decoder, budget),
            table: XrefTable::default(),
            rebuilt: OnceLock::new(),
            objects: Mutex::new(GenCache::new(
                (budget.max_memory_bytes / 8).min(MAX_OBJECT_CACHE),
            )),
            catalog: PdfDict::new(),
            pages: Mutex::new(PageTree::default()),
        };
        let first_error = match doc.open_with_startxref() {
            Ok(()) => return Ok(doc),
            Err(e @ NovaError::Io(_)) => return Err(e),
            Err(e) => e,
        };
        // Damaged structure: rely only on a scan of the file.
        let rebuilt = match doc.rebuilt.take() {
            Some(table) => table,
            None => doc.loader.rebuild_xref().ok(),
        };
        let Some(table) = rebuilt else {
            return Err(first_error);
        };
        match doc.adopt(table, true) {
            Ok(()) => Ok(doc),
            Err(_) => Err(first_error),
        }
    }

    fn open_with_startxref(&mut self) -> NovaResult<()> {
        let start = self.loader.find_startxref()?;
        let result = self
            .loader
            .read_xref(start, 0)
            .and_then(|t| self.adopt(t, false));
        match result {
            // Offsets may count from the header instead of from the start of the file (§7.5.2).
            Err(e) if !matches!(e, NovaError::Io(_)) => {
                let header = self.loader.header_offset()?;
                if header == 0 {
                    return Err(e);
                }
                self.loader
                    .read_xref(start, header)
                    .and_then(|t| self.adopt(t, false))
                    .map_err(|_| e)
            }
            other => other,
        }
    }

    /// Switches to `table` if it leads to a catalog with a page tree.
    fn adopt(&mut self, table: XrefTable, is_rebuilt: bool) -> NovaResult<()> {
        self.table = table;
        self.loader.set_security(SecurityState::None);
        self.objects = Mutex::new(GenCache::new(
            (self.loader.budget.max_memory_bytes / 8).min(MAX_OBJECT_CACHE),
        ));
        if is_rebuilt {
            self.rebuilt = OnceLock::from(None);
        }
        // Authenticate `/Encrypt` (if present) before resolving `/Root`, then clear cached
        // pre-auth objects so everything downstream is decrypted cleanly.
        let sec_state = DocSecurity::from_doc(self)?;
        let active = matches!(sec_state, SecurityState::Active(_));
        if !matches!(sec_state, SecurityState::None) {
            self.loader.set_security(sec_state);
            if active {
                self.objects = Mutex::new(GenCache::new(
                    (self.loader.budget.max_memory_bytes / 8).min(MAX_OBJECT_CACHE),
                ));
            }
        }
        let root = self
            .table
            .trailer
            .get(b"Root")
            .ok_or_else(|| parse_error("trailer without /Root"))?;
        let root = self.resolve(root)?;
        let PdfObj::Dict(catalog) = root else {
            return Err(parse_error("document catalog is not a dictionary"));
        };
        let pages = catalog
            .get(b"Pages")
            .ok_or_else(|| parse_error("catalog without /Pages"))?;
        let tree = PageTree::new(self, pages)?;
        self.pages = Mutex::new(tree);
        self.catalog = catalog;
        Ok(())
    }

    pub fn budget(&self) -> &Budget {
        &self.loader.budget
    }

    pub fn source(&self) -> &PdfSource {
        &self.loader.source
    }

    /// Trailer dictionary (§7.5.5).
    pub fn trailer(&self) -> &PdfDict {
        self.table.trailer()
    }

    /// Document catalog (§7.7.2).
    pub fn catalog(&self) -> &PdfDict {
        &self.catalog
    }

    /// Reports the presence of the trailer `/Encrypt` key (§7.6). Authenticated
    /// documents decrypt strings and streams on access. A malformed entry can
    /// still be present when the document was recovered without decryption.
    pub fn is_encrypted(&self) -> bool {
        self.trailer().contains_key(b"Encrypt")
    }

    /// Upper bound of the number of indirect objects.
    pub fn object_count(&self) -> u64 {
        self.table.entry_count()
    }

    pub(crate) fn primary_table(&self) -> &XrefTable {
        &self.table
    }

    fn rebuilt_table(&self) -> Option<&XrefTable> {
        self.rebuilt
            .get_or_init(|| self.loader.rebuild_xref().ok())
            .as_ref()
    }

    /// Runs `attempt` with the file's own table and, if that turns out to be wrong for this
    /// object, with one rebuilt from a scan. `None` is the null object.
    fn with_tables<T>(
        &self,
        attempt: &mut dyn FnMut(&XrefTable) -> Located<T>,
    ) -> NovaResult<Option<T>> {
        let error = match attempt(&self.table) {
            Ok(None) if self.table.incomplete => None,
            Ok(found) => return Ok(found),
            Err(Miss::Fail(e)) => return Err(e),
            Err(Miss::BadXref(e)) => Some(e),
        };
        match (self.rebuilt_table(), error) {
            (Some(table), _) => attempt(table).map_err(Miss::into_error),
            (None, None) => Ok(None),
            (None, Some(e)) => Err(e),
        }
    }

    /// Gives `f` a lexer at the body of object `r`. `f` may run several times.
    pub(crate) fn with_object<T>(
        &self,
        r: ObjRef,
        f: &mut dyn FnMut(&mut Lexer<'_>) -> NovaResult<T>,
    ) -> NovaResult<Option<T>> {
        self.with_tables(&mut |table| {
            self.loader
                .with_object(table, r, true, &mut |lexer, _| f(lexer))
        })
    }

    /// Reads an object bypassing the object cache.
    pub(crate) fn load_uncached(&self, r: ObjRef) -> NovaResult<(PdfObj, usize)> {
        let found = self.with_tables(&mut |table| self.loader.load(table, r, true))?;
        Ok(found.unwrap_or((PdfObj::Null, 0)))
    }

    /// Indirect object `r`, shared with the cache. Undefined objects are null (§7.3.10).
    pub fn get_shared(&self, r: ObjRef) -> NovaResult<Arc<PdfObj>> {
        let lock = || self.objects.lock().unwrap_or_else(PoisonError::into_inner);
        let cached = lock().get(&r);
        match cached {
            Some(Cached::Object(object)) => return Ok(object),
            Some(Cached::Failed(e)) => return Err(copy_error(&e)),
            None => {}
        }
        match self.load_uncached(r) {
            Ok((object, weight)) => {
                let object = Arc::new(object);
                lock().insert(
                    r,
                    Cached::Object(Arc::clone(&object)),
                    weight.saturating_add(128),
                );
                Ok(object)
            }
            Err(e @ NovaError::Io(_)) => Err(e), // possibly transient
            Err(e) => {
                lock().insert(r, Cached::Failed(Arc::new(copy_error(&e))), 256);
                Err(e)
            }
        }
    }

    /// Copy of indirect object `r`. Prefer [`PdfDoc::get_shared`] for large arrays.
    pub fn get_object(&self, r: ObjRef) -> NovaResult<PdfObj> {
        Ok((*self.get_shared(r)?).clone())
    }

    /// Follows indirect references until a direct object. Fails on circular chains.
    pub fn resolve(&self, obj: &PdfObj) -> NovaResult<PdfObj> {
        match obj {
            PdfObj::Ref(r) => Ok((*self.resolve_ref(*r)?).clone()),
            direct => Ok(direct.clone()),
        }
    }

    /// Like [`PdfDoc::resolve`] for a reference, without copying the object.
    pub fn resolve_ref(&self, r: ObjRef) -> NovaResult<Arc<PdfObj>> {
        let mut current = r;
        let mut seen = HashSet::new();
        loop {
            let object = self.get_shared(current)?;
            let PdfObj::Ref(next) = *object else {
                return Ok(object);
            };
            if !seen.insert(current) || next == current {
                return Err(parse_error(format!("circular reference through {current}")));
            }
            if seen.len() > self.loader.budget.max_recursion_depth {
                return Err(NovaError::LimitExceeded(
                    "chain of references too long".into(),
                ));
            }
            current = next;
        }
    }

    /// Resolved value of `dict[key]`, or null if absent.
    pub fn dict_get(&self, dict: &PdfDict, key: impl AsRef<[u8]>) -> NovaResult<PdfObj> {
        dict.get(key)
            .map_or(Ok(PdfObj::Null), |value| self.resolve(value))
    }

    /// Stream data as stored in the file, bounded by `budget.max_memory_bytes`.
    pub fn stream_raw_bytes(&self, stream: &PdfStream) -> NovaResult<Vec<u8>> {
        self.loader.raw_bytes(stream)
    }

    /// Incremental reader over the stored stream data, for streams too large for memory.
    pub fn stream_raw_reader(&self, stream: &PdfStream) -> StreamReader<'_> {
        StreamReader::new(&self.loader.source, stream.data_offset, stream.data_len)
    }

    /// Stream data after applying all its `/Filter`s, bounded by
    /// `budget.max_stream_output_bytes`.
    pub fn stream_decoded_bytes(&self, stream: &PdfStream) -> NovaResult<Vec<u8>> {
        self.loader.decode(stream, &|o| self.resolve(o), 0)
    }
}

impl std::fmt::Debug for PdfDoc {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PdfDoc")
            .field("source", &self.loader.source)
            .field("trailer", self.trailer())
            .finish_non_exhaustive()
    }
}

/// `NovaError` is not `Clone` because of its I/O variant.
fn copy_error(e: &NovaError) -> NovaError {
    match e {
        NovaError::Io(e) => NovaError::Io(io::Error::new(e.kind(), e.to_string())),
        NovaError::Parse(m) => NovaError::Parse(m.clone()),
        NovaError::Codec(m) => NovaError::Codec(m.clone()),
        NovaError::Font(m) => NovaError::Font(m.clone()),
        NovaError::Color(m) => NovaError::Color(m.clone()),
        NovaError::Function(m) => NovaError::Function(m.clone()),
        NovaError::Render(m) => NovaError::Render(m.clone()),
        NovaError::Unsupported(m) => NovaError::Unsupported(m.clone()),
        NovaError::LimitExceeded(m) => NovaError::LimitExceeded(m.clone()),
        NovaError::InvalidPage(n) => NovaError::InvalidPage(*n),
    }
}
