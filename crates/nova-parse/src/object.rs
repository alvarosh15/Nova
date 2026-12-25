//! PDF object model (ISO 32000-1 §7.3).

use std::fmt;
use std::sync::Arc;

/// Identifier of an indirect object (§7.3.10).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ObjRef {
    pub obj_num: u32,
    pub gen_num: u16,
}

impl ObjRef {
    pub const fn new(obj_num: u32, gen_num: u16) -> Self {
        Self { obj_num, gen_num }
    }
}

impl fmt::Display for ObjRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} {} R", self.obj_num, self.gen_num)
    }
}

/// Dictionary object (§7.3.7): entries sorted by key, so lookups are O(log n) and iteration order
/// is deterministic. Clones share storage and are O(1).
#[derive(Clone, Default, PartialEq)]
pub struct PdfDict {
    entries: Arc<Vec<(Vec<u8>, PdfObj)>>,
}

impl PdfDict {
    pub fn new() -> Self {
        Self::default()
    }

    /// Builds a dictionary in O(n log n). The last occurrence of a duplicated key wins, and
    /// null values are dropped because §7.3.7 makes them equivalent to an absent entry.
    pub fn from_pairs(mut pairs: Vec<(Vec<u8>, PdfObj)>) -> Self {
        if !pairs.is_sorted_by(|a, b| a.0 < b.0) {
            pairs.sort_by(|a, b| a.0.cmp(&b.0)); // stable: duplicates stay in file order
            pairs.dedup_by(|later, kept| {
                let duplicate = later.0 == kept.0;
                if duplicate {
                    std::mem::swap(&mut later.1, &mut kept.1);
                }
                duplicate
            });
        }
        pairs.retain(|(_, v)| !v.is_null());
        Self {
            entries: Arc::new(pairs),
        }
    }

    fn position(&self, key: &[u8]) -> Result<usize, usize> {
        self.entries
            .binary_search_by(|(k, _)| k.as_slice().cmp(key))
    }

    /// Value for `key` (without the leading slash). Indirect references are not followed.
    pub fn get(&self, key: impl AsRef<[u8]>) -> Option<&PdfObj> {
        let index = self.position(key.as_ref()).ok()?;
        self.entries.get(index).map(|(_, v)| v)
    }

    pub fn contains_key(&self, key: impl AsRef<[u8]>) -> bool {
        self.position(key.as_ref()).is_ok()
    }

    /// Sets one entry. Inserting null removes the key. Use [`PdfDict::from_pairs`] for bulk builds.
    pub fn insert(&mut self, key: impl Into<Vec<u8>>, value: PdfObj) {
        let key = key.into();
        let position = self.position(&key);
        if value.is_null() {
            if let Ok(i) = position {
                Arc::make_mut(&mut self.entries).remove(i);
            }
            return;
        }
        let entries = Arc::make_mut(&mut self.entries);
        match position {
            Ok(i) => entries[i].1 = value,
            Err(i) => entries.insert(i, (key, value)),
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Entries in ascending key order.
    pub fn iter(&self) -> impl Iterator<Item = (&[u8], &PdfObj)> {
        self.entries.iter().map(|(k, v)| (k.as_slice(), v))
    }
}

impl fmt::Debug for PdfDict {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_map()
            .entries(self.iter().map(|(k, v)| (String::from_utf8_lossy(k), v)))
            .finish()
    }
}

/// Stream object (§7.3.8). Only the location of the data is kept; bytes are read on demand.
#[derive(Debug, Clone, PartialEq)]
pub struct PdfStream {
    pub dict: PdfDict,
    /// Absolute file offset of the first raw (still encoded) byte.
    pub data_offset: u64,
    /// Number of raw bytes, already validated against the end of the file.
    pub data_len: u64,
    /// Indirect object identifier owning this stream (used for §7.6 per-object decryption).
    pub obj_ref: Option<ObjRef>,
}

/// Any PDF object.
#[derive(Debug, Clone, PartialEq, Default)]
pub enum PdfObj {
    #[default]
    Null,
    Bool(bool),
    Int(i64),
    Real(f64),
    Name(Vec<u8>),
    String(Vec<u8>),
    Array(Vec<PdfObj>),
    Dict(PdfDict),
    Stream(PdfStream),
    Ref(ObjRef),
}

impl PdfObj {
    pub fn is_null(&self) -> bool {
        matches!(self, Self::Null)
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    /// Integer value; a real is accepted only when it is exactly integral (`90.0`).
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Int(i) => Some(*i),
            Self::Real(r) if r.fract() == 0.0 && r.abs() < 9.0e18 => Some(*r as i64),
            _ => None,
        }
    }

    /// Numeric value of an integer or real.
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Int(i) => Some(*i as f64),
            Self::Real(r) => Some(*r),
            _ => None,
        }
    }

    pub fn as_name(&self) -> Option<&[u8]> {
        match self {
            Self::Name(n) => Some(n),
            _ => None,
        }
    }

    pub fn as_str_bytes(&self) -> Option<&[u8]> {
        match self {
            Self::String(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[PdfObj]> {
        match self {
            Self::Array(a) => Some(a),
            _ => None,
        }
    }

    /// The dictionary itself, or the dictionary part of a stream.
    pub fn as_dict(&self) -> Option<&PdfDict> {
        match self {
            Self::Dict(d) => Some(d),
            Self::Stream(s) => Some(&s.dict),
            _ => None,
        }
    }

    pub fn as_stream(&self) -> Option<&PdfStream> {
        match self {
            Self::Stream(s) => Some(s),
            _ => None,
        }
    }

    /// The target of an indirect reference.
    ///
    /// Named by the object-model contract; `PdfObj` does not implement `AsRef`.
    #[allow(clippy::should_implement_trait)]
    pub fn as_ref(&self) -> Option<ObjRef> {
        match self {
            Self::Ref(r) => Some(*r),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dict_last_duplicate_wins_and_null_is_absent() {
        let d = PdfDict::from_pairs(vec![
            (b"B".to_vec(), PdfObj::Int(1)),
            (b"A".to_vec(), PdfObj::Int(2)),
            (b"B".to_vec(), PdfObj::Int(3)),
            (b"B".to_vec(), PdfObj::Int(4)),
            (b"C".to_vec(), PdfObj::Null),
        ]);
        assert_eq!(d.len(), 2);
        assert_eq!(d.get(b"B"), Some(&PdfObj::Int(4)));
        assert_eq!(d.get("A"), Some(&PdfObj::Int(2)));
        assert!(!d.contains_key(b"C"));
    }

    #[test]
    fn dict_insert_does_not_affect_clones() {
        let mut a = PdfDict::new();
        a.insert("X", PdfObj::Int(1));
        let b = a.clone();
        a.insert("X", PdfObj::Int(2));
        a.insert("A", PdfObj::Bool(true));
        assert_eq!(b.get("X"), Some(&PdfObj::Int(1)));
        assert_eq!(a.get("X"), Some(&PdfObj::Int(2)));
        a.insert("X", PdfObj::Null);
        assert_eq!(a.len(), 1);
    }

    #[test]
    fn numeric_accessors() {
        assert_eq!(PdfObj::Real(90.0).as_i64(), Some(90));
        assert_eq!(PdfObj::Real(90.5).as_i64(), None);
        assert_eq!(PdfObj::Real(1e300).as_i64(), None);
        assert_eq!(PdfObj::Int(3).as_f64(), Some(3.0));
        assert_eq!(PdfObj::Null.as_f64(), None);
        assert_eq!(
            PdfObj::Ref(ObjRef::new(1, 0)).as_ref(),
            Some(ObjRef::new(1, 0))
        );
    }
}
