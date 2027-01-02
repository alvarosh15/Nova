//! Lazy page tree (ISO 32000-1 §7.7.3).
//!
//! Lookups walk down from the root skipping whole subtrees by `/Count`, with no recursion.
//! Two structures make later lookups cheap whatever the shape of the tree:
//!
//! * *Checkpoints* on visited intermediate nodes. The page ranges of the nodes of a tree are
//!   either nested or disjoint, so the deepest checkpoint containing a page is an ancestor of the
//!   last one starting at or before it, found with O(log n) jump pointers.
//! * *Prefix sums* of the page counts of the children of wide nodes.
//!
//! `/Count` is trusted only while it is consistent. Small trees are counted exactly up front, and
//! a contradiction found during a walk triggers a full count of the tree.

use crate::doc::PdfDoc;
use crate::lexer::{Lexer, Token, parse_error};
use crate::object::{ObjRef, PdfDict, PdfObj, PdfStream};
use nova_core::{NovaError, NovaResult, Rect};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{Arc, PoisonError};

/// Trees with at most this many nodes and leaves are counted exactly when first used.
const SMALL_TREE: usize = 256;
/// Every node above this depth gets a checkpoint, then one in `CHECKPOINT_INTERVAL`.
const DENSE_DEPTH: u32 = 64;
const CHECKPOINT_INTERVAL: u32 = 32;
const MAX_CHECKPOINTS: usize = 1 << 20;
/// Nodes with at least this many children are kept in memory.
const WIDE_NODE: usize = 8;
const MAX_PREFETCH_KIDS: usize = 8;
const MAX_WIDE_KIDS: usize = 1 << 23;

const INHERITABLE: [&str; 4] = ["MediaBox", "CropBox", "Rotate", "Resources"];

/// US Letter, used when a page lacks the required `/MediaBox`.
const DEFAULT_MEDIA_BOX: Rect = Rect {
    x0: 0.0,
    y0: 0.0,
    x1: 612.0,
    y1: 792.0,
};

/// A page with its inherited attributes resolved.
#[derive(Debug, Clone)]
pub struct PageInfo {
    /// Zero-based position in the document.
    pub index: usize,
    /// `None` for a page dictionary written directly inside `/Kids`.
    pub obj_ref: Option<ObjRef>,
    pub media_box: Rect,
    /// Intersected with `media_box`; equal to it if absent or disjoint.
    pub crop_box: Rect,
    /// Clockwise rotation: 0, 90, 180 or 270.
    pub rotate: i32,
    /// Size of a user space unit in points.
    pub user_unit: f64,
    pub resources: PdfDict,
    /// Indirect object reference of `resources`, if it came from a shared `/Resources` object.
    pub resources_ref: Option<ObjRef>,
    /// Content streams in order. They form a single token sequence when joined with white space.
    pub content_streams: Vec<PdfStream>,
    /// Entries of `/Contents` that could not be read as streams and were left out.
    pub damaged_contents: usize,
    pub page_dict: PdfDict,
}

#[derive(Clone)]
enum Kid {
    Ref(ObjRef),
    Direct(PdfDict),
    /// Not a dictionary: keeps its place in the page numbering, but fails when used.
    Broken,
}

/// What a child contributes to the page count.
enum Summary {
    Leaf,
    /// Intermediate node with its `/Count`, if valid.
    Node(Option<u32>),
}

/// Values of [`INHERITABLE`], null if absent.
type Inherited = [PdfObj; 4];

struct Node {
    kids: Vec<Kid>,
    own: Option<Box<Inherited>>,
    /// Pages in `kids[..=i]`, computed on demand.
    ends: Vec<u32>,
}

#[derive(Clone)]
enum NodeId {
    Ref(ObjRef),
    Direct(PdfDict),
}

impl NodeId {
    /// Identifies the node in `PageTree::cut`; object 0 cannot be a page tree node.
    fn key(&self) -> ObjRef {
        match self {
            Self::Ref(r) => *r,
            Self::Direct(_) => ObjRef::new(0, 0),
        }
    }
}

#[derive(Clone)]
struct Cursor {
    id: NodeId,
    /// First page of the node, and how many it has.
    start: u32,
    count: u32,
    depth: u32,
    /// Attributes inherited from the ancestors, not including the node itself.
    inherited: Arc<Inherited>,
    checkpoint: Option<u32>,
}

struct Checkpoint {
    cursor: Cursor,
    parent: Option<u32>,
    /// Some ancestor, chosen so that ancestor searches take O(log n) steps.
    jump: u32,
    level: u32,
}

#[derive(Default)]
struct Checkpoints {
    nodes: Vec<Checkpoint>,
    /// `(first page, depth) -> index`.
    order: BTreeMap<(u32, u32), u32>,
}

impl Checkpoints {
    /// Deepest checkpoint whose page range contains `page`.
    fn find(&self, page: u32) -> Option<Cursor> {
        let contains = |i: u32| {
            let c = &self.nodes[i as usize].cursor;
            c.start <= page && page - c.start < c.count
        };
        let (_, &last) = self.order.range(..=(page, u32::MAX)).next_back()?;
        let mut current = last;
        while !contains(current) {
            let node = &self.nodes[current as usize];
            let parent = node.parent?;
            current = if contains(node.jump) {
                parent
            } else {
                node.jump
            };
        }
        let mut cursor = self.nodes[current as usize].cursor.clone();
        cursor.checkpoint = Some(current);
        Some(cursor)
    }

    /// Records the node under `cursor` if its depth calls for it.
    fn record(&mut self, cursor: &mut Cursor) {
        let wanted = cursor.depth < DENSE_DEPTH || cursor.depth.is_multiple_of(CHECKPOINT_INTERVAL);
        if !wanted || matches!(cursor.id, NodeId::Direct(_)) {
            return;
        }
        let key = (cursor.start, cursor.depth);
        if let Some(&existing) = self.order.get(&key) {
            cursor.checkpoint = Some(existing);
            return;
        }
        if self.nodes.len() >= MAX_CHECKPOINTS {
            return;
        }
        let index = self.nodes.len() as u32;
        let (jump, level) = match cursor.checkpoint {
            None => (index, 0),
            Some(p) => {
                let parent = &self.nodes[p as usize];
                let hop = &self.nodes[parent.jump as usize];
                let hop2 = &self.nodes[hop.jump as usize];
                let balanced = parent.level - hop.level == hop.level - hop2.level;
                (if balanced { hop.jump } else { p }, parent.level + 1)
            }
        };
        self.nodes.push(Checkpoint {
            cursor: cursor.clone(),
            parent: cursor.checkpoint,
            jump,
            level,
        });
        self.order.insert(key, index);
        cursor.checkpoint = Some(index);
    }
}

/// Cached knowledge about the page tree.
#[derive(Default)]
pub(crate) struct PageTree {
    root: Option<NodeId>,
    /// Number of pages, once determined.
    total: Option<u32>,
    /// Exact page counts of the intermediate nodes, if the tree was fully traversed.
    exact: Option<HashMap<ObjRef, u32>>,
    /// Edges `(parent, child index)` that lead back to an ancestor, worth no pages.
    cut: HashSet<(ObjRef, u32)>,
    checkpoints: Checkpoints,
    wide: HashMap<ObjRef, Node>,
    wide_kids: usize,
    hints: PageHints,
}

impl PageTree {
    /// Checks that `pages` leads to a plausible root.
    pub(crate) fn new(doc: &PdfDoc, pages: &PdfObj) -> NovaResult<Self> {
        let PdfObj::Dict(dict) = doc.resolve(pages)? else {
            return Err(parse_error("page tree root is not a dictionary"));
        };
        let root = if dict.contains_key(b"Kids") {
            match pages {
                PdfObj::Ref(r) => NodeId::Ref(*r),
                _ => NodeId::Direct(dict),
            }
        } else if doc
            .dict_get(&dict, b"Type")
            .ok()
            .and_then(|t| t.as_name().map(<[u8]>::to_vec))
            .as_deref()
            == Some(b"Page")
        {
            // Some damaged PDFs point `/Catalog /Pages` directly at a `/Type /Page` leaf.
            // Prefer walking `/Parent` up to a real `/Pages` root if one exists; otherwise
            // wrap the single page in a synthetic direct root.
            let max_up = doc.budget().max_recursion_depth.min(64);
            let mut visited = HashSet::new();
            if let PdfObj::Ref(r) = pages {
                visited.insert(*r);
            }
            let mut best: Option<NodeId> = None;
            let mut cur = dict;
            for _ in 0..max_up {
                let Some(parent) = cur.get(b"Parent") else {
                    break;
                };
                if let PdfObj::Ref(pr) = parent
                    && !visited.insert(*pr)
                {
                    break;
                }
                let Ok(PdfObj::Dict(pdict)) = doc.resolve(parent) else {
                    break;
                };
                if pdict.contains_key(b"Kids") {
                    best = Some(match parent {
                        PdfObj::Ref(pr) => NodeId::Ref(*pr),
                        _ => NodeId::Direct(pdict.clone()),
                    });
                }
                cur = pdict;
            }
            best.unwrap_or_else(|| {
                let mut synthetic = PdfDict::new();
                synthetic.insert(b"Type", PdfObj::Name(b"Pages".to_vec()));
                synthetic.insert(b"Kids", PdfObj::Array(vec![pages.clone()]));
                synthetic.insert(b"Count", PdfObj::Int(1));
                NodeId::Direct(synthetic)
            })
        } else {
            return Err(parse_error("page tree root without /Kids"));
        };
        Ok(Self {
            root: Some(root),
            ..Self::default()
        })
    }

    fn put_back(&mut self, id: &NodeId, node: Node) -> Option<Node> {
        let NodeId::Ref(r) = id else {
            return Some(node);
        };
        let kids = node.kids.len();
        if kids < WIDE_NODE {
            return Some(node);
        }
        if self.wide_kids.saturating_add(kids) > MAX_WIDE_KIDS {
            self.wide.clear();
            self.wide_kids = 0;
        }
        self.wide_kids += kids;
        self.wide.insert(*r, node);
        None
    }
}

/// Why a walk stopped without finding the page.
enum Walk {
    /// The tree contradicts its own `/Count` values.
    Inconsistent(&'static str),
    Failed(NovaError),
}

impl From<NovaError> for Walk {
    fn from(e: NovaError) -> Self {
        Self::Failed(e)
    }
}

fn too_many_steps() -> NovaError {
    NovaError::LimitExceeded("page tree step budget exhausted".into())
}

impl PdfDoc {
    /// Number of pages.
    ///
    /// Small trees are counted; for larger ones this is the root's `/Count`, provided it is
    /// plausible. If a later [`PdfDoc::page`] call finds that value wrong, the tree is counted
    /// and this result changes accordingly.
    pub fn page_count(&self) -> usize {
        let mut tree = self.pages.lock().unwrap_or_else(PoisonError::into_inner);
        self.determine_total(&mut tree) as usize
    }

    /// Page number `page_index_0_based`, with inherited attributes resolved.
    ///
    /// [`NovaError::InvalidPage`] carries the one-based page number.
    pub fn page(&self, page_index_0_based: usize) -> NovaResult<PageInfo> {
        let invalid = || NovaError::InvalidPage(page_index_0_based.saturating_add(1));
        let target = u32::try_from(page_index_0_based).map_err(|_| invalid())?;
        let (kid, inherited) = {
            let mut tree = self.pages.lock().unwrap_or_else(PoisonError::into_inner);
            if target >= self.determine_total(&mut tree) {
                return Err(invalid());
            }
            match self.descend(&mut tree, target) {
                Ok(found) => found,
                Err(Walk::Failed(e)) => return Err(e),
                Err(Walk::Inconsistent(_)) if tree.exact.is_none() => {
                    if !self.count_exactly(&mut tree, self.budget().max_page_tree_steps)? {
                        return Err(too_many_steps());
                    }
                    if target >= tree.total.unwrap_or(0) {
                        return Err(invalid());
                    }
                    self.descend(&mut tree, target).map_err(Walk::into_error)?
                }
                Err(e) => return Err(e.into_error()),
            }
        };
        self.page_info(page_index_0_based, kid, &inherited)
    }

    fn determine_total(&self, tree: &mut PageTree) -> u32 {
        if let Some(total) = tree.total {
            return total;
        }
        if matches!(self.count_exactly(tree, SMALL_TREE), Ok(true)) {
            return tree.total.unwrap_or(0);
        }
        let declared = match &tree.root {
            Some(NodeId::Ref(r)) => self.summarize(*r),
            Some(NodeId::Direct(dict)) => self.summarize_dict(dict),
            None => Summary::Node(None),
        };
        // Every page is an object, so a larger count is certainly wrong.
        let limit = self.object_count();
        let declared = match declared {
            Summary::Node(Some(n)) if n > 0 && u64::from(n) <= limit => Some(n),
            _ => None,
        };
        if declared.is_none()
            && matches!(
                self.count_exactly(tree, self.budget().max_page_tree_steps),
                Ok(true)
            )
        {
            return tree.total.unwrap_or(0);
        }
        let total = declared.unwrap_or(0);
        tree.total = Some(total);
        total
    }

    /// Walks down to page `target`, which must be less than the total.
    fn descend(&self, tree: &mut PageTree, target: u32) -> Result<(Kid, Arc<Inherited>), Walk> {
        let max_steps = self.budget().max_page_tree_steps;
        let mut cursor = match tree.checkpoints.find(target) {
            Some(cursor) => cursor,
            None => Cursor {
                id: tree
                    .root
                    .clone()
                    .ok_or(Walk::Inconsistent("no page tree"))?,
                start: 0,
                count: tree.total.unwrap_or(0),
                depth: 0,
                inherited: Arc::default(),
                checkpoint: None,
            },
        };
        let (mut nodes, mut examined) = (0usize, 0usize);
        // Brent's cycle detection. It is enough because the page range can only shrink: coming
        // back to a node with the same /Count means that nothing was skipped in between.
        let (mut mark, mut since_mark, mut power) = (cursor.id.key(), 0usize, 1usize);
        let mut prefetched: Option<(ObjRef, Node)> = None;
        let mut kids_scratch: Vec<Kid> = Vec::new();
        loop {
            nodes += 1;
            if nodes > max_steps {
                return Err(too_many_steps().into());
            }
            tree.checkpoints.record(&mut cursor);
            if nodes == 128
                && target - cursor.start > 4096
                && tree.exact.is_none()
                && tree.hints.entries.is_empty()
            {
                tree.hints = self.page_hints(tree, &cursor, target - cursor.start);
            }
            let mut node = match prefetched.take() {
                Some((r, node)) if matches!(cursor.id, NodeId::Ref(cur) if cur == r) => node,
                _ => self.take_node(tree, &cursor.id)?,
            };
            let picked = self.pick_kid(
                tree,
                &cursor,
                &mut node,
                target - cursor.start,
                &mut examined,
                &mut kids_scratch,
            );
            let next = picked.map(|(i, is_leaf, first, end, next_node)| {
                if let Some(own) = node.own.as_deref() {
                    cursor.inherited = self.inherit(&cursor.inherited, Some(own));
                }
                (node.kids[i].clone(), is_leaf, first, end, next_node)
            });
            if let Some(mut discarded) = tree.put_back(&cursor.id, node)
                && kids_scratch.capacity() < discarded.kids.capacity()
            {
                discarded.kids.clear();
                kids_scratch = discarded.kids;
            }
            let (kid, is_leaf, first, end, next_node) = next?;
            if is_leaf {
                return Ok((kid, cursor.inherited));
            }
            if end > cursor.count {
                return Err(Walk::Inconsistent(
                    "children have more pages than their parent",
                ));
            }
            cursor.id = match kid {
                Kid::Ref(r) => {
                    if let Some(n) = next_node {
                        prefetched = Some((r, n));
                    }
                    NodeId::Ref(r)
                }
                Kid::Direct(dict) => NodeId::Direct(dict),
                Kid::Broken => return Err(Walk::Inconsistent("broken intermediate node")),
            };
            cursor.start += first;
            cursor.count = end - first;
            cursor.depth += 1;
            if let NodeId::Ref(r) = cursor.id {
                since_mark += 1;
                if r == mark {
                    return Err(Walk::Inconsistent("circular page tree"));
                }
                if since_mark == power {
                    (mark, since_mark, power) = (r, 0, power.saturating_mul(2));
                }
            }
        }
    }

    /// Child of `node` containing its page `relative`, and whether it is a leaf. Extends
    /// `node.ends` for wide nodes, and opportunistically returns the chosen child's parsed `Node`
    /// to avoid reading the same intermediate node twice.
    fn pick_kid(
        &self,
        tree: &PageTree,
        cursor: &Cursor,
        node: &mut Node,
        relative: u32,
        examined: &mut usize,
        kids_scratch: &mut Vec<Kid>,
    ) -> Result<(usize, bool, u32, u32, Option<Node>), Walk> {
        let missing = Walk::Inconsistent("intermediate node without a valid /Count");
        let known = node.ends.partition_point(|end| *end <= relative);
        if known < node.ends.len() {
            let summary = self.kid_summary(tree, cursor, known, &node.kids[known]);
            let first = known.checked_sub(1).map_or(0, |before| node.ends[before]);
            return Ok((
                known,
                matches!(summary, Summary::Leaf),
                first,
                node.ends[known],
                None,
            ));
        }
        let keep_ends = node.kids.len() >= WIDE_NODE;
        let mut prev_end = node.ends.last().copied().unwrap_or(0);
        for i in known..node.kids.len() {
            *examined += 1;
            // Intermediate nodes that get visited are accounted for by the caller.
            if *examined > self.budget().max_page_tree_steps.saturating_mul(2) {
                return Err(too_many_steps().into());
            }
            let remaining = relative.saturating_sub(prev_end);
            let (summary, prefetched) = if tree.exact.is_none()
                && let Kid::Ref(r) = node.kids[i]
                && !tree.wide.contains_key(&r)
            {
                self.summarize_or_prefetch(&tree.hints, r, remaining, kids_scratch)
            } else {
                (self.kid_summary(tree, cursor, i, &node.kids[i]), None)
            };
            let (count, is_leaf) = match summary {
                Summary::Leaf => (1, true),
                Summary::Node(Some(count)) => (count, false),
                Summary::Node(None) => return Err(missing),
            };
            let end = prev_end.saturating_add(count);
            if keep_ends {
                node.ends.push(end);
            }
            if relative < end {
                return Ok((i, is_leaf, prev_end, end, prefetched));
            }
            prev_end = end;
        }
        Err(Walk::Inconsistent("fewer pages than announced by /Count"))
    }

    /// Summarizes child `r` and, if it is a small intermediate node without inheritable
    /// attributes that we will descend into (`remaining < count`), also captures its `/Kids`
    /// in the same pass so `descend` does not look up and lex it a second time.
    fn summarize_or_prefetch(
        &self,
        hints: &PageHints,
        r: ObjRef,
        remaining: u32,
        kids_scratch: &mut Vec<Kid>,
    ) -> (Summary, Option<Node>) {
        if r.gen_num == 0
            && let Some(hint) = hints.entries.get(r.obj_num as usize)
        {
            if let Some((summary, keep)) = hint.unpack(remaining, kids_scratch) {
                return (
                    summary,
                    keep.then(|| Node {
                        kids: std::mem::take(kids_scratch),
                        own: None,
                        ends: Vec::new(),
                    }),
                );
            }
            if let Some(dict) = hints.branches.get(&r.obj_num) {
                let summary = self.summarize_dict(dict);
                if matches!(summary, Summary::Node(Some(count)) if remaining < count)
                    && let Ok(node) = self.node_from_dict(dict)
                {
                    return (summary, Some(node));
                }
            }
        }
        let result = self.with_object(r, &mut |lx| {
            skim_summary_and_kids(lx, remaining, kids_scratch)
        });
        match result {
            Ok(Some(Some((summary, has_kids)))) => (
                summary,
                has_kids.then(|| Node {
                    kids: std::mem::take(kids_scratch),
                    own: None,
                    ends: Vec::new(),
                }),
            ),
            Ok(Some(None)) => match self.load_node_dict(r) {
                Ok(dict) => (self.summarize_dict(&dict), None),
                Err(_) => (Summary::Leaf, None),
            },
            Ok(None) | Err(_) => (Summary::Leaf, None),
        }
    }

    fn kid_summary(&self, tree: &PageTree, parent: &Cursor, index: usize, kid: &Kid) -> Summary {
        if let Some(exact) = &tree.exact {
            if tree.cut.contains(&(parent.id.key(), index as u32)) {
                return Summary::Node(Some(0));
            }
            if let Kid::Ref(r) = kid
                && let Some(&count) = exact.get(r)
            {
                return Summary::Node(Some(count));
            }
        }
        match kid {
            Kid::Ref(r) => self.summarize(*r),
            Kid::Direct(dict) => self.summarize_dict(dict),
            Kid::Broken => Summary::Leaf,
        }
    }

    /// Classifies a child reading as little of it as possible.
    ///
    /// Unreadable children count as one page, as they did for whoever wrote `/Count`.
    fn summarize(&self, r: ObjRef) -> Summary {
        match self.with_object(r, &mut skim_node) {
            Ok(Some(Some(summary))) => summary,
            Ok(Some(None)) => match self.load_node_dict(r) {
                Ok(dict) => self.summarize_dict(&dict),
                Err(_) => Summary::Leaf,
            },
            Ok(None) | Err(_) => Summary::Leaf,
        }
    }

    fn summarize_dict(&self, dict: &PdfDict) -> Summary {
        let is_node = match self.dict_get(dict, b"Type") {
            Ok(PdfObj::Name(name)) if name == b"Page" => false,
            Ok(PdfObj::Name(name)) if name == b"Pages" => true,
            _ => dict.contains_key(b"Kids"),
        };
        if !is_node {
            return Summary::Leaf;
        }
        let count = self.dict_get(dict, b"Count").ok().and_then(|c| c.as_i64());
        Summary::Node(count.and_then(|n| u32::try_from(n).ok()))
    }

    /// Dictionary of a node, bypassing the object cache: a deep tree would only churn it.
    fn load_node_dict(&self, r: ObjRef) -> NovaResult<PdfDict> {
        let object = match self.load_uncached(r)?.0 {
            PdfObj::Ref(next) => self.resolve(&PdfObj::Ref(next))?,
            object => object,
        };
        match object {
            PdfObj::Dict(dict) => Ok(dict),
            _ => Err(parse_error(format!(
                "page tree node {r} is not a dictionary"
            ))),
        }
    }

    fn take_node(&self, tree: &mut PageTree, id: &NodeId) -> NovaResult<Node> {
        let dict = match id {
            NodeId::Direct(dict) => dict.clone(),
            NodeId::Ref(r) => {
                if let Some(node) = tree.wide.remove(r) {
                    tree.wide_kids -= node.kids.len();
                    return Ok(node);
                }
                // Most nodes have only indirect kids and no inheritable attributes.
                if let Ok(Some(Some(kids))) = self.with_object(*r, &mut skim_kids) {
                    return Ok(Node {
                        kids,
                        own: None,
                        ends: Vec::new(),
                    });
                }
                self.load_node_dict(*r)?
            }
        };
        self.node_from_dict(&dict)
    }

    fn node_from_dict(&self, dict: &PdfDict) -> NovaResult<Node> {
        let to_kid = |kid: &PdfObj| match kid {
            PdfObj::Ref(r) => Kid::Ref(*r),
            PdfObj::Dict(dict) => Kid::Direct(dict.clone()),
            _ => Kid::Broken,
        };
        let kids = match dict.get(b"Kids") {
            Some(PdfObj::Array(kids)) => kids.iter().map(to_kid).collect(),
            Some(PdfObj::Ref(r)) => match &*self.resolve_ref(*r)? {
                PdfObj::Array(kids) => kids.iter().map(to_kid).collect(),
                _ => Vec::new(),
            },
            _ => Vec::new(),
        };
        let own = INHERITABLE
            .iter()
            .any(|key| dict.contains_key(key))
            .then(|| Box::new(INHERITABLE.map(|key| dict.get(key).cloned().unwrap_or_default())));
        Ok(Node {
            kids,
            own,
            ends: Vec::new(),
        })
    }

    /// Attributes passed on to the children of a node that inherited `above` and defines `own`.
    fn inherit(&self, above: &Arc<Inherited>, own: Option<&Inherited>) -> Arc<Inherited> {
        let Some(own) = own else {
            return Arc::clone(above);
        };
        let mut merged = above.clone();
        for (i, value) in own.iter().enumerate() {
            if value.is_null() || merged[i] == *value {
                continue;
            }
            // A reference to null is the same as an absent entry (§7.3.7).
            if let PdfObj::Ref(r) = value
                && self.resolve_ref(*r).is_ok_and(|object| object.is_null())
            {
                continue;
            }
            Arc::make_mut(&mut merged)[i] = value.clone();
        }
        merged
    }

    /// Counts pages by traversing the whole tree in post-order, ignoring `/Count`. Returns false,
    /// changing nothing relevant, if more than `limit` nodes or children had to be visited.
    fn count_exactly(&self, tree: &mut PageTree, limit: usize) -> NovaResult<bool> {
        struct Frame {
            id: NodeId,
            node: Node,
            next: usize,
            pages: u32,
        }
        let Some(root) = tree.root.clone() else {
            return Ok(false);
        };
        // `None` marks a node whose traversal is in progress, i.e. an ancestor.
        let mut counts: HashMap<ObjRef, Option<u32>> = HashMap::new();
        let mut cut = HashSet::new();
        let (mut nodes, mut leaves) = (1usize, 0usize);
        if let NodeId::Ref(r) = root {
            counts.insert(r, None);
        }
        let node = self.take_node(tree, &root)?;
        // Each edge advances exactly one of the two counters, even for
        // repeated or cyclic references. A flat root alone can exceed both
        // budgets combined, so avoid fetching hundreds of children in vain.
        if node.kids.len() >= limit.saturating_mul(2) && limit != 0 {
            tree.put_back(&root, node);
            return Ok(false);
        }
        let mut stack = vec![Frame {
            id: root,
            node,
            next: 0,
            pages: 0,
        }];
        let mut total = 0;
        while let Some(frame) = stack.last_mut() {
            let index = frame.next;
            let Some(kid) = frame.node.kids.get(index) else {
                let pages = frame.pages;
                if let Some(Frame { id, node, .. }) = stack.pop() {
                    if let NodeId::Ref(r) = id {
                        counts.insert(r, Some(pages));
                    }
                    tree.put_back(&id, node);
                }
                match stack.last_mut() {
                    Some(parent) => parent.pages = parent.pages.saturating_add(pages),
                    None => total = pages,
                }
                continue;
            };
            frame.next += 1;
            leaves += 1;
            let mut child = None;
            let pages = match kid {
                Kid::Broken => 1,
                Kid::Direct(dict) => match self.summarize_dict(dict) {
                    Summary::Leaf => 1,
                    // Kids must be indirect (Table 29); direct nodes are taken at their word.
                    Summary::Node(count) => count.unwrap_or(0),
                },
                Kid::Ref(r) => match counts.get(r) {
                    Some(Some(count)) => *count,
                    Some(None) => {
                        cut.insert((frame.id.key(), index as u32));
                        0
                    }
                    None => match self.summarize(*r) {
                        Summary::Leaf => 1,
                        Summary::Node(_) => {
                            child = Some(*r);
                            0
                        }
                    },
                },
            };
            frame.pages = frame.pages.saturating_add(pages);
            if let Some(r) = child {
                leaves -= 1;
                nodes += 1;
                match self.take_node(tree, &NodeId::Ref(r)) {
                    Ok(node) => {
                        counts.insert(r, None);
                        stack.push(Frame {
                            id: NodeId::Ref(r),
                            node,
                            next: 0,
                            pages: 0,
                        });
                    }
                    Err(_) => {
                        counts.insert(r, Some(0));
                    }
                }
            }
            if nodes > limit || leaves > limit {
                for Frame { id, node, .. } in stack {
                    tree.put_back(&id, node);
                }
                return Ok(false);
            }
        }
        tree.exact = Some(
            counts
                .into_iter()
                .filter_map(|(r, n)| Some((r, n?)))
                .collect(),
        );
        tree.cut = cut;
        tree.total = Some(total);
        // These may derive from wrong /Count values.
        tree.checkpoints = Checkpoints::default();
        tree.hints = PageHints::default();
        for node in tree.wide.values_mut() {
            node.ends.clear();
        }
        Ok(true)
    }

    fn page_info(&self, index: usize, kid: Kid, inherited: &Inherited) -> NovaResult<PageInfo> {
        let (obj_ref, page_dict) = match kid {
            Kid::Ref(r) => (Some(r), self.load_node_dict(r)?),
            Kid::Direct(dict) => (None, dict),
            Kid::Broken => {
                return Err(parse_error(format!(
                    "page {} is not a dictionary",
                    index + 1
                )));
            }
        };
        let [media_box, crop_box, rotate] = [0, 1, 2].map(|i| {
            // Own value first, then the inherited one; unusable values are passed over.
            let own = page_dict.get(INHERITABLE[i]);
            own.into_iter()
                .chain([&inherited[i]])
                .filter_map(|value| self.resolve(value).ok())
                .filter(|value| !value.is_null())
        });
        let (resources, resources_ref) = page_dict
            .get(INHERITABLE[3])
            .into_iter()
            .chain([&inherited[3]])
            .find_map(|value| {
                let resolved = self.resolve(value).ok()?;
                match resolved {
                    PdfObj::Dict(dict) => Some((dict, value.as_ref())),
                    _ => None,
                }
            })
            .unzip();
        let media_box = { media_box }
            .find_map(|v| self.rect(&v))
            .unwrap_or(DEFAULT_MEDIA_BOX);
        let crop_box = { crop_box }
            .find_map(|v| self.rect(&v))
            .and_then(|crop| crop.intersect(media_box))
            .unwrap_or(media_box);
        let rotate = { rotate }
            .find_map(|v| v.as_i64())
            .map_or(0, |r| r.rem_euclid(360) as i32);
        let user_unit = self
            .dict_get(&page_dict, b"UserUnit")
            .ok()
            .and_then(|v| v.as_f64())
            .filter(|&u| {
                u.is_finite()
                    && u > 0.0
                    && [
                        media_box.width() * u,
                        media_box.height() * u,
                        crop_box.width() * u,
                        crop_box.height() * u,
                    ]
                    .into_iter()
                    .all(|dim| dim.is_finite() && dim > 0.0)
            })
            .unwrap_or(1.0);
        let (content_streams, damaged_contents) = self.contents(&page_dict)?;
        Ok(PageInfo {
            index,
            obj_ref,
            media_box,
            crop_box,
            // Only multiples of 90 are valid (Table 30).
            rotate: if rotate % 90 == 0 { rotate } else { 0 },
            user_unit,
            resources: resources.unwrap_or_default(),
            resources_ref: resources_ref.flatten(),
            content_streams,
            damaged_contents,
            page_dict,
        })
    }

    /// `/Contents`: one stream or an array of them (Table 30).
    fn contents(&self, page: &PdfDict) -> NovaResult<(Vec<PdfStream>, usize)> {
        let Some(contents) = page.get(b"Contents") else {
            return Ok((Vec::new(), 0));
        };
        let shared;
        let contents = match contents {
            PdfObj::Ref(r) => match self.resolve_ref(*r) {
                Ok(object) => {
                    shared = object;
                    &*shared
                }
                Err(e @ (NovaError::Io(_) | NovaError::LimitExceeded(_))) => return Err(e),
                Err(_) => return Ok((Vec::new(), 1)),
            },
            direct => direct,
        };
        let parts = match contents {
            PdfObj::Stream(stream) => return Ok((vec![stream.clone()], 0)),
            PdfObj::Null => return Ok((Vec::new(), 0)),
            PdfObj::Array(parts) => parts,
            _ => return Ok((Vec::new(), 1)),
        };
        let mut streams = Vec::new();
        let mut damaged = 0;
        for part in parts {
            let PdfObj::Ref(r) = part else {
                damaged += usize::from(!part.is_null());
                continue;
            };
            match self.resolve_ref(*r) {
                Ok(object) => match &*object {
                    PdfObj::Stream(stream) => streams.push(stream.clone()),
                    PdfObj::Null => {}
                    _ => damaged += 1,
                },
                Err(e @ (NovaError::Io(_) | NovaError::LimitExceeded(_))) => return Err(e),
                Err(_) => damaged += 1,
            }
        }
        Ok((streams, damaged))
    }

    /// Rectangle with a positive area (§7.9.5).
    fn rect(&self, value: &PdfObj) -> Option<Rect> {
        let array = value.as_array()?;
        let mut v = [0.0f64; 4];
        for (slot, item) in v.iter_mut().zip(array.get(..4)?) {
            *slot = self
                .resolve(item)
                .ok()?
                .as_f64()
                .filter(|n| n.is_finite())?;
        }
        let rect = Rect::new(v[0], v[1], v[2], v[3]);
        (rect.width().is_finite()
            && rect.height().is_finite()
            && rect.width() > 0.0
            && rect.height() > 0.0)
            .then_some(rect)
    }
}

impl Walk {
    fn into_error(self) -> NovaError {
        match self {
            Self::Inconsistent(what) => parse_error(format!("invalid page tree: {what}")),
            Self::Failed(e) => e,
        }
    }
}

/// Recognize a small, unambiguous subset of page dictionaries. Work on a private
/// slice so a miss leaves the lexer untouched, including its end-of-window flag.
/// In particular we must reach the closing >> before accepting a branch: later
/// entries can change the attributes inherited by its descendants.
fn simple_page(mut bytes: &[u8], kids: &mut Vec<Kid>) -> Option<Summary> {
    use crate::lexer::{is_regular, is_whitespace};
    fn trim(mut s: &[u8]) -> &[u8] {
        while let Some((&b, tail)) = s.split_first() {
            if !is_whitespace(b) {
                break;
            }
            s = tail;
        }
        s
    }
    fn number(s: &mut &[u8]) -> Option<u32> {
        let start = *s;
        let mut n = 0u32;
        while let Some((&digit @ b'0'..=b'9', tail)) = s.split_first() {
            n = n.checked_mul(10)?.checked_add(u32::from(digit - b'0'))?;
            *s = tail;
        }
        (s.len() != start.len()).then_some(n)
    }
    fn reference(s: &mut &[u8]) -> Option<ObjRef> {
        let n = number(s)?;
        // Nonzero generations and unusual spacing take the general path.
        *s = s.strip_prefix(b" 0 R")?;
        (!is_regular(*s.first()?)).then_some(ObjRef::new(n, 0))
    }

    kids.clear();
    bytes = trim(bytes).strip_prefix(b"<<")?;
    let (mut pages, mut count, mut array) = (false, None, false);
    loop {
        bytes = trim(bytes);
        if bytes.starts_with(b">>") {
            return (pages && array).then_some(Summary::Node(Some(count?)));
        }
        bytes = bytes.strip_prefix(b"/")?;
        let end = bytes.iter().take(9).position(|&b| !is_regular(b))?;
        let key = &bytes[..end];
        bytes = trim(&bytes[end..]);
        match key {
            b"Type" if !pages => {
                bytes = bytes.strip_prefix(b"/Page")?;
                if !is_regular(*bytes.first()?) {
                    kids.clear();
                    return Some(Summary::Leaf);
                }
                bytes = bytes.strip_prefix(b"s")?;
                if is_regular(*bytes.first()?) {
                    return None;
                }
                pages = true;
            }
            b"Count" if count.is_none() => count = Some(number(&mut bytes)?),
            b"Parent" | b"Contents" => {
                reference(&mut bytes)?;
            }
            b"Kids" if !array => {
                bytes = bytes.strip_prefix(b"[")?;
                array = true;
                loop {
                    bytes = trim(bytes);
                    if let Some(tail) = bytes.strip_prefix(b"]") {
                        bytes = tail;
                        break;
                    }
                    if kids.len() == MAX_PREFETCH_KIDS {
                        return None;
                    }
                    kids.push(Kid::Ref(reference(&mut bytes)?));
                }
            }
            _ => return None,
        }
    }
}

/// Reads `/Type`, `/Count`, and (for small intermediate nodes without inheritable attributes
/// that cover `remaining`) `/Kids` in a single pass, storing prefetched kids in `kids_scratch`.
/// `Ok(None)` falls back to a full parse.
fn skim_summary_and_kids(
    lexer: &mut Lexer<'_>,
    remaining: u32,
    kids_scratch: &mut Vec<Kid>,
) -> NovaResult<Option<(Summary, bool)>> {
    if let Some(summary) = simple_page(lexer.rest(), kids_scratch) {
        let keep = matches!(summary, Summary::Node(Some(n)) if remaining < n);
        return Ok(Some((summary, keep)));
    }
    kids_scratch.clear();
    if lexer.next_token()? != Token::DictStart {
        return Ok(None);
    }
    let (mut is_pages, mut has_kids, mut has_inheritable) = (false, false, false);
    let mut count: Option<i64> = None;
    let mut got_kids = false;
    loop {
        let key = match lexer.next_token()? {
            Token::Name(key) => key,
            Token::DictEnd => break,
            _ => return Ok(None),
        };
        let value = lexer.next_token()?;
        match (&*key, &value) {
            (b"Type", Token::Name(name)) => match &**name {
                b"Page" => return Ok(Some((Summary::Leaf, false))),
                b"Pages" => is_pages = true,
                _ => {}
            },
            (b"Count", Token::Int(n)) if lexer.try_reference_tail().is_none() => count = Some(*n),
            (b"Type" | b"Count", _) => return Ok(None),
            (b"Kids", Token::Keyword(_)) => return Ok(None),
            (b"Kids", Token::ArrayStart) => {
                let duplicate = has_kids;
                has_kids = true;
                if duplicate {
                    got_kids = false;
                    kids_scratch.clear();
                }
                let want_kids = !duplicate
                    && !has_inheritable
                    && count.is_none_or(|c| c >= 0 && u64::from(remaining) < c as u64);
                if want_kids {
                    kids_scratch.clear();
                    let mut clean = true;
                    loop {
                        let tok = lexer.next_token()?;
                        if tok == Token::ArrayEnd {
                            break;
                        }
                        if clean {
                            if kids_scratch.len() < MAX_PREFETCH_KIDS
                                && let Token::Int(num) = tok
                                && let (Ok(num), Some(gen_num)) =
                                    (u32::try_from(num), lexer.try_reference_tail())
                            {
                                kids_scratch.push(Kid::Ref(ObjRef::new(num, gen_num)));
                                continue;
                            }
                            clean = false;
                            kids_scratch.clear();
                        }
                        if !skip_value(lexer, tok)? {
                            return Ok(None);
                        }
                    }
                    got_kids = clean;
                } else if !skip_value(lexer, value)? {
                    return Ok(None);
                }
            }
            (key, _) => {
                if key == b"Kids" {
                    has_kids = true;
                    got_kids = false;
                    kids_scratch.clear();
                }
                if INHERITABLE.iter().any(|name| name.as_bytes() == key) {
                    has_inheritable = true;
                    got_kids = false;
                    kids_scratch.clear();
                }
                if !skip_value(lexer, value)? {
                    return Ok(None);
                }
            }
        }
        // Stop early once we have `/Type /Pages` and `/Count` if we will not prefetch `/Kids`.
        if is_pages
            && let Some(c) = count
            && (has_inheritable || c < 0 || u64::from(remaining) >= c as u64)
        {
            got_kids = false;
            kids_scratch.clear();
            break;
        }
    }
    if !is_pages && !has_kids {
        return Ok(Some((Summary::Leaf, false)));
    }
    let count_u32 = count.and_then(|n| u32::try_from(n).ok());
    let prefetched = got_kids && !has_inheritable && count_u32.is_some_and(|c| remaining < c);
    if !prefetched {
        kids_scratch.clear();
    }
    Ok(Some((Summary::Node(count_u32), prefetched)))
}

/// Reads `/Type` and `/Count` from a node without building objects. `Ok(None)` means that it
/// needs a full parse, e.g. because some value is indirect.
fn skim_node(lexer: &mut Lexer<'_>) -> NovaResult<Option<Summary>> {
    if lexer.next_token()? != Token::DictStart {
        return Ok(None);
    }
    let (mut is_pages, mut has_kids, mut count) = (false, false, None);
    loop {
        let key = match lexer.next_token()? {
            Token::Name(key) => key,
            Token::DictEnd => break,
            _ => return Ok(None),
        };
        let value = lexer.next_token()?;
        match (&*key, &value) {
            (b"Type", Token::Name(name)) => match &**name {
                b"Page" => return Ok(Some(Summary::Leaf)),
                b"Pages" => is_pages = true,
                _ => {}
            },
            (b"Count", Token::Int(n)) if lexer.try_reference_tail().is_none() => count = Some(*n),
            (b"Type" | b"Count", _) => return Ok(None),
            (b"Kids", Token::Keyword(_)) => return Ok(None),
            (key, _) => {
                has_kids |= key == b"Kids";
                if !skip_value(lexer, value)? {
                    return Ok(None);
                }
            }
        }
        if is_pages && count.is_some() {
            break;
        }
    }
    if !is_pages && !has_kids {
        return Ok(Some(Summary::Leaf));
    }
    Ok(Some(Summary::Node(
        count.and_then(|n| u32::try_from(n).ok()),
    )))
}

/// Reads the children of a node without building objects. `Ok(None)` means that it needs a full
/// parse: some child is not a reference, or there are attributes to inherit.
fn skim_kids(lexer: &mut Lexer<'_>) -> NovaResult<Option<Vec<Kid>>> {
    if lexer.next_token()? != Token::DictStart {
        return Ok(None);
    }
    let mut kids = None;
    loop {
        let key = match lexer.next_token()? {
            Token::Name(key) => key,
            Token::DictEnd => return Ok(kids),
            _ => return Ok(None),
        };
        if INHERITABLE.iter().any(|name| name.as_bytes() == &*key) {
            return Ok(None);
        }
        let value = lexer.next_token()?;
        if &*key != b"Kids" {
            if !skip_value(lexer, value)? {
                return Ok(None);
            }
            continue;
        }
        if value != Token::ArrayStart {
            return Ok(None);
        }
        let mut list = Vec::new();
        loop {
            let num = match lexer.next_token()? {
                Token::ArrayEnd => break,
                Token::Int(num) => u32::try_from(num).ok(),
                _ => return Ok(None),
            };
            let (Some(num), Some(gen_num)) = (num, lexer.try_reference_tail()) else {
                return Ok(None);
            };
            list.push(Kid::Ref(ObjRef::new(num, gen_num)));
        }
        kids = Some(list);
    }
}

/// Skips the value starting with token `first`. Returns false if it is malformed.
fn skip_value(lexer: &mut Lexer<'_>, first: Token<'_>) -> NovaResult<bool> {
    let mut depth = 0usize;
    let mut token = first;
    loop {
        match token {
            Token::ArrayStart | Token::DictStart => depth += 1,
            Token::ArrayEnd | Token::DictEnd if depth == 0 => return Ok(false),
            Token::ArrayEnd | Token::DictEnd => depth -= 1,
            Token::Int(_) if depth == 0 => {
                lexer.try_reference_tail();
            }
            Token::Keyword(b"true" | b"false" | b"null") => {}
            // Inside containers, the `R` of a reference shows up as a separate keyword.
            Token::Keyword(b"R") if depth > 0 => {}
            Token::Keyword(_) | Token::Eof => return Ok(false),
            _ => {}
        }
        if depth == 0 {
            return Ok(true);
        }
        token = lexer.next_token()?;
    }
}

#[derive(Default)]
struct PageHints {
    entries: Vec<Hint>,
    branches: HashMap<u32, PdfDict>,
}

/// A compact directory for deep walks through densely numbered, compressed
/// objects. The zero entry means "ask the ordinary parser". Only leaves and
/// branches with one or two generation-zero references fit in three words.
#[derive(Clone, Copy, Default)]
struct Hint {
    count: u32,
    first: u32,
    second: u32,
}

impl Hint {
    const LEAF: Self = Self {
        count: 1,
        first: 0,
        second: 0,
    };

    fn read(bytes: &[u8], kids: &mut Vec<Kid>) -> Option<Self> {
        match simple_page(bytes, kids)? {
            Summary::Leaf => Some(Self::LEAF),
            Summary::Node(Some(count)) if count > 0 && (1..=2).contains(&kids.len()) => {
                let number = |kid: &Kid| match kid {
                    Kid::Ref(ObjRef {
                        obj_num,
                        gen_num: 0,
                    }) if *obj_num != 0 => Some(*obj_num),
                    _ => None,
                };
                Some(Self {
                    count,
                    first: number(&kids[0])?,
                    second: if kids.len() == 2 {
                        number(&kids[1])?
                    } else {
                        0
                    },
                })
            }
            _ => None,
        }
    }

    fn unpack(self, remaining: u32, kids: &mut Vec<Kid>) -> Option<(Summary, bool)> {
        if self.count == 0 {
            return None;
        }
        if self.first == 0 {
            return Some((Summary::Leaf, false));
        }
        let keep = remaining < self.count;
        if keep {
            kids.clear();
            kids.push(Kid::Ref(ObjRef::new(self.first, 0)));
            if self.second != 0 {
                kids.push(Kid::Ref(ObjRef::new(self.second, 0)));
            }
        }
        Some((Summary::Node(Some(self.count)), keep))
    }
}

impl PdfDoc {
    /// Only consider indexing after one long descent has crossed many different
    /// containers. Sample a bounded prefix of the dense xref for candidates.
    /// The xref must agree with *both* the container and slot before publishing
    /// any result. Corrupt, stale, and unsupported objects stay on the normal path.
    fn page_hints(&self, tree: &PageTree, cursor: &Cursor, remaining: u32) -> PageHints {
        use crate::xref::XrefEntry;
        use std::sync::Mutex;
        let table = self.primary_table();
        let Some(len) = table.dense_len() else {
            return PageHints::default();
        };
        let budget = self.budget();
        let threads = nova_core::pool::default_threads().min(8);
        if threads < 2
            || len > (budget.max_memory_bytes / 16).min(128 << 20) / size_of::<Hint>()
            || budget.max_memory_bytes < 128 << 20
            || budget.max_page_tree_steps < len / 4
            || (remaining as usize) < len / 16
        {
            return PageHints::default();
        }
        let slot = |num| match table.lookup(&self.loader, num).ok()? {
            Some(XrefEntry::InStream { container, index }) => Some((container, index)),
            _ => None,
        };
        let mut seen = HashSet::new();
        let mut ancestor = cursor.checkpoint;
        while let Some(i) = ancestor {
            let checkpoint = &tree.checkpoints.nodes[i as usize];
            if cursor.depth - checkpoint.cursor.depth >= 128 {
                break;
            }
            ancestor = checkpoint.parent;
            if let Some((container, _)) = slot(checkpoint.cursor.id.key().obj_num) {
                seen.insert(container);
            }
        }
        if seen.len() < 16 {
            return PageHints::default();
        }
        // Never speculate more than the object cache capacity in aggregate,
        // even at the full per-probe output limit. Each worker discards the
        // stream immediately after extracting its summaries.
        let limit = self.loader.probe_limit().min(remaining as usize / 64);
        for num in 0..len.min(65536) as u32 {
            if seen.len() >= limit {
                break;
            }
            if let Some((container, _)) = slot(num) {
                seen.insert(container);
            }
        }
        let containers: Vec<_> = seen.into_iter().take(limit).collect();
        let hints = Mutex::new(PageHints {
            entries: vec![Hint::default(); len],
            ..PageHints::default()
        });
        nova_core::pool::par_for_range(containers.len(), threads, |i| {
            let container = containers[i];
            let Some(stm) = self.loader.probe_container(table, container) else {
                return;
            };
            let mut kids = Vec::new();
            let mut batch = Vec::new();
            let mut branches = Vec::new();
            for (index, &(num, offset)) in stm.objects.iter().enumerate() {
                if num as usize >= len || slot(num) != Some((container, index as u32)) {
                    continue;
                }
                let Some(bytes) = stm.body_at(offset) else {
                    continue;
                };
                // Bound speculative lexing and skip non-page dictionaries.
                let next = stm
                    .objects
                    .get(index + 1)
                    .and_then(|&(_, end)| end.checked_sub(offset).filter(|&d| d > 0))
                    .map_or(bytes.len(), |d| d as usize);
                let bytes = &bytes[..bytes.len().min(next).min(256)];
                if let Some(hint) = Hint::read(bytes, &mut kids) {
                    batch.push((num, hint));
                    continue;
                }
                if !bytes.windows(5).any(|s| s == b"/Page") {
                    continue;
                }
                let mut lx = Lexer::new(bytes);
                match skim_node(&mut lx) {
                    Ok(Some(Summary::Leaf)) if !lx.hit_end() => batch.push((num, Hint::LEAF)),
                    Ok(Some(Summary::Node(Some(count)))) if branches.len() < 16 => {
                        let mut lx = Lexer::new(bytes);
                        if let Ok(PdfObj::Dict(dict)) = crate::lexer::parse_object(&mut lx, budget)
                            && !lx.hit_end()
                            && dict.get("Type").and_then(PdfObj::as_name) == Some(b"Pages")
                            && dict.get("Count").and_then(PdfObj::as_i64) == Some(i64::from(count))
                            && dict
                                .get("Kids")
                                .and_then(PdfObj::as_array)
                                .is_some_and(|kids| {
                                    kids.iter().all(|k| matches!(k, PdfObj::Ref(_)))
                                })
                            && INHERITABLE.iter().any(|key| dict.contains_key(key))
                        {
                            branches.push((num, dict));
                        }
                    }
                    _ => {}
                }
            }
            let mut hints = hints.lock().unwrap_or_else(PoisonError::into_inner);
            for (num, hint) in batch {
                hints.entries[num as usize] = hint;
            }
            let space = 2048usize.saturating_sub(hints.branches.len());
            hints.branches.extend(branches.into_iter().take(space));
        });
        hints.into_inner().unwrap_or_else(PoisonError::into_inner)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simple_page_rejects_malformed_and_ambiguous_inputs() {
        let mut kids = Vec::new();
        // Valid leaf and branch.
        assert!(matches!(
            simple_page(b"<< /Type /Page /Parent 1 0 R >>", &mut kids),
            Some(Summary::Leaf)
        ));
        assert!(kids.is_empty());
        assert!(matches!(
            simple_page(
                b"<< /Type /Pages /Count 3 /Kids [2 0 R 3 0 R] >>",
                &mut kids
            ),
            Some(Summary::Node(Some(3)))
        ));
        assert_eq!(kids.len(), 2);

        // Trailing regular bytes on /Pages must fall back.
        assert!(simple_page(b"<< /Type /PagesFoo /Count 3 /Kids [2 0 R] >>", &mut kids).is_none());
        // Indirect /Count must fall back.
        assert!(simple_page(b"<< /Type /Pages /Count 3 0 R /Kids [2 0 R] >>", &mut kids).is_none());
        // Inheritable attribute must fall back.
        assert!(
            simple_page(
                b"<< /Type /Pages /Count 3 /Kids [2 0 R] /Rotate 90 >>",
                &mut kids
            )
            .is_none()
        );
        // Truncated dictionary must fall back.
        assert!(simple_page(b"<< /Type /Pages /Count 3 /Kids [2 0 R]", &mut kids).is_none());
        // Non-zero generation must fall back.
        assert!(simple_page(b"<< /Type /Pages /Count 3 /Kids [2 1 R] >>", &mut kids).is_none());
    }
}
