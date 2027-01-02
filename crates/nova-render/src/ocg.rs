//! Optional content (ISO 32000-1 §8.11).

use nova_core::NovaResult;
use nova_parse::{ObjRef, PdfDict, PdfDoc, PdfObj};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

/// Limit of operands visited while evaluating one membership dictionary.
const MAX_EXPRESSION_NODES: usize = 10_000;

/// Visibility of the optional content groups in the default configuration.
#[derive(Debug, Default)]
pub struct OptionalContent {
    hidden: HashSet<ObjRef>,
}

impl OptionalContent {
    /// Reads `/OCProperties` from the catalog. Damaged entries leave their groups visible.
    pub fn from_catalog(doc: &PdfDoc) -> Self {
        Self::read(doc).unwrap_or_default()
    }

    fn read(doc: &PdfDoc) -> NovaResult<Self> {
        let properties = doc.dict_get(doc.catalog(), "OCProperties")?;
        let Some(properties) = properties.as_dict() else {
            return Ok(Self::default());
        };
        let config = doc.dict_get(properties, "D")?;
        let empty = PdfDict::new();
        let config = config.as_dict().unwrap_or(&empty);
        let refs = |dict: &PdfDict, key: &str| -> Vec<ObjRef> {
            let array = doc.dict_get(dict, key).unwrap_or_default();
            let items = array.as_array().unwrap_or_default();
            items.iter().filter_map(PdfObj::as_ref).collect()
        };

        let mut hidden = HashSet::new();
        // `/Unchanged` has no previous state to keep here, so groups stay on, the initial state.
        if doc.dict_get(config, "BaseState")?.as_name() == Some(b"OFF") {
            hidden.extend(refs(properties, "OCGs"));
        }
        for group in refs(config, "ON") {
            hidden.remove(&group);
        }
        hidden.extend(refs(config, "OFF"));

        // Groups whose intent is not among those of the configuration do not affect visibility.
        let intents = names(doc, config, "Intent");
        hidden.retain(|group| {
            let Ok(object) = doc.resolve_ref(*group) else {
                return false;
            };
            let Some(dict) = object.as_dict() else {
                return false;
            };
            let own = names(doc, dict, "Intent");
            intents.iter().any(|i| i == b"All" || own.contains(i))
        });
        Ok(Self { hidden })
    }

    /// Visibility of content controlled by `oc`: a group, a membership dictionary, or a reference
    /// to either. Anything else does not hide content.
    pub fn is_visible(&self, doc: &PdfDoc, oc: &PdfObj) -> bool {
        if let PdfObj::Ref(r) = oc
            && self.hidden.contains(r)
        {
            return false;
        }
        let Ok(object) = doc.resolve(oc) else {
            return true;
        };
        let Some(dict) = object.as_dict() else {
            return true;
        };
        let kind = doc.dict_get(dict, "Type").unwrap_or_default();
        if kind.as_name() != Some(b"OCMD") {
            return true;
        }
        // `/VE` takes precedence over `/OCGs` and `/P` when it is usable.
        if let Some(expression) = dict.get("VE") {
            let mut eval = Expression {
                content: self,
                doc,
                nodes: 0,
                memo: HashMap::new(),
            };
            if let Some(visible) = eval.value(expression) {
                return visible;
            }
        }
        self.membership(doc, dict)
    }

    fn membership(&self, doc: &PdfDoc, dict: &PdfDict) -> bool {
        let groups: Vec<ObjRef> = match dict.get("OCGs") {
            None => Vec::new(),
            Some(value) => match (value, doc.resolve(value).unwrap_or_default()) {
                (_, PdfObj::Array(items)) => items.iter().filter_map(PdfObj::as_ref).collect(),
                (PdfObj::Ref(r), PdfObj::Dict(_)) => vec![*r],
                _ => Vec::new(),
            },
        };
        // Null and deleted groups count as absent.
        let mut states = groups
            .iter()
            .filter(|g| doc.resolve_ref(**g).is_ok_and(|o| o.as_dict().is_some()))
            .map(|g| !self.hidden.contains(g))
            .peekable();
        if states.peek().is_none() {
            return true;
        }
        let policy = doc.dict_get(dict, "P").unwrap_or_default();
        match policy.as_name() {
            Some(b"AllOn") => states.all(|on| on),
            Some(b"AnyOff") => states.any(|on| !on),
            Some(b"AllOff") => states.all(|on| !on),
            _ => states.any(|on| on),
        }
    }
}

/// `/Intent` as a list of names; `/View` when absent.
fn names(doc: &PdfDoc, dict: &PdfDict, key: &str) -> Vec<Vec<u8>> {
    match doc.dict_get(dict, key).unwrap_or_default() {
        PdfObj::Name(name) => vec![name],
        PdfObj::Array(items) => items
            .iter()
            .filter_map(|i| doc.resolve(i).ok()?.as_name().map(<[u8]>::to_vec))
            .collect(),
        _ => vec![b"View".to_vec()],
    }
}

/// Evaluation of a visibility expression (Table 99). `None` means the expression is malformed or
/// exceeds the limits.
struct Expression<'a> {
    content: &'a OptionalContent,
    doc: &'a PdfDoc,
    nodes: usize,
    /// Values of shared subexpressions, so expressions that fan out through references stay cheap.
    memo: HashMap<ObjRef, bool>,
}

#[derive(Clone, Copy)]
enum ExprOp {
    Not,
    And,
    Or,
}

enum Anchor<'a> {
    Root(&'a PdfObj),
    Shared(Arc<PdfObj>),
}

impl Anchor<'_> {
    fn get(&self, path: &[usize]) -> Option<&PdfObj> {
        let mut cur = match self {
            Self::Root(obj) => *obj,
            Self::Shared(arc) => arc.as_ref(),
        };
        for &idx in path {
            cur = cur.as_array()?.get(idx)?;
        }
        Some(cur)
    }
}

struct ExprFrame<'a> {
    key: Option<ObjRef>,
    /// Outer anchor and path (already pointing at the parent array) if this frame entered via `Ref`.
    prev_anchor: Option<(Anchor<'a>, Vec<usize>)>,
    op: ExprOp,
    next_idx: usize,
    len: usize,
    acc: bool,
}

impl Expression<'_> {
    fn value(&mut self, root: &PdfObj) -> Option<bool> {
        let mut stack: Vec<ExprFrame<'_>> = Vec::new();
        let mut visiting: HashSet<ObjRef> = HashSet::new();
        let mut anchor = Anchor::Root(root);
        let mut path: Vec<usize> = Vec::new();
        let mut entering = true;
        let mut result: Option<bool> = None;

        loop {
            if entering {
                entering = false;
                self.nodes += 1;
                if self.nodes > MAX_EXPRESSION_NODES {
                    return None;
                }
                let at_root = stack.is_empty();
                let mut key = None;
                let mut prev_anchor = None;

                if let Some(PdfObj::Ref(r)) = anchor.get(&path) {
                    let r = *r;
                    if let Some(&known) = self.memo.get(&r) {
                        if at_root {
                            // Root must be an array expression, never a bare OCG.
                            return None;
                        }
                        path.pop();
                        result = Some(known);
                        continue;
                    }
                    if !visiting.insert(r) {
                        return None;
                    }
                    let shared = self.doc.resolve_ref(r).ok()?;
                    let mut saved_path = std::mem::take(&mut path);
                    if !at_root {
                        saved_path.pop();
                    }
                    let saved_anchor = std::mem::replace(&mut anchor, Anchor::Shared(shared));
                    prev_anchor = Some((saved_anchor, saved_path));
                    key = Some(r);
                }

                match anchor.get(&path)? {
                    PdfObj::Dict(_) if !at_root => {
                        let val = !key.is_some_and(|r| self.content.hidden.contains(&r));
                        if let Some(r) = key {
                            visiting.remove(&r);
                            self.memo.insert(r, val);
                        }
                        if let Some((saved_anchor, saved_path)) = prev_anchor {
                            anchor = saved_anchor;
                            path = saved_path;
                        } else {
                            path.pop();
                        }
                        result = Some(val);
                    }
                    PdfObj::Array(items) => {
                        let (operator, operands) = items.split_first()?;
                        let operator = self.doc.resolve(operator).ok()?;
                        let (op, init) = match operator.as_name()? {
                            b"Not" if operands.len() == 1 => (ExprOp::Not, false),
                            // Every operand is evaluated: a malformed one invalidates the expression.
                            b"And" if !operands.is_empty() => (ExprOp::And, true),
                            b"Or" if !operands.is_empty() => (ExprOp::Or, false),
                            _ => return None,
                        };
                        let len = items.len();
                        stack.push(ExprFrame {
                            key,
                            prev_anchor,
                            op,
                            next_idx: 2,
                            len,
                            acc: init,
                        });
                        path.push(1);
                        entering = true;
                    }
                    _ => return None,
                }
            } else if let Some(val) = result.take() {
                let Some(frame) = stack.last_mut() else {
                    return Some(val);
                };
                match frame.op {
                    ExprOp::Not => frame.acc = !val,
                    ExprOp::And => frame.acc &= val,
                    ExprOp::Or => frame.acc |= val,
                }
                if frame.next_idx < frame.len {
                    let idx = frame.next_idx;
                    frame.next_idx += 1;
                    path.push(idx);
                    entering = true;
                } else {
                    let finished = stack.pop().unwrap();
                    if let Some(r) = finished.key {
                        visiting.remove(&r);
                        self.memo.insert(r, finished.acc);
                    }
                    if let Some((saved_anchor, saved_path)) = finished.prev_anchor {
                        anchor = saved_anchor;
                        path = saved_path;
                    } else if !stack.is_empty() {
                        path.pop();
                    }
                    result = Some(finished.acc);
                }
            } else {
                return None;
            }
        }
    }
}
