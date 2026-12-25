//! Lexical analysis and object syntax (ISO 32000-1 §7.2 and §7.3).
//!
//! [`Lexer`] works over a byte slice, so it serves file bodies, object streams and content
//! streams alike. The object parser is iterative: nesting never consumes native stack.

use crate::object::{ObjRef, PdfDict, PdfObj};
use nova_core::{Budget, NovaError, NovaResult};
use std::borrow::Cow;

/// Longest accepted name. Annex C suggests 127 bytes; real files occasionally exceed it.
pub const MAX_NAME_LEN: usize = 4096;
/// Longest accepted string token.
pub const MAX_STRING_LEN: usize = 64 * 1024 * 1024;
/// Hard nesting ceiling regardless of the budget: dropping or cloning an object recurses.
const MAX_NESTING: usize = 512;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Class {
    Regular,
    White,
    Delimiter,
}

const CLASSES: [Class; 256] = {
    let mut table = [Class::Regular; 256];
    let white = [0x00u8, 0x09, 0x0A, 0x0C, 0x0D, 0x20];
    let mut i = 0;
    while i < white.len() {
        table[white[i] as usize] = Class::White;
        i += 1;
    }
    let delimiters = *b"()<>[]{}/%";
    i = 0;
    while i < delimiters.len() {
        table[delimiters[i] as usize] = Class::Delimiter;
        i += 1;
    }
    table
};

/// White-space characters of Table 1.
pub fn is_whitespace(b: u8) -> bool {
    CLASSES[b as usize] == Class::White
}

/// Neither white space nor a delimiter.
pub fn is_regular(b: u8) -> bool {
    CLASSES[b as usize] == Class::Regular
}

/// One lexical token.
#[derive(Debug, Clone, PartialEq)]
pub enum Token<'a> {
    Int(i64),
    Real(f64),
    /// Name without the slash and with `#xx` escapes decoded.
    Name(Cow<'a, [u8]>),
    /// Literal or hexadecimal string, decoded.
    String(Vec<u8>),
    ArrayStart,
    ArrayEnd,
    DictStart,
    DictEnd,
    /// Any other run of regular characters (operators, `obj`, `true`...), or a single stray
    /// delimiter.
    Keyword(&'a [u8]),
    Eof,
}

/// Tokenizer over a byte slice.
#[derive(Debug, Clone)]
pub struct Lexer<'a> {
    buf: &'a [u8],
    pos: usize,
    hit_end: bool,
}

impl<'a> Lexer<'a> {
    pub fn new(buf: &'a [u8]) -> Self {
        Self {
            buf,
            pos: 0,
            hit_end: false,
        }
    }

    /// Starts at `pos`, clamped to the end of the buffer.
    pub fn at(buf: &'a [u8], pos: usize) -> Self {
        Self {
            buf,
            pos: pos.min(buf.len()),
            hit_end: false,
        }
    }

    pub fn pos(&self) -> usize {
        self.pos
    }

    /// Moves to an absolute position, clamped to the end of the buffer.
    pub fn set_pos(&mut self, pos: usize) {
        self.pos = pos.min(self.buf.len());
    }

    /// Bytes not yet consumed.
    pub fn rest(&self) -> &'a [u8] {
        &self.buf[self.pos..]
    }

    /// Whether some token needed a byte beyond the buffer, i.e. whether results could change if
    /// the buffer were a truncated view of longer data.
    pub(crate) fn hit_end(&self) -> bool {
        self.hit_end
    }

    fn peek(&mut self) -> Option<u8> {
        let b = self.buf.get(self.pos).copied();
        if b.is_none() {
            self.hit_end = true;
        }
        b
    }

    fn bump(&mut self) -> Option<u8> {
        let b = self.peek()?;
        self.pos += 1;
        Some(b)
    }

    /// Skips white space and comments (§7.2.3, §7.2.4).
    pub fn skip_whitespace(&mut self) {
        while let Some(b) = self.peek() {
            if is_whitespace(b) {
                self.pos += 1;
            } else if b == b'%' {
                while let Some(c) = self.peek() {
                    if c == b'\n' || c == b'\r' {
                        break;
                    }
                    self.pos += 1;
                }
            } else {
                break;
            }
        }
    }

    /// Next token. Malformed input yields an error but always makes progress.
    pub fn next_token(&mut self) -> NovaResult<Token<'a>> {
        self.skip_whitespace();
        let Some(b) = self.peek() else {
            return Ok(Token::Eof);
        };
        match b {
            b'0'..=b'9' | b'+' | b'-' | b'.' => Ok(self.number()),
            b'/' => {
                self.pos += 1;
                self.name()
            }
            b'(' => {
                self.pos += 1;
                self.literal_string()
            }
            b'<' => {
                self.pos += 1;
                if self.peek() == Some(b'<') {
                    self.pos += 1;
                    Ok(Token::DictStart)
                } else {
                    self.hex_string()
                }
            }
            b'>' => {
                self.pos += 1;
                if self.peek() == Some(b'>') {
                    self.pos += 1;
                    Ok(Token::DictEnd)
                } else {
                    Ok(self.stray())
                }
            }
            b'[' => {
                self.pos += 1;
                Ok(Token::ArrayStart)
            }
            b']' => {
                self.pos += 1;
                Ok(Token::ArrayEnd)
            }
            b')' | b'{' | b'}' => {
                self.pos += 1;
                Ok(self.stray())
            }
            _ => Ok(Token::Keyword(self.regular_run())),
        }
    }

    fn stray(&self) -> Token<'a> {
        Token::Keyword(&self.buf[self.pos - 1..self.pos])
    }

    fn regular_run(&mut self) -> &'a [u8] {
        let rest = self.rest();
        let len = match rest.iter().position(|b| !is_regular(*b)) {
            Some(len) => len,
            None => {
                self.hit_end = true;
                rest.len()
            }
        };
        self.pos += len;
        &rest[..len]
    }

    /// Numeric object (§7.3.3). Integers outside `i64` become reals, reals stay finite.
    fn number(&mut self) -> Token<'a> {
        let start = self.pos;
        let mut negative = false;
        while let Some(b @ (b'+' | b'-')) = self.peek() {
            negative |= b == b'-';
            self.pos += 1;
        }
        let digits_start = self.pos;
        // Fast path: a plain integer that cannot overflow.
        let rest = self.rest();
        let mut value = 0i64;
        for (i, &b) in rest.iter().enumerate().take(19) {
            if b.is_ascii_digit() {
                if i == 18 {
                    break;
                }
                value = value * 10 + i64::from(b - b'0');
            } else if i > 0 && !matches!(b, b'.' | b'+' | b'-') {
                self.pos += i;
                return Token::Int(if negative { -value } else { value });
            } else {
                break;
            }
        }
        let mut mantissa: u64 = 0;
        let mut exact = true;
        let mut fraction_digits: Option<usize> = None;
        while let Some(b) = self.peek() {
            match b {
                b'0'..=b'9' => {
                    match mantissa
                        .checked_mul(10)
                        .and_then(|m| m.checked_add(u64::from(b - b'0')))
                    {
                        Some(m) => mantissa = m,
                        None => exact = false,
                    }
                    if let Some(n) = &mut fraction_digits {
                        *n += 1;
                    }
                }
                b'.' if fraction_digits.is_none() => fraction_digits = Some(0),
                _ => break,
            }
            self.pos += 1;
        }
        // Tolerate garbage glued to a number by some producers, such as `12-34` or `1.2.3`.
        while let Some(b'-' | b'+' | b'.') = self.peek() {
            self.pos += 1;
            while self.peek().is_some_and(|b| b.is_ascii_digit()) {
                self.pos += 1;
            }
        }
        debug_assert!(self.pos > start);

        if fraction_digits.is_none()
            && exact
            && let Ok(value) = i64::try_from(mantissa)
        {
            return Token::Int(if negative { -value } else { value });
        }
        const POW10: [f64; 23] = [
            1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15,
            1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22,
        ];
        let decimals = fraction_digits.unwrap_or(0);
        let magnitude = if exact && mantissa < (1 << 53) && decimals < POW10.len() {
            // Both operands are exactly representable, so the quotient is correctly rounded.
            mantissa as f64 / POW10[decimals]
        } else {
            let text = &self.buf[digits_start..self.pos];
            let mut dots = 0;
            let end = text
                .iter()
                .position(|&b| {
                    dots += usize::from(b == b'.');
                    dots > 1 || !(b.is_ascii_digit() || b == b'.')
                })
                .unwrap_or(text.len());
            std::str::from_utf8(&text[..end])
                .ok()
                .and_then(|s| s.parse::<f64>().ok())
                .unwrap_or(0.0)
                .min(f64::MAX)
        };
        Token::Real(if negative { -magnitude } else { magnitude })
    }

    /// Name object (§7.3.5); the slash is already consumed.
    fn name(&mut self) -> NovaResult<Token<'a>> {
        let raw = self.regular_run();
        if raw.len() > MAX_NAME_LEN * 3 {
            return Err(name_too_long());
        }
        let name = if raw.contains(&b'#') {
            let mut out = Vec::with_capacity(raw.len());
            let mut i = 0;
            while i < raw.len() {
                if raw[i] == b'#'
                    && let (Some(hi), Some(lo)) = (hex_at(raw, i + 1), hex_at(raw, i + 2))
                {
                    out.push(hi << 4 | lo);
                    i += 3;
                } else {
                    out.push(raw[i]);
                    i += 1;
                }
            }
            Cow::Owned(out)
        } else {
            Cow::Borrowed(raw)
        };
        if name.len() > MAX_NAME_LEN {
            return Err(name_too_long());
        }
        Ok(Token::Name(name))
    }

    /// Literal string (§7.3.4.2); the opening parenthesis is already consumed.
    fn literal_string(&mut self) -> NovaResult<Token<'a>> {
        let mut out = Vec::new();
        let mut depth = 1usize;
        loop {
            let b = self
                .bump()
                .ok_or_else(|| parse_error("unterminated literal string"))?;
            match b {
                b'(' => {
                    depth += 1;
                    out.push(b);
                }
                b')' => {
                    depth -= 1;
                    if depth == 0 {
                        return Ok(Token::String(out));
                    }
                    out.push(b);
                }
                b'\r' => {
                    // An unescaped end-of-line of any kind reads as a single LF.
                    if self.peek() == Some(b'\n') {
                        self.pos += 1;
                    }
                    out.push(b'\n');
                }
                b'\\' => {
                    let e = self
                        .bump()
                        .ok_or_else(|| parse_error("unterminated literal string"))?;
                    match e {
                        b'n' => out.push(b'\n'),
                        b'r' => out.push(b'\r'),
                        b't' => out.push(b'\t'),
                        b'b' => out.push(0x08),
                        b'f' => out.push(0x0C),
                        b'0'..=b'7' => {
                            let mut code = u32::from(e - b'0');
                            for _ in 0..2 {
                                match self.peek() {
                                    Some(d @ b'0'..=b'7') => {
                                        code = code * 8 + u32::from(d - b'0');
                                        self.pos += 1;
                                    }
                                    _ => break,
                                }
                            }
                            out.push((code & 0xFF) as u8); // high-order overflow is ignored
                        }
                        b'\r' => {
                            if self.peek() == Some(b'\n') {
                                self.pos += 1;
                            }
                        }
                        b'\n' => {}
                        // The backslash before any other character is ignored.
                        other => out.push(other),
                    }
                }
                _ => out.push(b),
            }
            if out.len() > MAX_STRING_LEN {
                return Err(NovaError::LimitExceeded("string token too long".into()));
            }
        }
    }

    /// Hexadecimal string (§7.3.4.3); the opening `<` is already consumed.
    fn hex_string(&mut self) -> NovaResult<Token<'a>> {
        let mut out = Vec::new();
        let mut high: Option<u8> = None;
        loop {
            let b = self
                .bump()
                .ok_or_else(|| parse_error("unterminated hexadecimal string"))?;
            if b == b'>' {
                if let Some(h) = high {
                    out.push(h << 4); // a missing final digit is zero
                }
                return Ok(Token::String(out));
            }
            // Anything that is neither a digit nor white space is skipped as damage.
            if let Some(v) = hex_value(b) {
                match high.take() {
                    None => high = Some(v),
                    Some(h) => out.push(h << 4 | v),
                }
            }
            if out.len() > MAX_STRING_LEN {
                return Err(NovaError::LimitExceeded("string token too long".into()));
            }
        }
    }

    /// After an integer token, consumes `G R` if it follows and returns the generation number.
    /// Otherwise the position is unchanged.
    pub(crate) fn try_reference_tail(&mut self) -> Option<u16> {
        let start = self.pos;
        let found = self.reference_tail();
        if found.is_none() {
            self.pos = start;
        }
        found
    }

    fn reference_tail(&mut self) -> Option<u16> {
        self.skip_whitespace();
        let first = self.pos;
        let mut value: u32 = 0;
        while let Some(b @ b'0'..=b'9') = self.peek() {
            if self.pos - first == 5 {
                return None;
            }
            value = value * 10 + u32::from(b - b'0');
            self.pos += 1;
        }
        if self.pos == first || !self.peek().is_some_and(|b| is_whitespace(b) || b == b'%') {
            return None;
        }
        self.skip_whitespace();
        if self.bump() != Some(b'R') || self.peek().is_some_and(is_regular) {
            return None;
        }
        u16::try_from(value).ok()
    }

    /// If the `stream` keyword follows, consumes it with its end-of-line marker (§7.3.8.1) and
    /// returns true.
    pub(crate) fn enter_stream(&mut self) -> bool {
        self.skip_whitespace();
        for (i, &want) in b"stream".iter().enumerate() {
            match self.buf.get(self.pos + i) {
                Some(&b) if b == want => {}
                Some(_) => return false,
                None => {
                    self.hit_end = true;
                    return false;
                }
            }
        }
        self.pos += 6;
        // Some producers pad the keyword with blanks before the end-of-line marker.
        let after_keyword = self.pos;
        while matches!(self.peek(), Some(b' ' | b'\t')) {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'\r') => {
                self.pos += 1;
                if self.peek() == Some(b'\n') {
                    self.pos += 1;
                }
            }
            Some(b'\n') => self.pos += 1,
            _ => self.pos = after_keyword,
        }
        true
    }

    /// Recovers a damaged dictionary opening immediately following a stray keyword (such as `E<`
    /// where the first `<` of `<<` was corrupted, or stray bytes right before `<<`).
    pub(crate) fn try_damaged_dict_start(&mut self) -> bool {
        if self.peek() != Some(b'<') {
            return false;
        }
        let mut probe = self.clone();
        probe.pos += 1;
        if probe.peek() == Some(b'<') {
            self.pos += 2;
            return true;
        }
        probe.skip_whitespace();
        let next = probe.peek();
        let looks_like_dict = next == Some(b'/')
            || (next == Some(b'>') && {
                probe.pos += 1;
                probe.peek() == Some(b'>')
            });
        self.hit_end |= probe.hit_end();
        if looks_like_dict {
            self.pos += 1;
            true
        } else {
            false
        }
    }
}

fn hex_value(b: u8) -> Option<u8> {
    (b as char).to_digit(16).map(|d| d as u8)
}

fn hex_at(raw: &[u8], i: usize) -> Option<u8> {
    raw.get(i).copied().and_then(hex_value)
}

pub(crate) fn parse_error(message: impl Into<String>) -> NovaError {
    NovaError::Parse(message.into())
}

fn name_too_long() -> NovaError {
    NovaError::LimitExceeded(format!("name longer than {MAX_NAME_LEN} bytes"))
}

/// Whether `N G R` is recognized as an indirect reference.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RefMode {
    /// File bodies and object streams.
    Allow,
    /// Content streams, where indirect references are not permitted (§7.8.2).
    Forbid,
}

/// Parses one object, reading its first token from `lexer`.
pub fn parse_object(lexer: &mut Lexer<'_>, budget: &Budget) -> NovaResult<PdfObj> {
    let first = lexer.next_token()?;
    parse_object_from(lexer, first, budget, RefMode::Allow)
}

enum Frame {
    Array(Vec<PdfObj>),
    Dict {
        pairs: Vec<(Vec<u8>, PdfObj)>,
        key: Option<Vec<u8>>,
    },
}

/// Parses the object that starts with the already read token `first`.
///
/// Content-stream interpreters can use this with [`RefMode::Forbid`] for operands, after checking
/// that the token is not an operator keyword.
pub fn parse_object_from<'a>(
    lexer: &mut Lexer<'a>,
    first: Token<'a>,
    budget: &Budget,
    refs: RefMode,
) -> NovaResult<PdfObj> {
    let max_depth = budget.max_recursion_depth.min(MAX_NESTING);
    // Every element costs at least this much, whatever its size in the file.
    let max_nodes = budget.max_memory_bytes / (2 * size_of::<PdfObj>());
    let mut nodes = 0usize;
    let mut stack: Vec<Frame> = Vec::new();
    let mut token = first;
    loop {
        nodes += 1;
        if nodes > max_nodes {
            return Err(NovaError::LimitExceeded(
                "object has too many elements".into(),
            ));
        }
        let value = match token {
            Token::Int(n) => match u32::try_from(n) {
                Ok(num) if refs == RefMode::Allow => match lexer.try_reference_tail() {
                    Some(gen_num) => PdfObj::Ref(ObjRef::new(num, gen_num)),
                    None => PdfObj::Int(n),
                },
                _ => PdfObj::Int(n),
            },
            Token::Real(r) => PdfObj::Real(r),
            Token::String(s) => PdfObj::String(s),
            Token::Name(name) => {
                if let Some(Frame::Dict {
                    key: key @ None, ..
                }) = stack.last_mut()
                {
                    *key = Some(name.into_owned());
                    token = lexer.next_token()?;
                    continue;
                }
                PdfObj::Name(name.into_owned())
            }
            Token::ArrayStart | Token::DictStart => {
                if stack.len() >= max_depth {
                    return Err(NovaError::LimitExceeded(format!(
                        "objects nested deeper than {max_depth}"
                    )));
                }
                stack.push(if token == Token::ArrayStart {
                    Frame::Array(Vec::new())
                } else {
                    Frame::Dict {
                        pairs: Vec::new(),
                        key: None,
                    }
                });
                token = lexer.next_token()?;
                continue;
            }
            Token::ArrayEnd => match stack.pop() {
                Some(Frame::Array(items)) => PdfObj::Array(items),
                _ => return Err(parse_error("unexpected ']'")),
            },
            Token::DictEnd => match stack.pop() {
                // A trailing key without a value is dropped, like one with a null value.
                Some(Frame::Dict { pairs, .. }) => PdfObj::Dict(PdfDict::from_pairs(pairs)),
                _ => return Err(parse_error("unexpected '>>'")),
            },
            Token::Keyword(b"true") => PdfObj::Bool(true),
            Token::Keyword(b"false") => PdfObj::Bool(false),
            Token::Keyword(b"null") => PdfObj::Null,
            Token::Keyword(word) => {
                let shown = &word[..word.len().min(32)];
                return Err(parse_error(format!(
                    "unexpected keyword '{}'",
                    String::from_utf8_lossy(shown)
                )));
            }
            Token::Eof => return Err(parse_error("unexpected end of data inside an object")),
        };
        match stack.last_mut() {
            None => return Ok(value),
            Some(Frame::Array(items)) => items.push(value),
            Some(Frame::Dict { pairs, key }) => {
                // A value without a preceding key is damage; skipping it resynchronizes.
                if let Some(k) = key.take() {
                    pairs.push((k, value));
                }
            }
        }
        token = lexer.next_token()?;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(s: &[u8]) -> NovaResult<PdfObj> {
        parse_object(&mut Lexer::new(s), &Budget::default())
    }

    fn string(s: &[u8]) -> Vec<u8> {
        parse(s).unwrap().as_str_bytes().unwrap().to_vec()
    }

    #[test]
    fn numbers() {
        for (text, want) in [
            ("123", PdfObj::Int(123)),
            ("+17", PdfObj::Int(17)),
            ("-98", PdfObj::Int(-98)),
            ("34.5", PdfObj::Real(34.5)),
            ("-3.62", PdfObj::Real(-3.62)),
            ("4.", PdfObj::Real(4.0)),
            ("-.002", PdfObj::Real(-0.002)),
            ("9223372036854775807", PdfObj::Int(i64::MAX)),
            ("9223372036854775808", PdfObj::Real(9223372036854775808.0)),
            (
                "0.12345678901234567890123",
                PdfObj::Real(0.123_456_789_012_345_68),
            ),
            ("1.2.3", PdfObj::Real(1.2)),
            ("12-34", PdfObj::Int(12)),
        ] {
            assert_eq!(parse(text.as_bytes()).unwrap(), want, "{text}");
        }
    }

    #[test]
    fn huge_numbers_stay_finite_and_lone_signs_progress() {
        let mut text = vec![b'9'; 5000];
        assert_eq!(parse(&text).unwrap(), PdfObj::Real(f64::MAX));
        text.insert(0, b'-');
        assert_eq!(parse(&text).unwrap(), PdfObj::Real(-f64::MAX));
        for s in ["-", "+", ".", "--", "-."] {
            assert_eq!(parse(s.as_bytes()).unwrap().as_f64().unwrap().abs(), 0.0);
        }
    }

    #[test]
    fn names() {
        let name = |s: &[u8]| parse(s).unwrap().as_name().unwrap().to_vec();
        assert_eq!(name(b"/Name1 "), b"Name1");
        assert_eq!(
            name(b"/A;Name_With-Various***Characters?"),
            b"A;Name_With-Various***Characters?"
        );
        assert_eq!(name(b"/Lime#20Green"), b"Lime Green");
        assert_eq!(name(b"/paired#28#29parentheses"), b"paired()parentheses");
        assert_eq!(name(b"/ "), b"");
        assert_eq!(name(b"/Bad#G1#4"), b"Bad#G1#4");
        let mut long = vec![b'a'; MAX_NAME_LEN + 1];
        long.insert(0, b'/');
        assert!(matches!(parse(&long), Err(NovaError::LimitExceeded(_))));
    }

    #[test]
    fn literal_strings() {
        assert_eq!(string(b"(a (nested (x)) b)"), b"a (nested (x)) b");
        assert_eq!(
            string(b"(\\n\\r\\t\\b\\f\\(\\)\\\\\\q)"),
            b"\n\r\t\x08\x0C()\\q"
        );
        assert_eq!(string(b"(\\0053\\53\\5x\\777)"), b"\x053+\x05x\xFF");
        assert_eq!(
            string(b"(one \\\r\ntwo\\\nthree\\\rfour)"),
            b"one twothreefour"
        );
        assert_eq!(string(b"(a\r\nb\rc\nd)"), b"a\nb\nc\nd");
        assert!(parse(b"(never closed \\").is_err());
        assert!(parse(b"((unbalanced)").is_err());
    }

    #[test]
    fn hex_strings() {
        assert_eq!(string(b"<4E6F76 20\n73>"), b"Nov s");
        assert_eq!(string(b"<901FA>"), [0x90, 0x1F, 0xA0]);
        assert_eq!(string(b"<>"), b"");
        assert!(parse(b"<12").is_err());
    }

    #[test]
    fn containers_and_references() {
        let o = parse(b"<< /A [1 2 0 R 3 4 true null (x)] /B<</C/D>>/E 12 0 R/F 5 % c\n /G 1.5>>");
        let o = o.unwrap();
        let d = o.as_dict().unwrap();
        let a = d.get(b"A").unwrap().as_array().unwrap();
        assert_eq!(a.len(), 7);
        assert_eq!(a[1], PdfObj::Ref(ObjRef::new(2, 0)));
        assert_eq!(a[3], PdfObj::Int(4));
        assert_eq!(
            d.get(b"B")
                .unwrap()
                .as_dict()
                .unwrap()
                .get(b"C")
                .unwrap()
                .as_name(),
            Some(&b"D"[..])
        );
        assert_eq!(d.get(b"E").unwrap().as_ref(), Some(ObjRef::new(12, 0)));
        assert_eq!(d.get(b"F"), Some(&PdfObj::Int(5)));
        assert_eq!(parse(b"1 0 Rx").unwrap(), PdfObj::Int(1));
        assert_eq!(parse(b"1 99999 R").unwrap(), PdfObj::Int(1));
    }

    #[test]
    fn content_mode_does_not_build_references() {
        let mut lx = Lexer::new(b"[1 0 R]");
        let first = lx.next_token().unwrap();
        assert!(parse_object_from(&mut lx, first, &Budget::default(), RefMode::Forbid).is_err());
    }

    #[test]
    fn malformed_containers_fail_cleanly() {
        for s in [
            &b"[1 2"[..],
            b"<</A 1",
            b"]",
            b">>",
            b"[1 >>",
            b"<</A ]",
            b"[1 endobj",
            b"",
            b"%x",
        ] {
            assert!(parse(s).is_err(), "{}", String::from_utf8_lossy(s));
        }
        let d = parse(b"<</A 1 2 /B 3 /C>>").unwrap();
        let d = d.as_dict().unwrap();
        assert_eq!((d.len(), d.get(b"B")), (2, Some(&PdfObj::Int(3))));
    }

    #[test]
    fn deep_nesting_is_limited() {
        for open in [&b"["[..], b"<</A "] {
            let deep = open.repeat(10_000);
            assert!(matches!(parse(&deep), Err(NovaError::LimitExceeded(_))));
            let unlimited = Budget {
                max_recursion_depth: usize::MAX,
                ..Budget::default()
            };
            assert!(matches!(
                parse_object(&mut Lexer::new(&deep), &unlimited),
                Err(NovaError::LimitExceeded(_))
            ));
        }
        let ok = [b"[".repeat(64), b"]".repeat(64)].concat();
        assert!(parse(&ok).is_ok());
    }

    #[test]
    fn element_count_respects_memory_budget() {
        let budget = Budget {
            max_memory_bytes: 64 * 1000,
            ..Budget::default()
        };
        let big = [&b"["[..], &b"1 ".repeat(5000), b"]"].concat();
        assert!(matches!(
            parse_object(&mut Lexer::new(&big), &budget),
            Err(NovaError::LimitExceeded(_))
        ));
    }

    #[test]
    fn wide_dictionary() {
        let mut s = b"<<".to_vec();
        for i in 0..5000 {
            s.extend_from_slice(format!("/K{i} {i} ").as_bytes());
        }
        s.extend_from_slice(b">>");
        let o = parse(&s).unwrap();
        let d = o.as_dict().unwrap();
        assert_eq!(d.len(), 5000);
        for i in 0..5000 {
            assert_eq!(d.get(format!("K{i}")), Some(&PdfObj::Int(i)));
        }
    }

    #[test]
    fn arbitrary_bytes_never_panic_or_stall() {
        let mut state = 0x2545_F491_4F6C_DD1Du64;
        let alphabet = b"()<>[]{}/%#\\ \r\n0123456789+-.RobjstreamA\x00\xFF";
        for _ in 0..3000 {
            let mut data = Vec::new();
            for _ in 0..60 {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                data.push(alphabet[(state % alphabet.len() as u64) as usize]);
            }
            let _ = parse(&data);
            let mut lx = Lexer::new(&data);
            for step in 0.. {
                assert!(step <= data.len(), "lexer stalled");
                if matches!(lx.next_token(), Ok(Token::Eof)) {
                    break;
                }
            }
        }
    }
}
