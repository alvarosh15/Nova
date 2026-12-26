//! Operands and operators of content streams (ISO 32000-1 §7.8.2).
//!
//! Content streams may have tens of millions of tokens, nearly all of them plain numbers and short
//! operators. [`scan`] reads those without copying anything. It leaves the rest, everything unusual
//! included, to the [`Lexer`](nova_parse::Lexer), and never gives a different result.

use nova_core::{NovaError, NovaResult};
use nova_parse::PdfObj;
use nova_parse::lexer::{MAX_NAME_LEN, is_regular, is_whitespace};

/// Operand waiting for its operator.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Operand<'c> {
    Number(f64),
    Name(&'c [u8]),
    String(&'c [u8]),
    /// Anything else, or what had to be decoded.
    Object(PdfObj),
    Shared(&'c PdfObj),
}

impl Operand<'_> {
    pub(crate) fn number(&self) -> Option<f64> {
        match self {
            Self::Number(v) => Some(*v),
            other => other.object()?.as_f64(),
        }
    }

    pub(crate) fn object(&self) -> Option<&PdfObj> {
        match self {
            Self::Object(o) => Some(o),
            Self::Shared(o) => Some(o),
            _ => None,
        }
    }

    pub(crate) fn name(&self) -> Option<&[u8]> {
        match self {
            Self::Name(n) => Some(n),
            other => other.object()?.as_name(),
        }
    }

    pub(crate) fn string(&self) -> Option<&[u8]> {
        match self {
            Self::String(s) => Some(s),
            other => other.object()?.as_str_bytes(),
        }
    }

    pub(crate) fn array(&self) -> Option<&[PdfObj]> {
        self.object()?.as_array()
    }

    /// Copy that does not depend on the content.
    pub(crate) fn into_owned(self) -> Operand<'static> {
        match self {
            Self::Number(v) => Operand::Number(v),
            Self::Name(n) => Operand::Object(PdfObj::Name(n.to_vec())),
            Self::String(s) => Operand::Object(PdfObj::String(s.to_vec())),
            Self::Object(o) => Operand::Object(o),
            Self::Shared(o) => Operand::Object(o.clone()),
        }
    }
}

fn bad(message: impl Into<String>) -> NovaError {
    NovaError::Render(message.into())
}

/// The last `N` operands, which must be finite numbers.
pub(crate) fn numbers<const N: usize>(operands: &[Operand<'_>]) -> NovaResult<[f64; N]> {
    let missing = || bad(format!("operator needs {N} numbers"));
    let first = operands.len().checked_sub(N).ok_or_else(missing)?;
    let mut out = [0.0; N];
    for (o, v) in out.iter_mut().zip(&operands[first..]) {
        *o = v.number().filter(|v| v.is_finite()).ok_or_else(missing)?;
    }
    Ok(out)
}

pub(crate) fn name<'o>(operands: &'o [Operand<'_>]) -> NovaResult<&'o [u8]> {
    let name = operands.last().and_then(Operand::name);
    name.ok_or_else(|| bad("operator needs a name"))
}

pub(crate) fn string<'o>(operands: &'o [Operand<'_>]) -> NovaResult<&'o [u8]> {
    let string = operands.last().and_then(Operand::string);
    string.ok_or_else(|| bad("operator needs a string"))
}

/// What [`scan`] recognizes.
#[derive(Debug, PartialEq)]
pub(crate) enum Scanned<'c> {
    Operand(Operand<'c>),
    /// At most three characters, so none of `true`, `false` and `null`.
    Operator(&'c [u8]),
}

/// Reads the token that follows `at`, and returns the position after it.
///
/// `None` stands for anything out of the ordinary, tokens that reach the end of `content` included:
/// they could be longer if it is part of something larger.
#[inline(always)]
pub(crate) fn scan(content: &[u8], mut at: usize) -> Option<(Scanned<'_>, usize)> {
    let first = loop {
        let b = *content.get(at)?;
        if !is_whitespace(b) {
            break b;
        }
        at += 1;
    };
    match first {
        b'0'..=b'9' | b'-' | b'.' | b'+' => {
            let (value, end) = short_number(content, at).or_else(|| number(content, at))?;
            Some((Scanned::Operand(Operand::Number(value)), end))
        }
        b'a'..=b'z' | b'A'..=b'Z' | b'\'' | b'"' => {
            let mut end = at + 1;
            while is_regular(*content.get(end)?) {
                end += 1;
                if end - at > 3 {
                    return None;
                }
            }
            Some((Scanned::Operator(&content[at..end]), end))
        }
        b'/' => {
            let start = at + 1;
            let rest = content.get(start..)?;
            let length = rest.iter().position(|b| !is_regular(*b) || *b == b'#')?;
            if rest[length] == b'#' || length > MAX_NAME_LEN {
                return None;
            }
            let name = Operand::Name(&rest[..length]);
            Some((Scanned::Operand(name), start + length))
        }
        b'(' => {
            let start = at + 1;
            let rest = content.get(start..)?;
            let special = |b: &u8| matches!(b, b'(' | b')' | b'\\' | b'\r');
            let length = rest.iter().position(special)?;
            let end = start + length + 1;
            if rest[length] != b')' || end >= content.len() {
                return None;
            }
            let string = Operand::String(&rest[..length]);
            Some((Scanned::Operand(string), end))
        }
        _ => None,
    }
}

const EACH: u64 = 0x0101_0101_0101_0101;

/// How many digits there are at the start of eight bytes, the first of which is the lowest one.
#[inline(always)]
fn digits_at_start(digits: u64) -> u32 {
    // Only what is not a digit reaches the upper half of its byte. The carry goes to the next one,
    // which does not matter any more.
    let others = (digits | digits.wrapping_add(EACH * 6)) & (EACH * 0xF0);
    others.trailing_zeros() / 8
}

/// Value of the first `count` digits of eight bytes, which are from one to eight.
#[inline(always)]
fn value_of(digits: u64, count: u32) -> u64 {
    // Eight digits, with zeros before the first one, added up by pairs.
    let all = digits << (64 - 8 * count);
    let pairs = all.wrapping_mul(10).wrapping_add(all >> 8);
    const PAIRS: u64 = 0x0000_00FF_0000_00FF;
    let first = (pairs & PAIRS).wrapping_mul(100 + (1_000_000 << 32));
    let second = ((pairs >> 16) & PAIRS).wrapping_mul(1 + (10_000 << 32));
    first.wrapping_add(second) >> 32
}

/// Reads a number like `12.3456` or `12`, with seven digits at most at each side.
///
/// Where the next token starts is the only thing that whoever calls has to wait for, so it is found
/// out first, from all the bytes at once.
#[inline(always)]
pub(crate) fn short_number(content: &[u8], at: usize) -> Option<(f64, usize)> {
    const POW10: [u32; 8] = [1, 10, 100, 1_000, 10_000, 100_000, 1_000_000, 10_000_000];
    /// Upper bit of the bytes that are not in `./0123456789`.
    #[inline(always)]
    fn others(word: u64) -> u64 {
        let low = word & (EACH * 0x7F);
        let from_dot = low + EACH * (0x80 - 0x2E);
        let after_nine = low + EACH * (0x80 - 0x3A);
        (!from_dot | after_nine | word) & (EACH * 0x80)
    }
    let negative = content[at] == b'-';
    let start = at + usize::from(negative);
    let text: &[u8; 16] = content.get(start..)?.first_chunk()?;
    let word = |from: usize| Some(u64::from_le_bytes(*text.get(from..)?.first_chunk()?));
    let (first, second) = (word(0)?, word(8)?);
    let length = match others(first) {
        0 => 8 + others(second).trailing_zeros() / 8,
        others => others.trailing_zeros() / 8,
    };
    let end = start + length as usize;

    let digits = first ^ (EACH * 0x30);
    let whole = digits_at_start(digits);
    if whole == 0 || whole == 8 || matches!(content.get(end)?, b'+' | b'-') {
        return None;
    }
    if whole == length {
        // Integers have no negative zero.
        let value = value_of(digits, whole) as i64;
        return Some(((if negative { -value } else { value }) as f64, end));
    }
    let decimals = length - whole - 1;
    let fraction = word(whole as usize + 1)? ^ (EACH * 0x30);
    let is_plain = text[whole as usize] == b'.' && digits_at_start(fraction) == decimals;
    if !is_plain || decimals == 0 || decimals == 8 {
        return None;
    }
    let scale = POW10[decimals as usize];
    let value = value_of(digits, whole) * u64::from(scale) + value_of(fraction, decimals);
    let value = value as f64 / f64::from(scale);
    Some((if negative { -value } else { value }, end))
}

/// Reads a number (§7.3.3) with digits enough to be exact as a quotient of two `f64`.
#[inline(never)]
fn number(content: &[u8], at: usize) -> Option<(f64, usize)> {
    const MAX_DIGITS: usize = 18;
    const POW10: [f64; MAX_DIGITS + 1] = [
        1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16,
        1e17, 1e18,
    ];
    let negative = content[at] == b'-';
    let start = at + usize::from(matches!(content[at], b'-' | b'+'));
    let mut mantissa = 0u64;
    let mut digits = |mut at: usize| {
        loop {
            let b = *content.get(at)?;
            let digit = b.wrapping_sub(b'0');
            if digit > 9 {
                return Some((b, at));
            }
            // It cannot matter that it overflows: there would be too many digits.
            mantissa = mantissa.wrapping_mul(10).wrapping_add(u64::from(digit));
            at += 1;
        }
    };
    let (mut next, mut end) = digits(start)?;
    let mut count = end - start;
    let mut decimals = None;
    if next == b'.' {
        let from = end + 1;
        (next, end) = digits(from)?;
        decimals = Some(end - from);
        count += end - from;
    }
    // What some producers glue to numbers is skipped in another way.
    let is_plain = (1..=MAX_DIGITS).contains(&count) && !matches!(next, b'.' | b'+' | b'-');
    if !is_plain || mantissa >= 1 << 53 {
        return None;
    }
    let value = match decimals {
        // Integers have no negative zero.
        None => {
            return Some((
                (mantissa as i64 * if negative { -1 } else { 1 }) as f64,
                end,
            ));
        }
        Some(decimals) => mantissa as f64 / POW10[decimals],
    };
    Some((if negative { -value } else { value }, end))
}

#[cfg(test)]
mod tests {
    use super::*;
    use nova_core::Budget;
    use nova_parse::{Lexer, RefMode, Token, parse_object_from};

    #[test]
    fn it_agrees_with_the_lexer_or_abstains() {
        let words: [&[u8]; 66] = [
            b"0",
            b"-0",
            b"-0.0",
            b"+3",
            b"--3",
            b"+-3",
            b"12",
            b"-12.5",
            b".5",
            b"-.5",
            b"5.",
            b".",
            b"-",
            b"+",
            b"1.2.3",
            b"12-34",
            b"1e5",
            b"1234567890.0625",
            b"9007199254740991",
            b"9007199254740993",
            b"0.1234567890123456",
            b"123456789012345678",
            b"1234567890123456789",
            b"99999999999999999999999",
            b"-92233720368547758080",
            b"0.000000000000000001",
            b"re",
            b"m",
            b"f*",
            b"'",
            b"\"",
            b"true",
            b"false",
            b"null",
            b"BDC",
            b"scn",
            b"endstream",
            b"T*",
            b"d0",
            b"/Name",
            b"/",
            b"/A#42",
            b"/a/b",
            b"(text)",
            b"()",
            b"(a(b)c)",
            b"(a\\)b)",
            b"(a\rb)",
            b"(open",
            b"<41>",
            b"[1 2]",
            b"%x\n7",
            b"]",
            b">>",
            b"\x80",
            b"q%",
            b"12/N",
            b"7(x)",
            b"1234567.7654321",
            b"12345678.1",
            b"1.12345678",
            b"0.0000001",
            b"-0007.0500",
            b"9999999.9999999",
            b"3.14159x",
            b"8.5-3",
        ];
        let ends: [&[u8]; 9] = [
            b"",
            b" ",
            b"\n",
            b"[",
            b"%c",
            b"(x)",
            b".5 ",
            b" 1 2 3 4 5",
            b"\xFF\xFA\x0A 12345",
        ];
        let mut read = 0;
        for word in words {
            for end in ends {
                let content = [b" \t", word, end].concat();
                let Some((found, after)) = scan(&content, 0) else {
                    continue;
                };
                read += 1;
                assert!(after < content.len());
                let mut lexer = Lexer::new(&content);
                let expected = match lexer.next_token().unwrap() {
                    Token::Keyword(k) => Scanned::Operator(k),
                    first => {
                        let budget = Budget::default();
                        let object =
                            parse_object_from(&mut lexer, first, &budget, RefMode::Forbid).unwrap();
                        let value = object.as_f64();
                        Scanned::Operand(value.map_or(Operand::Object(object), Operand::Number))
                    }
                };
                let found = match found {
                    Scanned::Operand(o) => {
                        let o = o.into_owned();
                        if let (Some(a), Scanned::Operand(b)) = (o.number(), &expected) {
                            assert_eq!(a.to_bits(), b.number().unwrap().to_bits());
                        }
                        Scanned::Operand(o)
                    }
                    operator => operator,
                };
                assert_eq!(found, expected, "{}", String::from_utf8_lossy(&content));
                assert_eq!(after, lexer.pos());
            }
        }
        assert!(read > 150, "{read}");
    }

    #[test]
    fn operands_keep_their_values_when_the_content_goes_away() {
        let owned: Vec<Operand<'static>> = {
            let content = b"/F1 (ab) 2.5 ".to_vec();
            let mut at = 0;
            let mut found = Vec::new();
            while let Some((Scanned::Operand(o), next)) = scan(&content, at) {
                found.push(o.into_owned());
                at = next;
            }
            found
        };
        assert_eq!(owned[0].name(), Some(&b"F1"[..]));
        assert_eq!(string(&owned[..2]).unwrap(), b"ab");
        assert_eq!(numbers(&owned).unwrap(), [2.5]);
        assert!(numbers::<2>(&owned).is_err() && name(&owned).is_err());
    }
}
