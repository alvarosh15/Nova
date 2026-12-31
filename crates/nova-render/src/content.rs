//! Operands and operators of content streams (ISO 32000-1 §7.8.2).
//!
//! Content streams may have tens of millions of tokens, nearly all of them plain numbers and short
//! operators. [`scan`] reads those without copying anything. It leaves the rest, everything unusual
//! included, to the [`Lexer`](nova_parse::Lexer), and never gives a different result.

use nova_core::{Budget, NovaError, NovaResult};
use nova_parse::lexer::{MAX_NAME_LEN, is_regular, is_whitespace};
use nova_parse::{Lexer, PdfObj, RefMode, Token, parse_object_from};

/// Operand waiting for its operator.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Operand<'c> {
    Number(f64),
    Name(&'c [u8]),
    String(&'c [u8]),
    /// Anything else, or what had to be decoded.
    Object(PdfObj),
    Shared(&'c PdfObj),
    /// Array for `TJ`, with the content that its strings are in.
    Shown(&'c [Shown], &'c [u8]),
}

/// Element of the array of `TJ`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Shown {
    /// Where a string without escapes starts and ends.
    Text(u32, u32),
    Gap(f64),
}

/// The same with the string itself.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum ShownText<'c> {
    Text(&'c [u8]),
    Gap(f64),
}

/// Reads an array of numbers and strings without escapes that is followed by `TJ`. `at` is the
/// position after its `[`, and the one after its `]` is returned.
pub(crate) fn shown_array(content: &[u8], mut at: usize, out: &mut Vec<Shown>) -> Option<usize> {
    // Positions have to fit.
    u32::try_from(content.len()).ok()?;
    let from = out.len();
    let after = loop {
        match content.get(at) {
            Some(b']') => break Some(at + 1),
            Some(b' ' | b'\n' | b'\r') => at += 1,
            _ => match scan(content, at) {
                Some((Scanned::Operand(Operand::Number(v)), next)) => {
                    out.push(Shown::Gap(v));
                    at = next;
                }
                Some((Scanned::Operand(Operand::String(s)), next)) => {
                    let end = next - 1;
                    out.push(Shown::Text((end - s.len()) as u32, end as u32));
                    at = next;
                }
                _ => break None,
            },
        }
    };
    let is_shown = after.is_some_and(|after| {
        let rest = content[after..].trim_ascii_start();
        rest.starts_with(b"TJ") && rest.get(2).is_some_and(|b| !is_regular(*b))
    });
    if !is_shown {
        out.truncate(from);
        return None;
    }
    after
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

    /// What an array for `TJ` shows, whatever way it is stored.
    pub(crate) fn shown(&self) -> Option<impl Iterator<Item = ShownText<'_>>> {
        let (items, text, objects) = match self {
            Self::Shown(items, text) => (*items, *text, &[][..]),
            other => (&[][..], &[][..], other.array()?),
        };
        let items = items.iter().map(|item| match *item {
            Shown::Text(from, to) => ShownText::Text(&text[from as usize..to as usize]),
            Shown::Gap(v) => ShownText::Gap(v),
        });
        let objects = objects.iter().filter_map(|o| match o.as_str_bytes() {
            Some(text) => Some(ShownText::Text(text)),
            None => o.as_f64().filter(|v| v.is_finite()).map(ShownText::Gap),
        });
        Some(items.chain(objects))
    }

    /// Copy that does not depend on the content.
    pub(crate) fn into_owned(self) -> Operand<'static> {
        match self {
            Self::Number(v) => Operand::Number(v),
            Self::Name(n) => Operand::Object(PdfObj::Name(n.to_vec())),
            Self::String(s) => Operand::Object(PdfObj::String(s.to_vec())),
            Self::Object(o) => Operand::Object(o),
            Self::Shared(o) => Operand::Object(o.clone()),
            Self::Shown(items, text) => {
                let item = |item: &Shown| match *item {
                    Shown::Text(from, to) => {
                        PdfObj::String(text[from as usize..to as usize].to_vec())
                    }
                    Shown::Gap(v) => PdfObj::Real(v),
                };
                Operand::Object(PdfObj::Array(items.iter().map(item).collect()))
            }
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
            let length = plain_length(rest)?;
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

/// Position from `at` on of the next token, after white space and comments (§7.2.3).
///
/// A comment that is not over at the end of `content` is not skipped, because it could go on if that
/// is part of something larger. Nothing else that is returned starts with `%`.
pub(crate) fn skip_blank(content: &[u8], mut at: usize) -> usize {
    while let Some(&b) = content.get(at) {
        if b == b'%' {
            let ends = |b: &u8| matches!(b, b'\n' | b'\r');
            match content[at..].iter().position(ends) {
                Some(length) => at += length,
                None => break,
            }
        } else if !is_whitespace(b) {
            break;
        }
        at += 1;
    }
    at
}

/// Takes from `content` what has been used of it. Of a comment that goes on after its end, only the
/// start is kept: comments may be of any length, and nothing in them matters.
pub(crate) fn forget_used(content: &mut Vec<u8>, used: usize) {
    content.drain(..used);
    if content.first() == Some(&b'%') {
        content.truncate(1);
    } else if (content.starts_with(b"[") || content.starts_with(b"<<")) && content.contains(&b'%') {
        // Only walk the unfinished composite. In particular BI and its binary payload
        // must stay opaque. Let the ordinary lexer handle strings and their escapes.
        let (mut read, mut write, mut depth) = (0, 0, 0usize);
        while read < content.len() {
            let next = skip_blank(content, read);
            if next > read {
                content[write] = b' ';
                write += 1;
                read = next;
            }
            if content.get(read) == Some(&b'%') {
                content[write] = b'%';
                write += 1;
                read = content.len();
                break;
            }
            let mut lexer = Lexer::new(&content[read..]);
            match lexer.next_token() {
                Ok(Token::ArrayStart | Token::DictStart) => depth += 1,
                Ok(Token::ArrayEnd | Token::DictEnd) => depth -= 1,
                Ok(Token::Eof) | Err(_) => break,
                _ => {}
            }
            let len = lexer.pos();
            content.copy_within(read..read + len, write);
            write += len;
            read += len;
            if depth == 0 {
                break;
            }
        }
        content.copy_within(read.., write);
        content.truncate(write + content.len() - read);
    }
}

/// Operators that an array may have among its elements.
const MAX_STRAY_OPERATORS: usize = 256;

/// Parses the operand that starts with the token `first`, already read, which is not an operator.
///
/// Some producers leave operators inside of the arrays of `TJ`. Like most viewers this skips them,
/// unless the array is not closed before another one starts: then what is missing is its end, and
/// content goes on after the first operator. With `more`, content is the start of something longer,
/// and the lexer is left at its end if the array may be closed after it.
pub(crate) fn parse_operand<'c>(
    lexer: &mut Lexer<'c>,
    first: Token<'c>,
    budget: &Budget,
    more: bool,
) -> NovaResult<PdfObj> {
    let mut again = (first == Token::ArrayStart).then(|| lexer.clone());
    let result = parse_object_from(lexer, first, budget, RefMode::Forbid);
    let (Some(again), Err(NovaError::Parse(_))) = (&mut again, &result) else {
        return result;
    };
    if let Some(items) = array_with_operators(again, budget) {
        lexer.set_pos(again.pos());
        return Ok(PdfObj::Array(items));
    }
    if more && again.rest().is_empty() {
        lexer.set_pos(again.pos());
    }
    result
}

/// Elements of an array whose `[` has been read, without the operators among them.
fn array_with_operators(lexer: &mut Lexer<'_>, budget: &Budget) -> Option<Vec<PdfObj>> {
    let max_items = budget.max_memory_bytes / (2 * size_of::<PdfObj>());
    let (mut items, mut operators) = (Vec::new(), 0);
    loop {
        let item = match lexer.next_token().ok()? {
            Token::ArrayEnd => return Some(items),
            Token::ArrayStart | Token::DictEnd | Token::Eof => return None,
            Token::Keyword(word) if !matches!(word, b"true" | b"false" | b"null") => {
                operators += 1;
                if operators > MAX_STRAY_OPERATORS {
                    return None;
                }
                continue;
            }
            first => parse_object_from(lexer, first, budget, RefMode::Forbid).ok()?,
        };
        if items.len() >= max_items {
            return None;
        }
        items.push(item);
    }
}

const EACH: u64 = 0x0101_0101_0101_0101;

/// Position of the first byte of a literal string that is not just a character.
#[inline(always)]
fn plain_length(text: &[u8]) -> Option<usize> {
    /// Upper bit of the first byte that is zero, and maybe of others after it.
    #[inline(always)]
    fn zeros(word: u64) -> u64 {
        word.wrapping_sub(EACH) & !word & (EACH * 0x80)
    }
    let mut at = 0;
    while let Some(word) = text[at..].first_chunk() {
        let word = u64::from_le_bytes(*word);
        // Parentheses only differ in the last bit.
        let found = zeros((word & (EACH * 0xFE)) ^ (EACH * 0x28))
            | zeros(word ^ (EACH * 0x5C))
            | zeros(word ^ (EACH * 0x0D));
        if found != 0 {
            return Some(at + found.trailing_zeros() as usize / 8);
        }
        at += 8;
    }
    let special = |b: &u8| matches!(b, b'(' | b')' | b'\\' | b'\r');
    Some(at + text[at..].iter().position(special)?)
}

/// How many digits there are at the start of eight bytes, the first of which is the lowest one.
#[inline(always)]
fn digits_at_start(digits: u64) -> u32 {
    // Only what is not a digit reaches the upper half of its byte. The carry goes to the next one,
    // which does not matter any more.
    let others = (digits | digits.wrapping_add(EACH * 6)) & (EACH * 0xF0);
    others.trailing_zeros() / 8
}

/// Value of eight digits, the first of which is in the lowest byte.
#[inline(always)]
fn value_of(digits: u64) -> u64 {
    // They are added up by pairs: from eight digits to four numbers, then two and then one.
    let pairs = (digits.wrapping_mul(10).wrapping_add(digits >> 8)) & 0x00FF_00FF_00FF_00FF;
    let fours = (pairs.wrapping_mul(100).wrapping_add(pairs >> 16)) & 0x0000_FFFF_0000_FFFF;
    (fours.wrapping_mul(10_000).wrapping_add(fours >> 32)) & 0xFFFF_FFFF
}

/// Value of the first `count` digits of eight bytes, which are from one to eight.
#[inline(always)]
fn first_digits(digits: u64, count: u32) -> u64 {
    // With zeros before the first one.
    value_of(digits << (64 - 8 * count))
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
        let value = first_digits(digits, whole) as i64;
        return Some(((if negative { -value } else { value }) as f64, end));
    }
    let decimals = length - whole - 1;
    let fraction = word(whole as usize + 1)? ^ (EACH * 0x30);
    let is_plain = text[whole as usize] == b'.' && digits_at_start(fraction) == decimals;
    if !is_plain || decimals == 0 || decimals == 8 {
        return None;
    }
    let scale = POW10[decimals as usize];
    let value = first_digits(digits, whole) * u64::from(scale) + first_digits(fraction, decimals);
    let value = value as f64 / f64::from(scale);
    Some((if negative { -value } else { value }, end))
}

/// Bytes that [`spaced_number`] looks at.
pub(crate) const SPACED: usize = 17;

/// Reads a number like `-12.3456` or `12` with white space after it, and returns also its length,
/// that white space included. There may be seven digits at most at each side of the point. The first
/// byte has to be one of those that numbers start with.
///
/// Nearly all the numbers of crowded contents are like that. Whatever is not is left to [`scan`].
#[inline(always)]
pub(crate) fn spaced_number(text: &[u8; SPACED]) -> Option<(f64, usize)> {
    // Signs can be foreseen, so that nothing has to wait for them.
    if text[0] == b'-' {
        let (value, length) = spaced_digits::<true>(text.last_chunk()?)?;
        return Some((value, length + 1));
    }
    spaced_digits::<false>(text.first_chunk()?)
}

/// The same without the sign, which is given.
///
/// The digits at both sides of the point are joined, so that they are converted at once.
#[inline(always)]
fn spaced_digits<const NEGATIVE: bool>(text: &[u8; 16]) -> Option<(f64, usize)> {
    const BLANK: u64 = 1 << b' ' | 1 << b'\n' | 1 << b'\r' | 1 << b'\t' | 1 << 12 | 1;
    /// By what to divide ten digits, given how many of them are before the point.
    const SCALES: [f64; 8] = [1e10, 1e9, 1e8, 1e7, 1e6, 1e5, 1e4, 1e3];
    /// Ten digits and the point.
    const USUAL_LENGTH: u32 = 11;
    /// Bit that digits have, unlike the point and white space.
    const DIGIT: u64 = EACH << 4;
    let first = u64::from_le_bytes(*text.first_chunk()?) ^ (EACH * 0x30);
    let others = first & DIGIT;
    let after = others & others.wrapping_sub(1);
    // Whoever calls needs to know where the next token starts before going on. The usual lengths
    // are told apart by comparing, although counting is shorter, because the processor foresees
    // the results: numbers written by the same program are alike.
    let length = if after != 0 {
        after.trailing_zeros() / 8
    } else {
        let second = (u64::from_le_bytes(*text.last_chunk()?) ^ (EACH * 0x30)) & DIGIT;
        let is_other = |byte: u32| second & (0x10 << (8 * byte)) != 0;
        if is_other(0) {
            8
        } else if is_other(1) {
            9
        } else if is_other(2) {
            10
        } else if is_other(3) {
            11
        } else {
            8 + second.trailing_zeros() / 8
        }
    };
    if others == 0 {
        return None;
    }
    let bits = others.trailing_zeros() & 0x38;
    let whole = (bits / 8) as usize;
    let digits = first & !(u64::MAX << bits);
    let is_blank = |at: usize| {
        let byte = text[at & 15];
        matches!(byte, b' ' | b'\n') || byte <= b' ' && BLANK >> (byte & 63) & 1 == 1
    };
    if text[whole] != b'.' {
        if whole == 0 || !is_blank(whole) || has_others(digits, 0) {
            return None;
        }
        // Integers have no negative zero.
        let value = value_of(digits << (64 - bits)) as i64;
        return Some(((if NEGATIVE { -value } else { value }) as f64, whole + 1));
    }
    let fraction = u64::from_le_bytes(*text[whole + 1..].first_chunk()?) ^ (EACH * 0x30);
    let decimals = length - whole as u32 - 1;
    if decimals > 7 || length == 1 || !is_blank(length as usize) {
        return None;
    }
    let fraction = fraction & !(u64::MAX << (8 * decimals));
    if length > USUAL_LENGTH {
        // There are some digits before the point, because there cannot be so many after it.
        if has_others(digits, fraction) {
            return None;
        }
        let value = value_of(digits << (64 - bits)) * 100_000_000 + value_of(fraction);
        let value = value as f64 / 1e8;
        return Some((if NEGATIVE { -value } else { value }, length as usize + 1));
    }
    let digits = digits | fraction << bits;
    // The ninth and the tenth.
    let rest = fraction >> (56 - bits) >> 8;
    if has_others(digits, rest) {
        return None;
    }
    let rest = (rest * 10 + (rest >> 8)) & 0xFF;
    let value = (value_of(digits) * 100 + rest) as f64 / SCALES[whole];
    Some((if NEGATIVE { -value } else { value }, length as usize + 1))
}

/// Whether any byte of `a` or `b` is not the value of a digit.
#[inline(always)]
fn has_others(a: u64, b: u64) -> bool {
    // Only what is not a digit reaches the upper half of its byte. The carry goes to the next one,
    // which does not matter any more.
    let reach = |digits: u64| digits | digits.wrapping_add(EACH * 6);
    (reach(a) | reach(b)) & (EACH * 0xF0) != 0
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
    fn white_space_and_whole_comments_are_blank() {
        for (content, next) in [
            (&b""[..], 0),
            (b" \t\r\n\0", 5),
            (b" 12 ", 1),
            (b"% q\n% Q\r\n S", 10),
            (b"%\n%\n", 4),
            // It may go on.
            (b" %a\n  % b", 6),
            (b"%", 0),
        ] {
            assert_eq!(skip_blank(content, 0), next, "{content:?}");
        }
        assert_eq!(skip_blank(b"q", 5), 5);
    }

    #[test]
    fn only_the_start_of_a_comment_is_kept() {
        for (content, used, left) in [
            (&b"q %abc"[..], 2, &b"%"[..]),
            (b"%abc", 0, b"%"),
            (b"q 1.5", 2, b"1.5"),
            (b"q (%", 2, b"(%"),
            (
                br"[(foo%bar)(a(b%c)d)(a\)%z)<25>%bomb",
                0,
                br"[(foo%bar)(a(b%c)d)(a\)%z)<25>%",
            ),
            (b"<< /K %abc\r 1 >>", 0, b"<< /K 1 >>"),
            (b"BI /W 1 ID %data EI", 0, b"BI /W 1 ID %data EI"),
            (b"q", 1, b""),
        ] {
            let mut content = content.to_vec();
            forget_used(&mut content, used);
            assert_eq!(content, left);
        }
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

    #[test]
    fn numbers_with_a_space_after_them_are_those_of_the_lexer() {
        let mut words: Vec<String> = [
            "0",
            "-0",
            "-0.0",
            "0.",
            "-5.",
            ".5",
            "-.5",
            ".",
            "-",
            "--1",
            "-+1",
            "+1",
            "1-2",
            "1.2.3",
            "1..2",
            "1,5",
            "12a",
            "0007",
            "1234567",
            "12345678",
            "9999999.9999999",
            "1.12345678",
            "-9999999.9999999",
            "1e5",
            "1\u{80}",
            "0.0000001",
        ]
        .map(String::from)
        .to_vec();
        let mut seed = 0x2545_F491_4F6C_DD1Du64;
        for _ in 0..20_000 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let (whole, decimals) = ((seed >> 8) % 9, (seed >> 16) % 9);
            let digits = |count: u64, of: u64| {
                let digits = of % 10u64.pow(count as u32);
                format!("{digits:0count$}", count = count as usize)
            };
            let sign = if seed & 1 == 0 { "-" } else { "" };
            let whole = digits(whole.max(1), seed >> 20);
            let (first, last) = (seed & 6 == 0, seed & 24 == 0);
            words.push(match (first, last) {
                (true, true) => format!("{sign}{whole}"),
                (true, false) => format!("{sign}.{}", digits(decimals.max(1), seed >> 30)),
                _ => format!("{sign}{whole}.{}", digits(decimals, seed >> 30)),
            });
        }
        let mut read = 0;
        for word in &words {
            for end in [
                " ", "\n", "\r", "\t", "\u{0}", "\u{c}", "/", "(", "]", "\u{1}", "l",
            ] {
                // What follows must not matter, digits above all.
                for rest in ["", "9.9 -9 9", "         "] {
                    let mut text = [b'5'; SPACED + 32];
                    let content = [word, end, rest].concat();
                    text[..content.len()].copy_from_slice(content.as_bytes());
                    let start = text.first_chunk().unwrap();
                    let Some((value, length)) = spaced_number(start) else {
                        continue;
                    };
                    read += 1;
                    assert_eq!(length, word.len() + 1, "{word:?}");
                    assert!(b"\0\t\n\x0c\r ".contains(&end.as_bytes()[0]));
                    let token = Lexer::new(word.as_bytes()).next_token().unwrap();
                    let expected = match token {
                        Token::Int(v) => v as f64,
                        Token::Real(v) => v,
                        other => panic!("{word:?} is {other:?}"),
                    };
                    assert_eq!(value.to_bits(), expected.to_bits(), "{word:?}");
                }
            }
        }
        // Those that are not have too many digits.
        assert!(read > words.len() * 6 * 3 / 2, "{read}");
    }

    #[test]
    fn strings_end_at_the_first_special_byte() {
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        for _ in 0..20_000 {
            let mut text = Vec::new();
            for _ in 0..40 {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                text.push(match seed >> 58 {
                    // Those that differ from the special ones in one bit are the easiest to miss.
                    0 => b"()\\\r"[(seed >> 20) as usize % 4],
                    1..16 => b"()\\\r"[(seed >> 20) as usize % 4] ^ 1 << (seed >> 30 & 7),
                    _ => (seed >> 40) as u8,
                });
            }
            let text = &text[(seed >> 50) as usize % 40..];
            let special = |b: &u8| matches!(b, b'(' | b')' | b'\\' | b'\r');
            assert_eq!(plain_length(text), text.iter().position(special));
        }
    }

    /// What an array shows, read in some way.
    fn texts(operand: &Operand<'_>) -> Vec<(Vec<u8>, f64)> {
        let items = operand.shown().expect("it is an array");
        items
            .map(|item| match item {
                ShownText::Text(text) => (text.to_vec(), 0.0),
                ShownText::Gap(gap) => (Vec::new(), gap),
            })
            .collect()
    }

    #[test]
    fn arrays_of_text_are_the_same_in_both_forms() {
        let mut out = vec![Shown::Gap(7.0)];
        for text in [
            &b"[] TJ "[..],
            b"[(a)]TJ\n",
            b"[(a) -12.5 (bc)\n()3(d)] \n TJ/",
            b"[ 1 2 3 ] TJ[",
            b"[(\xff\x00 [ ] TJ)-.5] TJ ",
        ] {
            let after = shown_array(text, 1, &mut out).expect("it is simple");
            assert_eq!(after, text.iter().rposition(|b| *b == b']').unwrap() + 1);
            let items = out.split_off(1);
            let shown = Operand::Shown(&items, text);
            let budget = Budget::default();
            let mut lexer = Lexer::new(text);
            let first = lexer.next_token().unwrap();
            let object = parse_object_from(&mut lexer, first, &budget, RefMode::Forbid).unwrap();
            assert_eq!(lexer.pos(), after);
            let object = Operand::Object(object);
            assert_eq!(texts(&shown), texts(&object));
            assert_eq!(texts(&shown.into_owned()), texts(&object));
        }
        for text in [
            &b"[(a)] Tj "[..],
            b"[(a)] TJx ",
            b"[(a)] TJ",
            b"[(a)]",
            b"[(a)",
            b"[(a",
            b"[",
            b"[(a\\)b)] TJ ",
            b"[<41>] TJ ",
            b"[(a) [1] ] TJ ",
            b"[(a) /N ] TJ ",
            b"[(a) Tc (b)] TJ ",
            b"[(a) null] TJ ",
            b"[0 0] 0 d ",
        ] {
            assert_eq!(shown_array(text, 1, &mut out), None);
            assert_eq!(out, [Shown::Gap(7.0)], "nothing is left");
        }
        assert!(Operand::Number(1.0).shown().is_none());
        assert!(Operand::String(b"a").shown().is_none());
    }

    #[test]
    fn arrays_may_have_operators_but_not_too_many() {
        let read = |text: &[u8], budget: &Budget| {
            let mut lexer = Lexer::new(text);
            let first = lexer.next_token().unwrap();
            let object = parse_operand(&mut lexer, first, budget, false);
            (object.map(|o| texts(&Operand::Object(o))), lexer.pos())
        };
        let budget = Budget::default();
        let (items, at) = read(b"[(a) 0.5 Tc -3 (b) true] TJ", &budget);
        let gap = |v| (Vec::new(), v);
        let text = |t: &[u8]| (t.to_vec(), 0.0);
        assert_eq!(
            items.unwrap(),
            [text(b"a"), gap(0.5), gap(-3.0), text(b"b")]
        );
        assert_eq!(at, 24);
        // The end of the first one is missing.
        assert!(read(b"[(a) Tc 1 [(b)] TJ", &budget).0.is_err());
        assert!(read(b"[(a) Tc 1", &budget).0.is_err());
        assert!(read(b"[(a) Tc >> ]", &budget).0.is_err());
        let many = |count: usize| [b"[", &b"Tc ".repeat(count)[..], b"]"].concat();
        assert!(read(&many(MAX_STRAY_OPERATORS), &budget).0.is_ok());
        assert!(read(&many(MAX_STRAY_OPERATORS + 1), &budget).0.is_err());
        let little = Budget {
            max_memory_bytes: 20 * size_of::<PdfObj>(),
            ..budget
        };
        let long = |count: usize| [b"[Tc ", &b"1 ".repeat(count)[..], b"]"].concat();
        assert!(read(&long(10), &little).0.is_ok());
        assert!(read(&long(11), &little).0.is_err());
    }

    #[test]
    fn spaced_number_rejects_lone_minus_before_whitespace() {
        assert_eq!(spaced_number(b"-                "), None);
        assert_eq!(spaced_number(b"-\n               "), None);
        assert_eq!(spaced_number(b"-.               "), None);
        assert_eq!(spaced_number(b"-0               "), Some((0.0, 3)));
    }
}
