//! Packs the predefined CMaps of Adobe into `src/cmap_tables.bin`.
//!
//! ```text
//! git clone https://github.com/adobe-type-tools/cmap-resources /tmp/cmap-resources
//! git -C /tmp/cmap-resources checkout --detach f5cf3bc
//! cargo run --release -p nova-font --example pack_cmaps -- /tmp/cmap-resources crates/nova-font
//! ```
//!
//! It reads every CMap of the four character collections of ISO 32000-1 Table 118, without
//! choosing among them or among their characters, and writes two files:
//! - `src/cmap_tables.bin`, whose format is described in `src/cmap_tables.rs`; and
//! - `tests/data/predefined_cmaps.txt`, counts and checksums for effective CIDs and for notdef
//!   mappings alone, taken from the original files for `tests/predefined_cmaps.rs`.

use std::cmp::Reverse;
use std::collections::{BTreeMap, HashMap};
use std::error::Error;
use std::fmt::Write as _;
use std::path::Path;

const COLLECTIONS: [&str; 4] = [
    "Adobe-Japan1-7",
    "Adobe-GB1-6",
    "Adobe-CNS1-7",
    "Adobe-Korea1-2",
];
/// Names of the Unicode encodings, by their number in the packed file. The 0 is any other code.
const UNICODE_FORMS: [&str; 4] = ["-UCS2-", "-UTF8-", "-UTF16-", "-UTF32-"];

/// CIDs by number of bytes and code.
type Mapping = BTreeMap<(u8, u32), u16>;
/// First and last code, of as many bytes.
type CodeSpace = (Vec<u8>, Vec<u8>);

struct Source {
    name: String,
    wmode: u8,
    /// Position in [`UNICODE_FORMS`], from 1.
    form: u8,
    base: Option<String>,
    codespaces: Vec<CodeSpace>,
    mapping: Mapping,
    notdef: Mapping,
}

fn hex(token: &str) -> Result<Vec<u8>, Box<dyn Error>> {
    let digits = token
        .strip_prefix('<')
        .and_then(|t| t.strip_suffix('>'))
        .ok_or_else(|| format!("not a code: {token}"))?;
    (0..digits.len())
        .step_by(2)
        .map(|at| Ok(u8::from_str_radix(&digits[at..at + 2], 16)?))
        .collect()
}

fn number(bytes: &[u8]) -> u32 {
    bytes.iter().fold(0, |n, b| n << 8 | u32::from(*b))
}

fn parse(name: &str, text: &str) -> Result<Source, Box<dyn Error>> {
    let lines = text.lines().map(|l| l.split('%').next().unwrap_or(""));
    let tokens: Vec<&str> = lines.flat_map(str::split_whitespace).collect();
    let before = |word: &str| tokens.iter().position(|t| *t == word).map(|at| at - 1);
    let form = UNICODE_FORMS.iter().position(|form| name.contains(form));
    let wmode = tokens.iter().position(|t| *t == "/WMode");
    let mut source = Source {
        name: name.into(),
        wmode: tokens[wmode.ok_or("no /WMode")? + 1].parse()?,
        form: form.map_or(0, |at| at as u8 + 1),
        base: before("usecmap").map(|at| tokens[at].trim_start_matches('/').into()),
        codespaces: Vec::new(),
        mapping: Mapping::new(),
        notdef: Mapping::new(),
    };
    let mut at = 0;
    while at < tokens.len() {
        let (size, end) = match tokens[at] {
            "begincodespacerange" => (2, "endcodespacerange"),
            "begincidrange" => (3, "endcidrange"),
            "begincidchar" => (2, "endcidchar"),
            "beginnotdefrange" => (3, "endnotdefrange"),
            "beginnotdefchar" => (2, "endnotdefchar"),
            _ => {
                at += 1;
                continue;
            }
        };
        at += 1;
        while tokens[at] != end {
            let row = &tokens[at..at + size];
            at += size;
            let first = hex(row[0])?;
            if end == "endcodespacerange" {
                source.codespaces.push((first, hex(row[1])?));
                continue;
            }
            let last = if size == 3 {
                hex(row[1])?
            } else {
                first.clone()
            };
            let cid: u16 = row[size - 1].parse()?;
            let codes = number(&first)..=number(&last);
            if matches!(end, "endnotdefrange" | "endnotdefchar") {
                // Every code in a notdef range has the same CID, including CID 0.
                for code in codes {
                    source.notdef.insert((first.len() as u8, code), cid);
                }
                continue;
            }
            for (code, cid) in codes.zip(cid..) {
                let old = source.mapping.insert((first.len() as u8, code), cid);
                if old.is_some() || cid == 0 || cid > 0x7FFF {
                    return Err(format!("{name}: unexpected CID for {code:x}").into());
                }
            }
        }
    }
    Ok(source)
}

/// The mapping with Unicode values instead of codes, the same for every Unicode encoding.
fn by_character(form: u8, codes: &Mapping) -> Result<Mapping, Box<dyn Error>> {
    let mut mapping = Mapping::new();
    for (&(length, code), &cid) in codes {
        let bytes = &code.to_be_bytes()[4 - usize::from(length)..];
        let c = match form {
            0 => {
                mapping.insert((length, code), cid);
                continue;
            }
            2 => std::str::from_utf8(bytes)?.chars().next(),
            3 => {
                let units = bytes.chunks(2).map(|pair| number(pair) as u16);
                char::decode_utf16(units).next().transpose()?
            }
            _ => char::from_u32(code),
        };
        let c = c.ok_or("not a character")?;
        if mapping.insert((4, u32::from(c)), cid).is_some() {
            return Err("two codes for a character".into());
        }
    }
    Ok(mapping)
}

fn put_varint(out: &mut Vec<u8>, mut n: u64) {
    while n > 0x7F {
        out.push(n as u8 | 0x80);
        n >>= 7;
    }
    out.push(n as u8);
}

/// Keep the original code widths even for Unicode CMaps. Each Adobe CMap at the pinned
/// revision has at most one constant-CID range after resolving usecmap.
fn pack_notdef(out: &mut Vec<u8>, mapping: &Mapping) {
    let mut ranges = Vec::new();
    let mut entries = mapping.iter().peekable();
    while let Some((&(length, first), &cid)) = entries.next() {
        let mut last = first;
        while let Some((&(len, code), &next_cid)) = entries.peek().copied() {
            if len != length || last.checked_add(1) != Some(code) || next_cid != cid {
                break;
            }
            last = code;
            entries.next();
        }
        ranges.push(length);
        put_varint(&mut ranges, u64::from(first));
        put_varint(&mut ranges, u64::from(last));
        put_varint(&mut ranges, u64::from(cid));
    }
    put_varint(out, ranges.len() as u64);
    out.extend(ranges);
}

/// Ranges that turn the mapping `from` into `to`. The CID 0 is for the codes that only `from` has.
fn pack(from: &Mapping, to: &Mapping) -> Vec<u8> {
    let changed = to.iter().filter(|(code, cid)| from.get(code) != Some(cid));
    let mut changes: Mapping = changed.map(|(code, cid)| (*code, *cid)).collect();
    changes.extend(
        from.keys()
            .filter(|code| !to.contains_key(code))
            .map(|c| (*c, 0)),
    );
    let mut out = Vec::new();
    for length in 1..=4 {
        let mut ranges: Vec<(u32, u32, u16)> = Vec::new();
        for (&(_, code), &cid) in changes.range((length, 0)..=(length, u32::MAX)) {
            match ranges.last_mut() {
                Some((first, last, start))
                    if code == *last + 1
                        && match *start {
                            0 => cid == 0,
                            start => u32::from(cid) == u32::from(start) + code - *first,
                        } =>
                {
                    *last = code;
                }
                _ => ranges.push((code, code, cid)),
            }
        }
        if ranges.is_empty() {
            continue;
        }
        out.push(length);
        out.extend((ranges.len() as u16).to_be_bytes());
        let (mut code, mut expected) = (0, 0i32);
        for (first, last, cid) in ranges {
            let more = last - first;
            put_varint(&mut out, u64::from(first - code) << 1 | u64::from(more > 0));
            if more > 0 {
                put_varint(&mut out, u64::from(more - 1));
            }
            let step = i32::from(cid) - expected;
            match i8::try_from(step) {
                Ok(step @ -64..=63) => out.push(step as u8 & 0x7F),
                _ => out.extend((cid | 0x8000).to_be_bytes()),
            }
            code = last + 1;
            expected = i32::from(cid) + if cid == 0 { 0 } else { more as i32 + 1 };
        }
    }
    out
}

/// FNV-1a of the length, the code and the CID of each code, in order.
fn checksum(mapping: &Mapping) -> u64 {
    let mut hash = 0xCBF2_9CE4_8422_2325u64;
    for (&(length, code), &cid) in mapping {
        let code = code.to_be_bytes();
        for b in [length].iter().chain(&code).chain(&cid.to_be_bytes()) {
            hash = (hash ^ u64::from(*b)).wrapping_mul(0x0100_0000_01B3);
        }
    }
    hash
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args().skip(1);
    let (Some(resources), Some(crate_dir)) = (args.next(), args.next()) else {
        return Err("usage: pack_cmaps <cmap-resources> <crates/nova-font>".into());
    };
    let mut packed = Vec::new();
    let mut known: Vec<Mapping> = Vec::new();
    let mut summary =
        String::from("# name wmode effective_codes checksum notdef_codes notdef_checksum\n");
    for collection in COLLECTIONS {
        let mut sources = HashMap::new();
        for entry in std::fs::read_dir(Path::new(&resources).join(collection).join("CMap"))? {
            let entry = entry?;
            let name = entry.file_name().to_string_lossy().into_owned();
            // Those named after a collection are the identity, and are not for text.
            if !name.starts_with("Adobe-") {
                let text = String::from_utf8_lossy(&std::fs::read(entry.path())?).into_owned();
                sources.insert(name.clone(), parse(&name, &text)?);
            }
        }
        // Without `usecmap`.
        let mut complete = Vec::new();
        for source in sources.values() {
            let (mut mapping, mut codespaces) = (source.mapping.clone(), &source.codespaces);
            let mut notdef = source.notdef.clone();
            let mut base = source.base.as_ref();
            while let Some(name) = base {
                let source = sources.get(name).ok_or("unknown base")?;
                for (code, cid) in &source.mapping {
                    mapping.entry(*code).or_insert(*cid);
                }
                for (code, cid) in &source.notdef {
                    notdef.entry(*code).or_insert(*cid);
                }
                if codespaces.is_empty() {
                    codespaces = &source.codespaces;
                }
                base = source.base.as_ref();
            }
            let characters = by_character(source.form, &mapping)?;
            complete.push((source, codespaces, mapping, characters, notdef));
        }
        // First those that make the best base for others: UTF-32, and then the largest.
        complete.sort_by_key(|(source, _, _, characters, _)| {
            let is_unicode = source.form > 0;
            let size = if is_unicode { 0 } else { characters.len() };
            let name = source.name.clone();
            (!is_unicode, Reverse((source.form, size)), name)
        });
        let start = known.len();
        for (source, codespaces, mut mapping, characters, notdef) in complete {
            // Each one is written as what changes from the most similar of the previous ones.
            let mut data = (0, pack(&Mapping::new(), &characters));
            for (at, other) in known.iter().enumerate().skip(start) {
                let changes = pack(other, &characters);
                if changes.len() < data.1.len() {
                    data = (at + 1, changes);
                }
            }
            let (parent, data) = data;
            known.push(characters);

            packed.push(u8::try_from(source.name.len())?);
            packed.extend(source.name.as_bytes());
            packed.push(source.form << 1 | source.wmode);
            packed.push(u8::try_from(parent)?);
            packed.push(u8::try_from(codespaces.len())?);
            for (low, high) in codespaces {
                packed.push(u8::try_from(low.len())?);
                packed.extend(low.iter().chain(high));
            }
            pack_notdef(&mut packed, &notdef);
            packed.extend(u32::try_from(data.len())?.to_be_bytes());
            packed.extend(&data);
            // lookup_cid returns a notdef CID only when no normal mapping exists.
            for (&code, &cid) in &notdef {
                mapping.entry(code).or_insert(cid);
            }
            let (codes, sum) = (mapping.len(), checksum(&mapping));
            let (fallbacks, fallback_sum) = (notdef.len(), checksum(&notdef));
            writeln!(
                summary,
                "{} {} {codes} {sum:016x} {fallbacks} {fallback_sum:016x}",
                source.name, source.wmode
            )?;
            println!(
                "{:24} parent {parent:3} {:6} bytes",
                source.name,
                data.len()
            );
        }
    }
    println!("{} CMaps, {} bytes", known.len(), packed.len());
    let crate_dir = Path::new(&crate_dir);
    std::fs::write(crate_dir.join("src/cmap_tables.bin"), packed)?;
    std::fs::write(crate_dir.join("tests/data/predefined_cmaps.txt"), summary)?;
    Ok(())
}

#[test]
fn notdef_chars_override_constant_ranges_independently_of_normal_cids() {
    let source = parse(
        "Example",
        "/WMode 0 def
         1 beginnotdefrange <00> <02> 231 endnotdefrange
         2 beginnotdefchar <01> 0 <0001> 42 endnotdefchar
         1 begincidchar <02> 17 endcidchar",
    )
    .unwrap();
    assert_eq!(
        source.notdef,
        Mapping::from([((1, 0), 231), ((1, 1), 0), ((1, 2), 231), ((2, 1), 42)])
    );
    assert_eq!(source.mapping[&(1, 2)], 17);
}
