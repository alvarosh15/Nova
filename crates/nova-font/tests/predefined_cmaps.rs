//! Every predefined CMap, code by code, against the original files of Adobe.

use nova_font::{CMap, CodeSpaceRange};

/// Written by `examples/pack_cmaps.rs` from the original files. Each row has a name, writing
/// mode and two count/checksum pairs, for effective CIDs and for notdef mappings alone.
const ORIGINAL: &str = include_str!("data/predefined_cmaps.txt");

/// Calls `f` with every code of a codespace range.
fn for_each_code(range: &CodeSpaceRange, f: &mut impl FnMut(u32)) {
    fn next(range: &CodeSpaceRange, at: usize, code: u32, f: &mut impl FnMut(u32)) {
        if at == usize::from(range.byte_len) {
            return f(code);
        }
        for b in range.low_bytes[at]..=range.high_bytes[at] {
            next(range, at + 1, code << 8 | u32::from(b), f);
        }
    }
    next(range, 0, 0, f);
}

/// Codes of a CMap by length and value.
fn codes(name: &str, cmap: &CMap) -> Vec<(u8, u32)> {
    let mut codes = Vec::new();
    if name.contains("-UTF") {
        for c in '\0'..='\u{3FFFF}' {
            let (mut utf8, mut utf16) = ([0; 4], [0; 2]);
            codes.push(if name.contains("-UTF8-") {
                let bytes = c.encode_utf8(&mut utf8).as_bytes();
                let code = bytes.iter().fold(0, |code, b| code << 8 | u32::from(*b));
                (bytes.len() as u8, code)
            } else if name.contains("-UTF16-") {
                let units = c.encode_utf16(&mut utf16);
                let code = units.iter().fold(0, |code, u| code << 16 | u32::from(*u));
                (units.len() as u8 * 2, code)
            } else {
                (4, u32::from(c))
            });
        }
    } else {
        for range in &cmap.codespace_ranges {
            for_each_code(range, &mut |code| codes.push((range.byte_len, code)));
        }
    }
    codes.sort_unstable();
    codes.dedup();
    codes
}

fn check(row: &str) {
    let [name, wmode, mapped, checksum, notdef, notdef_checksum] =
        row.split(' ').collect::<Vec<_>>()[..]
    else {
        panic!("malformed row: {row}");
    };
    let cmap = CMap::from_predefined(name).unwrap_or_else(|| panic!("missing {name}"));
    assert_eq!(cmap.wmode.to_string(), wmode, "{name}");
    let mut totals = [(0, 0xCBF2_9CE4_8422_2325u64); 2];
    for (length, code) in codes(name, &cmap) {
        let bytes = code.to_be_bytes();
        let cids = [
            cmap.lookup_cid(code, length),
            cmap.lookup_notdef(code, length),
        ];
        if cids[0].is_some() {
            let next = cmap.next_code(&bytes[4 - usize::from(length)..]);
            assert_eq!(next, Some((code, length)), "{name}");
        }
        for ((found, hash), cid) in totals.iter_mut().zip(cids) {
            let Some(cid) = cid else { continue };
            *found += 1;
            let cid = u16::try_from(cid).expect("CIDs have 16 bits").to_be_bytes();
            for b in [length].iter().chain(&bytes).chain(&cid) {
                *hash = (*hash ^ u64::from(*b)).wrapping_mul(0x0100_0000_01B3);
            }
        }
    }
    let [(found, hash), (fallbacks, fallback_hash)] = totals;
    assert_eq!(found.to_string(), mapped, "{name}");
    assert_eq!(format!("{hash:016x}"), checksum, "{name}");
    assert_eq!(fallbacks.to_string(), notdef, "{name} notdef");
    assert_eq!(
        format!("{fallback_hash:016x}"),
        notdef_checksum,
        "{name} notdef"
    );
}

#[test]
fn all_the_codes_have_the_cids_of_the_original_cmaps() {
    let rows = ORIGINAL.lines().filter(|line| !line.starts_with('#'));
    let rows: Vec<&str> = rows.collect();
    assert_eq!(rows.len(), 141);
    const THREADS: usize = 8;
    std::thread::scope(|scope| {
        for start in 0..THREADS {
            let rows = rows.iter().skip(start).step_by(THREADS);
            scope.spawn(|| rows.for_each(|row| check(row)));
        }
    });
}

#[test]
fn the_cmaps_of_table_118_are_known() {
    const TABLE_118: &str = "GB-EUC GBpc-EUC GBK-EUC GBKp-EUC GBK2K UniGB-UCS2 UniGB-UTF16 \
        B5pc HKscs-B5 ETen-B5 ETenms-B5 CNS-EUC UniCNS-UCS2 UniCNS-UTF16 \
        90ms-RKSJ 90msp-RKSJ Add-RKSJ EUC Ext-RKSJ UniJIS-UCS2 UniJIS-UCS2-HW UniJIS-UTF16 \
        KSC-EUC KSCms-UHC KSCms-UHC-HW UniKS-UCS2 UniKS-UTF16 Identity";
    let mut names: Vec<String> = TABLE_118
        .split_whitespace()
        .flat_map(|stem| [format!("{stem}-H"), format!("{stem}-V")])
        .collect();
    // Those without a pair, or without a stem.
    names.extend(["83pv-RKSJ-H", "90pv-RKSJ-H", "KSCpc-EUC-H", "H", "V"].map(String::from));
    for name in names {
        let cmap = CMap::from_predefined(&name).unwrap_or_else(|| panic!("missing {name}"));
        assert_eq!(cmap.is_vertical(), name.ends_with('V'), "{name}");
    }
}
