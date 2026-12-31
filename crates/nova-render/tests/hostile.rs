//! Damaged and malicious documents: they must end soon, without panics, with whatever can be
//! painted or a clean error.

mod support;

use nova_core::{Budget, NovaError};
use std::time::{Duration, Instant};
use support::*;

const FORM: &str = "/Type /XObject /Subtype /Form /BBox [0 0 100 100]";
/// Painted after the damaged part, to check that the rest of the page is not lost.
const REST: &str = " 0 1 0 rg 90 90 10 10 re f";

#[track_caller]
fn damaged(doc: &Doc, content: &str) -> Picture {
    let (picture, _) = doc.render_damaged(format!("{content}{REST}"));
    picture.check((95, 95), GREEN, 0);
    picture
}

#[test]
fn operators_without_operands() {
    let operators = "q Q cm w J j M d ri i gs m l c v y h re S s f F f* B B* b b* n W W* CS cs SC \
                     SCN sc scn G g RG rg K k sh Do BT Tc Tw Tz TL Tf Tr Ts Td TD Tm T* Tj TJ ' \" ET \
                     d0 d1 BMC EMC MP DP BX EX";
    let names =
        "/A /B gs /A Do /A sh /A cs /A 3 Tf (a) Tj [(a) 3 /N null] TJ /OC /A BDC /OC BDC EMC";
    damaged(
        &Doc::new(),
        &format!("{operators} {names} Q Q Q EMC EMC EX"),
    );
    // Operands of other types and absurd values.
    for operator in operators.split_whitespace() {
        for operands in [
            "/N",
            "(s)",
            "[1 2]",
            "<< /A 1 >>",
            "null",
            "1e39 -1e39 1e39 -1e39 1e39 1e39",
        ] {
            let content = format!("q {operands} {operator} EX EX 0 0 10 10 re f S Q{REST}");
            // `W` with an empty clip can hide the rest. Only that there is an answer matters.
            render(Doc::new().bytes(content)).unwrap();
        }
    }
}

#[test]
fn unbalanced_stack_and_unfinished_content() {
    damaged(&Doc::new(), "Q Q 1 0 0 rg q q q 0 0 10 10 re f");
    let endless = "q ".repeat(100_000);
    assert!(render(Doc::new().bytes(endless)).is_ok());
    for tail in [
        "(abc",
        "<41",
        "[1 2",
        "<< /A",
        "BI /W 1 /H 1 ID abc",
        "BI /W",
        "/",
    ] {
        let content = format!("1 0 0 rg 0 0 10 10 re f {tail}");
        let (page, _) = render(Doc::new().bytes(content)).unwrap();
        Picture(page).check((5, 5), RED, 0);
    }
}

#[test]
fn objects_that_contain_themselves() {
    let form = Doc::new().resources("/XObject << /F 10 0 R >>").stream(
        10,
        &format!("{FORM} /Resources << /XObject << /F 10 0 R >> >>"),
        "1 0 0 rg 0 0 50 50 re f /F Do",
    );
    damaged(&form, "/F Do").check((20, 20), RED, 0);

    let pattern = Doc::new().resources("/Pattern << /P 10 0 R >>").stream(
        10,
        "/PatternType 1 /PaintType 1 /TilingType 1 /BBox [0 0 10 10] /XStep 10 /YStep 10 \
         /Resources << /Pattern << /P 10 0 R >> >>",
        "/Pattern cs /P scn 0 0 10 10 re f",
    );
    damaged(&pattern, "/Pattern cs /P scn 0 0 80 80 re f");

    let font = Doc::new()
        .resources("/Font << /F 10 0 R >>")
        .object(
            10,
            "<< /Type /Font /Subtype /Type3 /FontBBox [0 0 1 1] /FontMatrix [1 0 0 1 0 0] \
             /FirstChar 97 /LastChar 97 /Widths [1] /Encoding << /Differences [97 /a] >> \
             /CharProcs << /a 11 0 R >> /Resources << /Font << /F 10 0 R >> >> >>",
        )
        .stream(11, "", "1 0 d0 BT /F 1 Tf (a) Tj ET");
    damaged(&font, "BT /F 10 Tf (a) Tj ET");

    let mask = Doc::new()
        .resources("/ExtGState << /M 11 0 R >>")
        .object(11, "<< /SMask << /S /Alpha /G 10 0 R >> >>")
        .stream(
            10,
            &format!(
                "{FORM} /Group << /S /Transparency >> /Resources << /ExtGState << /M 11 0 R >> >>"
            ),
            "/M gs 0 0 50 50 re f",
        );
    damaged(&mask, "q /M gs 0 0 50 50 re f Q");

    let function = Doc::new()
        .resources("/ColorSpace << /S [/Separation /A /DeviceGray 10 0 R] >>")
        .object(
            10,
            "<< /FunctionType 3 /Domain [0 1] /Functions [10 0 R 10 0 R] /Bounds [0.5] \
             /Encode [0 1 0 1] >>",
        );
    damaged(&function, "/S cs 0.5 scn 0 0 10 10 re f");
    let space = Doc::new()
        .resources("/ColorSpace << /S 10 0 R >>")
        .object(10, "[/Indexed 10 0 R 1 <0001>]");
    damaged(&space, "/S cs 1 sc 0 0 10 10 re f");
}

#[test]
fn soft_masks_that_contain_themselves_through_a_form() {
    // The page draws the form, whose content needs the mask, whose group draws the form.
    let group = format!("{FORM} /Group << /S /Transparency >>");
    let doc = Doc::new()
        .resources("/XObject << /F 10 0 R /T 13 0 R >> /ExtGState << /M 12 0 R >>")
        .stream(
            10,
            &format!("{group} /Resources << /ExtGState << /M 12 0 R >> >>"),
            "1 0 0 rg 0 0 20 20 re f /M gs 0 0 1 rg 20 0 60 60 re f",
        )
        .stream(
            11,
            &format!("{group} /Resources << /XObject << /F 10 0 R >> >>"),
            "/F Do",
        )
        .object(12, "<< /SMask << /S /Alpha /G 11 0 R >> >>")
        .stream(13, FORM, "0 0 1 rg 0 0 100 100 re f");
    let picture = damaged(&doc, "q /F Do Q");
    picture.check((10, 10), RED, 0);
    // In whatever order they are found, and as many times as they are used.
    let picture = damaged(&doc, "q /M gs /T Do Q q /F Do Q");
    picture.check((10, 10), RED, 0);
    picture.check((90, 50), WHITE, 0);

    // Two masks that need each other.
    let mask = |other: u32| format!("{group} /Resources << /ExtGState << /M {other} 0 R >> >>");
    let doc = Doc::new()
        .resources("/ExtGState << /A 12 0 R /B 13 0 R >>")
        .stream(10, &mask(13), "/M gs 0 0 50 50 re f")
        .stream(11, &mask(12), "/M gs 0 0 50 50 re f")
        .object(12, "<< /SMask << /S /Alpha /G 10 0 R >> >>")
        .object(13, "<< /SMask << /S /Luminosity /G 11 0 R >> >>");
    damaged(&doc, "q /A gs 0 0 50 50 re f Q q /B gs 0 0 50 50 re f Q");
}

#[test]
fn endless_dashes() {
    let doc = Doc::new();
    let start = Instant::now();
    // Thin lines, so that the average is the same as the dashes.
    let content = "[0.003 0.003] 0 d 0.02 w 0 50 m 100 50 l S ".repeat(2000);
    doc.render(&content);
    // Wide ones, with corners.
    let content = "[0.02 0.02] 0 d 9 w 10 10 m 90 10 l 90 90 l S ".repeat(60);
    let picture = doc.render(&content);
    picture.check((50, 50), WHITE, 0);
    assert!(start.elapsed() < Duration::from_secs(60));
}

#[test]
fn absurd_images() {
    let image = |entries: &str| {
        Doc::new().resources("/XObject << /I 10 0 R >>").stream(
            10,
            &format!("/Subtype /Image {entries}"),
            "abc",
        )
    };
    let draw = "q 80 0 0 80 0 0 cm /I Do Q";
    let gray = "/ColorSpace /DeviceGray /BitsPerComponent 8";
    for entries in [
        &format!("/Width -1 /Height 5 {gray}"),
        &format!("/Width 0 /Height 5 {gray}"),
        &format!("/Height 5 {gray}"),
        "/Width 1 /Height 1 /ColorSpace /DeviceGray /BitsPerComponent 7",
        "/Width 1 /Height 1 /ColorSpace /Nothing /BitsPerComponent 8",
        &format!("/Width 1 /Height 3 {gray} /Filter /DCTDecode"),
        &format!("/Width 1 /Height 3 {gray} /Filter /Unknown"),
    ] {
        damaged(&image(entries), draw);
    }
    // These may render, with the missing samples as they come, or fail as a whole.
    for entries in [
        &format!("/Width 2000000000 /Height 2000000000 {gray}"),
        &format!("/Width 100 /Height 100 {gray}"),
        &format!("/Width 1 /Height 3 {gray} /SMask 10 0 R"),
        &format!("/Width 1 /Height 3 {gray} /Mask 10 0 R"),
        &format!("/Width 1 /Height 3 {gray} /Decode [1]"),
    ] {
        for matrix in [
            "80 0 0 80 0 0",
            "0 0 0 0 0 0",
            "1e30 0 0 1e30 0 0",
            "1 1 1 1 0 0",
        ] {
            let _ = render(image(entries).bytes(format!("{matrix} cm /I Do")));
        }
    }
}

/// zlib stream with 258 spaces for each one of the `copies`, and then `rest`.
fn spaces(copies: usize, rest: &str) -> Vec<u8> {
    let (mut out, mut bits, mut length) = (vec![0x78, 0x01], 0u32, 0);
    let mut push = |value: u32, count: u32| {
        bits |= value << length;
        length += count;
        while length >= 8 {
            out.push(bits as u8);
            bits >>= 8;
            length -= 8;
        }
    };
    // Codes start with their highest bit.
    let code = |code: u32, count: u32| (code.reverse_bits() >> (32 - count), count);
    let (space, copy, end) = (code(0x30 + 32, 8), code(0xC5, 8), (0, 7));
    push(0b010, 3); // fixed codes
    push(space.0, space.1);
    for _ in 1..copies {
        push(copy.0, copy.1);
        push(0, 5); // from the previous byte
    }
    for _ in 1..258 {
        push(space.0, space.1);
    }
    push(end.0, end.1);
    push(0b001, 3); // stored, and the last one
    push(0, 7);
    let size = rest.len() as u16;
    out.extend(size.to_le_bytes());
    out.extend((!size).to_le_bytes());
    out.extend(rest.bytes());
    let (mut a, mut b) = (1u32, 0u32);
    let all = std::iter::repeat_n(b' ', copies * 258).chain(rest.bytes());
    for byte in all {
        a = (a + u32::from(byte)) % 65521;
        b = (b + a) % 65521;
    }
    out.extend((b << 16 | a).to_be_bytes());
    out
}

#[test]
fn forms_that_become_much_longer() {
    let entries = format!("{FORM} /Filter /FlateDecode");
    let rest = "1 0 0 rg 0 0 50 50 re f";
    // Short, but too long to keep; long; and short with little memory for each stream.
    for (copies, stored, limit) in [
        (60_000, 40 << 10..256 << 10, 512 << 20),
        (170_000, 256 << 10..512 << 10, 1 << 20),
        (30_000, 40 << 10..256 << 10, 1 << 20),
    ] {
        let data = spaces(copies, rest);
        assert!(stored.contains(&data.len()), "{} bytes", data.len());
        let doc = Doc::new().resources("/XObject << /F 10 0 R >>");
        let doc = doc.stream(10, &entries, data);
        let budget = Budget {
            max_stream_output_bytes: limit,
            ..Budget::default()
        };
        let (page, warnings) = render_within(doc.bytes(format!("/F Do {REST}")), budget).unwrap();
        assert_eq!(warnings, Vec::<String>::new());
        let page = Picture(page);
        page.check((20, 20), RED, 0);
        page.check((95, 95), GREEN, 0);
    }
}

#[test]
fn comments_longer_than_any_token() {
    let budget = Budget {
        max_stream_output_bytes: 1 << 20,
        ..Budget::default()
    };
    let start = "0 0 1 rg 0 0 100 100 re f\n";
    let end = "1 0 0 rg 0 0 50 50 re f";
    let short = format!("%{}\n", " ".repeat(126)).repeat(50_000);
    // Its text looks like operators, for whoever takes a part of it for something else.
    let long = format!("%{}\n", " 0 g 0 0 100 100 re f".repeat(300_000));
    for comments in [short, long] {
        let content = [start, &comments, end].concat();
        let page = Doc::new().bytes(&content);
        let form = Doc::new().resources("/XObject << /F 10 0 R >>");
        let form = form.stream(10, FORM, &content).bytes("/F Do");
        for file in [page, form] {
            let (page, warnings) = render_within(file, budget).unwrap();
            assert_eq!(warnings, Vec::<String>::new());
            let page = Picture(page);
            page.check((20, 20), RED, 0);
            page.check((80, 80), BLUE, 0);
        }
    }
    // Any other token has to fit in memory.
    let string = format!("{start}({})\n{end}", "x".repeat(6 << 20));
    let error = render_within(Doc::new().bytes(string), budget).err();
    assert!(
        matches!(error, Some(NovaError::LimitExceeded(_))),
        "{error:?}"
    );
}

#[test]
fn long_forms_inside_one_another() {
    // More of them than what other threads read at once.
    let blank = " ".repeat(300_000);
    let last = 50;
    for group in ["", "/Group << /S /Transparency /I true /K true >>"] {
        let mut doc = Doc::new().resources("/XObject << /F 10 0 R >> /ExtGState << /G 9 0 R >>");
        doc = doc.object(9, "<< /ca 0.5 >>");
        for i in 10..=last {
            // The last one draws the first one, which is not drawn again.
            let next = if i == last { 10 } else { i + 1 };
            let entries = format!("{FORM} {group} /Resources << /XObject << /F {next} 0 R >> >>");
            let content = format!("{blank} /F Do 1 0 0 rg {} 0 1 50 re f", i - 10);
            doc = doc.stream(i, &entries, content);
        }
        let start = Instant::now();
        let picture = damaged(&doc, "/F Do");
        for x in 0..=last - 10 {
            picture.check((x, 20), RED, 0);
        }
        picture.check((45, 20), WHITE, 0);
        assert!(start.elapsed() < Duration::from_secs(60));
    }
}

/// Checks that a document is refused soon because of its limits.
#[track_caller]
fn assert_limited(file: Vec<u8>, budget: Budget) {
    let start = Instant::now();
    let result = render_within(file, budget).map(|(_, warnings)| warnings);
    assert!(
        matches!(result, Err(NovaError::LimitExceeded(_))),
        "{result:?}"
    );
    assert!(start.elapsed() < Duration::from_secs(20));
}

#[test]
fn rows_of_images_have_to_fit_in_memory() {
    let image = |width: u32, entries: &str, data: &[u8]| {
        let entries = format!("/Subtype /Image /Width {width} /Height 1 {entries}");
        let doc = Doc::new().resources("/XObject << /I 10 0 R /J 11 0 R >>");
        doc.stream(10, &entries, data).stream(
            11,
            "/Subtype /Image /Width 1 /Height 1 /ColorSpace /DeviceGray /BitsPerComponent 8 \
             /SMask 10 0 R",
            "a",
        )
    };
    let small = |max_memory_bytes| Budget {
        max_memory_bytes,
        ..Budget::default()
    };
    let zlib = [0x78, 0x01, 0x01, 3, 0, 0xFC, 0xFF, 1, 2, 3];
    let rgb = "/ColorSpace /DeviceRGB /BitsPerComponent 16";
    let gray = "/ColorSpace /DeviceGray /BitsPerComponent 8";
    let filter = "/Filter /FlateDecode";
    let predictor = "/DecodeParms << /Predictor 15 /Colors 3 /BitsPerComponent 16 \
                     /Columns 1000000000 >>";
    // Six gigabytes in a single row, that the file does not have.
    let huge = 1_000_000_000;
    for (entries, data) in [
        (format!("{rgb} {filter}"), &zlib[..]),
        (format!("{rgb} {filter} {predictor}"), &zlib[..]),
        (rgb.into(), b"abc"),
    ] {
        let doc = image(huge, &entries, data);
        assert_limited(doc.bytes("80 0 0 80 0 0 cm /I Do"), Budget::default());
    }
    // Rows that fit, but not with everything that is needed to paint them.
    for entries in [format!("{gray} {filter}"), gray.into()] {
        let doc = image(20_000_000, &entries, &zlib);
        for name in ["I", "J"] {
            let content = format!("80 0 0 80 0 0 cm /{name} Do");
            assert_limited(doc.bytes(content), small(40_000_000));
        }
    }
    // Ordinary ones need little.
    let doc = image(1000, &format!("{gray} {filter}"), &zlib);
    render_within(doc.bytes("80 0 0 80 0 0 cm /I Do"), small(64 << 20)).unwrap();
}

#[test]
fn stencils_have_one_bit_per_sample() {
    let size = "/Subtype /Image /Width 64 /Height 64";
    for entries in [
        "/Filter /DCTDecode",
        "/BitsPerComponent 1 /Filter /DCTDecode",
        "/BitsPerComponent 1 /Decode [1 0] /Filter [/DCTDecode]",
    ] {
        let doc = Doc::new()
            .resources("/XObject << /I 10 0 R /J 11 0 R >>")
            .stream(
                10,
                &format!("{size} /ImageMask true {entries}"),
                striped_jpeg(8),
            )
            .stream(
                11,
                "/Subtype /Image /Width 1 /Height 1 /ColorSpace /DeviceGray /BitsPerComponent 8 \
                 /Mask 10 0 R",
                "a",
            );
        // Smaller and larger than its samples.
        for side in [10, 80, 5000] {
            for name in ["I", "J"] {
                damaged(&doc, &format!("q {side} 0 0 {side} 0 0 cm /{name} Do Q"));
            }
        }
    }
}

#[test]
fn colours_beyond_the_limits_are_not_black() {
    // A function that takes more operations than there may be, but not for the first colour.
    let tint = format!("{{ dup 0.5 gt {{ {} }} if }}", "1 add 1 sub ".repeat(100));
    let function = "/FunctionType 4 /Domain [0 1] /Range [0 1]";
    let space = "[/Separation /A /DeviceGray 11 0 R]";
    let budget = Budget {
        max_ps_ops: 50,
        ..Budget::default()
    };
    let indexed = format!("[/Indexed {space} 1 <00FF>]");
    // With a table for all the values of a sample, or one by one.
    for (space, bits) in [(space, 8), (space, 16), (&*indexed, 8)] {
        let entries = format!(
            "/Subtype /Image /Width 1 /Height 1 /ColorSpace {space} /BitsPerComponent {bits}"
        );
        let doc = Doc::new()
            .resources("/XObject << /I 10 0 R >>")
            .stream(10, &entries, [0xFF, 0xFF])
            .stream(11, function, &tint);
        let file = doc.bytes("80 0 0 80 0 0 cm /I Do");
        render(file.clone()).unwrap();
        assert_limited(file, budget);
    }
}

#[test]
fn contents_that_cannot_be_read() {
    let doc = Doc::new()
        .stream(5, "", "1 0 0 rg 0 0 50 50 re f")
        .object(6, "<< /NotAStream true >>");
    // What can be read is painted, and the rest is reported.
    for contents in ["[5 0 R 6 0 R]", "[6 0 R 5 0 R]"] {
        let (page, warnings) = render(doc.with_content(contents.into())).unwrap();
        Picture(page).check((20, 20), RED, 0);
        assert_eq!(warnings.len(), 1, "{warnings:?}");
    }
    // A page without anything to read is not an empty page.
    for contents in ["[6 0 R]", "[6 0 R 6 0 R]"] {
        let result = render(doc.with_content(contents.into())).map(|(_, warnings)| warnings);
        assert!(matches!(result, Err(NovaError::Render(_))), "{result:?}");
    }
    // But one without contents is.
    let (page, warnings) = render(doc.with_content("[]".into())).unwrap();
    assert!(warnings.is_empty() && Picture(page).ink() == 0.0);
}

#[test]
fn pages_have_a_finite_size() {
    // Numbers have no exponents.
    for unit in [format!("1{}", "0".repeat(308)), "9".repeat(308)] {
        // It is refused, or the unit ignored.
        match render(Doc::new().page(&format!("/UserUnit {unit}")).bytes("")) {
            Ok((page, _)) => assert!(page.width_pt.is_finite() && page.height_pt.is_finite()),
            Err(e) => assert!(matches!(e, NovaError::Render(_)), "{e}"),
        }
    }
}

#[test]
fn absurd_geometry() {
    let contents = [
        "1e30 0 0 1e30 0 0 cm 5 w 0 0 m 1 1 l S 0 0 1 1 re B",
        "0 0 0 0 0 0 cm 5 w 0 0 m 1 1 l S 0 0 1 1 re B",
        "1 1 1 1 0 0 cm 5 w [1 1] 0 d 0 0 m 1 1 l S 0 0 1 1 re B",
        "1e-30 w [1e-30 1e-30] 0 d 0 0 m 1e30 1e30 l S",
        "1e30 w 1 j 1 J 0 0 m 1e30 1e30 l S",
        "[0 0] 0 d 0 0 m 50 50 l S [-1] 0 d 0 0 m 50 50 l S [1 2] -1e30 d 0 0 m 50 50 l S",
        "1e-9 0 0 1e9 0 0 cm 1 w 1 j 1 J 0 0 m 1e9 1e-9 l S",
        "BT 1e30 Tf (a) Tj ET 0 0 1e300 1e300 re W n 0 0 50 50 re f",
    ];
    for content in contents {
        let _ = render(Doc::new().bytes(content));
    }
}

#[test]
fn endless_chains_of_clips() {
    // Each clip is a little smaller than the previous one, and filled with a lighter colour.
    const COUNT: u32 = 100_000;
    let level = |i: u32| f64::from(i) / f64::from(COUNT);
    let ring = |i: u32, shape: &str| format!("{shape} W* n {:.5} g 0 0 100 100 re f\n", level(i));
    let boxes = |i: u32| {
        let inset = 40.0 * level(i);
        let side = 100.0 - 2.0 * inset;
        ring(i, &format!("{inset:.4} {inset:.4} {side:.4} {side:.4} re"))
    };
    let picture = Doc::new().render((0..COUNT).map(boxes).collect::<String>());
    picture.check((50, 50), [255; 3], 1);
    for x in [5, 15, 25, 35] {
        // The last clips that let see the whole pixel leave their colour in it.
        let expected = level(COUNT / 40 * x) * 255.0;
        picture.check((x, 50), [expected as u8; 3], 8);
    }

    // A chain that never gets smaller, with a hole in the middle of every clip, saved each time.
    let holes = |i: u32| {
        let shape = "0 0 100 100 re 30 30 40 40 re";
        format!("q {} ", ring(i, shape))
    };
    let (page, _) = render(Doc::new().bytes((0..COUNT).map(holes).collect::<String>())).unwrap();
    Picture(page).check((50, 50), WHITE, 0);
}

#[test]
fn absurd_patterns_and_shadings() {
    let pattern = |entries: &str| {
        Doc::new().resources("/Pattern << /P 10 0 R >>").stream(
            10,
            &format!("/PatternType 1 /PaintType 1 /TilingType 1 /Resources << >> {entries}"),
            "0 0 1 rg 0 0 1 1 re f",
        )
    };
    let paint = "/Pattern cs /P scn 0 0 80 80 re f";
    for entries in [
        "/BBox [0 0 1 1] /XStep 0 /YStep 0",
        "/BBox [0 0 1 1] /XStep 1e-9 /YStep 1e-9",
        "/BBox [0 0 1 1] /XStep -1e30 /YStep 1e30",
        "/BBox [0 0 0 0] /XStep 1 /YStep 1",
        "/BBox [-1e9 -1e9 1e9 1e9] /XStep 1 /YStep 1",
        "/BBox [0 0 1 1] /XStep 1 /YStep 1 /Matrix [1e-9 0 0 1e-9 0 0]",
        "/BBox [0 0 1 1] /XStep 1 /YStep 1 /Matrix [0 0 0 0 0 0]",
        "/BBox [0 0 1 1] /XStep 1 /YStep 1 /Matrix [1 1 1 1 0 0]",
        "/BBox [0 0 1]",
    ] {
        let _ = render(pattern(entries).bytes(paint));
    }
    let function = "/Function << /FunctionType 2 /Domain [0 1] /C0 [0 0 0] /C1 [1 1 1] /N 1 >>";
    for entries in [
        &format!("/ShadingType 2 /Coords [0 0 0 0] /Extend [true true] {function}"),
        &format!("/ShadingType 2 /Coords [0 0 1e-30 0] /Extend [true true] {function}"),
        &format!("/ShadingType 3 /Coords [0 0 1e30 0 0 -1] /Extend [true true] {function}"),
        &format!("/ShadingType 3 /Coords [50 50 0 50 50 0] /Extend [true true] {function}"),
        &format!("/ShadingType 1 /Matrix [0 0 0 0 0 0] {function}"),
        &format!("/ShadingType 9 {function}"),
        "/ShadingType 2 /Coords [0 0 1 1]",
        "/ShadingType 4",
    ] {
        let doc = Doc::new().resources(&format!(
            "/Shading << /S << /ColorSpace /DeviceRGB {entries} >> >>"
        ));
        let _ = render(doc.bytes("/S sh"));
    }
}

/// Small deterministic generator (xorshift).
struct Random(u64);

impl Random {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n as u64) as usize
    }
}

/// Document that uses most features, as a base for corrupted ones.
fn varied() -> Vec<u8> {
    let group = "/Group << /S /Transparency /K true >>";
    let doc = Doc::new()
        .resources(
            "/XObject << /F 10 0 R /I 11 0 R >> /Pattern << /P 12 0 R >> \
             /Shading << /S 13 0 R >> /ExtGState << /G 14 0 R >> \
             /Font << /T 15 0 R /H << /Subtype /TrueType /BaseFont /Arial >> >> \
             /ColorSpace << /C [/Separation /A /DeviceCMYK 17 0 R] >>",
        )
        .stream(
            10,
            &format!("{FORM} {group} /Resources << >>"),
            "0.5 g 10 10 50 50 re f 3 w [3 0 1] 1 d 10 10 m 20 90 80 90 90 10 c S",
        )
        .stream(
            11,
            "/Subtype /Image /Width 2 /Height 2 /BitsPerComponent 4 /ColorSpace /DeviceRGB \
             /SMask 18 0 R",
            [0x12, 0x34, 0x56, 0x78, 0x9A, 0xBC],
        )
        .stream(
            12,
            "/PatternType 1 /PaintType 1 /TilingType 1 /BBox [0 0 9 9] /XStep 7 /YStep 8 \
             /Matrix [1 0.2 0 1 0 0] /Resources << >>",
            "1 0 0 rg 0 0 5 5 re f",
        )
        .stream(
            13,
            "/ShadingType 6 /ColorSpace /DeviceGray /BitsPerCoordinate 8 /BitsPerComponent 8 \
             /BitsPerFlag 8 /Decode [0 100 0 100 0 1]",
            (0..29).map(|i| i * 9).collect::<Vec<u8>>(),
        )
        .object(
            14,
            "<< /ca 0.5 /BM /Hue /SMask << /S /Luminosity /G 10 0 R /BC [0.5] >> /D [[2 3] 1] >>",
        )
        .object(
            15,
            "<< /Subtype /Type3 /FontBBox [0 0 9 9] /FontMatrix [0.1 0 0 0.1 0 0] /FirstChar 97 \
             /Widths [9] /Encoding << /Differences [97 /a] >> /CharProcs << /a 16 0 R >> >>",
        )
        .stream(16, "", "9 0 0 0 9 9 d1 0 0 7 7 re f")
        .stream(
            17,
            "/FunctionType 4 /Domain [0 1] /Range [0 1 0 1 0 1 0 1]",
            "{ dup 0.5 gt { 0 0 0 } { dup dup 1 exch sub } ifelse }",
        )
        .stream(
            18,
            "/Subtype /Image /Width 3 /Height 1 /BitsPerComponent 8 /ColorSpace /DeviceGray",
            [0, 128, 255],
        );
    doc.bytes(
        "q /G gs /F Do Q q 50 9 -9 50 30 30 cm /I Do Q /Pattern cs /P scn 0 0 60 60 re B* \
         q 10 10 50 50 re W n /S sh Q /C cs 0.7 scn BT /T 20 Tf 5 60 Td (aa) Tj /H 15 Tf 2 Tr \
         [(Hi) -200 (x)] TJ ET BI /W 2 /H 2 /IM true ID \x55\x55 EI 5 0 0 5 80 80 cm /F Do",
    )
}

#[test]
fn corrupted_documents() {
    let base = varied();
    assert_eq!(render(base.clone()).unwrap().1, Vec::<String>::new());
    let mut random = Random(0x9E37_79B9_7F4A_7C15);
    let mut rendered = 0;
    for _ in 0..300 {
        let mut file = base.clone();
        for _ in 0..=random.below(6) {
            let at = random.below(file.len());
            match random.below(4) {
                0 => file[at] = random.below(256) as u8,
                // A digit makes the file valid more often.
                1 => file[at] = b'0' + random.below(10) as u8,
                2 => {
                    let end = (at + random.below(12)).min(file.len());
                    file.drain(at..end);
                }
                _ => {
                    let from = random.below(file.len());
                    let end = (from + random.below(30)).min(file.len());
                    let copy = file[from..end].to_vec();
                    file.splice(at..at, copy);
                }
            }
        }
        if let Err(e) = render(file).map(|_| rendered += 1) {
            assert!(!e.to_string().contains("internal error"), "{e}");
        }
    }
    assert!(rendered > 50, "{rendered}");
}

#[test]
fn results_are_reproducible() {
    let first = render(varied()).unwrap();
    for _ in 0..3 {
        let again = render(varied()).unwrap();
        assert!(first.0.pixmap.rgb == again.0.pixmap.rgb && first.1 == again.1);
    }
}

#[test]
fn distant_line_crosses_the_entire_clip() {
    let page = Doc::new().render("2 w -10000000 50 m 10000000 50 l S");
    for x in [0, 50, 99] {
        page.check((x, 50), [0; 3], 0);
        page.check((x, 54), [255; 3], 0);
    }
}

#[test]
fn long_single_byte_text_keeps_its_advance() {
    let doc =
        Doc::new().resources("/Font << /F << /Type /Font /Subtype /Type1 /BaseFont /Courier /FirstChar 32 /LastChar 32 /Widths [600] >> >>");
    let spaces = " ".repeat(32768);
    let whole = doc.render(format!("BT /F 10 Tf -6 Tc 10 50 Td ({spaces}A) Tj ET"));
    let short = doc.render("BT /F 10 Tf -6 Tc 10 50 Td (A) Tj ET");
    assert!(short.ink() > 0.0);
    for y in 0..100 {
        for x in 0..100 {
            assert_eq!(whole.at(x, y), short.at(x, y));
        }
    }
}
