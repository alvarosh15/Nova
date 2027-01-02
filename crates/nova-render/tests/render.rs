//! End-to-end rendering of synthetic documents. Expected colours come from the formulas of
//! ISO 32000-1.

mod support;

use nova_core::{Budget, NovaError};
use support::*;

// ---- Paths ------------------------------------------------------------------------------------

#[test]
fn fill_rules_and_coverage() {
    // Two squares with the same orientation, one inside the other.
    let squares = "10 10 40 40 re 20 20 20 20 re";
    let nonzero = Doc::new().render(format!("1 0 0 rg {squares} f"));
    nonzero.check((30, 30), RED, 0);
    nonzero.check((12, 30), RED, 0);
    nonzero.check((60, 30), WHITE, 0);
    let evenodd = Doc::new().render(format!("1 0 0 rg {squares} f*"));
    evenodd.check((30, 30), WHITE, 0);
    evenodd.check((12, 30), RED, 0);

    // Edges in the middle of a pixel cover it in proportion.
    let half = Doc::new().render("0 g 10.5 10.25 5 5 re f");
    half.check((10, 12), [128; 3], 1);
    half.check((12, 10), [64; 3], 1);
    half.check((10, 10), [159; 3], 1);
    half.check((12, 12), BLACK, 0);
}

#[test]
fn curves_enclose_their_area() {
    // Circle of radius 40 made of four curves.
    let k = 40.0 * 0.552_284_749_8;
    let (a, b) = (50.0 - k, 50.0 + k);
    let circle = format!(
        "90 50 m 90 {b} {b} 90 50 90 c {a} 90 10 {b} 10 50 c 10 {a} {a} 10 50 10 c {b} 10 90 {a} 90 50 c f"
    );
    let area = Doc::new().render(circle).ink();
    assert!((area - std::f64::consts::PI * 1600.0).abs() < 5.0, "{area}");
}

#[test]
fn current_transformation_matrix_is_stacked() {
    let picture =
        Doc::new().render("q 1 0 0 1 50 0 cm 2 0 0 2 0 0 cm 0 0 5 5 re f Q 0 90 5 5 re f");
    picture.check((55, 5), BLACK, 0);
    picture.check((61, 5), WHITE, 0);
    picture.check((2, 92), BLACK, 0);
}

#[test]
fn clip_applies_after_the_painting_operator() {
    let content = "0 1 0 rg 10 10 30 30 re W f q 50 50 10 10 re W n 1 0 0 rg 0 0 100 100 re f Q \
                   0 0 1 rg 20 20 100 100 re f";
    let picture = Doc::new().render(content);
    picture.check((12, 12), GREEN, 0);
    picture.check((30, 30), BLUE, 0);
    picture.check((60, 60), WHITE, 0);
    picture.check((55, 55), WHITE, 0);
}

/// A circle and a slanted rectangle inside, whose edges cross pixels at all angles.
const CURVED: &str = "90 50 m 90 72.1 72.1 90 50 90 c 27.9 90 10 72.1 10 50 c 10 27.9 27.9 10 50 10 c \
                      72.1 10 90 27.9 90 50 c h 40 33 m 67 41 l 60 66 l 33 58 l h";

/// Blue page with a black area, which is painted only once.
fn black_on_blue(area: &str) -> Picture {
    let picture = Doc::new().render(format!(
        "0 0 1 rg 0 0 100 100 re f q {area} W* n 0 g 0 0 100 100 re f Q"
    ));
    let rgb = picture.0.pixmap.rgb.chunks_exact(3);
    let edges = rgb.filter(|px| px[2] > 0 && px[2] < 255).count();
    assert!(edges > 100, "{edges} pixels at the edges");
    picture
}

#[track_caller]
fn assert_same(found: &Picture, expected: &Picture, tolerance: u8) {
    for (x, y) in (0..100 * 100).map(|i| (i % 100, i / 100)) {
        found.check((x, y), expected.at(x, y), tolerance);
    }
}

#[test]
fn nothing_shows_around_what_covers_a_path_that_is_also_the_clip() {
    let once = black_on_blue(CURVED);
    // White has red and green, and what is painted has neither.
    let form = Doc::new().resources("/XObject << /F 10 0 R >>").stream(
        10,
        "/Type /XObject /Subtype /Form /BBox [0 0 100 100] /Resources << >>",
        "0 g 0 0 100 100 re f",
    );
    let page = "0 0 1 rg 0 0 100 100 re f";
    for inside in ["q /F Do Q", "0 g 0 0 100 100 re f"] {
        for (fill, clip) in [("f*", "W*"), ("f", "W")] {
            // Without the hole both rules give the same.
            let path = CURVED.split(" 40 33 m").next().unwrap();
            let path = if fill == "f" { path } else { CURVED };
            let expected = black_on_blue(path);
            let picture = form.render(format!("{page} q 1 g {path} {clip} {fill} {inside} Q"));
            assert_same(&picture, &expected, 1);
        }
    }
    // Also through another clip, and if there is still another one inside.
    let picture = form.render(format!(
        "{page} q 0 0 50 100 re W n q 1 g {CURVED} W* f* q 0 0 100 100 re W n /F Do Q Q Q \
         q 50 0 50 100 re W n q 1 g {CURVED} W* f* /F Do Q Q"
    ));
    assert_same(&picture, &once, 1);
    // What nothing covers has the colour and the edges of always.
    let alone = Doc::new().render(format!("1 0 0 rg {CURVED} W* f*"));
    assert_same(
        &alone,
        &Doc::new().render(format!("1 0 0 rg {CURVED} f*")),
        0,
    );
    // Transparency is that of the pixels that are inside.
    let half = form
        .clone()
        .resources("/ExtGState << /G << /ca 0.5 >> /M << /BM /Multiply >> >>");
    let picture = half.render(format!("{page} q /G gs 1 g {CURVED} W* f* /F Do Q"));
    let expected = half.render(format!(
        "{page} q {CURVED} W* n /G gs 1 g 0 0 100 100 re f /F Do Q"
    ));
    assert_same(&picture, &expected, 1);
    let picture = half.render(format!("{page} q /M gs 1 0 0 rg {CURVED} W* f* Q"));
    assert_same(&picture, &once, 1);
}

#[test]
fn nothing_shows_around_what_covers_the_inside_of_a_clip() {
    let once = black_on_blue(CURVED);
    let page = "0 0 1 rg 0 0 100 100 re f";
    let all = "0 0 100 100 re f";
    // One after another, and with other clips between them that share its edges or not.
    let covered = [
        format!("q {CURVED} W* n 1 g {all} 0 g {all} Q"),
        format!("q {CURVED} W* n 1 g {all} q 20 0 31.5 100 re W n {all} Q 0 g {all} Q"),
        format!(
            "q {CURVED} W* n q 0 0 80 100 re W n 1 g {all} Q q {CURVED} W* n 1 g {all} Q 0 g {all} Q"
        ),
        format!(
            "q {CURVED} W* n q 0 0 80 100 re W n 1 g {all} Q \
             q 0 0 100 60 re W n 0 g {all} Q q 0 60 100 40 re W n 0 g {all} Q Q"
        ),
        // So many objects that they are not painted together.
        format!(
            "q {CURVED} W* n 1 g {all} {} 0 g {all} Q",
            "50 80 1 1 re f ".repeat(70_000)
        ),
        format!(
            "q 1 g {CURVED} W* f* {} 0 g {all} Q",
            "50 80 1 1 re f ".repeat(70_000)
        ),
    ];
    for content in covered {
        let picture = Doc::new().render(format!("{page} {content}"));
        assert_same(&picture, &once, 1);
    }
}

#[test]
fn strokes_and_other_rules_are_not_cut_by_the_clip_that_follows() {
    // The outer half of the line stays, whatever comes later inside.
    for operator in ["W S", "W* S", "W B", "W* B*", "W s", "W b"] {
        let picture = Doc::new().render(format!(
            "0 1 0 rg 1 0 0 RG 10 w q 20 20 60 60 re {operator} 0 0 1 rg 0 0 100 100 re f Q"
        ));
        for outer in [(17, 50), (82, 50), (50, 17), (50, 82), (16, 16)] {
            picture.check(outer, RED, 0);
        }
        picture.check((22, 50), BLUE, 0);
        picture.check((50, 50), BLUE, 0);
        picture.check((12, 50), WHITE, 0);
    }
    // The clip does not have the hole that the fill leaves, nor the other way round.
    let squares = "10 10 80 80 re 30 30 40 40 re";
    let hole = Doc::new().render(format!("1 0 0 rg {squares} W f* 0 0 1 rg 0 0 50 100 re f"));
    hole.check((60, 50), WHITE, 0);
    hole.check((40, 50), BLUE, 0);
    hole.check((80, 50), RED, 0);
    let whole = Doc::new().render(format!("1 0 0 rg {squares} W* f 0 0 1 rg 0 0 50 100 re f"));
    whole.check((60, 50), RED, 0);
    whole.check((40, 50), RED, 0);
    whole.check((20, 50), BLUE, 0);
}

// ---- Strokes ----------------------------------------------------------------------------------

#[test]
fn joins() {
    // Right angle with its corner at (50, 50).
    let corner = |join: &str| Doc::new().render(format!("20 w {join} 10 50 m 50 50 l 50 10 l S"));
    let (miter, round, bevel) = (corner("0 j"), corner("1 j"), corner("2 j"));
    miter.check((59, 59), BLACK, 0);
    round.check((59, 59), WHITE, 0);
    round.check((56, 56), BLACK, 0);
    bevel.check((56, 56), WHITE, 0);
    bevel.check((53, 53), BLACK, 0);
    // A miter over the limit becomes a bevel.
    let limited = corner("0 j 1 M");
    limited.check((56, 56), WHITE, 0);
    limited.check((53, 53), BLACK, 0);
    // The outline of a joint has no holes.
    for picture in [&miter, &round, &bevel] {
        picture.check((50, 50), BLACK, 0);
        picture.check((45, 45), BLACK, 0);
    }
}

#[test]
fn caps_and_dots() {
    let line = |cap: &str| Doc::new().render(format!("20 w {cap} 30 50 m 70 50 l S"));
    let (butt, round, square) = (line("0 J"), line("1 J"), line("2 J"));
    butt.check((28, 50), WHITE, 0);
    butt.check((31, 58), BLACK, 0);
    round.check((22, 50), BLACK, 0);
    round.check((21, 58), WHITE, 0);
    square.check((21, 58), BLACK, 0);
    square.check((19, 50), WHITE, 0);

    // Subpaths without length are only painted by round caps (§8.5.3.2).
    let ink = |content: &str| Doc::new().render(format!("20 w {content} S")).ink();
    for dot in [
        "1 J 50 50 m 50 50 l",
        "1 J 50 50 m h",
        "1 J 50 50 m h 90 90 m",
    ] {
        let round = ink(dot);
        assert!((round - 314.16).abs() < 1.5, "{dot}: {round}");
    }
    for nothing in ["0 J 50 50 m 50 50 l", "2 J 50 50 m 50 50 l", "1 J 50 50 m"] {
        assert_eq!(ink(nothing), 0.0, "{nothing}");
    }
}

#[test]
fn segments_after_a_closed_subpath_start_where_it_began() {
    let picture =
        Doc::new().render("4 w 10 10 m 90 10 l 90 50 l h 10 90 l S 20 60 20 20 re 60 80 l B");
    picture.check((10, 50), BLACK, 0);
    let filled = Doc::new().render("20 20 40 40 re 80 20 l 80 80 l f");
    filled.check((70, 40), BLACK, 0);
    filled.check((30, 50), BLACK, 0);
    filled.check((70, 90), WHITE, 0);
}

#[test]
fn dashes() {
    let picture = Doc::new().render("10 w [10 5] 5 d 0 50 m 100 50 l S");
    for (x, color) in [
        (2, BLACK),
        (7, WHITE),
        (12, BLACK),
        (18, BLACK),
        (22, WHITE),
    ] {
        picture.check((x, 50), color, 0);
    }
    // Dots of a dash without length, including the one at the start.
    let dots = Doc::new().render("10 w 1 J [0 20] 0 d 10 50 m 90 50 l S");
    for x in [10, 30, 50, 70] {
        dots.check((x, 50), BLACK, 0);
        dots.check((x + 10, 50), WHITE, 0);
    }
    // Only the visible part of an endless line has to be dashed.
    let endless = Doc::new().render("10 w [10 10] 0 d -100000000000 50 m 100000000000 50 l S");
    endless.check((5, 50), BLACK, 0);
    endless.check((15, 50), WHITE, 0);
    endless.check((85, 50), BLACK, 0);
}

#[test]
fn fine_dashes_of_one_path_that_cross() {
    // Each line leaves half of what is below, so a quarter is left where there are both.
    let cross = "20 w [0.0005 0.0005] 0 d 0 50 m 100 50 l 50 0 m 50 100 l S";
    let picture = Doc::new().render(cross);
    picture.check((50, 50), [64; 3], 2);
    picture.check((44, 57), [64; 3], 2);
    picture.check((10, 50), [128; 3], 2);
    picture.check((50, 90), [128; 3], 2);
    picture.check((10, 10), WHITE, 0);
    // As when they are two paths.
    let apart = Doc::new().render(cross.replace(" 50 0 m", " S 50 0 m"));
    apart.check((50, 50), [64; 3], 1);
}

/// `count` dots at random inside of a square of 30 points, and the area of their union, computed
/// with points a hundredth apart.
fn random_dots(count: usize, size: f64, is_round: bool) -> (String, f64) {
    const GRID: usize = 3000;
    let mut taken = vec![false; GRID * GRID];
    let mut seed = 9u64;
    let mut random = || {
        seed = seed.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(1);
        (seed >> 32) as f64 / (1u64 << 32) as f64 * (30.0 - size)
    };
    let mut content = String::from("1 0 0 1 10 10 cm 0 g ");
    let half = size * 0.5;
    let k = half * 0.552_284_75;
    for _ in 0..count {
        let (x, y) = (random(), random());
        let (cx, cy) = (x + half, y + half);
        if is_round {
            let (l, r, b, t) = (cx - half, cx + half, cy - half, cy + half);
            let curves = [
                [r, cy + k, cx + k, t, cx, t],
                [cx - k, t, l, cy + k, l, cy],
                [l, cy - k, cx - k, b, cx, b],
                [cx + k, b, r, cy - k, r, cy],
            ];
            content += &format!("{r:.5} {cy:.5} m ");
            for curve in curves {
                for v in curve {
                    content += &format!("{v:.5} ");
                }
                content += "c ";
            }
            content += "f ";
        } else {
            content += &format!("{x:.5} {y:.5} {size} {size} re f ");
        }
        let cells = |from: f64| (from * 100.0 - 0.5).ceil() as usize..;
        let place = |cell: usize| (cell as f64 + 0.5) / 100.0;
        for row in cells(y).take_while(|row| place(*row) < y + size) {
            for column in cells(x).take_while(|column| place(*column) < x + size) {
                let far = (place(column) - cx).hypot(place(row) - cy);
                taken[row * GRID + column] |= !is_round || far <= half;
            }
        }
    }
    let union = taken.iter().filter(|t| **t).count() as f64 / 1e4;
    (content, union)
}

#[test]
fn crowds_of_dots_paint_their_union() {
    for (size, is_round, counts) in [
        (0.05, false, [20_000, 61_000, 120_000]),
        (0.1, true, [10_000, 40_000, 90_000]),
    ] {
        for count in counts {
            let (content, union) = random_dots(count, size, is_round);
            let one = size
                * size
                * if is_round {
                    std::f64::consts::PI / 4.0
                } else {
                    1.0
                };
            let sum = one * count as f64;
            let ink = Doc::new().render(content).ink();
            let case = format!("{count} of {size}: {ink}, union {union}, sum {sum}");
            assert!(ink <= sum * 1.01, "{case}");
            assert!((ink / union - 1.0).abs() < 0.04, "{case}");
        }
    }
}

#[test]
fn lines_side_by_side() {
    // From 10.5 to 13.5, in any order.
    let lines = "1 w 10 11 m 90 11 l S 90 13 m 10 13 l S 10 12 m 90 12 l S";
    let picture = Doc::new().render(lines);
    picture.check((50, 11), BLACK, 0);
    picture.check((50, 12), BLACK, 0);
    picture.check((50, 10), [128; 3], 1);
    picture.check((50, 13), [128; 3], 1);

    // With dashes too fine to be seen, half and a quarter of the line.
    let dashed = "1 w [1e-5 1e-5] 0 d 10 11 m 90 11 l S 10 12 m 90 12 l S \
                  [1e-5 3e-5] 0 d 10 13 m 90 13 l S";
    let dashed = dashed.replace("1e-5", "0.00001").replace("3e-5", "0.00003");
    let picture = Doc::new().render(dashed);
    picture.check((50, 11), [128; 3], 1);
    picture.check((50, 12), [159; 3], 1);

    // Together they hide as much as one, also in groups and through a clip.
    let doc = Doc::new()
        .resources("/ExtGState << /Half << /CA 0.5 >> >> /XObject << /F 10 0 R >>")
        .stream(
            10,
            "/Subtype /Form /BBox [0 0 100 100] /Group << /S /Transparency >>",
            lines,
        );
    let picture = doc.render(format!("0 0 1 rg 0 0 100 100 re f /Half gs {lines}"));
    picture.check((50, 11), [0, 0, 128], 1);
    let picture = doc.render("0 0 1 rg 0 0 100 100 re f /F Do");
    picture.check((50, 11), BLACK, 0);
    picture.check((50, 10), [0, 0, 128], 1);
    let picture = doc.render(format!("20 0 40.5 100 re W n {lines}"));
    picture.check((60, 11), [128; 3], 1);
    picture.check((50, 11), BLACK, 0);

    // Not if they overlap, nor if there is something else in between or the colour changes.
    for content in [
        "1 w 10 11 m 90 11 l S 10 11 m 90 11 l S",
        "1 w 10 10 m 90 10 l S 0 0 1 1 re f 10 11 m 90 11 l S",
        "1 w 10 10 m 90 10 l S 0.001 G 10 11 m 90 11 l S",
    ] {
        Doc::new().render(content).check((50, 10), [64; 3], 1);
    }
}

#[test]
fn thinnest_line_measures_one_pixel() {
    let ink = Doc::new().render("0 w 10 50.5 m 90 50.5 l S").ink();
    assert!((ink - 80.0).abs() < 0.5, "{ink}");
    let scaled = Doc::new()
        .render("0.01 0 0 0.01 0 0 cm 0 w 1000 5050 m 9000 5050 l S")
        .ink();
    assert!((scaled - 80.0).abs() < 0.5, "{scaled}");
}

// ---- Streams ----------------------------------------------------------------------------------

/// zlib stream made of stored blocks.
fn flate(data: &[u8]) -> Vec<u8> {
    let mut out = vec![0x78, 0x01];
    let mut chunks = data.chunks(0xFFFF).peekable();
    while let Some(chunk) = chunks.next() {
        let length = chunk.len() as u16;
        out.push(u8::from(chunks.peek().is_none()));
        out.extend(length.to_le_bytes());
        out.extend((!length).to_le_bytes());
        out.extend(chunk);
    }
    let (mut a, mut b) = (1u32, 0u32);
    for byte in data {
        a = (a + u32::from(*byte)) % 65521;
        b = (b + a) % 65521;
    }
    out.extend((b << 16 | a).to_be_bytes());
    out
}

fn ascii85(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    for chunk in data.chunks(4) {
        let mut group = [0; 4];
        group[..chunk.len()].copy_from_slice(chunk);
        let mut value = u32::from_be_bytes(group);
        let mut digits = [0; 5];
        for digit in digits.iter_mut().rev() {
            *digit = b'!' + (value % 85) as u8;
            value /= 85;
        }
        match chunk.len() {
            4 if digits == *b"!!!!!" => out.push(b'z'),
            n => out.extend(&digits[..=n]),
        }
    }
    out.extend(b"~>");
    out
}

fn run_length(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    for chunk in data.chunks(128) {
        out.push(chunk.len() as u8 - 1);
        out.extend(chunk);
    }
    out.push(128);
    out
}

/// LZW with 9-bit codes only, clearing the table before it grows.
fn lzw(data: &[u8]) -> Vec<u8> {
    let mut codes = Vec::new();
    for chunk in data.chunks(200) {
        codes.push(256);
        codes.extend(chunk.iter().map(|b| u16::from(*b)));
    }
    codes.push(257);
    let bits: Vec<u8> = codes
        .iter()
        .flat_map(|code| (0..9).rev().map(move |i| (code >> i & 1) as u8))
        .collect();
    let byte = |c: &[u8]| (0..8).fold(0, |v, i| v << 1 | c.get(i).copied().unwrap_or(0));
    bits.chunks(8).map(byte).collect()
}

#[test]
fn content_filters() {
    let content = b"0 0 1 rg 10 10 80 80 re f";
    let plain = Doc::new().render(content);
    plain.check((50, 50), BLUE, 0);
    let hex: Vec<u8> = content
        .iter()
        .flat_map(|b| format!("{b:02X}").into_bytes())
        .collect();
    for (filter, data) in [
        ("/FlateDecode", flate(content)),
        ("/ASCII85Decode", ascii85(content)),
        ("/ASCIIHexDecode", [&hex[..], b">"].concat()),
        ("/RunLengthDecode", run_length(content)),
        ("/LZWDecode", lzw(content)),
        ("[/ASCII85Decode /FlateDecode]", ascii85(&flate(content))),
        (
            "[/A85 /LZW /RL /Fl]",
            ascii85(&lzw(&run_length(&flate(content)))),
        ),
    ] {
        let file = Doc::new().with_content(stream(&format!("/Filter {filter}"), &data));
        let (page, warnings) = render(file).unwrap();
        assert_eq!(warnings, Vec::<String>::new(), "{filter}");
        assert!(page.pixmap.rgb == plain.0.pixmap.rgb, "{filter}");
    }
}

#[test]
fn content_split_in_several_streams() {
    // Streams are joined with white space between them (Table 30).
    let doc = Doc::new()
        .object(4, "[5 0 R 6 0 R]")
        .stream(5, "", "1 0 0 rg 10 10 80")
        .stream(6, "", "80 re f");
    let file = doc.with_content(b"[5 0 R 6 0 R]".to_vec());
    let (page, warnings) = render(file).unwrap();
    assert!(warnings.is_empty());
    Picture(page).check((50, 50), RED, 0);
}

/// Images are decoded in other threads as soon as their names are seen, unless they have escapes.
#[test]
fn images_are_the_same_whoever_decodes_them() {
    const COUNT: u32 = 40;
    let image = |i: u32| {
        let samples = (0..32 * 32 * 3).map(|s| (s * (i + 3) % 251) as u8);
        samples.collect::<Vec<u8>>()
    };
    let entries = "/Subtype /Image /Width 32 /Height 32 /BitsPerComponent 8";
    let mut names = String::new();
    let mut doc = Doc::new();
    for i in 0..COUNT {
        let number = 100 + i;
        names.push_str(&format!("/I{i} {number} 0 R "));
        let more = match i % 5 {
            // Its space only has a name in the resources of whoever draws it.
            0 => "/ColorSpace /Named",
            1 => "/ColorSpace /DeviceRGB /SMask 90 0 R",
            // Hidden, but it may be found.
            2 => "/ColorSpace /DeviceRGB /OC 91 0 R",
            // Damaged.
            3 if i == 13 => "/ColorSpace /DeviceRGB /Filter /DCTDecode",
            _ => "/ColorSpace /DeviceRGB",
        };
        doc = doc.stream(number, &format!("{entries} {more}"), image(i));
    }
    let objects = format!("/XObject << {names} /F 80 0 R /G 81 0 R >>");
    let spaces = "/ColorSpace << /Named [/CalRGB << /WhitePoint [0.95 1 1.09] >>] >>";
    let form = "/Subtype /Form /BBox [0 0 100 100]";
    let draw = |from: u32, to: u32, mark: &str| -> String {
        let one = |i: u32| {
            let (x, y) = (i % 8 * 12, i / 8 * 12);
            format!("q 11.5 0 0 11 {x}.5 {y} cm /{mark}{i} Do Q\n")
        };
        (from..to).map(one).collect()
    };
    let doc = doc
        .catalog("/OCProperties << /OCGs [91 0 R] /D << /OFF [91 0 R] >> >>")
        .object(91, "<< /Type /OCG /Name (Hidden) >>")
        .stream(
            90,
            "/Subtype /Image /Width 1 /Height 1 /BitsPerComponent 8 /ColorSpace /DeviceGray",
            [128],
        )
        .resources(&format!("{objects} {spaces}"));
    let render = |mark: &str, form_mark: &str, rest: &str| {
        // The second form has its own resources, and draws the first one, which draws itself.
        let own = format!("{form} /Resources << {objects} {spaces} >>");
        let inner = format!("{} /{form_mark} Do", draw(10, 20, mark));
        let outer = format!("{} /{form_mark} Do", draw(20, 30, mark));
        let doc = doc.clone().stream(80, form, inner).stream(81, &own, outer);
        let (first, last) = (draw(0, 10, mark), draw(25, COUNT, mark));
        let second = form_mark.replace('F', "G").replace("46", "47");
        let content = format!("{rest}{first} /{second} Do /{form_mark} Do {last} /{mark}3 Do");
        let (page, warnings) = doc.render_damaged(content);
        (page.0.pixmap.rgb, warnings)
    };
    // Contents that are decoded before running them, while they run, and in several threads.
    for rest in [String::new(), squares(1000), long_content()] {
        let expected = render("#49", "#46", &rest);
        assert!(expected.0.iter().any(|v| *v != 255));
        assert!(expected == render("I", "F", &rest), "{} bytes", rest.len());
    }
}

/// Content of `count` squares.
fn squares(count: u32) -> String {
    let square = |i: u32| {
        let (x, y, shade) = (i * 7 % 97, i * 13 % 89, f64::from(i % 1000) / 1000.0);
        format!(
            "{shade} {} 0.5 rg {x}.25 {y}.5 5.5 4.25 re f\n",
            1.0 - shade
        )
    };
    (0..count).map(square).collect()
}

/// More content than what is decoded before running it, even in the file.
fn long_content() -> String {
    squares(12_000)
}

/// Document with a form `X` whose content is decoded before running it, because of its filter.
fn form_in_memory(entries: &str, content: &str) -> Doc {
    let entries = format!("/Subtype /Form /BBox [0 0 100 100] /Filter /RunLengthDecode {entries}");
    let data = run_length(content.as_bytes());
    let doc = Doc::new().resources("/XObject << /X 10 0 R >>");
    doc.stream(10, &entries, data)
}

#[test]
fn long_content_runs_while_it_is_decoded() {
    let content = long_content();
    assert!(content.len() > 300_000);
    let expected = form_in_memory("", &content).render("/X Do").0.pixmap;
    assert!(Doc::new().render(&content).0.pixmap.rgb == expected.rgb);

    // In several streams with different filters, cut between the operands of an operator.
    let third = content.len() / 3;
    let cut = |at: usize| at + content[at..].find(" rg").unwrap();
    let (a, b) = (cut(third), cut(2 * third));
    let doc = Doc::new()
        .stream(5, "", &content[..a])
        .stream(6, "/Filter /FlateDecode", flate(&content.as_bytes()[a..b]))
        .stream(
            7,
            "/Filter [/A85 /Fl]",
            ascii85(&flate(&content.as_bytes()[b..])),
        );
    let (page, warnings) = render(doc.with_content(b"[5 0 R 6 0 R 7 0 R]".to_vec())).unwrap();
    assert_eq!(warnings, Vec::<String>::new());
    assert!(page.pixmap.rgb == expected.rgb);
}

/// Content of some length with operators of all kinds, some of them without what they need.
fn varied_content(seed: u64, length: usize) -> String {
    let mut state = seed;
    let mut below = move |n: u64| {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 33) % n
    };
    let mut out = String::new();
    // One matrix and style for a while, as real contents do, or something different each time.
    while out.len() < length {
        let is_steady = below(3) > 0;
        out.push_str(
            [
                "q ",
                "Q q ",
                "q 0.7 0.7 -0.7 0.7 40 -10 cm ",
                "q 0.5 0 0 0.5 9 9 cm ",
            ][below(4) as usize],
        );
        for _ in 0..20 + below(150) {
            if !is_steady || below(40) == 0 {
                let v = below(100) as f64 / 100.0;
                out.push_str(&match below(16) {
                    0 => format!("{v} 0.2 0.9 rg "),
                    1 => format!("{v} g "),
                    2 => format!("0.1 {v} 0 0.3 k "),
                    3 => format!("{v} 0 0.5 RG "),
                    4 => format!("{} w ", v * 3.0),
                    5 => format!("{} J {} j ", below(3), below(3)),
                    6 => format!("[{} 1] 0 d ", 1.0 + v),
                    7 => "[] 0 d ".into(),
                    8 => format!("/G{} gs ", below(2)),
                    9 => format!("1 0 0 1 {v} {v} cm "),
                    10 => format!("Q q {} {} 70 60 re W n ", below(30), below(30)),
                    11 => format!("{v} Tc {v} Tw {} Tz {v} Ts ", 60 + below(80)),
                    12 => format!("{} TL {} Tr ", below(9), below(3)),
                    13 => "Q q ".into(),
                    14 => "q Q Q Q ".into(),
                    // Wrong, or unusual.
                    _ => [
                        "1 w w ",
                        "cm ",
                        "/Nothing gs ",
                        "BX nothing EX ",
                        "(x) rg ",
                        "%c\n",
                    ][below(6) as usize]
                        .into(),
                });
            }
            let (x, y, count, kind) = (below(9), below(5), below(60), below(14));
            let mut at = || format!("{}.{} {}.5 ", below(95), below(100), below(95));
            let (a, b, c, d) = (at(), at(), at(), at());
            out.push_str(&match kind {
                0 => format!("{a}m {b}l S "),
                1 => format!("{a}m {b}l {c}l h f "),
                2 => format!("{a}m {b}{c}{d}c {b}l f* "),
                3 => format!("{a}m {b}{c}v {d}{a}y S "),
                4 => format!("{a}{x} {y} re f "),
                5 => format!("{a}{x} {y} re {b}{y} {x} re B "),
                6 => format!("{a}{x} {y} re s "),
                7 => format!("{a}m {b}l {c}l b* "),
                8 => format!("BT /F 6 Tf {a}Td (Some text) Tj T* [(a) -300 (b)] TJ ET "),
                9 => format!("BT /F {x} Tf 1 0.2 0 1 {a}Tm (More) ' 1 2 (x) \" ET "),
                10 => format!("{a}m {b}l n "),
                // Lines without end, and a path that goes on.
                11 => format!("{a}m {a}l S {b}m "),
                12 => (0..count).map(|_| at() + "l ").collect(),
                _ => format!(
                    "{a}m {} f ",
                    (0..40).map(|_| at() + "l ").collect::<String>()
                ),
            });
        }
        out.push_str("Q\n");
    }
    out
}

/// Contents that are run in several threads, compared with forms that are not.
#[test]
fn long_content_of_any_kind_is_the_same_as_a_form() {
    let resources = "/Font << /F << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >> \
                     /ExtGState << /G0 << /ca 0.5 /CA 0.7 >> /G1 << /ca 1 /CA 1 >> >>";
    // One path that takes several of the pieces in which the content is read.
    let point = |i: u32| format!("{}.{} {}.7 l\n", i % 97, i % 1000, i / 97 % 89);
    let endless: String = (0..100_000).map(point).collect();
    // Shapes of a pixel or so, with the same colour for longer than any piece, among others.
    let tiny: String = (0..60_000)
        .map(|i: u32| {
            let (x, y, w) = (i * 37 % 9973, i * 61 % 9949, i % 11);
            let shape = format!(
                "{}.{:02} {}.{:02} 0.{w} 0.7 re f\n",
                x / 100,
                x % 100,
                y / 100,
                y % 100
            );
            match i % 9000 {
                100 => format!("{} g {shape}", i / 9000 % 5),
                2000 => format!("/G0 gs {shape}"),
                2500 => format!("0.2 0.8 0.4 rg {} 20 9 60 re f /G1 gs {shape}", i / 900),
                6000 => format!("q 15 15 m 85 30 l 40 90 l h W n 1 0 0 rg {shape}"),
                6500 => format!("Q {shape}"),
                _ => shape,
            }
        })
        .collect();
    let contents = [
        varied_content(1, 270_000),
        varied_content(2, 1_060_000),
        format!("0.3 0.1 0.6 rg {tiny}"),
        format!("q 0.3 w 0 0 m {endless} S Q 0 0 1 rg 5 5 m {endless} f* 1 1 9 9 re f"),
    ];
    for (i, content) in contents.iter().enumerate() {
        let form = form_in_memory("", content).resources(resources);
        let (expected, warnings) = render(form.bytes("/X Do")).unwrap();
        let (found, others) = render(Doc::new().resources(resources).bytes(content)).unwrap();
        assert!(found.pixmap.rgb == expected.pixmap.rgb, "content {i}");
        assert_eq!(warnings, others, "content {i}");
    }
}

/// Long paths are kept in another way, and their strokes may be added up.
#[test]
fn many_rectangles_in_a_path_are_the_same_as_a_form() {
    let rectangle = |i: u32| {
        let (x, y) = (f64::from(i % 90) * 1.1 + 0.3, f64::from(i / 90) * 1.1 - 2.0);
        let (w, h) = (0.5 + f64::from(i % 7) / 20.0, 0.8 - f64::from(i % 5) / 15.0);
        match i % 3 {
            0 => format!("{x:.3} {y:.3} {w:.3} {h:.3} re\n"),
            // Not in the usual order, or not a rectangle.
            1 => format!(
                "{x:.3} {y:.3} m {x:.3} {:.3} l {:.3} {:.3} l {:.3} {y:.3} l h\n",
                y + h,
                x + w,
                y + h,
                x + w
            ),
            _ if i % 1000 < 5 => format!("{x:.3} {y:.3} m {:.3} {:.3} l h\n", x + w, y + h),
            _ => format!("{x:.3} {y:.3} {w:.3} {h:.3} re "),
        }
    };
    let path: String = (0..9000).map(rectangle).collect();
    for (state, paint) in [
        ("0.05 w 1 j", "S"),
        ("0.2 w", "S"),
        ("0.1 w 2 j 0.9 0.3 -0.3 0.9 10 0 cm", "S"),
        ("0.8 w", "S"),
        ("[0.2 0.1] 0 d 0.05 w", "S"),
        ("0.05 w 0 1 0 RG", "B*"),
        ("", "W n 0 0 100 100 re f"),
    ] {
        let content = format!("1 0 0 rg {state} {path} {paint} ");
        let form = form_in_memory("", &content);
        let expected = form.render("/X Do").0.pixmap.rgb;
        let found = Doc::new().render(&content).0.pixmap.rgb;
        assert!(found.iter().any(|v| *v < 230), "{state} {paint}");
        let pairs = found.iter().zip(&expected);
        let worst = pairs.map(|(a, b)| a.abs_diff(*b)).max();
        assert!(worst <= Some(1), "{state} {paint}: {worst:?}");
    }
}

#[test]
fn content_is_the_same_whatever_its_length() {
    // Around the sizes from which it is decoded while it runs.
    for count in [150, 250, 1000, 6000, 9000] {
        let content = squares(count);
        let expected = form_in_memory("", &content).render("/X Do").0.pixmap;
        let found = Doc::new().render(&content).0.pixmap;
        assert!(found.rgb == expected.rgb, "{count} squares");
        // A token longer than what is examined at once.
        let comment = "x".repeat(50_000);
        let content = format!("%{comment}\n{content} ({comment}) pop");
        let (page, _) = render(Doc::new().bytes(&content)).unwrap();
        assert!(page.pixmap.rgb == expected.rgb, "{count} squares");
    }
}

/// Long forms run while they are decoded, whatever they are and whoever draws them.
#[test]
fn long_forms_are_the_same_as_in_memory() {
    let resources = "/Font << /F << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >> \
                     /ExtGState << /G0 << /ca 0.5 /CA 0.7 >> /G1 << /ca 1 /CA 1 >> \
                     /M << /BM /Multiply >> >>";
    // Blank spaces make it long without taking long.
    let varied = varied_content(3, 50_000).replace("Q\n", &format!("Q\n{}", " ".repeat(100_000)));
    let content = format!("{varied} /M gs 0.5 0.7 0.9 rg 10 10 50 50 re f ");
    assert!(content.len() > 300_000);
    let data = content.as_bytes();
    let files = [
        ("", data.to_vec()),
        ("/Filter /FlateDecode", flate(data)),
        ("/Filter /ASCII85Decode", ascii85(data)),
        (
            "/Filter [/ASCII85Decode /FlateDecode]",
            ascii85(&flate(data)),
        ),
    ];
    // Drawn twice in the same circumstances, and in others.
    let page = "0.9 0.8 0.2 rg 0 0 70 70 re f /X Do /X Do q /G0 gs 0.4 0 0 0.4 50 50 cm /X Do Q";
    for (i, group) in [
        "",
        "/Group << /S /Transparency >>",
        "/Group << /S /Transparency /I true >>",
        "/Group << /S /Transparency /K true >>",
        "/Group << /S /Transparency /I true /K true >>",
    ]
    .into_iter()
    .enumerate()
    {
        let form = form_in_memory(group, &content).resources(resources);
        let (expected, warnings) = render(form.bytes(page)).unwrap();
        assert!(expected.pixmap.rgb.iter().any(|v| *v != 255));
        for (filter, data) in files.iter().skip(i % 2).step_by(if i == 0 { 1 } else { 2 }) {
            let entries = format!("/Subtype /Form /BBox [0 0 100 100] {group} {filter}");
            let doc = Doc::new().resources(&format!("/XObject << /X 10 0 R >> {resources}"));
            let doc = doc.stream(10, &entries, data);
            let (found, others) = render(doc.bytes(page)).unwrap();
            assert!(found.pixmap.rgb == expected.pixmap.rgb, "{group} {filter}");
            assert_eq!(others, warnings, "{group} {filter}");
        }
    }
}

/// The limit of what a stream may take in memory is not for what is never there.
#[test]
fn long_forms_do_not_have_to_fit_in_memory() {
    let content = long_content();
    let budget = Budget {
        max_stream_output_bytes: 100_000,
        ..Budget::default()
    };
    let expected = Doc::new().render(&content).0.pixmap;
    for group in ["", "/Group << /S /Transparency >>"] {
        for (filter, data) in [
            ("/FlateDecode", flate(content.as_bytes())),
            ("[/A85 /Fl]", ascii85(&flate(content.as_bytes()))),
        ] {
            let entries = format!("/Subtype /Form /BBox [0 0 100 100] /Filter {filter} {group}");
            let doc = Doc::new().resources("/XObject << /X 10 0 R >>");
            let file = doc.stream(10, &entries, &data).bytes("/X Do");
            let (page, warnings) = render_within(file, budget).unwrap();
            assert_eq!(warnings, Vec::<String>::new());
            assert!(page.pixmap.rgb == expected.rgb, "{filter} {group}");
        }
        assert!(render_within(form_in_memory(group, &content).bytes("/X Do"), budget).is_err());
    }
    // As a soft mask, which is not drawn with `Do`.
    let mask = "/ExtGState << /M << /SMask << /S /Luminosity /G 10 0 R >> >> >>";
    let group = "/Group << /S /Transparency /CS /DeviceRGB >>";
    let content = format!("1 g 0 0 50 100 re f {content}");
    let expected = form_in_memory(group, &content).resources(mask);
    let entries = format!("/Subtype /Form /BBox [0 0 100 100] {group}");
    let found = Doc::new().resources(mask).stream(10, &entries, &content);
    let page = "/M gs 0 0 1 rg 0 0 100 100 re f";
    assert!(found.render(page).0.pixmap.rgb == expected.render(page).0.pixmap.rgb);
}

#[test]
fn long_damaged_forms_are_painted_up_to_the_damage() {
    let content = format!("0 0 1 rg 0 0 40 40 re f {}", long_content());
    let mut data = flate(content.as_bytes());
    // Length of the third stored block.
    data[2 + 2 * (5 + 0xFFFF) + 1] ^= 1;
    let mut encoded = ascii85(content.as_bytes());
    encoded[200_000] = b'}';
    let page = "/X Do 0 1 0 rg 60 60 40 40 re f";
    let form = |filter: &str, data: &[u8]| {
        let entries = format!("/Subtype /Form /BBox [0 0 100 100] /Filter {filter}");
        let doc = Doc::new().resources("/XObject << /X 10 0 R >>");
        doc.stream(10, &entries, data).render_damaged(page)
    };
    for (filter, data) in [
        ("/FlateDecode", &data),
        ("[/A85 /Fl]", &ascii85(&data)),
        ("/A85", &encoded),
    ] {
        let (picture, warnings) = form(filter, data);
        // An operator may be cut too.
        let reported = warnings.iter().filter(|w| w.starts_with("form: "));
        assert_eq!(reported.count(), 1, "{filter}: {warnings:?}");
        assert_ne!(picture.at(20, 20), WHITE, "{filter}");
        picture.check((80, 80), GREEN, 0);
    }
    // Nothing at all can be read.
    data[2] = 7;
    let (picture, warnings) = form("/FlateDecode", &data);
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    picture.check((20, 20), WHITE, 0);
    picture.check((80, 80), GREEN, 0);
}

#[test]
fn long_damaged_content_is_painted_up_to_the_damage() {
    let content = format!(
        "0 0 1 rg 0 0 40 40 re f {} 1 0 0 rg 0 0 40 40 re f ",
        long_content()
    );
    let mut data = flate(content.as_bytes());
    // Length of the third stored block.
    data[2 + 2 * (5 + 0xFFFF) + 1] ^= 1;
    let doc = Doc::new().stream(5, "/Filter /FlateDecode", &data).stream(
        6,
        "",
        "0 1 0 rg 60 60 40 40 re f",
    );
    let (page, warnings) = render(doc.with_content(b"[5 0 R 6 0 R]".to_vec())).unwrap();
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    let page = Picture(page);
    assert_ne!(page.at(20, 20), RED);
    assert_ne!(page.at(20, 20), WHITE);
    // The next stream is not lost.
    page.check((80, 80), GREEN, 0);

    // Nothing at all can be read: warn and leave the page blank, matching standard viewers.
    let mut broken = flate(content.as_bytes());
    broken[2] = 7;
    for bytes in [&broken[..], &broken[..1000]] {
        let doc = Doc::new().stream(5, "/Filter /FlateDecode", bytes);
        let (page, warnings) = render(doc.with_content(b"5 0 R".to_vec())).unwrap();
        assert_eq!(warnings.len(), 1, "{warnings:?}");
        Picture(page).check((20, 20), WHITE, 0);
    }
}

// ---- Colour -----------------------------------------------------------------------------------

#[test]
fn colour_spaces() {
    let doc = Doc::new()
        .resources(
            "/ColorSpace << /Sep [/Separation /Spot /DeviceRGB 10 0 R] \
             /Two [/DeviceN [/A /B] /DeviceRGB 11 0 R] \
             /Ind [/Indexed /DeviceRGB 2 <FF000000FF000000FF>] \
             /Lab [/Lab << /WhitePoint [0.9505 1 1.089] /Range [-128 127 -128 127] >>] \
             /Icc [/ICCBased 12 0 R] /None [/Separation /None /DeviceGray 13 0 R] >>",
        )
        .object(
            10,
            "<< /FunctionType 2 /Domain [0 1] /C0 [1 1 1] /C1 [1 0.5 0] /N 1 >>",
        )
        .stream(
            11,
            "/FunctionType 4 /Domain [0 1 0 1] /Range [0 1 0 1 0 1]",
            "{ 0 3 1 roll }",
        )
        .stream(12, "/N 3 /Alternate /DeviceRGB", "")
        .object(
            13,
            "<< /FunctionType 2 /Domain [0 1] /C0 [1] /C1 [0] /N 1 >>",
        );
    let square = |setup: &str| doc.render(format!("{setup} 20 20 60 60 re f")).at(50, 50);
    assert_eq!(square("/Sep cs 1 scn"), [255, 128, 0]);
    assert_eq!(square("/Sep cs 0.5 scn"), [255, 191, 128]);
    // The initial tint is full (§8.6.6.4).
    assert_eq!(square("/Sep cs"), [255, 128, 0]);
    assert_eq!(square("/Two cs 0.2 0.6 scn"), [0, 51, 153]);
    assert_eq!(square("/Ind cs 1 sc"), GREEN);
    // Indices are clamped to the table.
    assert_eq!(square("/Ind cs 7 sc"), BLUE);
    assert_eq!(square("/Icc cs 0 0.6 1 scn"), [0, 153, 255]);
    assert_eq!(square("/None cs 1 scn"), WHITE);
    assert_eq!(square("0.4 g"), [102; 3]);
    assert_eq!(square("0 0 0 1 k"), square("/DeviceCMYK cs"));
    let lab = square("/Lab cs 100 0 0 scn");
    assert!(lab.iter().all(|v| *v >= 253), "{lab:?}");
    let lab = square("/Lab cs 50 0 0 scn");
    assert!(lab.iter().all(|v| v.abs_diff(119) <= 2), "{lab:?}");
    let red = square("/Lab cs 53.24 80.09 67.2 scn");
    assert!(red[0] >= 250 && red[1] <= 12 && red[2] <= 12, "{red:?}");
}

#[test]
fn cmyk_is_the_same_wherever_it_is_used() {
    // Cyan, magenta, yellow and black as bytes.
    for inks in [
        [0, 0, 0, 255],
        [0, 0, 0, 0],
        [191, 0, 255, 0],
        [128, 64, 32, 16],
        [255, 255, 0, 0],
    ] {
        let [c, m, y, k] = inks.map(|v: u8| f64::from(v) / 255.0);
        let doc = Doc::new()
            .resources("/XObject << /I 10 0 R >> /Shading << /S 11 0 R >>")
            .stream(
                10,
                "/Subtype /Image /Width 2 /Height 1 /BitsPerComponent 8 /ColorSpace /DeviceCMYK",
                [inks, inks].concat(),
            )
            .object(
                11,
                &format!(
                    "<< /ShadingType 2 /ColorSpace /DeviceCMYK /Coords [0 0 100 0] /Function \
                     << /FunctionType 2 /Domain [0 1] /C0 [{c} {m} {y} {k}] \
                     /C1 [{c} {m} {y} {k}] /N 1 >> >>"
                ),
            );
        let fill = doc.render(format!("{c} {m} {y} {k} k 0 0 100 100 re f"));
        let fill = fill.at(50, 50);
        doc.render("100 0 0 100 0 0 cm /I Do")
            .check((50, 50), fill, 1);
        doc.render("/S sh").check((50, 50), fill, 1);
    }
    // Black ink on paper is lighter than the black of the screen.
    let black = Doc::new().render("0 0 0 1 k 0 0 100 100 re f");
    black.check((50, 50), [30, 30, 32], 2);
    // Solid magenta and yellow, L*a*b* 47, 68, 48 on a paper of 95, 0, -2 (ISO 12647-2).
    let red = Doc::new().render("0 1 1 0 k 0 0 100 100 re f");
    red.check((50, 50), [227, 9, 21], 6);
}

#[test]
fn cmyk_meshes_are_not_interpolated_in_rgb() {
    // From paper to solid black: half of the ink is much darker than the mean of both colours.
    let mut data = Vec::new();
    for (x, y, k) in [(0, 0, 0), (255, 0, 255), (0, 255, 0), (255, 255, 255)] {
        data.extend([0, x, y, 0, 0, 0, k]);
    }
    // The flags of a strip: a new triangle and one more that shares its last side.
    data[21] = 1;
    let doc = Doc::new().resources("/Shading << /S 10 0 R >>").stream(
        10,
        "/ShadingType 4 /ColorSpace /DeviceCMYK /BitsPerCoordinate 8 /BitsPerComponent 8 \
         /BitsPerFlag 8 /Decode [0 100 0 100 0 1 0 1 0 1 0 1]",
        data,
    );
    let mesh = doc.render("/S sh");
    for x in [25, 50, 75] {
        let k = (f64::from(x) + 0.5) / 100.0;
        let fill = Doc::new().render(format!("0 0 0 {k} k 0 0 100 100 re f"));
        mesh.check((x, 50), fill.at(50, 50), 3);
    }
}

// ---- Shadings ---------------------------------------------------------------------------------

const RED_TO_BLUE: &str = "<< /FunctionType 2 /Domain [0 1] /C0 [1 0 0] /C1 [0 0 1] /N 1 >>";

fn shading(dict: &str) -> Doc {
    Doc::new().resources(&format!(
        "/Shading << /S << /ColorSpace /DeviceRGB {dict} >> >>"
    ))
}

#[test]
fn axial_shading() {
    let coords = "/ShadingType 2 /Coords [20 0 80 0]";
    let bare = shading(&format!("{coords} /Function {RED_TO_BLUE}")).render("/S sh");
    bare.check((10, 50), WHITE, 0);
    bare.check((90, 50), WHITE, 0);
    bare.check((20, 50), [253, 0, 2], 1);
    bare.check((50, 10), [125, 0, 130], 3);
    let extended = format!("{coords} /Extend [true false] /Function {RED_TO_BLUE}");
    let extended = shading(&extended).render("/S sh");
    extended.check((10, 50), RED, 0);
    extended.check((90, 50), WHITE, 0);
}

#[test]
fn radial_shading() {
    let dict = format!("/ShadingType 3 /Coords [50 50 0 50 50 40] /Function {RED_TO_BLUE}");
    let picture = shading(&dict).render("/S sh");
    picture.check((50, 50), [251, 0, 4], 2);
    picture.check((70, 50), [125, 0, 130], 4);
    picture.check((95, 50), WHITE, 0);
}

#[test]
fn function_shading() {
    let doc =
        shading("/ShadingType 1 /Domain [0 1 0 1] /Matrix [100 0 0 100 0 0] /Function 10 0 R")
            .stream(
                10,
                "/FunctionType 4 /Domain [0 1 0 1] /Range [0 1 0 1 0 1]",
                "{ 0 }",
            );
    let picture = doc.render("/S sh");
    picture.check((20, 70), [52, 180, 0], 1);
    picture.check((99, 0), [254, 1, 0], 1);
}

/// Bytes of mesh vertices with 8 bits per value, on a page of 255 units.
fn mesh(kind: &str, data: &[u8]) -> Doc {
    Doc::new()
        .media_box("[0 0 255 255]")
        .resources("/Shading << /S 10 0 R >>")
        .stream(
            10,
            &format!(
                "{kind} /ColorSpace /DeviceRGB /BitsPerCoordinate 8 /BitsPerComponent 8 \
                 /Decode [0 255 0 255 0 1 0 1 0 1]"
            ),
            data,
        )
}

#[test]
fn triangle_meshes() {
    #[rustfmt::skip]
    let free = [
        0, 0, 0, 255, 0, 0,
        0, 255, 0, 0, 255, 0,
        0, 0, 255, 0, 0, 255,
    ];
    let picture = mesh("/ShadingType 4 /BitsPerFlag 8", &free).render("/S sh");
    picture.check((99, 99), WHITE, 0);
    picture.check((1, 1), [250, 4, 4], 3);
    // The colour is the average of the vertices at the centroid.
    picture.check((33, 33), [84, 85, 85], 3);

    #[rustfmt::skip]
    let lattice = [
        0, 0, 255, 0, 0,
        255, 0, 255, 0, 0,
        0, 255, 0, 0, 255,
        255, 255, 0, 0, 255,
    ];
    let picture = mesh("/ShadingType 5 /VerticesPerRow 2", &lattice).render("/S sh");
    picture.check((50, 1), [251, 0, 4], 2);
    picture.check((20, 50), [126, 0, 129], 2);
    picture.check((80, 50), [126, 0, 129], 2);
}

#[test]
fn patch_meshes() {
    // Boundary of the square, counterclockwise in `u` and `v` from the lower-left corner.
    #[rustfmt::skip]
    let boundary = [
        0, 0, 0, 85, 0, 170, 0, 255,
        85, 255, 170, 255, 255, 255,
        255, 170, 255, 85, 255, 0,
        170, 0, 85, 0,
    ];
    #[rustfmt::skip]
    let colors = [
        255, 0, 0,
        255, 0, 0,
        0, 0, 255,
        0, 0, 255,
    ];
    let interior = [85, 85, 85, 170, 170, 170, 170, 85];
    let coons = [&[0][..], &boundary, &colors].concat();
    let tensor = [&[0][..], &boundary, &interior, &colors].concat();
    for (kind, data) in [("/ShadingType 6", coons), ("/ShadingType 7", tensor)] {
        let picture = mesh(&format!("{kind} /BitsPerFlag 8"), &data).render("/S sh");
        picture.check((2, 50), [249, 0, 6], 3);
        picture.check((50, 50), [126, 0, 129], 3);
        picture.check((97, 20), [6, 0, 249], 3);
    }
}

// ---- Transparency -----------------------------------------------------------------------------

#[test]
fn alpha_and_blend_modes() {
    let doc = Doc::new().resources(
        "/ExtGState << /Half << /ca 0.5 /CA 0.25 >> /Mul << /BM /Multiply >> \
         /List << /BM [/Unknown /Screen] >> /Lum << /BM /Luminosity >> >>",
    );
    let half = doc.render("/Half gs 1 0 0 rg 10 10 40 80 re f 20 w 0 G 80 0 m 80 100 l S");
    half.check((30, 50), [255, 128, 128], 1);
    half.check((80, 50), [191; 3], 1);

    let over = |state: &str| {
        let content =
            format!("0.8 0.6 0.4 rg 0 0 100 100 re f {state} 0.5 0.5 1 rg 20 20 60 60 re f");
        doc.render(content)
    };
    over("/Mul gs").check((50, 50), [102, 77, 102], 1);
    over("/List gs").check((50, 50), [230, 204, 255], 1);
    // Luminosity: SetLum(backdrop, Lum(source)), where Lum = 0.3 R + 0.59 G + 0.11 B.
    let shift = (0.3 * 0.5 + 0.59 * 0.5 + 0.11) - (0.3 * 0.8 + 0.59 * 0.6 + 0.11 * 0.4);
    let expected = [0.8, 0.6, 0.4].map(|c: f64| ((c + shift) * 255.0).round() as u8);
    over("/Lum gs").check((50, 50), expected, 1);
}

#[test]
fn fill_and_stroke_do_not_show_through_each_other() {
    let doc = Doc::new().resources("/ExtGState << /Half << /ca 0.5 /CA 0.5 >> >>");
    let picture = doc.render("/Half gs 1 0 0 rg 0 0 1 RG 20 w 30 30 40 40 re B");
    picture.check((50, 50), [255, 128, 128], 1);
    // Over both the interior and the exterior of the path.
    picture.check((35, 50), [128, 128, 255], 1);
    picture.check((25, 50), [128, 128, 255], 1);
}

fn group(flags: &str, content: &str) -> Doc {
    Doc::new()
        .resources(
            "/XObject << /G 10 0 R >> /ExtGState << /Mul << /BM /Multiply >> /Half << /ca 0.5 >> \
             /Thin << /CA 0.1 >> >>",
        )
        .stream(
            10,
            &format!(
                "/Type /XObject /Subtype /Form /BBox [0 0 100 100] \
                 /Group << /S /Transparency {flags} >> \
                 /Resources << /ExtGState << /Mul << /BM /Multiply >> /Half << /ca 0.5 >> >> >>"
            ),
            content,
        )
}

#[test]
fn isolated_groups_ignore_the_backdrop() {
    let content = "/Mul gs 0 1 1 rg 20 20 60 60 re f";
    let page = "1 1 0 rg 0 0 100 100 re f /G Do";
    group("/I false", content)
        .render(page)
        .check((50, 50), GREEN, 0);
    group("/I true", content)
        .render(page)
        .check((50, 50), [0, 255, 255], 0);
}

#[test]
fn knockout_groups_keep_the_last_element() {
    let content = "/Half gs 1 0 0 rg 0 0 60 100 re f 0 0 1 rg 40 0 60 100 re f";
    let page = "/G Do";
    let knockout = group("/I true /K true", content).render(page);
    knockout.check((20, 50), [255, 128, 128], 1);
    knockout.check((50, 50), [128, 128, 255], 1);
    let plain = group("/I true /K false", content).render(page);
    plain.check((50, 50), [128, 64, 191], 1);
    // Without isolation each element is composited with the initial backdrop.
    let over = group("/K true", content).render("0 1 0 rg 0 0 100 100 re f /G Do");
    over.check((50, 50), [0, 128, 128], 1);
}

#[test]
fn group_opacity_applies_to_the_result() {
    let content = "1 0 0 rg 0 0 60 100 re f 0 0 1 rg 40 0 60 100 re f";
    let picture = group("", content).render("/Half gs /G Do");
    picture.check((20, 50), [255, 128, 128], 1);
    picture.check((50, 50), [128, 128, 255], 1);
}

#[test]
fn group_parameters_start_from_their_initial_values() {
    // The group is opaque inside whatever the parameters outside are (§11.6.6).
    let doc = group("", "0 G 20 w 0 50 m 100 50 l S");
    doc.render("/Thin gs /G Do").check((50, 50), BLACK, 0);
}

fn soft_mask(mask: &str, content: &str) -> Doc {
    Doc::new()
        .resources(&format!(
            "/ExtGState << /M << /SMask << /Type /Mask /G 10 0 R {mask} >> >> \
             /Off << /SMask /None >> >>"
        ))
        .stream(
            10,
            "/Type /XObject /Subtype /Form /BBox [0 0 50 100] /Resources << >> \
             /Group << /S /Transparency /I true /CS /DeviceGray >>",
            content,
        )
        .object(
            11,
            "<< /FunctionType 2 /Domain [0 1] /C0 [1] /C1 [0] /N 1 >>",
        )
}

#[test]
fn soft_masks() {
    let page = "/M gs 0 g 0 0 100 50 re f /Off gs 0 50 100 50 re f";
    let content = "0.4 g 0 0 25 100 re f";
    let luminosity = soft_mask("/S /Luminosity", content).render(page);
    luminosity.check((10, 20), [153; 3], 1);
    // Without `/BC` the backdrop is black, inside the group and outside its box.
    luminosity.check((40, 20), WHITE, 0);
    luminosity.check((80, 20), WHITE, 0);
    luminosity.check((80, 70), BLACK, 0);

    let backdrop = soft_mask("/S /Luminosity /BC [0.8]", content).render(page);
    backdrop.check((10, 20), [153; 3], 1);
    backdrop.check((40, 20), [51; 3], 1);
    backdrop.check((80, 20), [51; 3], 1);

    let inverted = soft_mask("/S /Luminosity /TR 11 0 R", content).render(page);
    inverted.check((10, 20), [102; 3], 1);
    inverted.check((80, 20), BLACK, 0);

    let alpha = soft_mask("/S /Alpha", content).render(page);
    alpha.check((10, 20), BLACK, 0);
    alpha.check((40, 20), WHITE, 0);
}

// ---- Patterns, forms and fonts ----------------------------------------------------------------

#[test]
fn tiling_patterns() {
    let dict = |paint: u8| {
        format!(
            "/Type /Pattern /PatternType 1 /PaintType {paint} /TilingType 1 /BBox [0 0 10 10] \
             /XStep 20 /YStep 20 /Resources << >>"
        )
    };
    let doc = Doc::new()
        .resources(
            "/Pattern << /Colored 10 0 R /Stencil 11 0 R /Axial 12 0 R >> \
             /ColorSpace << /P [/Pattern /DeviceRGB] >>",
        )
        .stream(10, &dict(1), "0 1 0 rg 0 0 5 10 re f")
        .stream(11, &dict(2), "0 0 10 10 re f")
        .object(
            12,
            &format!(
                "<< /PatternType 2 /Matrix [0.5 0 0 1 0 0] /Shading << /ShadingType 2 \
                 /ColorSpace /DeviceRGB /Coords [0 0 200 0] /Function {RED_TO_BLUE} >> >>"
            ),
        );
    let colored = doc.render("/Pattern cs /Colored scn 20 20 70 70 re f");
    colored.check((22, 22), GREEN, 0);
    colored.check((27, 22), WHITE, 0);
    colored.check((62, 42), GREEN, 0);
    colored.check((2, 2), WHITE, 0);
    let stencil = doc.render("/P cs 0 0 1 /Stencil scn 0 0 100 100 re f");
    stencil.check((27, 22), BLUE, 0);
    stencil.check((32, 22), WHITE, 0);
    // The pattern matrix maps to the default space of the page, not to the current one.
    let axial = doc.render("/Pattern cs /Axial scn 1 0 0 1 50 0 cm 0 0 50 100 re f");
    axial.check((75, 50), [62, 0, 193], 3);
    axial.check((25, 50), WHITE, 0);
}

#[test]
fn tiles_that_overlap_are_painted_by_rows() {
    // Cells of 16 every 10, each with a red square and a green one over the next cells.
    let doc = |bbox: u32, step: u32, content: &str| {
        Doc::new()
            .resources("/Pattern << /T 10 0 R >>")
            .stream(
                10,
                &format!(
                    "/PatternType 1 /PaintType 1 /TilingType 1 /BBox [0 0 {bbox} {bbox}] \
                     /XStep {step} /YStep {step} /Resources << >>"
                ),
                content,
            )
            .render("/Pattern cs /T scn 0 0 100 100 re f")
    };
    let picture = doc(
        16,
        10,
        "1 0 0 rg 0 0 6 6 re f 0 0 1 rg 10 0 6 6 re f 0 1 0 rg 0 10 6 6 re f",
    );
    // The next cell of the row covers the blue square, and so does the next row with the green one.
    for (x, y) in [(23, 23), (43, 73), (93, 93)] {
        picture.check((x, y), RED, 0);
    }
    picture.check((28, 23), WHITE, 0);
    // The other way round, what a cell paints over the ones before stays.
    let picture = doc(16, 10, "1 0 0 rg 0 0 10 16 re f 0 0 1 rg 0 0 5 16 re f");
    picture.check((22, 23), BLUE, 0);
    picture.check((27, 23), RED, 0);
}

#[test]
fn many_tiles_that_overlap_keep_their_order() {
    // Cells of 15 every 10. What they paint outside the first 10 is covered by the next ones.
    let show = |scale: f64| {
        Doc::new()
            .resources("/Pattern << /T 10 0 R >>")
            .stream(
                10,
                &format!(
                    "/PatternType 1 /PaintType 1 /TilingType 1 /BBox [0 0 15 15] /XStep 10 \
                     /YStep 10 /Matrix [{scale} 0 0 {scale} 0 0] /Resources << >>"
                ),
                "1 0 0 rg 0 0 10 10 re f 0 0 1 rg 10 0 5 15 re f 0 1 0 rg 0 10 10 5 re f",
            )
            .render("/Pattern cs /T scn 0 0 100 100 re f")
    };
    // With 100 rows and columns, tiles are cut in pieces. With 10, they are painted whole.
    for picture in [show(0.1), show(1.0)] {
        for at in [(15, 15), (55, 25), (82, 91), (33, 48)] {
            picture.check(at, RED, 0);
        }
    }
}

#[test]
fn form_xobjects() {
    let doc = Doc::new().resources("/XObject << /F 10 0 R >>").stream(
        10,
        "/Type /XObject /Subtype /Form /BBox [0 0 10 10] /Matrix [2 0 0 2 10 10] \
             /Resources << >>",
        "1 0 0 rg 0 0 100 100 re f",
    );
    let picture = doc.render("0 0 1 rg q /F Do Q 50 50 10 10 re f");
    picture.check((12, 12), RED, 0);
    picture.check((28, 28), RED, 0);
    picture.check((31, 31), WHITE, 0);
    // The form does not change the state of the page.
    picture.check((55, 55), BLUE, 0);
}

#[test]
fn type_3_fonts() {
    let doc = Doc::new()
        .resources("/Font << /F 10 0 R >>")
        .object(
            10,
            "<< /Type /Font /Subtype /Type3 /FontBBox [0 0 1000 1000] \
             /FontMatrix [0.001 0 0 0.001 0 0] /FirstChar 97 /LastChar 98 /Widths [1000 500] \
             /Encoding << /Type /Encoding /Differences [97 /square /own] >> \
             /CharProcs << /square 11 0 R /own 12 0 R >> /Resources << >> >>",
        )
        .stream(11, "", "1000 0 0 0 1000 1000 d1 1 0 0 rg 0 0 800 800 re f")
        .stream(12, "", "500 0 d0 1 0 0 rg 0 0 400 800 re f");
    let picture = doc.render("0 0 1 rg BT /F 20 Tf 10 10 Td (aba) Tj ET");
    // `d1` glyphs take the colour of the text and `d0` glyphs bring their own.
    picture.check((12, 12), BLUE, 0);
    picture.check((27, 12), WHITE, 0);
    picture.check((32, 12), RED, 0);
    picture.check((42, 12), BLUE, 0);
    picture.check((60, 12), WHITE, 0);

    // Only invisible mode affects Type 3 glyphs (§9.3.6), including those with their own colour.
    let invisible = doc.render("BT /F 20 Tf 10 10 Td 3 Tr (ab) Tj ET");
    assert_eq!(invisible.ink(), 0.0);
    for mode in [0, 1, 2, 4, 5, 6, 7] {
        let content = format!("0 0 1 rg BT /F 20 Tf 10 10 Td {mode} Tr (ab) Tj ET");
        let picture = doc.render(content);
        picture.check((12, 12), BLUE, 0);
        picture.check((27, 12), WHITE, 0);
        picture.check((32, 12), RED, 0);
    }
    // Both invisible glyphs advance by their widths and character spacing (20 + 2 + 10 + 2).
    let picture = doc.render("0 0 1 rg BT /F 20 Tf 10 10 Td 2 Tc 3 Tr (ab) Tj 0 Tr (a) Tj ET");
    picture.check((43, 12), WHITE, 0);
    picture.check((44, 12), BLUE, 0);
    picture.check((59, 12), BLUE, 0);
    picture.check((60, 12), WHITE, 0);

    // They add nothing to the clip, and an empty text clip does not clip (§9.3.6).
    let picture = doc.render("BT /F 20 Tf 10 10 Td 7 Tr (a) Tj ET 0 0 1 rg 0 0 100 100 re f");
    picture.check((12, 12), BLUE, 0);
    picture.check((60, 60), BLUE, 0);
}

#[test]
fn text_without_an_embedded_font() {
    let doc = Doc::new()
        .resources("/Font << /F << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >>");
    let ink = |content: &str| doc.render(content).ink();
    let filled = ink("BT /F 40 Tf 10 30 Td (HI) Tj ET");
    assert!((100.0..1200.0).contains(&filled), "{filled}");
    assert_eq!(ink("BT /F 40 Tf 10 30 Td 3 Tr (HI) Tj ET"), 0.0);
    assert_eq!(ink("BT /F 40 Tf 10 30 Td (  ) Tj ET"), 0.0);
    // Half of the size is a quarter of the area.
    let small = ink("BT /F 20 Tf 10 30 Td (HI) Tj ET");
    assert!((filled / small - 4.0).abs() < 0.1, "{filled} {small}");
    // As a clip, the text lets through the same area.
    let clip = ink("BT /F 40 Tf 10 30 Td 7 Tr (HI) Tj ET 0 0 100 100 re f");
    assert!((clip - filled).abs() < 1.0, "{clip} {filled}");
}

#[test]
fn missing_width_does_not_stretch_glyphs() {
    let show = |entries: &str| {
        Doc::new()
            .resources("/Font << /F 10 0 R >>")
            .object(
                10,
                &format!(
                    "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica {entries} \
                     /FontDescriptor << /Type /FontDescriptor /FontName /Helvetica /Flags 32 \
                     /MissingWidth 1444 >> >>"
                ),
            )
            .render("BT /F 40 Tf 10 30 Td (HI) Tj ET")
    };
    let natural = show("/FirstChar 72 /LastChar 73 /Widths [722 278]");
    // Without the width of `H`, it keeps its shape and only what follows it moves.
    let missing = show("/FirstChar 73 /LastChar 73 /Widths [278]");
    assert!((natural.ink() - missing.ink()).abs() < 2.0);
    for x in 10..38 {
        // The font of the system may be some thousandths wider or narrower than Helvetica.
        missing.check((x, 40), natural.at(x, 40), 4);
    }
    // A width that is given does change it.
    let wide = show("/FirstChar 72 /LastChar 73 /Widths [1444 278]");
    assert!(wide.ink() > natural.ink() * 1.2);
}

#[test]
fn embedded_fonts_without_the_glyphs_are_replaced() {
    let doc = |program: Option<Vec<u8>>| {
        let file = program.as_ref().map_or("", |_| "/FontFile3 11 0 R");
        Doc::new()
            .resources("/Font << /F 10 0 R >>")
            .object(
                10,
                &format!(
                    "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding \
                     /WinAnsiEncoding /FirstChar 72 /LastChar 72 /Widths [722] /FontDescriptor \
                     << /Type /FontDescriptor /FontName /Helvetica /Flags 32 {file} >> >>"
                ),
            )
            .stream(11, "/Subtype /Type1C", program.unwrap_or_default())
    };
    let content = "BT /F 50 Tf 10 30 Td (H) Tj ET";
    let replaced = doc(None).render(content);
    let own = doc(Some(compact_font(true))).render(content);
    assert!((own.ink() - 900.0).abs() < 1.0, "{}", own.ink());
    // None of the codes has a glyph in this one.
    let (picture, warnings) = doc(Some(compact_font(false))).render_damaged(content);
    assert!(
        warnings[0].contains("no character has a glyph"),
        "{warnings:?}"
    );
    assert_eq!(picture.0.pixmap.rgb, replaced.0.pixmap.rgb);
    assert!(replaced.ink() > 100.0);
}

#[test]
fn composite_fonts_place_glyphs_by_their_metrics() {
    let font = |cmap: &str| {
        Doc::new()
            .resources("/Font << /F 10 0 R >>")
            .object(
                10,
                &format!(
                    "<< /Type /Font /Subtype /Type0 /BaseFont /None /Encoding /{cmap} \
                     /DescendantFonts [11 0 R] /ToUnicode 12 0 R >>"
                ),
            )
            .object(
                11,
                "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /None /DW 1000 /W [1 [3000] 2 2 500] \
                 /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> >>",
            )
            .stream(
                12,
                "",
                "begincmap 1 begincodespacerange <0000> <FFFF> endcodespacerange \
                 1 beginbfrange <0001> <0002> <0048> endbfrange endcmap",
            )
    };
    // Darkness of the area to the right of `x` and above `y`.
    let ink = |picture: &Picture, x: u32, y: u32| {
        let pixels = (x..100).flat_map(|x| (y..100).map(move |y| (x, y)));
        pixels
            .map(|(x, y)| 255 - u32::from(picture.at(x, y)[0]))
            .sum::<u32>()
    };
    let content = "BT /F 20 Tf 10 50 Td <00010002> Tj ET";
    // The first glyph takes three times the size of the font and the second one half of it.
    let horizontal = font("Identity-H").render(content);
    let (all, second) = (ink(&horizontal, 0, 0), ink(&horizontal, 70, 0));
    assert!(second > 0 && second < all);
    assert_eq!(ink(&horizontal, 80, 0), 0);
    // In vertical writing each glyph goes below the previous one (§9.7.4.3).
    let vertical = font("Identity-V").render(content);
    let (all, first) = (ink(&vertical, 0, 0), ink(&vertical, 0, 32));
    assert!(first > 0 && first < all);
    assert_eq!(ink(&vertical, 45, 0), 0);
}

#[test]
fn metrics_of_unicode_cmaps_go_by_the_cids_of_the_collection() {
    let show = |ordering: &str, cmap: &str, widths: &str, text: &str| {
        Doc::new()
            .resources("/Font << /F 10 0 R >>")
            .object(
                10,
                &format!(
                    "<< /Type /Font /Subtype /Type0 /BaseFont /None /Encoding /{cmap} \
                     /DescendantFonts [11 0 R] >>"
                ),
            )
            .object(
                11,
                &format!(
                    "<< /Type /Font /Subtype /CIDFontType0 /BaseFont /None /DW 1000 /W {widths} \
                     /CIDSystemInfo << /Registry (Adobe) /Ordering ({ordering}) /Supplement 0 >> >>"
                ),
            )
            .render(format!("BT /F 20 Tf 10 50 Td <{text}> Tj ET"))
    };
    // Right edge of what is painted.
    let end = |picture: &Picture| {
        let is_inked = |x: &u32| (0..100).any(|y| picture.at(*x, y) != WHITE);
        (0..100).rev().find(is_inked).expect("the text is visible")
    };
    // `H`, U+0048, is the CID 41 of the four collections. The widths of the CID 72 are not its own.
    let widths = "[41 [500] 72 [3000]]";
    for (ordering, cmap) in [
        ("GB1", "UniGB-UCS2-H"),
        ("CNS1", "UniCNS-UTF16-H"),
        ("Japan1", "UniJIS-UCS2-H"),
        ("Korea1", "UniKS-UCS2-H"),
    ] {
        let three = end(&show(ordering, cmap, widths, "004800480048"));
        // Third glyph origin is x = 30 (two 500-unit advances at 20 pt); its right edge sits in
        // 34..=46 depending on the substituted CJK font's `H` width (CID 72's 3000 would exceed 90).
        assert!((34..=46).contains(&three), "{cmap}: {three}");
    }
    let half = "[41 [3000] 271 [500]]";
    let three = end(&show("Japan1", "UniJIS-UCS2-HW-H", half, "004800480048"));
    assert!((34..=46).contains(&three), "{three}");
    // Other characters keep the default width, whatever the table says about their code.
    let far = "[41 [500] 233 [3000]]";
    let two = end(&show("Korea1", "UniKS-UCS2-H", far, "00E90048"));
    assert!((34..=46).contains(&two), "{two}");
}

#[test]
fn dots_edge_to_edge_fill_their_area() {
    // Squares of an eighth of a pixel, and others that are not aligned with the pixels.
    for (size, count) in [(0.125, 240u32), (0.124, 240), (0.1, 300), (0.3, 100)] {
        let places = (0..count).flat_map(|y| (0..count).map(move |x| (x, y)));
        let squares: String = places
            .map(|(x, y)| (20.0 + f64::from(x) * size, 20.0 + f64::from(y) * size))
            .map(|(x, y)| format!("{x:.3} {y:.3} {size} {size} re f\n"))
            .collect();
        let picture = Doc::new().render(format!("0 1 0 rg 0 0 100 100 re f 1 0 0 rg {squares}"));
        for x in 21..49 {
            for y in 21..49 {
                picture.check((x, y), RED, 0);
            }
        }
        picture.check((18, 30), GREEN, 0);
        picture.check((52, 30), GREEN, 0);
    }
}

#[test]
fn tiny_glyphs_add_up_to_their_area() {
    let doc = Doc::new()
        .resources("/Font << /F << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >>");
    let large = doc.render("BT /F 50 Tf 10 30 Td (o) Tj ET").ink();
    // Each glyph is 1000 times smaller; 40 000 of them fall on the edge between four pixels.
    let line = "(oooooooooooooooooooo) Tj 0 0 Td ".repeat(2000);
    let small = doc
        .render(format!("BT /F 0.05 Tf 50 50 Td {line} ET"))
        .ink();
    let covered = 40_000.0 * large / 1e6;
    assert!(small > 0.5 && small < covered, "{small} {covered}");
}

// ---- Images -----------------------------------------------------------------------------------

#[test]
fn image_xobjects_and_masks() {
    let image = "/Type /XObject /Subtype /Image /Width 2 /Height 2 /BitsPerComponent 8 \
                 /ColorSpace /DeviceRGB";
    let pixels = [RED, GREEN, BLUE, BLACK].concat();
    let mask = "/Type /XObject /Subtype /Image /ColorSpace /DeviceGray /BitsPerComponent 8";
    let doc = Doc::new()
        .resources("/XObject << /I 10 0 R /Soft 11 0 R /Key 13 0 R /Hole 14 0 R /Stencil 15 0 R >>")
        .stream(10, image, &pixels)
        .stream(11, &format!("{image} /SMask 12 0 R"), &pixels)
        .stream(
            12,
            &format!("{mask} /Width 1 /Height 4"),
            [255, 255, 128, 0],
        )
        .stream(13, &format!("{image} /Mask [0 10 250 255 0 10]"), &pixels)
        .stream(14, &format!("{image} /Mask 15 0 R"), &pixels)
        .stream(
            15,
            "/Type /XObject /Subtype /Image /ImageMask true /Width 2 /Height 1 /BitsPerComponent 1",
            [0b0100_0000],
        );
    let show = |name: &str| doc.render(format!("0 1 0 rg q 80 0 0 80 10 10 cm /{name} Do Q"));
    let plain = show("I");
    // The first row of samples is at the top.
    for (at, color) in [
        ((20, 80), RED),
        ((80, 80), GREEN),
        ((20, 20), BLUE),
        ((80, 20), BLACK),
    ] {
        plain.check(at, color, 0);
    }
    plain.check((5, 5), WHITE, 0);
    // A mask of other dimensions covers the same unit square.
    let soft = show("Soft");
    soft.check((20, 80), RED, 0);
    soft.check((20, 40), [127, 127, 255], 1);
    soft.check((20, 15), WHITE, 0);
    let key = show("Key");
    key.check((20, 80), RED, 0);
    key.check((80, 80), WHITE, 0);
    let hole = show("Hole");
    hole.check((20, 20), BLUE, 0);
    hole.check((80, 20), WHITE, 0);
    let stencil = show("Stencil");
    stencil.check((20, 20), GREEN, 0);
    stencil.check((80, 20), WHITE, 0);
}

#[test]
fn masks_that_are_not_stencils_are_opacity() {
    let show = |entries: &str, data: &[u8]| {
        Doc::new()
            .resources("/XObject << /I 10 0 R >>")
            .stream(
                10,
                "/Subtype /Image /Width 1 /Height 1 /BitsPerComponent 8 /ColorSpace /DeviceRGB \
                 /Mask 11 0 R",
                RED,
            )
            .stream(
                11,
                &format!("/Subtype /Image /Width 2 /Height 1 {entries}"),
                data,
            )
            .render("100 0 0 100 0 0 cm /I Do")
    };
    // In a stencil, 1 masks out (§8.9.6.3). Samples of gray say how much is painted.
    let stencil = show("/ImageMask true /BitsPerComponent 1", &[0b0100_0000]);
    stencil.check((20, 50), RED, 0);
    stencil.check((80, 50), WHITE, 0);
    let bits = show(
        "/ColorSpace /DeviceGray /BitsPerComponent 1",
        &[0b0100_0000],
    );
    bits.check((20, 50), WHITE, 0);
    bits.check((80, 50), RED, 0);
    let bytes = show("/ColorSpace /DeviceGray /BitsPerComponent 8", &[255, 128]);
    bytes.check((20, 50), RED, 0);
    bytes.check((80, 50), [255, 127, 127], 1);
}

#[test]
fn small_jpeg_images_average_colours_and_not_samples() {
    // Dark samples are red, light ones blue, and those in between, which it does not have, green.
    let palette: String = (0..256)
        .map(|i| match i {
            0..100 => "FF0000",
            100..157 => "00FF00",
            _ => "0000FF",
        })
        .collect();
    let tint = "/FunctionType 4 /Domain [0 1] /Range [0 1 0 1 0 1]";
    let program = "{ dup 0.39 lt { pop 1 0 0 } { 0.61 gt { 0 0 1 } { 0 1 0 } ifelse } ifelse }";
    for space in [
        &format!("[/Indexed /DeviceRGB 255 <{palette}>]"),
        "[/Separation /A /DeviceRGB 11 0 R]",
        "[/DeviceN [/A] /DeviceRGB 11 0 R]",
        "/DeviceGray",
    ] {
        let entries = format!(
            "/Subtype /Image /Width 64 /Height 64 /BitsPerComponent 8 /ColorSpace {space} \
             /Filter /DCTDecode"
        );
        let doc = Doc::new()
            .resources("/XObject << /I 10 0 R >>")
            .stream(10, &entries, striped_jpeg(8))
            .stream(11, tint, program);
        for side in [32, 16, 8, 4] {
            let picture = doc.render(format!("{side} 0 0 {side} 0 0 cm /I Do"));
            for (x, y) in [(0, 0), (side / 2, 1), (side - 1, side - 1)] {
                let [r, g, b] = picture.at(x, y);
                match space {
                    "/DeviceGray" => assert!(r == g && g == b, "{r} {g} {b}"),
                    _ => assert!(
                        g == 0 && r.saturating_add(b) >= 254,
                        "{r} {g} {b} in {space}"
                    ),
                }
            }
        }
    }
}

#[test]
fn image_decode_and_depths() {
    let show = |entries: &str, data: &[u8]| {
        Doc::new()
            .resources("/XObject << /I 10 0 R >>")
            .stream(10, &format!("/Subtype /Image /Height 1 {entries}"), data)
            .render("100 0 0 100 0 0 cm /I Do")
    };
    let gray = "/ColorSpace /DeviceGray";
    let bits = show(
        &format!("/Width 2 /BitsPerComponent 1 {gray}"),
        &[0b0100_0000],
    );
    bits.check((20, 50), BLACK, 0);
    bits.check((80, 50), WHITE, 0);
    let inverted = format!("/Width 2 /BitsPerComponent 1 {gray} /Decode [1 0]");
    show(&inverted, &[0b0100_0000]).check((20, 50), WHITE, 0);
    let deep = show(&format!("/Width 1 /BitsPerComponent 16 {gray}"), &[0x80, 0]);
    deep.check((50, 50), [128; 3], 1);
    let indexed = "/Width 4 /BitsPerComponent 2 /ColorSpace [/Indexed /DeviceRGB 3 \
                   <FF000000FF000000FF000000>]";
    let indexed = show(indexed, &[0b0001_1011]);
    for (x, color) in [(12, RED), (37, GREEN), (62, BLUE), (87, BLACK)] {
        indexed.check((x, 50), color, 0);
    }
}

#[test]
fn inline_images() {
    // The data contain `EI` surrounded by white space.
    let mut content = b"q 80 0 0 80 10 10 cm BI /W 4 /H 2 /BPC 8 /CS /G ID ".to_vec();
    content.extend(b"\0 EI \xFF\xFF\0\nEI Q 1 0 0 rg 0 0 5 5 re f");
    let picture = Doc::new().render(content);
    picture.check((15, 80), BLACK, 0);
    picture.check((40, 80), [b' '; 3], 0);
    picture.check((60, 20), WHITE, 0);
    picture.check((2, 2), RED, 0);
    // Encoded data end where the filter says.
    let content = "q 80 0 0 80 10 10 cm BI /W 1 /H 1 /BPC 8 /CS /RGB /F /AHx ID 0000FF> EI Q";
    Doc::new().render(content).check((50, 50), BLUE, 0);
}

#[test]
fn inline_images_with_the_end_glued_to_the_data() {
    let content = |data: &[u8], after: &str| {
        let mut content = b"q 80 0 0 80 10 10 cm BI /W 2 /H 2 /BPC 8 /CS /G /F /RL ID ".to_vec();
        content.extend(data);
        content.extend(after.as_bytes());
        content
    };
    const NEXT: &str = "EI Q 1 0 0 rg 0 0 5 5 re f";
    for after in [NEXT, &format!("\n{NEXT}"), "EI"] {
        let picture = Doc::new().render(content(b"\x01\0\xFF\xFF\0\x80", after));
        picture.check((30, 70), BLACK, 0);
        picture.check((70, 70), WHITE, 0);
        picture.check((30, 30), BLACK, 0);
        picture.check((2, 2), if after == "EI" { WHITE } else { RED }, 0);
    }
    // What follows the first `EI` is not content.
    let picture = Doc::new().render(content(b"\x03\0EI \x80", NEXT));
    picture.check((30, 70), BLACK, 0);
    picture.check((70, 70), [b'E'; 3], 0);
    picture.check((30, 30), [b'I'; 3], 0);
    picture.check((2, 2), RED, 0);
    // It could be, but there would be samples missing.
    let picture = Doc::new().render(content(b"\x00\x40\x12EI 1 0 0 1 0 0 cm  \x80", NEXT));
    picture.check((30, 70), [0x40; 3], 0);
    picture.check((70, 30), [b' '; 3], 0);
    picture.check((2, 2), RED, 0);
    // Without any end there is nothing to show.
    let (picture, warnings) = Doc::new().render_damaged(content(b"\x01\0", " Q 0 0 9 9 re f"));
    assert!(warnings[0].contains("without EI"), "{warnings:?}");
    assert_eq!(picture.ink(), 0.0);
}

#[test]
fn operators_inside_arrays() {
    let doc = Doc::new()
        .resources("/Font << /F << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >>");
    let text = |array: &str| format!("BT /F 40 Tf 10 10 Td {array} ET");
    let expected = doc.render(text("[(a) -500 (a)] TJ"));
    assert!(expected.ink() > 100.0);
    for array in [
        "[(a) 0 Tc -500 (a)] TJ",
        "[(a) 0.0 Tc\n-500 foo ET (a) f] TJ",
        "[Q (a) -500 null true (a)Tj]TJ",
    ] {
        let picture = doc.render(text(array));
        assert!(picture.0.pixmap.rgb == expected.0.pixmap.rgb, "{array}");
    }
    // An array without its end does not swallow what follows.
    let many = format!("[(a) {} 1 0 0 rg 0 0 5 5 re f", "n ".repeat(2000));
    for content in [
        "[(a) TJ 1 0 0 rg 0 0 5 5 re f [(a)] n",
        "[(a) q 1 0 0 rg 0 0 5 5 re f",
        &many,
    ] {
        let (picture, warnings) = doc.render_damaged(content);
        assert!(warnings[0].contains("unexpected keyword"), "{warnings:?}");
        picture.check((2, 2), RED, 0);
    }
}

/// TrueType program with two glyphs: 0 is a square that fills its em, and 1, that of the character
/// 165 in its only table of characters, its left half.
fn small_truetype() -> Vec<u8> {
    fn words(values: &[i32]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|v| (*v as u16).to_be_bytes())
            .collect()
    }
    // One contour with four points on the curve, given by words relative to the previous one.
    let glyph = |width: i32| {
        let mut out = words(&[1, 0, 0, width, 1000, 3, 0]);
        out.extend([1; 4]);
        out.extend(words(&[0, 0, width, 0, 0, 1000, 0, -1000]));
        out
    };
    let glyphs = [glyph(1000), glyph(500)];
    let length = glyphs[0].len() as i32;
    let mut head = words(&[1, 0, 1, 0, 0, 0, 0x5F0F, 0x3CF5, 0, 1000]);
    head.extend([0; 16]);
    head.extend(words(&[0, 0, 1000, 1000, 0, 8, 2, 0, 0]));
    let mut hhea = words(&[1, 0, 1000, 0, 0, 1000]);
    hhea.extend([0; 22]);
    hhea.extend(words(&[2]));
    let mut maxp = words(&[1, 0, 2, 4, 1]);
    maxp.extend([0; 22]);
    let mut cmap = words(&[0, 1, 1, 0, 0, 12]);
    cmap.extend(words(&[6, 12, 0, 165, 1, 1]));
    let tables = [
        (b"cmap", cmap),
        (b"glyf", glyphs.concat()),
        (b"head", head),
        (b"hhea", hhea),
        (b"hmtx", words(&[1000, 0, 500, 0])),
        (b"loca", words(&[0, length / 2, length])),
        (b"maxp", maxp),
    ];
    let mut out = words(&[1, 0, tables.len() as i32, 64, 2, 48]);
    let mut at = out.len() + 16 * tables.len();
    let mut data = Vec::new();
    for (name, table) in tables {
        out.extend(name);
        out.extend([0; 4]);
        out.extend((at as u32).to_be_bytes());
        out.extend((table.len() as u32).to_be_bytes());
        at += table.len().next_multiple_of(4);
        data.extend_from_slice(&table);
        data.resize(data.len().next_multiple_of(4), 0);
    }
    out.extend(data);
    out
}

/// CIDs 7 and 8 both select the half-em rectangle (GID 1). CID 0 is a full square.
/// The parent supplies the codespace and a constant substitute for a whole range.
fn notdef_font(mode: u8) -> Doc {
    Doc::new()
        .resources("/Font << /F 10 0 R >>")
        .object(
            10,
            "<< /Type /Font /Subtype /Type0 /BaseFont /Small /Encoding 11 0 R
                       /DescendantFonts [13 0 R] >>",
        )
        .stream(
            11,
            &format!("/UseCMap 12 0 R /WMode {mode}"),
            "begincmap /Parent usecmap
             2 beginnotdefchar <9000> 8 <9001> 10 endnotdefchar
             3 begincidchar <8100> 0 <8101> 9 <8102> 6 endcidchar endcmap",
        )
        .stream(
            12,
            "/CMapName /Parent",
            "begincmap /CMapName /Parent def
             1 begincodespacerange <0000> <FFFF> endcodespacerange
             1 beginnotdefrange <8000> <8FFF> 7 endnotdefrange endcmap",
        )
        .object(
            13,
            "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /Small
                       /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >>
                       /DW 2000 /W [0 [1100] 7 [1500]] /DW2 [600 -2000] /W2 [7 [-1500 200 800]]
                       /FontDescriptor << /Type /FontDescriptor /Flags 4 /FontFile2 14 0 R >>
                       /CIDToGIDMap 15 0 R >>",
        )
        .stream(14, "", small_truetype())
        .stream(15, "", [vec![0; 14], vec![0, 1, 0, 1]].concat())
}

#[test]
fn notdef_range_selects_embedded_glyph_and_horizontal_width() {
    // Both endpoints and an interior code use /W[7]. CID 8 takes /DW.
    // The explicit CID 0 inside the range still selects its own glyph and width.
    let actual = notdef_font(0).render("BT /F 10 Tf 5 30 Td <800080AB8FFF900081008001> Tj ET");
    let expected = Doc::new().render(
        "5 30 5 10 re 20 30 5 10 re 35 30 5 10 re 50 30 5 10 re
         70 30 10 10 re 81 30 5 10 re f",
    );
    assert_same(&actual, &expected, 0);
}

#[test]
fn notdef_replaces_missing_embedded_glyphs_before_measuring() {
    // CID 9 lies outside the map and CID 6 has GID 0. Both use CID 7.
    // The substitute for <9001> is itself absent, so use CID 0.
    let actual = notdef_font(0).render("BT /F 10 Tf 5 30 Td <8101810290018000> Tj ET");
    let expected = Doc::new().render("5 30 5 10 re 20 30 5 10 re 35 30 10 10 re 46 30 5 10 re f");
    assert_same(&actual, &expected, 0);
}

#[test]
fn notdef_range_uses_vertical_origins_and_advances() {
    // CID 7 uses /W2. CID 8 takes its origin from /DW and /DW2, and advance from /DW2.
    let actual = notdef_font(1).render("BT /F 10 Tf 40 90 Td <80008FFF900080AB> Tj ET");
    let expected = Doc::new().render("38 82 5 10 re 38 67 5 10 re 30 54 5 10 re 38 32 5 10 re f");
    assert_same(&actual, &expected, 0);
}

#[test]
fn characters_without_a_glyph_in_a_truetype_font() {
    let widths = |from: u8, given: &str| {
        let font = format!(
            "<< /Type /Font /Subtype /TrueType /BaseFont /Small /Encoding /MacRomanEncoding \
             /FirstChar {from} /LastChar 165 /FontDescriptor 11 0 R /Widths [{given}] >>"
        );
        Doc::new()
            .resources("/Font << /F 10 0 R >>")
            .object(10, &font)
            .object(
                11,
                "<< /Type /FontDescriptor /Flags 32 /FontFile2 12 0 R >>",
            )
            .stream(12, "", small_truetype())
    };
    let given = format!("600 {} 500", "600 ".repeat(164));
    let doc = widths(0, &given);
    let ink = |doc: &Doc, text: &str| {
        doc.render(format!("BT /F 10 Tf 10 10 Td ({text}) Tj ET"))
            .ink()
    };
    // The one that it has, and one that it does not have, in and out of a text object.
    assert!((ink(&doc, "\\245") - 50.0).abs() < 1.0);
    assert!((ink(&doc, "\\000") - 100.0).abs() < 1.0);
    let picture = doc.render("1 0 0 1 50 50 Tm /F 20 Tf (\\000) Tj");
    picture.check((60, 60), BLACK, 0);
    // Spaces and the ends of lines are never seen.
    for text in [" ", "\\t", "\\n", "\\r", "\\312"] {
        assert_eq!(ink(&doc, text), 0.0, "{text:?}");
    }
    // Neither is what the font does not know about.
    assert_eq!(ink(&widths(165, "500"), "\\000A"), 0.0);
}

/// Codes of one, two and four bytes of predefined CMaps, whose CIDs are those of the collection and
/// not the code points, reach the glyphs of an embedded font through `/CIDToGIDMap`.
#[test]
fn predefined_cmaps_with_an_embedded_font() {
    for (cmap, ordering, code, cid) in [
        ("UniJIS-UTF16-H", "Japan1", "D842DFB7", 13706),
        ("UniCNS-UTF16-H", "CNS1", "D85FDFF9", 16061),
        ("UniGB-UTF16-H", "GB1", "4E2D", 4559),
        ("UniKS-UTF16-H", "Korea1", "AC00", 1086),
        ("UniKS-UCS2-H", "Korea1", "AC00", 1086),
        ("UniJIS-UCS2-HW-H", "Japan1", "0041", 264),
        ("90ms-RKSJ-H", "Japan1", "41", 264),
        ("H", "Japan1", "2422", 843),
        ("GBK2K-H", "GB1", "8139EE39", 22529),
        ("CNS-EUC-H", "CNS1", "8EA2A1A1", 5996),
    ] {
        // The glyph 1, half as wide as the 0, only for that CID.
        let mut map = vec![0; cid * 2];
        map.extend([0, 1]);
        let picture = Doc::new()
            .resources("/Font << /F 10 0 R >>")
            .object(
                10,
                &format!(
                    "<< /Type /Font /Subtype /Type0 /BaseFont /Small /Encoding /{cmap} \
                     /DescendantFonts [11 0 R] >>"
                ),
            )
            .object(
                11,
                &format!(
                    "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /Small /DW 1000 \
                     /W [{cid} [2000]] /CIDToGIDMap 13 0 R /FontDescriptor 12 0 R \
                     /CIDSystemInfo << /Registry (Adobe) /Ordering ({ordering}) /Supplement 0 >> >>"
                ),
            )
            .object(12, "<< /Type /FontDescriptor /Flags 4 /FontFile2 14 0 R >>")
            .stream(13, "", map)
            .stream(14, "", small_truetype())
            .render(format!("BT /F 10 Tf 10 10 Td <{code}{code}> Tj ET"));
        // Two glyphs, the second one at twice the size of the font.
        assert!((picture.ink() - 100.0).abs() < 1.0, "{cmap}");
        for (x, color) in [(12, BLACK), (17, WHITE), (27, WHITE), (32, BLACK)] {
            assert_eq!(picture.at(x, 15), color, "{cmap} {x}");
        }
    }
}

// ---- Document ---------------------------------------------------------------------------------

#[test]
fn optional_content() {
    let doc = Doc::new()
        .catalog("/OCProperties << /OCGs [10 0 R 11 0 R] /D << /BaseState /ON /OFF [11 0 R] >> >>")
        .resources(
            "/Properties << /On 10 0 R /Off 11 0 R /Any 12 0 R /All 13 0 R /Not 14 0 R \
             /Both 15 0 R >> /XObject << /F 16 0 R >>",
        )
        .object(10, "<< /Type /OCG /Name (on) >>")
        .object(11, "<< /Type /OCG /Name (off) >>")
        .object(12, "<< /Type /OCMD /OCGs [10 0 R 11 0 R] >>")
        .object(13, "<< /Type /OCMD /OCGs [10 0 R 11 0 R] /P /AllOn >>")
        .object(
            14,
            "<< /Type /OCMD /OCGs 10 0 R /P /AllOff /VE [/Not 11 0 R] >>",
        )
        .object(
            15,
            "<< /Type /OCMD /VE [/And 10 0 R [/Or 11 0 R [/Not 10 0 R]]] >>",
        )
        .stream(
            16,
            "/Subtype /Form /BBox [0 0 100 100] /OC 11 0 R",
            "0 0 100 100 re f",
        );
    let shown = |name: &str| {
        let content =
            format!("/OC /{name} BDC /Span BMC 0 0 50 50 re f EMC EMC 1 0 0 rg 50 50 9 9 re f");
        let picture = doc.render(content);
        picture.check((55, 55), RED, 0);
        picture.at(20, 20) == BLACK
    };
    assert!(shown("On") && shown("Any") && shown("Not"));
    assert!(!shown("Off") && !shown("All") && !shown("Both"));
    assert_eq!(doc.render("/F Do").ink(), 0.0);
    // Hidden content still changes the graphics state.
    let moved = doc.render("/OC /Off BDC 1 0 0 1 50 0 cm EMC 0 0 10 10 re f");
    moved.check((55, 5), BLACK, 0);
}

#[test]
fn appearances_may_be_hidden() {
    let catalog = "/OCProperties << /OCGs [10 0 R 11 0 R] /D << /OFF [11 0 R] >> >>";
    let form = |group: u32| format!("/Subtype /Form /BBox [0 0 10 10] /OC {group} 0 R");
    let doc = Doc::new()
        .catalog(catalog)
        .page(
            "/Annots [<< /Subtype /Stamp /Rect [20 20 40 40] /AP << /N 12 0 R >> >> \
             << /Subtype /Stamp /Rect [60 60 80 80] /AP << /N 13 0 R >> >> \
             << /Subtype /Stamp /Rect [60 20 80 40] /OC 11 0 R /AP << /N 12 0 R >> >>]",
        )
        .object(10, "<< /Type /OCG /Name (on) >>")
        .object(11, "<< /Type /OCG /Name (off) >>")
        .stream(12, &form(10), "1 0 0 rg 0 0 10 10 re f")
        // Its content cannot be decoded, but there is no need to.
        .stream(
            13,
            &(form(11) + " /Filter /None"),
            "0 0 1 rg 0 0 10 10 re f",
        );
    let picture = doc.render("");
    picture.check((30, 30), RED, 0);
    picture.check((70, 70), WHITE, 0);
    picture.check((70, 30), WHITE, 0);
}

/// Forms from object 10 on, each of which draws the next one, except for the last one.
fn nested_forms(count: u32, entries: &str, last: &str) -> Doc {
    let mut doc = Doc::new().resources("/XObject << /F 10 0 R >> /ExtGState << /G 9 0 R >>");
    doc = doc.object(9, "<< /ca 0.999 >>");
    for i in 0..count {
        let next = 11 + i;
        let entries = format!(
            "/Subtype /Form /BBox [0 0 100 100] {entries} \
             /Resources << /XObject << /F {next} 0 R /Again 10 0 R >> /ExtGState << /G 9 0 R >> >>"
        );
        let content = if i + 1 < count { "/G gs /F Do" } else { last };
        doc = doc.stream(10 + i, &entries, content);
    }
    doc
}

#[test]
fn forms_nested_very_deep() {
    let last = "1 0 0 rg 0 0 50 50 re f";
    let picture = nested_forms(600, "", last).render("/F Do");
    // The alpha does not add up without groups.
    picture.check((20, 20), RED, 1);
    picture.check((70, 70), WHITE, 0);
    // With them, 0.999^500 is what is left of it.
    let groups = nested_forms(500, "/Group << /S /Transparency /I true >>", last);
    let picture = groups.render("/G gs /F Do");
    picture.check((20, 20), [255, 100, 100], 3);
    picture.check((70, 70), WHITE, 0);
}

#[test]
fn deep_forms_that_contain_the_first_one() {
    let doc = nested_forms(400, "", "/Again Do 1 0 0 rg 0 0 50 50 re f");
    let (picture, warnings) = doc.render_damaged("/F Do");
    picture.check((20, 20), RED, 0);
    assert!(
        warnings.iter().any(|w| w.contains("contains itself")),
        "{warnings:?}"
    );
}

#[test]
fn annotations_show_their_appearance() {
    let form = "/Type /XObject /Subtype /Form /BBox [0 0 10 10] /Resources << >>";
    let doc = Doc::new()
        .page(
            "/Annots [<< /Subtype /Stamp /Rect [20 20 60 40] /F 4 /AP << /N 10 0 R >> >> \
             << /Subtype /Stamp /Rect [70 70 90 90] /F 2 /AP << /N 10 0 R >> >> \
             << /Subtype /Widget /Rect [70 10 80 20] /AS /Yes /AP << /N << /Yes 11 0 R /No 10 0 R \
             >> >> >>]",
        )
        .stream(10, form, "1 0 0 rg 0 0 5 10 re f")
        .stream(11, form, "0 1 0 rg 0 0 10 10 re f");
    let picture = doc.render("");
    // The box of the appearance is stretched to the rectangle of the annotation (§12.5.5).
    picture.check((38, 38), RED, 0);
    picture.check((42, 38), WHITE, 0);
    picture.check((72, 80), WHITE, 0);
    picture.check((75, 15), GREEN, 0);
}

#[test]
fn crop_box_and_rotation() {
    let doc = |rotate: i32| {
        Doc::new()
            .media_box("[0 0 200 100]")
            .page(&format!("/CropBox [50 0 150 50] /Rotate {rotate}"))
    };
    // Lower-left corner of the visible page.
    let content = "1 0 0 rg 50 0 10 10 re f 0 g 0 0 45 100 re f";
    for (rotate, size, corner) in [
        (0, (100, 50), (5, 5)),
        (90, (50, 100), (5, 95)),
        (180, (100, 50), (95, 45)),
        (270, (50, 100), (45, 5)),
        (-90, (50, 100), (45, 5)),
    ] {
        let picture = doc(rotate).render(content);
        let pixmap = &picture.0.pixmap;
        assert_eq!((pixmap.width, pixmap.height), size, "{rotate}");
        let points = (picture.0.width_pt, picture.0.height_pt);
        assert_eq!(points, (f64::from(size.0), f64::from(size.1)), "{rotate}");
        picture.check(corner, RED, 0);
        assert!((picture.ink() * 3.0 - 200.0).abs() < 1.0, "{rotate}");
    }
}

/// Fonts are loaded in other threads as soon as their names are seen, if there are several.
#[test]
fn fonts_are_the_same_whoever_loads_them() {
    let truetype = "/Type /Font /Subtype /TrueType /BaseFont /Small /Encoding /MacRomanEncoding \
                    /FirstChar 165 /LastChar 165 /Widths [500] /FontDescriptor 11 0 R";
    let standard = "/Type /Font /Subtype /Type1 /BaseFont /Times-Roman";
    let type3 = "/Type /Font /Subtype /Type3 /FontBBox [0 0 1 1] /FontMatrix [1 0 0 1 0 0] \
                 /CharProcs << /a 13 0 R >> /Encoding << /Differences [97 /a] >> /FirstChar 97 \
                 /LastChar 97 /Widths [1] /Resources << /Font << /F1 21 0 R >> >>";
    let damaged = "/Type /Font /Subtype /Type0 /BaseFont /X /Encoding /Identity-H";
    let broken = "/Type /Font /Subtype /TrueType /BaseFont /Bad /FontDescriptor 14 0 R";
    let fonts = [truetype, standard, type3, damaged, broken];
    let page = |are_references: bool| {
        let mut doc = Doc::new()
            .object(
                11,
                "<< /Type /FontDescriptor /Flags 32 /FontFile2 12 0 R >>",
            )
            .stream(12, "", small_truetype())
            .stream(13, "", "1 0 d0 BT /F1 0.5 Tf (g) Tj ET 0 0 0.5 0.3 re f")
            .object(
                14,
                "<< /Type /FontDescriptor /Flags 32 /FontFile2 15 0 R >>",
            )
            .stream(15, "/Filter /FlateDecode", b"nothing that can be decoded");
        let mut names = String::from("/F6 99 0 R /F7 /None ");
        for (i, font) in fonts.iter().enumerate() {
            doc = doc.object(20 + i as u32, &format!("<< {font} >>"));
            match are_references {
                true => names.push_str(&format!("/F{i} {} 0 R ", 20 + i)),
                false => names.push_str(&format!("/F{i} << {font} >> ")),
            }
        }
        let text = |y: u32| {
            let line = |i: u32| format!("/F{i} 12 Tf 1 0 0 1 {} {y} Tm (a\\245b) Tj ", i * 12);
            format!("BT {} ET", (0..8).map(line).collect::<String>())
        };
        let resources = format!("/Font << {names} >>");
        let form = format!("/Subtype /Form /BBox [0 0 100 100] /Resources << {resources} >>");
        let doc = doc
            .resources(&format!("{resources} /XObject << /X 16 0 R >>"))
            .stream(16, &form, text(60));
        let (picture, warnings) = doc.render_damaged(format!("{} /X Do {0}", text(10)));
        (picture.0.pixmap.rgb, warnings)
    };
    let (expected, warnings) = page(false);
    assert!(expected.iter().filter(|v| **v < 128).count() > 300);
    for _ in 0..20 {
        let (found, others) = page(true);
        assert!(found == expected);
        assert_eq!(others, warnings);
    }
}

// ---- Default colour spaces --------------------------------------------------------------------

/// Resources whose device spaces stand for others: gray is inverted, red and blue change places, and
/// inks are always green.
fn default_spaces() -> Doc {
    let function = |inputs: usize| {
        let domain = "0 1 ".repeat(inputs);
        format!("/FunctionType 4 /Domain [{domain}] /Range [0 1 0 1 0 1]")
    };
    Doc::new()
        .resources(
            "/ColorSpace << /DefaultGray [/Separation /X /DeviceRGB 10 0 R] \
             /DefaultRGB [/DeviceN [/X /Y /Z] /DeviceRGB 11 0 R] \
             /DefaultCMYK [/DeviceN [/A /B /C /D] /DeviceRGB 12 0 R] /Alias /DeviceRGB \
             /Spot [/Separation /S /DeviceRGB 13 0 R] /Tint [/Pattern /DeviceRGB] >> \
             /XObject << /I 14 0 R /Own 15 0 R /Inherits 16 0 R /J 14 0 R >> \
             /Shading << /S 17 0 R >> /Pattern << /P 18 0 R >>",
        )
        .stream(10, &function(1), "{ 1 exch sub dup dup }")
        .stream(11, &function(3), "{ 3 1 roll exch }")
        .stream(12, &function(4), "{ pop pop pop pop 0 1 0 }")
        .stream(13, &function(1), "{ pop 1 0 0 }")
        .stream(
            14,
            "/Subtype /Image /Width 1 /Height 1 /ColorSpace /DeviceRGB /BitsPerComponent 8",
            [255, 0, 0],
        )
        .stream(
            15,
            "/Subtype /Form /BBox [0 0 100 100] /Resources << /XObject << /I 14 0 R >> >>",
            "1 0 0 rg 0 0 10 10 re f q 10 0 0 10 10 0 cm /I Do Q",
        )
        .stream(
            16,
            "/Subtype /Form /BBox [0 0 100 100]",
            "1 0 0 rg 0 0 10 10 re f",
        )
        .object(
            17,
            "<< /ShadingType 2 /ColorSpace /DeviceRGB /Coords [0 0 1 0] /Extend [true true] \
             /Function << /FunctionType 2 /Domain [0 1] /C0 [1 0 0] /C1 [1 0 0] /N 1 >> >>",
        )
        .stream(
            18,
            "/PatternType 1 /PaintType 2 /TilingType 1 /BBox [0 0 5 5] /XStep 5 /YStep 5 \
             /Resources << >>",
            "0 0 5 5 re f",
        )
}

#[test]
fn device_spaces_have_defaults() {
    let doc = default_spaces();
    // What sets the colour, and how it is seen.
    for (content, expected) in [
        ("1 g", BLACK),
        ("0 g", WHITE),
        ("1 0 0 rg", BLUE),
        ("0 0 0 1 k", GREEN),
        ("/DeviceGray cs 1 sc", BLACK),
        ("/DeviceRGB cs 1 0 0 sc", BLUE),
        ("/DeviceCMYK cs", GREEN),
        ("/Alias cs 1 0 0 sc", BLUE),
        // Defaults also apply to /Separation alternates and /Indexed bases (§8.6.5.6).
        ("/Spot cs 1 sc", BLUE),
        ("/Tint cs 1 0 0 /P scn", BLUE),
    ] {
        let fill = format!("0.5 0.5 0.5 rg 0 0 100 100 re f {content} 10 10 50 50 re f");
        doc.render(fill).check((30, 30), expected, 0);
        // The same with the operators for strokes.
        if !content.contains('/') {
            let stroke = content.to_ascii_uppercase();
            let picture = doc.render(format!("0 g 0 0 9 9 re f 20 w {stroke} 0 30 m 90 30 l S"));
            picture.check((30, 30), expected, 0);
        }
    }
    // Nobody has selected the initial colour, which is black.
    doc.render("0 0 50 50 re f").check((20, 20), BLACK, 0);
}

#[test]
fn defaults_of_images_and_shadings() {
    let doc = default_spaces();
    doc.render("/S sh").check((30, 30), BLUE, 0);
    let image = doc.render("50 0 0 50 0 0 cm /I Do");
    image.check((30, 30), BLUE, 0);
    let content = "q 50 0 0 50 0 0 cm BI /W 1 /H 1 /BPC 8 /CS /RGB /F /AHx ID ff0000> EI Q";
    doc.render(content).check((30, 30), BLUE, 0);
    // The same image depends on where it is drawn: a form with resources of its own has no
    // defaults, and one without them takes those of the page.
    for order in [
        "/I Do Q {own} q 10 0 0 10 0 50 cm /J Do",
        "Q {own} q 10 0 0 10 20 20 cm /I Do",
    ] {
        let content = format!("q 10 0 0 10 20 20 cm {order} Q").replace("{own}", "/Own Do");
        let picture = doc.render(content);
        picture.check((25, 25), BLUE, 0);
        picture.check((5, 5), RED, 0);
        picture.check((15, 5), RED, 0);
    }
    doc.render("/Inherits Do").check((5, 5), BLUE, 0);
}

#[test]
fn defaults_of_long_content() {
    // Other threads read it, and they do not know these spaces.
    let squares = "1 0 0 rg 0 0 10 10 re f 1 g 10 0 10 10 re f\n".repeat(30_000);
    let picture = default_spaces().render(squares);
    picture.check((5, 5), BLUE, 0);
    picture.check((15, 5), BLACK, 0);
}

#[test]
fn invalid_defaults_are_ignored() {
    for default in [
        "/DefaultRGB",
        "/DeviceGray",
        "/DeviceRGB",
        "/Missing",
        "[/Indexed /DeviceRGB 0 <00ff00>]",
        "[/Lab << /WhitePoint [0.9505 1 1.089] >>]",
        "[/Pattern /DeviceRGB]",
        "[/DeviceN [/A] /DeviceRGB 10 0 R]",
    ] {
        let doc = Doc::new().resources(&format!("/ColorSpace << /DefaultRGB {default} >>"));
        let picture = doc.render("1 0 0 rg 0 0 50 50 re f");
        picture.check((20, 20), RED, 0);
    }
}

// ---- Clips of many edges ----------------------------------------------------------------------

/// Path that crosses the page from top to bottom, or only a part of it, once for each segment.
fn zigzag(count: u32, height: u32) -> String {
    let mut out = String::from("0 0 m\n");
    for i in 1..count {
        let y = if i % 2 == 0 { 0 } else { height };
        out.push_str(&format!("{} {y} l\n", i * 37 % 100));
    }
    out + "h W n 1 0 0 rg 0 0 100 100 re f"
}

#[test]
fn clips_with_too_many_edges() {
    let start = std::time::Instant::now();
    let result = support::render(Doc::new().bytes(zigzag(3_000_000, 100)));
    let error = result.map(|(_, warnings)| warnings).unwrap_err();
    assert!(
        matches!(&error, NovaError::LimitExceeded(what) if what.contains("clip")),
        "{error}"
    );
    assert!(start.elapsed() < std::time::Duration::from_secs(60));
}

#[test]
fn clips_with_many_edges() {
    // Longer than the pieces that long paths are kept in.
    let picture = Doc::new().render(zigzag(300_001, 2));
    assert!(picture.at(50, 0) != WHITE);
    picture.check((50, 5), WHITE, 0);
}

#[test]
fn long_paths_are_the_same_in_pieces() {
    // Stairs of a single subpath, that end where they started.
    const STEPS: u32 = 200_000;
    let step = |i: u32| f64::from(i) / f64::from(STEPS) * 80.0 + 10.0;
    let mut path = String::from("10 10 m\n");
    for i in 1..=STEPS {
        path += &format!(
            "{:.4} {:.4} l {:.4} {:.4} l\n",
            step(i),
            step(i - 1),
            step(i),
            step(i)
        );
    }
    for (end, inside) in [("h f", BLACK), ("h W n 1 0 0 rg 0 0 100 100 re f", RED)] {
        let picture = Doc::new().render(format!("{path} 10 90 l {end}"));
        picture.check((20, 60), inside, 0);
        picture.check((60, 20), WHITE, 0);
        picture.check((5, 50), WHITE, 0);
    }
    let picture = Doc::new().render(format!("{path} 2 w S"));
    picture.check((50, 50), BLACK, 0);
    picture.check((60, 20), WHITE, 0);
}

/// Entries of a form whose `/BBox` is a square of `side` units.
fn square_form(side: u32, more: &str) -> String {
    format!("/Type /XObject /Subtype /Form /BBox [0 0 {side} {side}] {more}")
}

#[test]
fn tiny_forms_edge_to_edge_leave_no_holes() {
    // Each one is a fifth of a pixel wide, and its content fills its `/BBox`.
    let mut content = String::from("0 0 1 rg 0 0 100 100 re f ");
    for i in 0..2500 {
        let (x, y) = (
            f64::from(i % 50) / 5.0 + 40.0,
            f64::from(i / 50) / 5.0 + 40.0,
        );
        content += &format!("q .002 0 0 .002 {x:.1} {y:.1} cm /F Do Q ");
    }
    // Long enough to be remembered.
    let fill = format!("%{}\n1 0 0 rg 0 0 100 100 re f", "x".repeat(1100));
    let isolated = "/Group << /S /Transparency /CS /DeviceRGB /I true >>";
    let blends = "/Resources << /ExtGState << /M << /BM /Multiply >> >> >>";
    for (more, is_apart) in [
        (String::new(), false),
        (isolated.to_owned(), false),
        // It has to be composited as a group, once its own coverage is known.
        (format!("{isolated} {blends}"), true),
    ] {
        let doc = Doc::new().resources("/XObject << /F 10 0 R >>");
        let picture = doc
            .stream(10, &square_form(100, &more), &fill)
            .render(&content);
        for (x, y) in [(40, 40), (45, 44), (49, 49)] {
            if !is_apart {
                // The first one is not known to be the start of a crowd, and shows a part of what is
                // below.
                picture.check((x, y), RED, 11);
                continue;
            }
            // What the 25 of each pixel leave uncovered if each one hides a part of the rest.
            let left = (0.96f64.powi(25) * 255.0).round() as u8;
            picture.check((x, y), [255 - left, 0, left], 2);
        }
        for outside in [(39, 45), (50, 45), (45, 39), (45, 50)] {
            picture.check(outside, BLUE, 0);
        }
    }
}

#[test]
fn a_box_does_not_cut_twice_what_fills_it() {
    let doc = |content: &str, more: &str| {
        let doc = Doc::new().resources("/XObject << /F 10 0 R >>");
        doc.stream(10, &square_form(10, more), content)
    };
    let group = "/Group << /S /Transparency /I true >> \
                 /Resources << /ExtGState << /M << /BM /Multiply >> >> >>";
    let half = [255, 128, 128];
    let red = "1 0 0 rg 0 0 10 10 re f";
    // A path with several subpaths is still a single object.
    let steps = "1 0 0 rg 0 0 5 10 re 5 0 5 10 re f";
    for (content, more) in [(red, ""), (red, group), (steps, ""), (steps, group)] {
        let picture = doc(content, more).render("1 0 0 1 20.5 30 cm /F Do");
        for y in [30, 35, 39] {
            picture.check((20, y), half, 1);
            picture.check((25, y), RED, 0);
            picture.check((30, y), half, 1);
            picture.check((31, y), WHITE, 0);
        }
    }
    // What goes out of the box is still cut.
    let picture = doc("1 0 0 rg -5 -5 30 30 re f", "").render("1 0 0 1 20.5 30 cm /F Do");
    picture.check((20, 35), half, 1);
    picture.check((19, 35), WHITE, 0);
    picture.check((25, 29), WHITE, 0);
}

// ---- Blending over edges ------------------------------------------------------------------------

/// The largest difference, in levels, between each pixel of a page and the mean of the 64 that it
/// has in the same page rendered eight times larger, and where it is.
fn worst_edge(doc: &Doc, content: &str) -> (f64, u32, u32) {
    const TIMES: u32 = 8;
    let side = |side: u32| {
        let decoder = std::sync::Arc::new(nova_render::CodecStreamDecoder);
        let doc = nova_parse::PdfDoc::from_bytes(doc.bytes(content), decoder, Budget::default());
        let (page, warnings) =
            nova_render::render_page_with_warnings(&doc.unwrap(), 0, side).unwrap();
        assert_eq!(warnings, Vec::<String>::new());
        Picture(page)
    };
    let (found, large) = (side(SIDE), side(SIDE * TIMES));
    let mut worst = (0.0, 0, 0);
    for (x, y) in (0..SIDE * SIDE).map(|i| (i % SIDE, i / SIDE)) {
        for c in 0..3 {
            let points = (0..TIMES * TIMES).map(|i| (x * TIMES + i % TIMES, y * TIMES + i / TIMES));
            let sum: f64 = points.map(|(x, y)| f64::from(large.at(x, y)[c])).sum();
            let mean = sum / f64::from(TIMES * TIMES);
            let error = (f64::from(found.at(x, y)[c]) - mean).abs();
            if error > worst.0 {
                worst = (error, x, y);
            }
        }
    }
    worst
}

const CURVED_MODES: [&str; 11] = [
    "Difference",
    "Darken",
    "Lighten",
    "Overlay",
    "ColorDodge",
    "ColorBurn",
    "SoftLight",
    "Hue",
    "Saturation",
    "Color",
    "Luminosity",
];

#[test]
fn edges_are_blended_before_they_are_averaged() {
    // Grey over an edge between white and black: the same grey at both sides, and also between them.
    let doc = Doc::new().resources("/ExtGState << /D << /BM /Difference >> >>");
    let picture = doc.render("0 g 20.5 0 30 100 re f /D gs 0.5 g 0 0 100 100 re f");
    for x in [10, 20, 30, 50, 60] {
        picture.check((x, 50), [128; 3], 1);
    }
    // And over that, white gives the opposite of an edge between two colours that are there.
    let picture =
        doc.render("1 g 0 0 100 100 re f 0 g 20.25 0 30 100 re f /D gs 0.2 g 0 0 100 100 re f 0.8 g 0 0 100 100 re f");
    picture.check((10, 50), [0; 3], 1);
    picture.check((30, 50), [153; 3], 1);
    picture.check((20, 50), [115; 3], 1);

    let shapes = "1 0.9 0.1 rg 5.3 5.6 85 85 re f 0.1 0.3 0.8 rg 20 10.5 m 70.7 22 l 41 88 l h f";
    for mode in CURVED_MODES {
        for alpha in [1.0, 0.6] {
            let doc = Doc::new().resources(&format!(
                "/ExtGState << /B << /BM /{mode} /ca {alpha} >> >>"
            ));
            let over = "/B gs 0.7 0.4 0.2 rg 30.5 0 60 50.5 re f";
            let (error, x, y) = worst_edge(&doc, &format!("{shapes} {over}"));
            // Where two edges cross, the area that they have in common comes from 64 points.
            assert!(error < 12.0, "{mode} {alpha}: {error} at ({x}, {y})");
        }
    }
}

#[test]
fn curved_modes_know_the_edges_of_everything_below() {
    let font = "/F << /Type /Font /Subtype /Type3 /FontBBox [0 0 1 1] /FontMatrix [1 0 0 1 0 0] \
                /Encoding << /Differences [97 /a] >> /FirstChar 97 /LastChar 97 /Widths [1] \
                /CharProcs << /a 11 0 R >> >>";
    let doc = Doc::new()
        .resources(&format!(
            "/ExtGState << /D << /BM /Difference >> /L << /BM /Lighten /ca 0.8 >> /N << /BM \
             /Normal /ca 1 >> /H << /ca 0.5 >> >> /Font << {font} >> /XObject << /G 12 0 R /I 13 0 R \
             >> /Shading << /S << /ShadingType 2 /ColorSpace /DeviceRGB /Coords [0 0 100 0] \
             /Function << /FunctionType 2 /Domain [0 1] /N 1 /C0 [1 0 0] /C1 [0 1 0.5] >> >> >>"
        ))
        .stream(11, "", "1 0 0 0 1 1 d1 0.1 0 m 0.9 0.2 l 0.4 0.9 l h f")
        .stream(
            12,
            "/Type /XObject /Subtype /Form /BBox [0 0 100 100] /Group << /S /Transparency /I true \
             >> /Resources << /ExtGState << /D << /BM /Difference >> >> >>",
            "1 g 0 0 100 100 re f 0.2 0.8 0.4 rg 15 12 m 80 30 l 40 77 l h f /D gs 0.4 g \
             0 0 100 100 re f",
        )
        .stream(
            13,
            "/Type /XObject /Subtype /Image /Width 1 /Height 1 /ColorSpace /DeviceRGB \
             /BitsPerComponent 8",
            [40, 90, 230],
        );
    let page = "1 1 0.8 rg 0 0 100 100 re f 0 0.2 0.6 rg";
    let area = "15 12 m 80 30 l 40 77 l h";
    let over = "/D gs 0.5 0.6 0.4 rg 0 0 100 100 re f";
    for (name, content) in [
        ("stroke", format!("{page} 0 0.2 0.6 RG 7 w {area} S {over}")),
        (
            "text",
            format!("{page} BT /F 70 Tf 10 10 Td (a) Tj ET {over}"),
        ),
        (
            "image",
            format!("{page} q 60 20 -20 55 25 10 cm /I Do Q {over}"),
        ),
        (
            "shading below",
            format!("/S sh 0 0.2 0.6 rg {area} f {over}"),
        ),
        ("shading above", format!("{page} {area} f /D gs /S sh")),
        (
            "clip",
            format!("{page} q {area} W n 0 0 100 100 re f Q {over}"),
        ),
        (
            "blended inside of a clip",
            format!("{page} q {area} W n 0 0 100 100 re f {over} Q"),
        ),
        (
            "edges inside of clips",
            format!(
                "{page} q {area} W n 0 0 100 100 re f q 40 0 m 60 100 l 0 100 l h W n 1 0 0 rg \
                 0 0 100 100 re f Q 1 g 30 40.5 60 9 re f {over} Q /L gs 0.4 g 0 0 100 100 re f"
            ),
        ),
        (
            "translucent",
            format!("{page} /H gs {area} f 0 1 0 rg 30 20 m 90 60 l 20 70 l h f /N gs {over}"),
        ),
        ("group", format!("{page} /G Do")),
        (
            "several modes",
            format!("{page} {area} f {over} /L gs 0.5 g 0 0 100 100 re f"),
        ),
        // The page is still transparent.
        ("nothing below", format!("0 0.2 0.6 rg {area} f {over}")),
    ] {
        let (error, x, y) = worst_edge(&doc, &content);
        assert!(error < 6.0, "{name}: {error} at ({x}, {y})");
    }
}

#[test]
fn empty_filtered_page_content_is_a_noop() {
    let file = Doc::new().with_content(stream("/Filter /FlateDecode", b""));
    let (page, warnings) = render(file).unwrap();
    assert!(warnings.is_empty());
    Picture(page).check((50, 50), WHITE, 0);
}

#[test]
fn touching_images_share_fractional_pixels_even_at_a_clip_edge() {
    let doc = Doc::new().resources("/XObject << /I 10 0 R >>").stream(
        10,
        "/Subtype /Image /Width 1 /Height 1 /BitsPerComponent 8 /ColorSpace /DeviceRGB",
        BLACK,
    );
    for clip in ["", "10 10 80 40.5 re W n"] {
        let page = doc.render(format!(
            "q 80 0 0 40 10 50.5 cm /I Do Q q {clip} 80 0 0 40.5 10 10 cm /I Do Q"
        ));
        page.check((50, 50), BLACK, 1);
    }
}

#[test]
fn cmyk_isolated_group_uses_subtractive_screen_blend() {
    let doc = Doc::new()
        .resources("/ExtGState << /A << /ca 0.5 >> >> /XObject << /F 10 0 R >>")
        .stream(
            10,
            "/Type /XObject /Subtype /Form /BBox [0 0 100 100] \
             /Group << /S /Transparency /I true /CS /DeviceCMYK >> \
             /Resources << /ExtGState << /S << /BM /Screen >> >> >>",
            b"0 0 0 1 k 0 0 100 100 re f /S gs 1 0 0 0 k 0 0 100 100 re f",
        );
    // Cyan Screened over Black in CMYK yields White; at 0.5 alpha over Black background -> mid-gray.
    let page = doc.render("0 0 0 rg 0 0 100 100 re f /A gs /F Do");
    page.check((50, 50), [128, 128, 128], 2);
}

#[test]
fn deep_ocmd_visibility_expression_exceeding_64_levels() {
    for (depth, off) in [(65usize, false), (66usize, true)] {
        let mut ve = String::new();
        for _ in 0..depth {
            ve.push_str("[/Not ");
        }
        ve.push_str("10 0 R");
        for _ in 0..depth {
            ve.push(']');
        }
        let off_entry = if off { "/OFF [10 0 R]" } else { "" };
        let doc = Doc::new()
            .catalog(&format!(
                "/OCProperties << /OCGs [10 0 R] /D << /Order [10 0 R] {off_entry} >> >>"
            ))
            .resources("/Properties << /M 11 0 R >>")
            .object(10, "<< /Type /OCG /Name (Layer) >>")
            .object(11, &format!("<< /Type /OCMD /VE {ve} >>"));
        // Both (65 Nots of ON) and (66 Nots of OFF) evaluate to hidden, leaving the red backdrop.
        let page = doc.render("1 0 0 rg 0 0 100 100 re f /OC /M BDC 0 0 1 rg 0 0 100 100 re f EMC");
        page.check((50, 50), RED, 1);
    }
}

#[test]
fn icc_based_cmyk_initial_color_is_white() {
    let doc = Doc::new()
        .resources(
            "/ExtGState << /M << /BM /Multiply >> >> /ColorSpace << /I [/ICCBased 10 0 R] >>",
        )
        .stream(10, "/N 4 /Alternate /DeviceCMYK", b"");
    // §8.6.5.5: initial color is [0, 0, 0, 0] (white), which in Multiply leaves the red backdrop unchanged.
    let page = doc.render("1 0 0 rg 0 0 100 100 re f /M gs /I cs 0 0 100 100 re f");
    page.check((50, 50), RED, 1);
}

#[test]
fn oversized_type3_font_bbox_renders_translucent_grid() {
    let doc = Doc::new()
        .resources("/ExtGState << /A << /ca 0.5 >> >> /Font << /F1 10 0 R >>")
        .object(
            10,
            "<< /Type /Font /Subtype /Type3 /FontBBox [-9000000 -9000000 9000000 9000000] \
             /FontMatrix [.001 0 0 .001 0 0] /FirstChar 65 /LastChar 65 /Widths [1000] \
             /Encoding << /Type /Encoding /Differences [65 /a] >> \
             /CharProcs << /a 11 0 R >> /Resources << >> >>",
        )
        .stream(11, "", b"1000 0 d0 0 0 1000 1000 re f");
    let row = "A".repeat(20);
    let mut content =
        String::from("0 0 0 rg 0 0 100 100 re f /A gs 1 1 1 rg BT /F1 5 Tf 5 TL 0 95 Td ");
    for _ in 0..20 {
        content.push_str(&format!("({row}) Tj T* "));
    }
    content.push_str("ET");
    let page = doc.render(content);
    page.check((50, 50), [128, 128, 128], 2);
}

#[test]
fn overflowing_translucent_text_object_preserves_knockout() {
    // 5,000 overlapping translucent glyphs inside a single TJ exceed MAX_WAITING_SHOWS (4,096)
    // and must knock each other out to a single 50% alpha layer rather than stacking.
    let doc = Doc::new()
        .resources("/ExtGState << /A << /ca 0.5 >> >> /Font << /F1 10 0 R >>")
        .object(
            10,
            "<< /Type /Font /Subtype /Type3 /FontBBox [0 0 1000 1000] \
             /FontMatrix [.001 0 0 .001 0 0] /FirstChar 65 /LastChar 65 /Widths [1000] \
             /Encoding << /Type /Encoding /Differences [65 /a] >> \
             /CharProcs << /a 11 0 R >> /Resources << >> >>",
        )
        .stream(11, "", b"1000 0 d0 0 0 1000 1000 re f");
    let mut content =
        String::from("0 0 0 rg 0 0 100 100 re f /A gs 1 1 1 rg BT /F1 100 Tf 0 0 Td [");
    for _ in 0..5000 {
        content.push_str("(A) 1000 ");
    }
    content.push_str("] TJ ET");
    let page = doc.render(content);
    page.check((50, 50), [128, 128, 128], 2);
}

#[test]
fn direct_cmyk_page_counts_toward_cumulative_layer_memory_budget() {
    let pdf = Doc::new()
        .page("/Group << /S /Transparency /CS /DeviceCMYK >>")
        .resources("/XObject << /F 10 0 R >> /ExtGState << /M << /BM /Multiply >> >>")
        .stream(
            10,
            "/Type /XObject /Subtype /Form /BBox [0 0 100 100] \
             /Group << /S /Transparency /I true /CS /DeviceCMYK >> \
             /Resources << /ExtGState << /M << /BM /Multiply >> >> >>",
            "/M gs 1 0 0 0 k 0 0 100 100 re f",
        )
        .bytes("0 1 0 0 k 0 0 100 100 re f /F Do");
    let err = render_within(
        pdf,
        Budget {
            max_memory_bytes: 370_000,
            ..Default::default()
        },
    )
    .unwrap_err();
    assert!(matches!(err, NovaError::LimitExceeded(_)), "{err:?}");
}

#[test]
fn dense_band_alternating_thin_stripes_are_not_erased() {
    for op in ["f", "f*"] {
        let mut content = String::new();
        for i in 0..4100 {
            let x = 2.0 + f64::from(i) / 100.0;
            content.push_str(&format!(
                "{x:.4} 80 m {:.4} 100 l {:.4} 100 l {:.4} 80 l h ",
                x + 0.001,
                x + 0.006,
                x + 0.005,
            ));
        }
        for j in 0..512 {
            let y = 100.0 - f64::from(j) / 32.0;
            let (l, w) = if j % 2 == 0 { (0, 1) } else { (1, -1) };
            content.push_str(&format!("{l} {y} {w} -0.015625 re "));
        }
        content.push_str(op);
        let page = Doc::new().render(content);
        page.check((0, 95), [128, 128, 128], 4);
    }
}

#[test]
fn dense_band_interior_varying_width_stripes_do_not_alias() {
    // Alternating interior stripes with identical crossing counts per line but different widths
    // (0.01 on sampled stride lines, 0.75 on intermediate lines) must not alias to near-white.
    for op in ["f", "f*"] {
        let mut content = String::new();
        for i in 0..4100 {
            let x = 2.0 + f64::from(i) / 100.0;
            content.push_str(&format!(
                "{x:.4} 80 m {:.4} 100 l {:.4} 100 l {:.4} 80 l h ",
                x + 0.001,
                x + 0.006,
                x + 0.005,
            ));
        }
        for j in 0..256 {
            let y = 100.0 - f64::from(j) / 16.0;
            let (x0, w) = if j % 2 == 0 {
                (0.495, 0.01)
            } else {
                (0.125, 0.75)
            };
            let (start, width) = if (j / 2) % 2 == 0 {
                (x0, w)
            } else {
                (x0 + w, -w)
            };
            content.push_str(&format!("{start} {y} {width} -0.0625 re "));
        }
        content.push_str(op);
        let page = Doc::new().render(content);
        page.check((0, 95), [158, 158, 158], 6);
    }
}

#[test]
fn composite_group_plate_respects_memory_budget() {
    let pdf = Doc::new()
        .resources("/XObject << /F 10 0 R >>")
        .stream(
            10,
            "/Type /XObject /Subtype /Form /BBox [0 0 100 100] \
             /Group << /S /Transparency /I true >> \
             /Resources << /ExtGState << /M << /BM /Multiply >> >> /XObject << /A 11 0 R >> >>",
            "q .4 0 0 .4 0 0 cm /A Do Q ".repeat(64),
        )
        .stream(
            11,
            "/Type /XObject /Subtype /Form /BBox [0 0 100 100] \
             /Group << /S /Transparency /I true >> /Resources << /XObject << >> >>",
            "q Q",
        )
        .bytes("/F Do");
    // Must stay within the 1 MiB budget without allocating an oversized plate.
    let (page, _) = render_within(
        pdf,
        Budget {
            max_memory_bytes: 1_048_576,
            ..Default::default()
        },
    )
    .unwrap();
    Picture(page).check((5, 5), [255, 255, 255], 0);
}
