//! Patterns and groups that are drawn once and copied wherever they are needed.
//!
//! Documents are compared with others that paint the same without anything to copy, at a larger
//! size. The objects of a page are composited one by one, so the edges of those that share a pixel
//! are only right when it is made of smaller ones.

mod support;

use nova_core::{Budget, NovaError};
use nova_parse::PdfDoc;
use nova_render::{CodecStreamDecoder, render_page};
use std::sync::Arc;
use std::time::{Duration, Instant};
use support::*;

/// Page made of the averages of 8 by 8 pixels.
fn fine(doc: &Doc, content: &str) -> Vec<u8> {
    const N: usize = 8;
    let decoder = Arc::new(CodecStreamDecoder);
    let doc = PdfDoc::from_bytes(doc.bytes(content), decoder, Budget::default()).unwrap();
    let side = SIDE as usize;
    let large = render_page(&doc, 0, SIDE * N as u32).unwrap().pixmap.rgb;
    assert_eq!(large.len(), side * side * N * N * 3);
    let mut out = Vec::new();
    for i in 0..side * side * 3 {
        let (x, y, c) = (i / 3 % side, i / 3 / side, i % 3);
        let row = |j: usize| ((y * N + j) * side * N + x * N) * 3 + c;
        let block = (0..N * N).map(|k| u32::from(large[row(k / N) + k % N * 3]));
        out.push((f64::from(block.sum::<u32>()) / (N * N) as f64).round() as u8);
    }
    out
}

/// Largest difference of a component, and mean of all of them.
#[track_caller]
fn difference(a: &[u8], b: &[u8]) -> (u8, f64) {
    assert_eq!(a.len(), b.len());
    let each = || a.iter().zip(b).map(|(a, b)| a.abs_diff(*b));
    let sum: f64 = each().map(f64::from).sum();
    (each().max().unwrap_or(0), sum / a.len() as f64)
}

#[track_caller]
fn assert_close(a: &Picture, b: &[u8], max: u8, mean: f64) {
    let found = difference(&a.0.pixmap.rgb, b);
    assert!(found.0 <= max && found.1 <= mean, "{found:?}");
}

fn tile(paint: u8, side: f64, step: f64, more: &str) -> String {
    format!(
        "/Type /Pattern /PatternType 1 /PaintType {paint} /TilingType 1 /BBox [0 0 {side} {side}] \
         /XStep {step} /YStep {step} {more}"
    )
}

const NONE: &str = "/Resources << >>";

#[test]
fn patterns_inside_patterns() {
    // Squares of 2 every 4 units, in the left half of cells of 20.
    let inner = "/Resources << /Pattern << /In 11 0 R >> >>";
    let doc = Doc::new()
        .resources("/Pattern << /Out 10 0 R >>")
        .stream(
            10,
            &tile(1, 20.0, 20.0, inner),
            "/Pattern cs /In scn 0 0 10 20 re f",
        )
        .stream(11, &tile(1, 4.0, 4.0, NONE), "1 0 0 rg 0 0 2 2 re f");
    let picture = doc.render("/Pattern cs /Out scn 0 0 100 60 re f");
    for (x, y) in [(0, 0), (21, 1), (49, 4), (8, 25), (68, 57)] {
        picture.check((x, y), RED, 0);
    }
    for (x, y) in [(2, 0), (0, 2), (10, 0), (12, 4), (32, 0), (0, 60)] {
        picture.check((x, y), WHITE, 0);
    }
}

#[test]
fn many_levels_of_patterns_take_little_time() {
    // Each pattern has 100 x 100 cells of the next one in each of its own, and covers its lower
    // half. Without copies there would be 10^16 squares.
    let mut doc = Doc::new().resources("/Pattern << /P 10 0 R >>");
    for i in 0..4u32 {
        let next = format!(
            "/Matrix [{0} 0 0 {0} 0 0] /Resources << /Pattern << /P {1} 0 R >> >>",
            0.01f64.powi(i as i32 + 1),
            11 + i
        );
        let content = match i {
            3 => "0 0 1 rg 0 0 100 50 re f",
            _ => "/Pattern cs /P scn 0 0 100 50 re f",
        };
        doc = doc.stream(10 + i, &tile(1, 100.0, 100.0, &next), content);
    }
    let start = Instant::now();
    let picture = doc.render("/Pattern cs /P scn 0 0 100 100 re f");
    assert!(start.elapsed() < Duration::from_secs(20));
    // Half of half of half of half of every pixel.
    let level = (255.0f64 * (1.0 - 0.0625)).round() as u8;
    for (x, y) in [(0, 0), (50, 50), (99, 99), (31, 77)] {
        picture.check((x, y), [level, level, 255], 1);
    }
}

#[test]
fn cells_keep_what_makes_them_different() {
    // The same uncoloured pattern in two colours, with cells that overlap the next ones.
    let doc = Doc::new()
        .resources(
            "/Pattern << /P 10 0 R /Hole 11 0 R >> /ColorSpace << /S [/Pattern /DeviceRGB] >>",
        )
        .stream(10, &tile(2, 10.0, 5.0, NONE), "0 0 7 2 re f")
        .stream(
            11,
            &tile(1, 4.0, 4.0, NONE),
            "0 1 0 rg 0 0 4 4 re 1 1 2 2 re f*",
        );
    let picture = doc.render(
        "/S cs 1 0 0 /P scn 0 0 50 50 re f 0 0 1 /P scn 50 0 50 50 re f \
         0 0 1 rg 0 50 100 50 re f /Pattern cs /Hole scn 0 50 100 50 re f",
    );
    for x in [0, 3, 6, 9, 14, 49] {
        picture.check((x, 6), RED, 0);
        picture.check((50 + x, 6), BLUE, 0);
        picture.check((x, 8), WHITE, 0);
    }
    // The background shows through the holes. The cells start at the origin of the page.
    picture.check((4, 52), GREEN, 0);
    picture.check((5, 53), BLUE, 0);
}

#[test]
fn cells_that_blend_see_what_is_below() {
    let dark = "/Resources << /ExtGState << /D << /BM /Multiply >> >> >>";
    let doc = Doc::new().resources("/Pattern << /P 10 0 R >>").stream(
        10,
        &tile(1, 4.0, 4.0, dark),
        "/D gs 0 1 1 rg 0 0 2 4 re f",
    );
    let picture = doc.render("1 1 0 rg 0 0 100 50 re f /Pattern cs /P scn 0 0 100 100 re f");
    picture.check((1, 10), GREEN, 0);
    picture.check((2, 10), [255, 255, 0], 0);
    picture.check((1, 70), [0, 255, 255], 0);
    picture.check((2, 70), WHITE, 0);
}

#[test]
fn cells_that_blend_see_what_is_below_however_many_there_are() {
    // Cells that cover the next ones, so that the page is painted whole with any step.
    let dark = "/Resources << /ExtGState << /D << /BM /Multiply >> >> >>";
    let page = |step: f64| {
        let doc = Doc::new().resources("/Pattern << /P 10 0 R >>").stream(
            10,
            &tile(1, 4.0, step, dark),
            "/D gs 0 1 1 rg 0 0 4 4 re f",
        );
        doc.bytes("1 1 0 rg 0 0 100 50 re f /Pattern cs /P scn 0 0 100 100 re f")
    };
    // From a hundred to a hundred thousand tiles, with 20,000 in between.
    for step in [4.0, 0.75, 0.7, 0.3] {
        let (picture, warnings) = render(page(step)).unwrap();
        assert_eq!(warnings, Vec::<String>::new());
        let picture = Picture(picture);
        for x in [5, 50, 95] {
            picture.check((x, 10), GREEN, 0);
            picture.check((x, 70), [0, 255, 255], 0);
        }
    }
    // Too many to paint them one by one. The rest of the page would be wrong.
    for step in [1e-4, 1e-7, 1e-30] {
        let start = Instant::now();
        let result = render(page(step)).map(|(_, warnings)| warnings);
        assert!(
            matches!(result, Err(NovaError::LimitExceeded(_))),
            "{result:?}"
        );
        assert!(start.elapsed() < Duration::from_secs(20));
    }
}

#[test]
fn turned_and_distorted_cells() {
    // Stripes, compared with the same stripes one by one.
    let matrix = "0.96 0.28 -0.7 0.72 3.3 1.7";
    let mut content = format!("10 10 80 80 re W n {matrix} cm ");
    for i in -60..60 {
        for j in -60..60 {
            let (x, y) = (f64::from(i) * 5.0, f64::from(j) * 5.0);
            content.push_str(&format!(
                "1 0 0 rg {x} {y} 2.5 5 re f 0 0 1 rg {} {} 1 1 re f ",
                x + 2.5,
                y + 1.0
            ));
        }
    }
    let each = fine(&Doc::new(), &content);
    // Cells are only copied if they are small and could contain others.
    for resources in [NONE, "/Resources << /Pattern << /Other 11 0 R >> >>"] {
        let doc = Doc::new()
            .resources("/Pattern << /P 10 0 R >>")
            .stream(
                10,
                &tile(1, 5.0, 5.0, &format!("/Matrix [{matrix}] {resources}")),
                "1 0 0 rg 0 0 2.5 5 re f 0 0 1 rg 2.5 1 1 1 re f",
            )
            .stream(11, &tile(1, 5.0, 5.0, NONE), "0 0 1 1 re f");
        let cells = doc.render("/Pattern cs /P scn 10 10 80 80 re f");
        assert_close(&cells, &each, 60, 1.5);
    }
}

/// Where a drawing has smaller copies of itself: in three of its quarters or in all of them.
const TRIANGLE: &[(u32, u32)] = &[(0, 0), (50, 0), (25, 50)];
const SQUARE: &[(u32, u32)] = &[(0, 0), (50, 0), (0, 50), (50, 50)];

/// A drawing with copies of itself inside, `depth` times. The first form is object 10. With
/// `group`, every form is a group with these entries.
fn nest(
    places: &[(u32, u32)],
    depth: u32,
    group: Option<&str>,
    leaf: &str,
    resources: &str,
) -> Doc {
    let mut doc = Doc::new().resources(&format!("/XObject << /F 10 0 R >> {resources}"));
    let group = group.map_or(String::new(), |g| {
        format!("/Group << /S /Transparency {g} >>")
    });
    let copy = |(x, y): &(u32, u32)| format!("q .5 0 0 .5 {x} {y} cm /F Do Q ");
    let copies: String = places.iter().map(copy).collect();
    for i in 0..=depth {
        let entries = format!(
            "/Subtype /Form /BBox [0 0 100 100] {group} \
             /Resources << /XObject << /F {} 0 R >> {resources} >>",
            11 + i
        );
        let content = if i == depth { leaf } else { &copies };
        doc = doc.stream(10 + i, &entries, content);
    }
    doc
}

const LEAF: &str = "10 0 80 90 re f";

#[test]
fn groups_drawn_many_times_look_the_same() {
    // Few enough to paint each one.
    let depth = 8;
    let plain = nest(TRIANGLE, depth, None, LEAF, "");
    for content in [
        "0 0.4 0.8 rg /F Do",
        "0 0.4 0.8 rg 0.8 0.3 -0.3 0.7 22 3 cm /F Do",
        "0 0.4 0.8 rg 40 0 0 40 -900 -300 cm /F Do",
        "0 0.4 0.8 rg .01 0 0 .01 40.2 30.7 cm /F Do",
    ] {
        let each = fine(&plain, content);
        // Copies are more exact than painting so many objects that share pixels.
        let (max, mean) = difference(&plain.render(content).0.pixmap.rgb, &each);
        for flags in ["/I true", "", "/I true /K true"] {
            let groups = nest(TRIANGLE, depth, Some(flags), LEAF, "").render(content);
            assert_close(&groups, &each, max.max(5), mean + 0.01);
        }
    }
}

#[test]
fn hairlines_of_groups_measure_one_pixel_at_any_size() {
    let line = "10 10 m 90 20 l 50 80 l S";
    let states = "/ExtGState << /H << /LW 0 >> >>";
    for (leaf, before) in [
        (format!("0 w {line}"), ""),
        // Set by the page, or by a dictionary.
        (line.into(), "0 w "),
        (format!("/H gs {line}"), ""),
        (format!("0 w 0 0.5 0 RG {line} 5 w 0 0 20 20 re B"), ""),
    ] {
        // The same drawing at several sizes, as each level of the groups does.
        let content = format!(
            "{before} 0 0.4 0.8 RG 0.7 0 0 0.7 0 0 cm /F Do 0.8 0.3 -0.3 0.7 52 33 cm /F Do"
        );
        // Many enough to copy those that have no hairlines.
        let each = nest(TRIANGLE, 6, None, &leaf, states).render(&content);
        let groups = nest(TRIANGLE, 6, Some("/I true"), &leaf, states).render(&content);
        assert!(each.ink() > 200.0);
        assert_close(&groups, &each.0.pixmap.rgb, 0, 0.0);
    }
}

#[test]
fn many_nested_groups_take_little_time() {
    // 4^30 of them, which cover the page.
    let doc = nest(SQUARE, 30, Some("/I true"), "0 0 100 100 re f", "");
    let start = Instant::now();
    let picture = doc.render("1 0 0 rg /F Do");
    assert!(start.elapsed() < Duration::from_secs(20));
    // The first ones, in a corner, are not copies.
    for at in [(50, 50), (99, 99), (30, 87), (99, 0), (0, 60)] {
        picture.check(at, RED, 1);
    }
    assert!(picture.ink() > 0.66 * 10_000.0);
}

#[test]
fn copies_of_a_group_take_the_colour_of_each_place() {
    let content = "q .5 0 0 .5 0 0 cm 1 0 0 rg /F Do Q q .5 0 0 .5 50 0 cm 0 0 1 rg /F Do Q \
                   q .5 0 0 .5 0 50 cm 0 1 0 rg /F Do Q 1 0 1 rg .5 0 0 .5 50 50 cm /F Do";
    let groups = nest(TRIANGLE, 8, Some("/I true"), LEAF, "").render(content);
    let plain = nest(TRIANGLE, 8, None, LEAF, "");
    let each = fine(&plain, content);
    let (max, mean) = difference(&plain.render(content).0.pixmap.rgb, &each);
    assert_close(&groups, &each, max, mean);
}

#[test]
fn groups_that_blend_with_the_page_are_not_copied() {
    // Each of the smallest ones takes two by two pixels.
    let dark = "/ExtGState << /D << /BM /Multiply >> >>";
    let doc = |group| nest(SQUARE, 6, group, "/D gs 0 1 1 rg 0 0 100 100 re f", dark);
    let content = "1 1 0 rg 0 0 50 100 re f 1.28 0 0 1.28 0 0 cm /F Do";
    let through = doc(Some("/I false")).render(content);
    through.check((10, 10), GREEN, 0);
    through.check((60, 10), [0, 255, 255], 0);
    assert_close(&through, &doc(None).render(content).0.pixmap.rgb, 1, 0.1);
    // An isolated group does not see the page.
    let alone = doc(Some("/I true")).render(content);
    alone.check((10, 10), [0, 255, 255], 1);
}

#[test]
fn results_do_not_depend_on_the_moment() {
    let groups = nest(TRIANGLE, 9, Some("/I true"), LEAF, "");
    let content = "0.3 0.4 0.8 rg 0.8 0.3 -0.3 0.7 22 3 cm /F Do";
    let first = groups.render(content);
    for _ in 0..5 {
        assert_close(&groups.render(content), &first.0.pixmap.rgb, 0, 0.0);
    }
}
