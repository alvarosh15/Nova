//! Pages rendered one after another by the same session, with what it keeps between them.
//!
//! A form is only recorded when its content is long, so padding it with white space is enough to
//! compare a recorded form with one that runs every time.

mod support;

use nova_core::Budget;
use nova_parse::PdfDoc;
use nova_render::{
    CodecStreamDecoder, NovaResult, RenderSession, RenderedPage, render_page_with_warnings,
};
use std::sync::Arc;
use support::stream;

type Page = (Vec<u8>, Vec<String>);

/// Every page has its own content and resources. The rest of the objects are numbered from 100.
fn document(pages: &[(String, String)], objects: &[(u32, Vec<u8>)]) -> PdfDoc {
    let mut all = vec![(1, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec())];
    let mut kids = String::new();
    for (i, (content, resources)) in pages.iter().enumerate() {
        let number = 3 + 2 * i as u32;
        kids.push_str(&format!("{number} 0 R "));
        let page = format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents {} 0 R \
             /Resources << {resources} >> >>",
            number + 1
        );
        all.push((number, page.into_bytes()));
        all.push((number + 1, stream("", content.as_bytes())));
    }
    let tree = format!("<< /Type /Pages /Kids [{kids}] /Count {} >>", pages.len());
    all.push((2, tree.into_bytes()));
    all.extend(objects.iter().cloned());

    let mut file = b"%PDF-1.7\n".to_vec();
    let mut table = String::from("xref\n0 1\n0000000000 65535 f \n");
    for (number, body) in &all {
        table.push_str(&format!("{number} 1\n{:010} 00000 n \n", file.len()));
        file.extend(format!("{number} 0 obj\n").bytes());
        file.extend(body);
        file.extend(b"\nendobj\n");
    }
    let start = file.len();
    file.extend(table.bytes());
    file.extend(b"trailer\n<< /Size 200 /Root 1 0 R >>\nstartxref\n");
    file.extend(format!("{start}\n%%EOF\n").bytes());
    PdfDoc::from_bytes(file, Arc::new(CodecStreamDecoder), Budget::default()).unwrap()
}

fn form(entries: &str, content: &str, recorded: bool) -> Vec<u8> {
    let padding = if recorded { 2000 } else { 0 };
    let entries = format!("/Subtype /Form /BBox [0 0 60 60] {entries}");
    stream(
        &entries,
        format!("{content}{}", " ".repeat(padding)).as_bytes(),
    )
}

fn plain(result: NovaResult<(RenderedPage, Vec<String>)>) -> Page {
    let (page, warnings) = result.unwrap();
    (page.pixmap.rgb, warnings)
}

fn in_session(doc: &PdfDoc, requests: &[(usize, u32)]) -> Vec<Page> {
    RenderSession::run(doc, |session| {
        let pages = requests.iter();
        pages
            .map(|(n, side)| plain(session.render_page(*n, *side)))
            .collect()
    })
    .unwrap()
}

/// Everything a form without resources takes from who draws it.
const SENSITIVE: &str = "2 3 m 50 12 l 30 40 l S 5 20 20 15 re f 35 30 12 12 re B \
                         0 0 1 RG 4 50 m 40 55 l S BT 5 5 Td (a b) Tj T* (b) Tj ET /Own gs 8 40 9 9 re f \
                         /Space cs 1 sc 20 48 8 8 re f";

/// Graphics states in which the form is drawn. The first one is the usual one, and most of the
/// others only change one thing.
const STATES: [&str; 31] = [
    "",
    "1 0 0 rg",
    "0 1 0 RG",
    "0 0.4 0.4 rg 0.3 0 0.9 RG",
    "5 w",
    "4 w 1 J",
    "4 w 2 j",
    "4 w 1.1 M",
    "3 w [6 3] 0 d",
    "3 w [6 3] 2 d",
    "/Half gs",
    "/HalfStroke gs",
    "/Dark gs",
    "/Masked gs 1 0 0 rg",
    "/Pattern cs /Tiles scn",
    "/Pattern CS /Tiles SCN 6 w",
    "BT /Font 20 Tf ET",
    "BT 1 Tr ET",
    "BT 150 Tz ET",
    "BT 3 Tc ET",
    "BT 7 Tw ET",
    "BT 4 Ts ET",
    "BT 6 TL ET",
    "10 10 30 30 re W n",
    "10.5 10 30 30 re W n",
    "30 30 m 50 5 l 5 5 l h W n",
    "2 0 0 2 0 0 cm",
    "1 0 0 1 7 3 cm",
    "1 0 0 1 7.25 3 cm",
    "0.8 0.6 -0.6 0.8 20 0 cm",
    "-1 0 0 1 60 0 cm",
];

const RESOURCES: &str = "/XObject << /F 100 0 R >> /Font << /Font 110 0 R >> \
    /ColorSpace << /Space /DeviceGray >> /Pattern << /Tiles 120 0 R >> \
    /ExtGState << /Half << /ca 0.5 >> /HalfStroke << /CA 0.5 >> /Dark << /BM /Multiply >> \
    /Own << /ca 0.9 >> /Masked << /SMask << /S /Alpha /G 130 0 R >> >> >>";

fn objects(entries: &str, recorded: bool) -> Vec<(u32, Vec<u8>)> {
    let tile = "/PatternType 1 /PaintType 1 /TilingType 1 /BBox [0 0 5 5] /XStep 5 /YStep 5 \
                /Resources << >>";
    vec![
        (100, form(entries, SENSITIVE, recorded)),
        (
            110,
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
        ),
        (120, stream(tile, b"1 0 1 rg 0 0 2 3 re f")),
        (
            130,
            stream(
                "/Subtype /Form /BBox [0 0 100 100] /Group << /S /Transparency >>",
                b"10 10 30 40 re f",
            ),
        ),
    ]
}

#[test]
fn recorded_forms_follow_every_inherited_state() {
    let own = format!("/Resources << {RESOURCES} >>");
    for entries in [
        "",
        &own,
        "/Matrix [0.9 0 0.1 1 2 1]",
        "/Group << /S /Transparency >>",
    ] {
        // Each state on a page of its own, and then all of them on the same page, twice.
        let draw = |state: &&str| format!("q BT /Font 12 Tf ET {state} /F Do Q\n");
        let mut pages: Vec<String> = STATES.iter().map(draw).collect();
        let usual = draw(&STATES[0]);
        pages.push(STATES.iter().map(|s| draw(s) + &usual).collect());
        let background = "q 0.9 0.8 1 rg 0 0 100 100 re f Q ";
        let pages = pages
            .into_iter()
            .map(|c| (format!("{background}{c}"), RESOURCES.to_owned()));
        let pages: Vec<_> = pages.collect();

        let recorded = document(&pages, &objects(entries, true));
        let direct = document(&pages, &objects(entries, false));
        // The usual state goes before and after each of the others.
        let order: Vec<_> = (0..pages.len())
            .flat_map(|n| [(0, 100), (n, 100), (n, 100)])
            .collect();
        let expected: Vec<Page> = (0..pages.len())
            .map(|n| plain(render_page_with_warnings(&direct, n, 100)))
            .collect();
        for (page, &(n, _)) in in_session(&recorded, &order).iter().zip(&order) {
            // Forms with problems are not recorded.
            assert_eq!(page.1, Vec::<String>::new(), "{entries}, state {n}");
            assert!(
                page.0 == expected[n].0,
                "{entries}, state {n}: {}",
                pages[n].0
            );
        }
        // The states are there to make a difference.
        let same = (1..expected.len())
            .filter(|n| expected[*n].0 == expected[0].0)
            .count();
        assert!(same <= 1, "{same} states have no effect with {entries}");
    }
}

#[test]
fn recorded_forms_keep_their_lines_together() {
    // Lines side by side, before, in and after the form.
    let line = |y: u32| format!("5 {y} m 55 {y} l S ");
    let lines = |from: u32, to: u32| (from..to).map(line).collect::<String>();
    let content = format!("{} /F Do {}", lines(5, 10), lines(20, 25));
    let page = (content, RESOURCES.to_owned());
    let doc = |recorded| {
        let form = form("/Resources << >>", &lines(10, 20), recorded);
        document(&[page.clone(), page.clone()], &[(100, form)])
    };
    let (recorded, plain_doc) = (doc(true), doc(false));
    let pages = in_session(&recorded, &[(0, 100), (1, 100), (0, 100)]);
    assert!(pages.iter().all(|p| *p == pages[0]));
    let expected = in_session(&plain_doc, &[(0, 100)]);
    for (y, x) in (0..100).flat_map(|y| (0..100).map(move |x| (y, x))) {
        let at = (y * 100 + x) * 3;
        // What is recorded has nothing to do with the lines around it.
        let is_end = [9, 19].contains(&(99 - y));
        assert!(
            is_end || pages[0].0[at] == expected[0].0[at],
            "pixel ({x}, {y})"
        );
    }
    assert_eq!(expected[0].0[(99 - 15) * 300 + 90], 0);
}

#[test]
fn pages_do_not_depend_on_the_ones_before() {
    // The same names mean something else on every page, and the form has no resources.
    let page = |shade: f64, width: u32| {
        let state = format!("/Own << /ca {shade} /LW {width} >>");
        (
            format!("BT /Font 9 Tf ET {shade} 0 0 rg /F Do 1 0 0 1 30 30 cm /F Do"),
            RESOURCES.replace("/Own << /ca 0.9 >>", &state),
        )
    };
    let pages = [page(0.2, 1), page(0.4, 5), page(0.2, 1), page(0.9, 3)];
    let doc = document(&pages, &objects("", true));
    let mut requests: Vec<(usize, u32)> = Vec::new();
    for side in [100, 37, 250, 100] {
        requests.extend((0..pages.len()).map(|n| (n, side)));
        requests.extend((0..pages.len()).rev().map(|n| (n, side)));
    }
    for (page, (n, side)) in in_session(&doc, &requests).iter().zip(&requests) {
        let alone = plain(render_page_with_warnings(&doc, *n, *side));
        assert!(*page == alone, "page {n}, side {side}");
    }
}

#[test]
fn names_mean_what_the_page_says() {
    // Only the resources of the page change, and not all of them.
    let content = "BT /Font 9 Tf ET /F Do".to_owned();
    let light = RESOURCES.replace("/Own << /ca 0.9 >>", "/Own << /ca 0.1 >>");
    let color = RESOURCES.replace(
        "/Space /DeviceGray",
        "/Space [/Indexed /DeviceRGB 1 <00FF00FF0000>]",
    );
    let pages = [RESOURCES.to_owned(), light, color].map(|r| (content.clone(), r));
    let doc = document(&pages, &objects("", true));
    let alone: Vec<Page> = (0..3)
        .map(|n| plain(render_page_with_warnings(&doc, n, 100)))
        .collect();
    assert!(alone[0] != alone[1] && alone[0] != alone[2] && alone[1] != alone[2]);
    let order = [0, 1, 2, 0, 2, 1, 0].map(|n| (n, 100));
    for (page, (n, _)) in in_session(&doc, &order).iter().zip(&order) {
        assert!(*page == alone[*n], "page {n}");
    }
}

#[test]
fn problems_are_reported_on_every_page() {
    let mut objects = objects("", true);
    objects[0] = (
        100,
        form("", "0 0 20 20 re f nonsense /None gs 9 9 5 5 re f", true),
    );
    let pages = vec![("/F Do /F Do".to_owned(), RESOURCES.to_owned()); 3];
    let doc = document(&pages, &objects);
    let rendered = in_session(&doc, &[(0, 100), (1, 100), (2, 100), (0, 100)]);
    let alone = plain(render_page_with_warnings(&doc, 0, 100));
    assert_eq!(alone.1.len(), 4, "{:?}", alone.1);
    for page in rendered {
        assert_eq!(page.1, alone.1);
    }
}

#[test]
fn a_page_that_fails_does_not_affect_the_rest() {
    let good = (
        "BT /Font 9 Tf ET 1 0 0 rg /F Do".to_owned(),
        RESOURCES.to_owned(),
    );
    let doc = document(&[good.clone(), good], &objects("", true));
    let pages = RenderSession::run(&doc, |session| {
        let first = plain(session.render_page(0, 100));
        assert!(session.render_page(7, 100).is_err());
        assert!(session.render_page(0, u32::MAX).is_err());
        [first, plain(session.render_page(1, 100))]
    })
    .unwrap();
    assert!(pages[0].1.is_empty() && pages[0] == pages[1]);
    assert!(pages[0] == plain(render_page_with_warnings(&doc, 0, 100)));
}

#[test]
fn shared_images_and_fonts_follow_each_page() {
    let image = |entries: &str, data: &[u8]| {
        let entries = format!("/Subtype /Image /Width 2 /Height 2 {entries}");
        stream(&entries, data)
    };
    let gray = "/ColorSpace /DeviceGray /BitsPerComponent 8";
    let objects = [
        (
            100,
            image("/ImageMask true /BitsPerComponent 1", &[0x40, 0x80]),
        ),
        (
            101,
            image(&format!("{gray} /SMask 102 0 R"), &[0, 60, 120, 180]),
        ),
        (102, image(gray, &[255, 128, 64, 0])),
        // Its colours are the ones that the resources of each page say.
        (
            103,
            image("/ColorSpace /Space /BitsPerComponent 8", &[0, 1, 1, 0]),
        ),
        (
            110,
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
        ),
    ];
    let states = [
        ("", "/DeviceGray"),
        ("1 0 0 rg", "[/Indexed /DeviceRGB 1 <00FF00FF0000>]"),
        ("0 0 1 rg /Half gs", "[/Indexed /DeviceGray 1 <4080>]"),
        ("/Dark gs", "[/Indexed /DeviceRGB 1 <0000FF00FFFF>]"),
        ("0 1 0 rg 0.5 0 0 2 3 -20 cm", "/DeviceGray"),
        ("0.9 0.4 -0.4 0.9 20 0 cm", "/DeviceGray"),
        ("10 10 m 90 20 l 40 90 l h W n", "/DeviceGray"),
        ("/Pattern cs /Tiles scn", "/DeviceGray"),
    ];
    let pages = states.iter().enumerate().map(|(i, (state, space))| {
        // The same font under another name and with another size.
        let content = format!(
            "0.9 1 0.8 rg 0 0 100 70 re f 0 g {state} q 30 0 0 30 5 5 cm /Mask Do Q \
             q 30 0 0 30 40 5 cm /Soft Do Q q 20 0 0 20 75 5 cm /Named Do Q \
             BT /Font{i} {} Tf 5 60 Td (abc) Tj ET",
            10 + 3 * (i % 3)
        );
        let resources = format!(
            "/XObject << /Mask 100 0 R /Soft 101 0 R /Named 103 0 R >> \
             /Font << /Font{i} 110 0 R >> /ColorSpace << /Space {space} >> \
             /ExtGState << /Half << /ca 0.5 >> /Dark << /BM /Multiply >> >> \
             /Pattern << /Tiles << /PatternType 2 /Shading << /ShadingType 2 /ColorSpace \
             /DeviceGray /Coords [0 0 100 0] /Function << /FunctionType 2 /Domain [0 1] /N 1 >> \
             >> >> >>"
        );
        (content, resources)
    });
    let pages: Vec<_> = pages.collect();
    let doc = document(&pages, &objects);
    let count = pages.len();
    let alone = |side: u32| -> Vec<Page> {
        (0..count)
            .map(|n| plain(render_page_with_warnings(&doc, n, side)))
            .collect()
    };
    let expected = [100, 170].map(|side| (side, alone(side)));
    for (_, pages) in &expected {
        for (n, page) in pages.iter().enumerate() {
            assert!(page.1.is_empty(), "{:?}", page.1);
            assert!(pages[..n].iter().all(|other| other.0 != page.0), "page {n}");
        }
    }
    // Forwards, backwards and jumping, with changes of size.
    let mut requests: Vec<(usize, usize)> = (0..count).map(|n| (n, 0)).collect();
    requests.extend((0..count).rev().map(|n| (n, 1)));
    requests.extend((0..4 * count).map(|i| (i * 3 % count, i % 2)));
    let asked: Vec<_> = requests.iter().map(|(n, s)| (*n, expected[*s].0)).collect();
    for (page, (n, side)) in in_session(&doc, &asked).iter().zip(&requests) {
        assert!(*page == expected[*side].1[*n], "page {n}");
    }
}

#[test]
fn recycled_pixmaps_match_fresh_renders() {
    let pages = [
        // Blank page
        (String::new(), String::new()),
        // Sparse page (many empty bands)
        ("1 0 0 rg 10 80 20 10 re f".into(), String::new()),
        // Dense multi-band page with curves and text
        (
            "0.2 0.4 0.8 rg 0 0 100 100 re f 1 1 0 rg 10 10 m 90 30 10 70 90 90 c f \
             0 g BT /F1 14 Tf 12 45 Td (Recycle!) Tj ET"
                .into(),
            "/Font << /F1 100 0 R >>".into(),
        ),
    ];
    let objects = [(
        100,
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
    )];
    let doc = document(&pages, &objects);
    let requests = [
        (2, 600),
        (0, 600),
        (1, 600),
        (2, 800),
        (1, 300),
        (0, 800),
        (2, 600),
    ];
    let expected: Vec<Page> = requests
        .iter()
        .map(|&(n, side)| plain(render_page_with_warnings(&doc, n, side)))
        .collect();
    let actual: Vec<Page> = RenderSession::run(&doc, |session| {
        requests
            .iter()
            .map(|&(n, side)| {
                let (page, warnings) = session.render_page(n, side).unwrap();
                let rgb = page.pixmap.rgb.clone();
                session.recycle_pixmap(page.pixmap);
                (rgb, warnings)
            })
            .collect()
    })
    .unwrap();
    for (i, (got, want)) in actual.iter().zip(&expected).enumerate() {
        assert_eq!(got, want, "request {i}: {:?}", requests[i]);
    }
}
