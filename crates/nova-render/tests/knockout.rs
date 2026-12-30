//! Text knockout (ISO 32000-1 §9.3.8 and §11.7.4.4).

mod support;

use support::*;

/// Red and blue with an opacity of one half over white, and one over the other.
const PINK: [u8; 3] = [255, 128, 128];
const PALE_BLUE: [u8; 3] = [128, 128, 255];
const PINK_TWICE: [u8; 3] = [255, 64, 64];
const BLUE_OVER_PINK: [u8; 3] = [128, 64, 191];

/// `H` is a square of 0.6 by 0.6, and each one starts 0.4 after the previous one. The parameters `T`
/// and `F` make things translucent, with text knockout and without it, and `O` opaque.
fn doc() -> Doc {
    Doc::new()
        .resources(
            "/Font << /F 10 0 R /G 20 0 R >> /ExtGState << /T << /ca .5 /CA .5 /TK true >> \
             /F << /ca .5 /CA .5 /TK false >> /O << /ca 1 /CA 1 >> /A << /ca .5 /CA .5 >> \
             /K << /TK true >> /N << /TK false >> /M << /BM /Multiply >> \
             /S << /ca .5 /CA .5 /AIS true >> /Z << /ca 0 >> \
             /L << /SMask << /Type /Mask /S /Luminosity /G 14 0 R >> >> >> \
             /Pattern << /P << /PatternType 2 /Shading << /ShadingType 2 /ColorSpace /DeviceRGB \
             /Coords [0 0 1 0] /Extend [true true] /Function << /FunctionType 2 /Domain [0 1] \
             /C0 [1 0 0] /C1 [1 0 0] /N 1 >> >> >> >> /XObject << /X 15 0 R /Y 16 0 R >>",
        )
        .object(
            10,
            "<< /Type /Font /Subtype /Type1 /BaseFont /T /FontDescriptor 11 0 R \
             /FirstChar 72 /LastChar 72 /Widths [400] >>",
        )
        .object(
            11,
            "<< /Type /FontDescriptor /FontName /T /Flags 32 /FontFile3 12 0 R >>",
        )
        .stream(12, "/Subtype /Type1C", compact_font(true))
        .stream(
            14,
            "/Subtype /Form /BBox [0 0 100 100] /Group << /S /Transparency /CS /DeviceGray >>",
            ".5 g 0 0 100 100 re f",
        )
        // Groups whose text is `TWO`, non-isolated, and one of them with knockout.
        .stream(
            15,
            "/Subtype /Form /BBox [0 0 100 100] /Group << /S /Transparency /K true >> \
             /Resources << /Font << /F 10 0 R >> /ExtGState << /A << /ca .5 >> >> \
             /XObject << /Y 16 0 R >> >>",
            "0 1 0 rg 0 0 100 100 re f /Y Do",
        )
        .stream(
            16,
            "/Subtype /Form /BBox [0 0 100 100] /Group << /S /Transparency >> \
             /Resources << /Font << /F 10 0 R >> /ExtGState << /A << /ca .5 >> >> >>",
            format!("/A gs {TWO}"),
        )
        .object(
            20,
            "<< /Type /Font /Subtype /Type3 /FontBBox [0 0 600 600] \
             /FontMatrix [0.001 0 0 0.001 0 0] /FirstChar 97 /LastChar 98 /Widths [400 400] \
             /Encoding << /Differences [97 /stencil /own] >> \
             /CharProcs << /stencil 21 0 R /own 22 0 R >> /Resources << >> >>",
        )
        .stream(21, "", "400 0 0 0 600 600 d1 0 0 600 600 re f")
        // Its upper half has two objects.
        .stream(
            22,
            "",
            "400 0 d0 0 0 1 rg 0 0 600 600 re f 1 0 0 rg 0 300 600 300 re f",
        )
}

/// A red square and a blue one over its right third: from 10 to 40, and from 30 to 60.
const TWO: &str = "BT /F 50 Tf 10 10 Td 1 0 0 rg (H) Tj 0 0 1 rg (H) Tj ET";
const LEFT: (u32, u32) = (20, 25);
const BOTH: (u32, u32) = (35, 25);
const RIGHT: (u32, u32) = (50, 25);

#[test]
fn glyphs_of_a_text_object_do_not_add_up() {
    let doc = doc();
    for shown in [
        "(HH) Tj",
        "(H) Tj (H) Tj",
        "[(H) (H)] TJ",
        "[(H) 200 (H)] TJ",
        "(H) Tj T* 20 0 Td (H) '",
        "(H) Tj 1 0 0 1 30 10 Tm (H) Tj",
        // The glyphs are as large as before, but closer.
        "-10 Tc (HHH) Tj",
        // In different directions.
        "(H) Tj -1 0 0 1 60 10 Tm (H) Tj",
    ] {
        for (params, both) in [("/T", PINK), ("/A", PINK), ("/F", PINK_TWICE)] {
            let picture = doc.render(format!(
                "{params} gs 1 0 0 rg BT /F 50 Tf 10 10 Td {shown} ET"
            ));
            let both = if shown.starts_with("-10") && params == "/F" {
                // All three are there.
                [255, 32, 32]
            } else {
                both
            };
            picture.check((15, 25), PINK, 1);
            picture.check(BOTH, both, 1);
            picture.check((70, 25), WHITE, 0);
        }
    }
    // Two text objects are two objects, and so are strings out of them.
    let one = "1 0 0 1 10 10 Tm (H) Tj";
    let picture = doc.render(format!(
        "/T gs 1 0 0 rg BT /F 50 Tf {one} ET BT 1 0 0 1 30 10 Tm (H) Tj ET"
    ));
    picture.check(BOTH, PINK_TWICE, 1);
    let picture = doc.render("/T gs 1 0 0 rg BT /F 50 Tf 10 10 Td ET (HH) Tj (H) Tj");
    picture.check(BOTH, PINK, 1);
    picture.check((55, 25), PINK_TWICE, 1);
}

#[test]
fn the_last_glyph_is_composited_with_what_is_below_the_text() {
    let doc = doc();
    let picture = doc.render(format!("/T gs {TWO}"));
    picture.check(LEFT, PINK, 1);
    picture.check(BOTH, PALE_BLUE, 1);
    picture.check(RIGHT, PALE_BLUE, 1);
    doc.render(format!("/F gs {TWO}"))
        .check(BOTH, BLUE_OVER_PINK, 1);

    let below = "0 1 0 rg 0 0 100 100 re f";
    let picture = doc.render(format!("{below} /T gs {TWO}"));
    picture.check(LEFT, [128, 128, 0], 1);
    picture.check(BOTH, [0, 128, 128], 1);
    picture.check(RIGHT, [0, 128, 128], 1);
    picture.check((80, 80), GREEN, 0);
    doc.render(format!("{below} /F gs {TWO}"))
        .check(BOTH, [64, 64, 128], 1);

    // A glyph that cannot be seen hides the previous ones too.
    let picture = doc.render(format!(
        "{below} BT /F 50 Tf 10 10 Td 1 0 0 rg (H) Tj /Z gs (H) Tj ET"
    ));
    picture.check(LEFT, RED, 1);
    picture.check(BOTH, GREEN, 1);
}

#[test]
fn blend_modes_see_what_is_below_the_text() {
    let content = |params: &str| {
        format!(
            "1 1 0 rg 0 0 100 100 re f {params} gs /M gs BT /F 50 Tf 10 10 Td 0 1 1 rg (H) Tj \
             1 0 1 rg (H) Tj ET"
        )
    };
    let picture = doc().render(content("/K"));
    picture.check(LEFT, GREEN, 0);
    picture.check(BOTH, RED, 0);
    picture.check(RIGHT, RED, 0);
    let picture = doc().render(content("/N"));
    picture.check(LEFT, GREEN, 0);
    picture.check(BOTH, BLACK, 0);
}

#[test]
fn soft_masks_and_patterns() {
    let doc = doc();
    for (params, both) in [("/K", PALE_BLUE), ("/N", BLUE_OVER_PINK)] {
        let picture = doc.render(format!("{params} gs /L gs {TWO}"));
        picture.check(LEFT, PINK, 2);
        picture.check(BOTH, both, 2);
    }
    for (params, both) in [("/T", PINK), ("/F", PINK_TWICE)] {
        let picture = doc.render(format!(
            "{params} gs /Pattern cs /P scn BT /F 50 Tf 10 10 Td (HH) Tj ET"
        ));
        picture.check(LEFT, PINK, 1);
        picture.check(BOTH, both, 1);
    }
    // With a pattern and a colour there have to be two objects in the group.
    let text = "/T gs BT /F 50 Tf 10 10 Td 0 0 1 rg (H) Tj /Pattern cs /P scn (H) Tj ET";
    let picture = doc.render(text);
    picture.check(LEFT, PALE_BLUE, 1);
    picture.check(BOTH, PINK, 1);
    // Alpha that is shape knocks out in the same proportion.
    doc.render("/S gs 1 0 0 rg BT /F 50 Tf 10 10 Td (HH) Tj ET")
        .check(BOTH, PINK_TWICE, 1);
}

#[test]
fn a_glyph_hides_the_strokes_of_the_previous_ones() {
    let doc = doc();
    let text = "4 w 1 0 0 rg 0 0 1 RG BT /F 50 Tf 2 Tr 10 10 Td (HH) Tj ET";
    let picture = doc.render(format!("/T gs {text}"));
    picture.check(LEFT, PINK, 1);
    // The left side of the second one, over the interior of the first one.
    picture.check((30, 25), PALE_BLUE, 1);
    // The right side of the first one, below the interior of the second one.
    picture.check((40, 25), PINK, 1);
    picture.check((60, 25), PALE_BLUE, 1);
    // Without knockout it is only the fill and the stroke of each glyph that do not add up.
    let picture = doc.render(format!("/F gs {text}"));
    picture.check((10, 25), PALE_BLUE, 1);
    picture.check((30, 25), BLUE_OVER_PINK, 1);
    picture.check((40, 25), [191, 64, 128], 1);

    // Strokes alone.
    let text = "8 w 1 0 0 RG BT /F 50 Tf 1 Tr 10 10 Td (HH) Tj ET";
    for (params, crossed) in [("/T", PINK), ("/F", PINK_TWICE)] {
        let picture = doc.render(format!("{params} gs {text}"));
        picture.check(LEFT, WHITE, 0);
        picture.check((30, 25), PINK, 1);
        picture.check((30, 40), crossed, 1);
    }
}

#[test]
fn parameters_may_change_inside_of_the_text() {
    let doc = doc();
    let text = |start: &str, first: &str, second: &str, end: &str| {
        format!(
            "{start} BT /F 50 Tf 10 10 Td {first} 1 0 0 rg (H) Tj {second} 0 0 1 rg (H) Tj {end}"
        )
    };
    for (content, left, both, right) in [
        // Opaque text below the first that is not.
        (text("", "", "/A gs", "ET"), RED, PALE_BLUE, PALE_BLUE),
        (
            text("/N gs", "", "/A gs", "ET"),
            RED,
            [128, 0, 128],
            PALE_BLUE,
        ),
        (text("", "/A gs", "/O gs", "ET"), PINK, BLUE, BLUE),
        (
            text("/T gs", "/O gs", "/A gs", "ET"),
            RED,
            PALE_BLUE,
            PALE_BLUE,
        ),
        // Text knockout is that of the start, whatever comes later.
        (text("/T gs", "/N gs", "", "ET"), PINK, PALE_BLUE, PALE_BLUE),
        (
            text("/F gs", "/K gs", "", "ET"),
            PINK,
            BLUE_OVER_PINK,
            PALE_BLUE,
        ),
        (text("", "/F gs", "/K gs", "ET"), PINK, PALE_BLUE, PALE_BLUE),
        // States are saved around the text and inside of it.
        (format!("q /F gs Q /A gs {TWO}"), PINK, PALE_BLUE, PALE_BLUE),
        (
            format!("q /F gs q /T gs Q {TWO} Q"),
            PINK,
            BLUE_OVER_PINK,
            PALE_BLUE,
        ),
        // The text matrix is part of the state here, so the second one goes over the first one.
        (
            text("/A gs", "q /O gs", "Q 20 0 Td", "ET"),
            RED,
            PALE_BLUE,
            PALE_BLUE,
        ),
        // Without its end, or with another start.
        (text("/T gs", "", "", ""), PINK, PALE_BLUE, PALE_BLUE),
        (
            text("/T gs", "", "BT 30 10 Td", "ET"),
            PINK,
            BLUE_OVER_PINK,
            PALE_BLUE,
        ),
        (
            text("", "", "BT 30 10 Td /A gs", ""),
            RED,
            [128, 0, 128],
            PALE_BLUE,
        ),
    ] {
        let picture = doc.render(&content);
        for (at, expected) in [(LEFT, left), (BOTH, both), (RIGHT, right)] {
            let found = picture.at(at.0, at.1);
            let differs = |(a, b): (&u8, u8)| a.abs_diff(b) > 1;
            assert!(
                !found.iter().zip(expected).any(differs),
                "{content}: {found:?} at {at:?} instead of {expected:?}"
            );
        }
    }
}

#[test]
fn what_is_painted_among_the_text_keeps_its_place() {
    // It is not allowed there, but it happens.
    let content = "/T gs BT /F 50 Tf 10 10 Td 1 0 0 rg (H) Tj /O gs 0 1 0 rg 0 0 100 100 re f \
                   /A gs 0 0 1 rg (H) Tj ET";
    let picture = doc().render(content);
    picture.check(LEFT, GREEN, 0);
    picture.check(BOTH, [0, 128, 128], 1);
}

#[test]
fn text_that_clips_is_painted_before() {
    let doc = doc();
    let after = "/O gs 0 1 0 rg 0 0 100 20 re f";
    for (params, both) in [("/T", PINK), ("/F", PINK_TWICE)] {
        for mode in 4..8 {
            let text = format!(
                "{params} gs 1 0 0 rg 1 0 0 RG BT /F 50 Tf {mode} Tr 10 10 Td (H) Tj (H) Tj ET"
            );
            let picture = doc.render(format!("{text} {after}"));
            let (left, both) = match mode {
                4 | 6 => (PINK, both),
                _ => (WHITE, WHITE),
            };
            picture.check(LEFT, left, 1);
            picture.check(BOTH, both, 1);
            // The clip is that of all the glyphs, and only once.
            for x in [15, 35, 55] {
                picture.check((x, 15), GREEN, 0);
            }
            picture.check((5, 15), WHITE, 0);
            picture.check((70, 15), WHITE, 0);
        }
    }
    // The clip does not apply to the text that makes it, not even to the strings that wait.
    let picture = doc.render(format!(
        "/T gs 1 0 0 rg BT /F 50 Tf 0 Tr 10 50 Td (H) Tj 7 Tr 0 -40 Td (H) Tj ET {after}"
    ));
    picture.check((20, 65), PINK, 1);
    picture.check((20, 15), GREEN, 0);
    picture.check((60, 15), WHITE, 0);
}

#[test]
fn type_3_glyphs_are_elements() {
    let doc = doc();
    let show = |params: &str, text: &str| {
        doc.render(format!(
            "{params} gs 1 0 0 rg BT /G 50 Tf 10 10 Td {text} ET"
        ))
    };
    show("/T", "(aa) Tj").check(BOTH, PINK, 1);
    show("/F", "(aa) Tj").check(BOTH, PINK_TWICE, 1);
    // The objects of a glyph are composited with each other, but not with those of other glyphs.
    let picture = show("/T", "(ab) Tj");
    picture.check((35, 15), PALE_BLUE, 1);
    picture.check((35, 35), [191, 64, 128], 1);
    picture.check((50, 35), [191, 64, 128], 1);
    let picture = show("/F", "(ab) Tj");
    picture.check((35, 15), BLUE_OVER_PINK, 1);
    // With glyphs of other fonts.
    let picture = show("/T", "0 0 1 rg (a) Tj /F 50 Tf 1 0 0 rg (H) Tj");
    picture.check(LEFT, PALE_BLUE, 1);
    picture.check(BOTH, PINK, 1);
}

#[test]
fn text_inside_of_groups() {
    let doc = doc();
    // An ordinary group, which has its own initial opacity but the same text knockout.
    doc.render("/Y Do").check(BOTH, PALE_BLUE, 1);
    doc.render("/N gs /Y Do").check(BOTH, BLUE_OVER_PINK, 1);
    // The same one as an element of a knockout group, where the green rectangle goes away.
    let picture = doc.render("/X Do");
    picture.check((80, 80), GREEN, 0);
    picture.check(LEFT, PINK, 1);
    picture.check(BOTH, PALE_BLUE, 1);
    doc.render("/N gs /X Do").check(BOTH, BLUE_OVER_PINK, 1);
    // Directly on a knockout group each glyph hides the others anyway.
    let page = doc.page("/Group << /S /Transparency /K true >>");
    for params in ["/T", "/F"] {
        let picture = page.render(format!("{params} gs {TWO}"));
        picture.check(LEFT, PINK, 1);
        picture.check(BOTH, PALE_BLUE, 1);
    }
}

#[test]
fn opaque_text_is_the_same_if_it_waits() {
    let doc = doc();
    let text = |before: &str, inside: &str| {
        format!(
            "{before} 1 0 0 rg BT /F 17.3 Tf 3.1 9.7 Td -1 Tc (HHH) Tj {inside} 0 0 1 rg [(H) 77 (HH)] TJ \
             1 Tr (HH) Tj 0 Tr .02 Ts 5 13 Td /F .9 Tf (HHHHHH) Tj ET"
        )
    };
    let plain = doc.render(text("", ""));
    for (before, inside) in [
        ("", "/O gs"),
        ("/N gs", "/O gs"),
        ("", "/K gs"),
        ("/N gs", ""),
    ] {
        let picture = doc.render(text(before, inside));
        assert!(
            picture.0.pixmap.rgb == plain.0.pixmap.rgb,
            "{before} {inside}"
        );
    }
}

#[test]
fn long_content_knocks_out_the_same() {
    let doc = doc();
    // Enough opaque things to run ahead, up to a text object that may end up being translucent.
    let squares: String = (0..60)
        .map(|i| format!("{i} 80 1 1 re f BT /F 9 Tf {i} 60 Td (HH) Tj ET\n"))
        .collect();
    let texts = [
        "BT /F 50 Tf 10 10 Td 1 0 0 rg (H) Tj /A gs 0 0 1 rg (H) Tj ET /O gs",
        "BT /F 50 Tf 10 10 Td 1 0 0 rg (H) Tj 0 0 1 rg (H) Tj ET /A gs",
        "/A gs BT /F 50 Tf 10 10 Td 1 0 0 rg (H) Tj /O gs 0 0 1 rg (H) Tj 0 g",
        "q /N gs BT /F 50 Tf 10 10 Td 1 0 0 rg (H) Tj /A gs 0 0 1 rg (H) Tj ET Q",
    ];
    for text in texts {
        let whole = format!("{squares}{text} ET {squares}");
        let expected = doc.render(&whole);
        // Where each piece of content ends changes with the length of what comes before.
        for shift in [0, 1000, 3000] {
            let filler = "0 0 0 rg 0 0 1 1 re f 1 1 1 rg 0 0 1 1 re f 0 g\n".repeat(13_000);
            let content = format!("{filler}{}{whole}", " ".repeat(shift));
            let long = doc.render(content);
            for at in [LEFT, BOTH, RIGHT, (30, 80), (30, 62)] {
                assert_eq!(
                    long.at(at.0, at.1),
                    expected.at(at.0, at.1),
                    "{text} {at:?}"
                );
            }
        }
        let content = format!("{squares}{text} ").repeat(200);
        assert!(content.len() > 256 << 10);
        let long = doc.render(content);
        long.check((80, 40), WHITE, 0);
    }
}
