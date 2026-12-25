//! `/ICCBased` spaces give the colours of their profiles (ISO 32000-1 §8.6.5.5).

mod support;

use support::*;

const SRGB: [[f64; 3]; 3] = [
    [0.4360, 0.2225, 0.0139],
    [0.3851, 0.7169, 0.0971],
    [0.1431, 0.0606, 0.7139],
];
/// Adobe RGB (1998), whose green is out of reach of sRGB.
const WIDE: [[f64; 3]; 3] = [
    [0.6097, 0.3111, 0.0195],
    [0.2053, 0.6257, 0.0609],
    [0.1492, 0.0632, 0.7446],
];

fn number(v: f64) -> [u8; 4] {
    ((v * 65536.0).round() as i32).to_be_bytes()
}

/// Tone curve given by its exponent, in units of 1/256.
fn gamma(units: u16) -> Vec<u8> {
    [
        &b"curv\0\0\0\0\0\0\0\x01"[..],
        &units.to_be_bytes(),
        &[0, 0],
    ]
    .concat()
}

/// The curve of sRGB as a function.
fn srgb_curve() -> Vec<u8> {
    let values = [2.4, 1.0 / 1.055, 0.055 / 1.055, 1.0 / 12.92, 0.04045];
    [&b"para\0\0\0\0\0\x03\0\0"[..], &values.map(number).concat()].concat()
}

fn profile(space: &[u8; 4], tags: &[(&[u8; 4], Vec<u8>)]) -> Vec<u8> {
    let mut out = vec![0u8; 128];
    out[16..20].copy_from_slice(space);
    out[20..24].copy_from_slice(b"XYZ ");
    out[36..40].copy_from_slice(b"acsp");
    out.extend((tags.len() as u32).to_be_bytes());
    let mut at = out.len() + tags.len() * 12;
    for (name, value) in tags {
        out.extend(*name);
        out.extend((at as u32).to_be_bytes());
        out.extend((value.len() as u32).to_be_bytes());
        at += value.len();
    }
    tags.iter().for_each(|(_, value)| out.extend(value));
    out
}

fn rgb(primaries: [[f64; 3]; 3], curve: Vec<u8>) -> Vec<u8> {
    let [r, g, b] = primaries.map(|v| [&b"XYZ \0\0\0\0"[..], &v.map(number).concat()].concat());
    profile(
        b"RGB ",
        &[
            (b"rXYZ", r),
            (b"gXYZ", g),
            (b"bXYZ", b),
            (b"rTRC", curve.clone()),
            (b"gTRC", curve.clone()),
            (b"bTRC", curve),
        ],
    )
}

fn doc(components: u32, profile: Vec<u8>) -> Doc {
    Doc::new()
        .resources("/ColorSpace << /Icc [/ICCBased 10 0 R] >> /XObject << /Im 11 0 R >>")
        .stream(10, &format!("/N {components}"), profile)
}

fn fill(doc: &Doc, color: &str) -> [u8; 3] {
    doc.render(format!("/Icc cs {color} 0 0 100 100 re f"))
        .at(50, 50)
}

#[track_caller]
fn assert_close(found: [u8; 3], expected: [u8; 3], tolerance: u8) {
    let close = found.iter().zip(expected);
    assert!(
        close.into_iter().all(|(a, b)| a.abs_diff(b) <= tolerance),
        "{found:?} instead of {expected:?}"
    );
}

#[test]
fn profile_of_srgb_changes_nothing() {
    let doc = doc(3, rgb(SRGB, srgb_curve()));
    assert_eq!(fill(&doc, "0.2 0.6 1 sc"), [51, 153, 255]);
    assert_eq!(fill(&doc, "0.02 0.5 0 sc"), [5, 128, 0]);
}

#[test]
fn profile_with_linear_light() {
    let linear = doc(3, rgb(SRGB, gamma(256)));
    assert_close(fill(&linear, "0.5 0.5 0.5 sc"), [188; 3], 1);
    assert_close(fill(&linear, "1 0.214 0 sc"), [255, 128, 0], 1);
    let gray = profile(b"GRAY", &[(b"kTRC", gamma(256))]);
    assert_close(fill(&doc(1, gray), "0.5 sc"), [188; 3], 1);
}

#[test]
fn initial_colour_is_black_whatever_the_profile() {
    let curve = [&b"curv\0\0\0\0\0\0\0\x03"[..], &[0, 0, 0x20, 0, 0xff, 0xff]].concat();
    for (components, profile) in [
        (3, rgb(WIDE, gamma(563))),
        (3, rgb(WIDE, srgb_curve())),
        (3, rgb(WIDE, curve.clone())),
        (1, profile(b"GRAY", &[(b"kTRC", curve)])),
    ] {
        assert_eq!(fill(&doc(components, profile), ""), BLACK);
    }
}

#[test]
fn images_and_vector_graphics_agree() {
    let samples = [[0u8, 0, 0], [255, 255, 255], [128, 60, 200], [30, 220, 90]];
    let table: Vec<u8> = (0..=64u32)
        .flat_map(|i| ((i * i * 65535 / 4096) as u16).to_be_bytes())
        .collect();
    let table = [&b"curv\0\0\0\0\0\0\0\x41"[..], &table].concat();
    for (name, curve) in [
        ("gamma", gamma(563)),
        ("function", srgb_curve()),
        ("table", table),
    ] {
        let image = "/Type /XObject /Subtype /Image /Width 4 /Height 1 /BitsPerComponent 8";
        let doc = doc(3, rgb(WIDE, curve)).stream(
            11,
            &format!("{image} /ColorSpace [/ICCBased 10 0 R]"),
            samples.concat(),
        );
        let picture = doc.render("100 0 0 100 0 0 cm /Im Do");
        for (i, sample) in samples.iter().enumerate() {
            let color = sample.map(|v| (f64::from(v) / 255.0).to_string()).join(" ");
            let drawn = picture.at(12 + 25 * i as u32, 50);
            let filled = fill(&doc, &format!("{color} sc"));
            for (a, b) in drawn.iter().zip(filled) {
                assert!(
                    a.abs_diff(b) <= 3,
                    "{name} {sample:?}: {drawn:?} {filled:?}"
                );
            }
            // A wider gamut makes colours more saturated in sRGB.
            let spread = |c: &[u8; 3]| c.iter().max().unwrap() - c.iter().min().unwrap();
            assert!(spread(&drawn) >= spread(sample), "{name} {drawn:?}");
        }
        assert_eq!(picture.at(12, 50), BLACK);
        assert_close(picture.at(37, 50), WHITE, 1);
    }
}

#[test]
fn the_alternate_stands_for_profiles_that_cannot_be_used() {
    let good = rgb(WIDE, gamma(256));
    let mut lut = good.clone();
    lut[132..136].copy_from_slice(b"A2B0"); // a primary is missing
    let cmyk = profile(b"CMYK", &[(b"A2B0", vec![0; 64])]);
    for profile in [good[..200].to_vec(), lut, cmyk, vec![b'x'; 300]] {
        let doc = Doc::new()
            .resources("/ColorSpace << /Icc [/ICCBased 10 0 R] >>")
            .stream(10, "/N 3 /Alternate /DeviceRGB", profile);
        assert_eq!(fill(&doc, "0.2 0.6 1 sc"), [51, 153, 255]);
    }
}
