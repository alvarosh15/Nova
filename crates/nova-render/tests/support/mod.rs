//! Synthetic one-page documents for the integration tests.
//!
//! The page measures 100 by 100 units and is rendered with one pixel per unit.

#![allow(dead_code)]

use nova_core::Budget;
use nova_parse::PdfDoc;
use nova_render::{CodecStreamDecoder, NovaResult, RenderedPage, render_page_with_warnings};
use std::sync::Arc;

pub(crate) const SIDE: u32 = 100;

/// Object numbers from 1 to 4 are taken by the catalog, the page tree, the page and its content.
#[derive(Clone, Default)]
pub(crate) struct Doc {
    catalog: String,
    page: String,
    resources: String,
    media_box: Option<String>,
    objects: Vec<(u32, Vec<u8>)>,
}

impl Doc {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Adds entries to the catalog.
    pub(crate) fn catalog(mut self, entries: &str) -> Self {
        self.catalog.push_str(entries);
        self
    }

    /// Adds entries to the page.
    pub(crate) fn page(mut self, entries: &str) -> Self {
        self.page.push_str(entries);
        self
    }

    pub(crate) fn media_box(mut self, media_box: &str) -> Self {
        self.media_box = Some(media_box.into());
        self
    }

    /// Adds entries to the resources of the page.
    pub(crate) fn resources(mut self, entries: &str) -> Self {
        self.resources.push_str(entries);
        self
    }

    pub(crate) fn object(mut self, number: u32, body: &str) -> Self {
        self.objects.push((number, body.into()));
        self
    }

    pub(crate) fn stream(mut self, number: u32, entries: &str, data: impl AsRef<[u8]>) -> Self {
        self.objects.push((number, stream(entries, data.as_ref())));
        self
    }

    pub(crate) fn bytes(&self, content: impl AsRef<[u8]>) -> Vec<u8> {
        self.with_content(stream("", content.as_ref()))
    }

    /// File whose content stream is the given object body.
    pub(crate) fn with_content(&self, content: Vec<u8>) -> Vec<u8> {
        let media_box = self.media_box.as_deref().unwrap_or("[0 0 100 100]");
        let page = format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox {media_box} /Contents 4 0 R {} /Resources << {} >> >>",
            self.page, self.resources
        );
        let mut objects = vec![
            (
                1,
                format!("<< /Type /Catalog /Pages 2 0 R {} >>", self.catalog).into_bytes(),
            ),
            (2, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
            (3, page.into_bytes()),
            (4, content),
        ];
        objects.extend(self.objects.iter().cloned());

        let mut out = b"%PDF-1.7\n".to_vec();
        let mut table = String::from("xref\n0 1\n0000000000 65535 f \n");
        let mut size = 0;
        for (number, body) in objects {
            table.push_str(&format!("{number} 1\n{:010} 00000 n \n", out.len()));
            out.extend(format!("{number} 0 obj\n").bytes());
            out.extend(body);
            out.extend(b"\nendobj\n");
            size = size.max(number + 1);
        }
        let start = out.len();
        out.extend(table.bytes());
        let trailer =
            format!("trailer\n<< /Size {size} /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n");
        out.extend(trailer.bytes());
        out
    }

    /// Renders content that must not produce any warning.
    #[track_caller]
    pub(crate) fn render(&self, content: impl AsRef<[u8]>) -> Picture {
        let (page, warnings) = render(self.bytes(content)).expect("the page must render");
        assert_eq!(warnings, Vec::<String>::new());
        Picture(page)
    }

    /// Renders content that has something wrong, and returns the warnings too.
    #[track_caller]
    pub(crate) fn render_damaged(&self, content: impl AsRef<[u8]>) -> (Picture, Vec<String>) {
        let (page, warnings) = render(self.bytes(content)).expect("the page must render");
        assert!(!warnings.is_empty(), "expected a warning");
        (Picture(page), warnings)
    }
}

pub(crate) fn stream(entries: &str, data: &[u8]) -> Vec<u8> {
    let mut out = format!("<< {entries} /Length {} >>\nstream\n", data.len()).into_bytes();
    out.extend(data);
    out.extend(b"\nendstream");
    out
}

pub(crate) fn render(file: Vec<u8>) -> NovaResult<(RenderedPage, Vec<String>)> {
    render_within(file, Budget::default())
}

pub(crate) fn render_within(
    file: Vec<u8>,
    budget: Budget,
) -> NovaResult<(RenderedPage, Vec<String>)> {
    let doc = PdfDoc::from_bytes(file, Arc::new(CodecStreamDecoder), budget)?;
    render_page_with_warnings(&doc, 0, SIDE)
}

/// Gray JPEG image of `blocks` by `blocks` blocks of 8 by 8 samples, with very dark and very light
/// columns in turn: 198, 0, 255, 0, 255, 0, 255 and 58. Their mean, 128, is not in any of them.
pub(crate) fn striped_jpeg(blocks: u16) -> Vec<u8> {
    let mut out = vec![0xFF, 0xD8, 0xFF, 0xDB, 0, 67, 0];
    out.extend([255; 64]);
    let [high, low] = (blocks * 8).to_be_bytes();
    out.extend([0xFF, 0xC0, 0, 11, 8, high, low, high, low, 1, 1, 0x11, 0]);
    // Codes: 0 for a mean without changes; 00, 01 and 10 for 16 zeros, for 11 zeros and a
    // coefficient of 4 bits, and for the end of the block.
    out.extend([0xFF, 0xC4, 0, 20, 0x00, 1]);
    out.extend([0; 16]);
    out.extend([0xFF, 0xC4, 0, 22, 0x10, 0, 3]);
    out.extend([0; 14]);
    out.extend([0xF0, 0xB4, 0x00]);
    out.extend([0xFF, 0xDA, 0, 8, 1, 1, 0, 0, 63, 0]);
    // The highest horizontal frequency is 8 times 255.
    let block = [0, 0, 0, 0, 1, 1, 0, 0, 0, 1, 0];
    let mut bits = block.repeat(usize::from(blocks) * usize::from(blocks));
    bits.resize(bits.len().next_multiple_of(8), 1);
    for byte in bits.chunks(8) {
        out.push(byte.iter().fold(0, |n, bit| n << 1 | bit));
    }
    out.extend([0xFF, 0xD9]);
    out
}

/// Font program with a single glyph, a square of 600 by 600 units, called `zz` or `H`.
pub(crate) fn compact_font(standard_name: bool) -> Vec<u8> {
    let index = |items: &[&[u8]]| {
        let mut out = vec![0, items.len() as u8];
        if items.is_empty() {
            return out;
        }
        out.push(1);
        let mut end = 1;
        out.push(end);
        for item in items {
            end += item.len() as u8;
            out.push(end);
        }
        out.extend(items.concat());
        out
    };
    let number = |v: i16| [&[28][..], &v.to_be_bytes()].concat();
    let start = [&[1, 0, 4, 1][..], &index(&[b"T"])].concat();
    let names = [index(&[b"zz"]), index(&[])].concat();
    // `/charset` and `/CharStrings`, with offsets of fixed size.
    let top = |charset: i16, glyphs: i16| {
        index(&[&[&number(charset)[..], &[15], &number(glyphs), &[17]].concat()])
    };
    let charset = start.len() + top(0, 0).len() + names.len();
    let top = top(charset as i16, charset as i16 + 3);
    let sid: u16 = if standard_name { 41 } else { 391 };
    let square = [
        &number(0)[..],
        &number(0),
        &[21],
        &number(600),
        &[6],
        &number(600),
        &[7],
        &number(-600),
        &[6, 14],
    ]
    .concat();
    let glyphs = index(&[&[14], &square]);
    [&start[..], &top, &names, &[0], &sid.to_be_bytes(), &glyphs].concat()
}

pub(crate) struct Picture(pub(crate) RenderedPage);

impl Picture {
    /// Colour of the pixel whose lower-left corner is (`x`, `y`), counting rows from the bottom.
    #[track_caller]
    pub(crate) fn at(&self, x: u32, y: u32) -> [u8; 3] {
        let pixmap = &self.0.pixmap;
        assert!(x < pixmap.width && y < pixmap.height);
        let i = ((pixmap.height - 1 - y) * pixmap.width + x) as usize * 3;
        [pixmap.rgb[i], pixmap.rgb[i + 1], pixmap.rgb[i + 2]]
    }

    /// Checks a pixel, allowing for a difference of `tolerance` levels.
    #[track_caller]
    pub(crate) fn check(&self, (x, y): (u32, u32), expected: [u8; 3], tolerance: u8) {
        let found = self.at(x, y);
        let close = found
            .iter()
            .zip(expected)
            .all(|(a, b)| a.abs_diff(b) <= tolerance);
        assert!(
            close,
            "pixel ({x}, {y}) is {found:?} instead of {expected:?}"
        );
    }

    /// Sum of the darkness of all pixels, where a black one counts 1.
    pub(crate) fn ink(&self) -> f64 {
        let levels = self.0.pixmap.rgb.iter().map(|v| 255.0 - f64::from(*v));
        levels.sum::<f64>() / (3.0 * 255.0)
    }
}

pub(crate) const WHITE: [u8; 3] = [255; 3];
pub(crate) const BLACK: [u8; 3] = [0; 3];
pub(crate) const RED: [u8; 3] = [255, 0, 0];
pub(crate) const GREEN: [u8; 3] = [0, 255, 0];
pub(crate) const BLUE: [u8; 3] = [0, 0, 255];
