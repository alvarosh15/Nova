//! Whole-document tests over synthetic files.

use crate::*;
use nova_core::Rect;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;

/// Assembles PDF files byte by byte.
struct Pdf {
    buf: Vec<u8>,
    offsets: BTreeMap<u32, usize>,
}

impl Pdf {
    fn new() -> Self {
        Self {
            buf: b"%PDF-1.7\n%\xE2\xE3\xCF\xD3\n".to_vec(),
            offsets: BTreeMap::new(),
        }
    }

    fn raw(&mut self, bytes: impl AsRef<[u8]>) -> &mut Self {
        self.buf.extend_from_slice(bytes.as_ref());
        self
    }

    fn obj(&mut self, num: u32, body: impl AsRef<[u8]>) -> &mut Self {
        self.offsets.insert(num, self.buf.len());
        self.raw(format!("{num} 0 obj\n"))
            .raw(body)
            .raw("\nendobj\n")
    }

    /// `entries` goes in the dictionary together with a correct `/Length`.
    fn stream(&mut self, num: u32, entries: &str, data: impl AsRef<[u8]>) -> &mut Self {
        let data = data.as_ref();
        let mut body = format!("<<{entries}/Length {}>>\nstream\n", data.len()).into_bytes();
        body.extend_from_slice(data);
        body.extend_from_slice(b"\nendstream");
        self.obj(num, body)
    }

    /// Writes a classic section with the objects added since the last one, returning its offset.
    fn xref(&mut self, trailer: &str) -> usize {
        let at = self.buf.len();
        let offsets = std::mem::take(&mut self.offsets);
        self.raw("xref\n0 1\n0000000000 65535 f \n");
        let mut entries = offsets.into_iter().peekable();
        while let Some((first, offset)) = entries.next() {
            let mut run = vec![offset];
            while let Some((_, o)) = entries.next_if(|(n, _)| *n == first + run.len() as u32) {
                run.push(o);
            }
            self.raw(format!("{first} {}\n", run.len()));
            for o in run {
                self.raw(format!("{o:010} 00000 n \n"));
            }
        }
        self.raw(format!("trailer\n<<{trailer}>>\n"));
        at
    }

    fn startxref(&mut self, at: usize) -> &mut Self {
        self.raw(format!("startxref\n{at}\n%%EOF\n"))
    }

    fn finish(&mut self) -> Vec<u8> {
        let at = self.xref("/Size 100/Root 1 0 R");
        self.startxref(at);
        std::mem::take(&mut self.buf)
    }
}

fn open(bytes: Vec<u8>) -> PdfDoc {
    try_open(bytes).unwrap()
}

fn try_open(bytes: Vec<u8>) -> NovaResult<PdfDoc> {
    PdfDoc::from_bytes(bytes, Arc::new(NoopDecoder), Budget::default())
}

const CATALOG: &str = "<</Type/Catalog/Pages 2 0 R>>";

fn minimal() -> Pdf {
    let mut pdf = Pdf::new();
    pdf.obj(1, CATALOG)
        .obj(
            2,
            "<</Type/Pages/Kids[3 0 R]/Count 1/MediaBox[0 0 200 100]>>",
        )
        .obj(3, "<</Type/Page/Parent 2 0 R/Contents 4 0 R>>")
        .stream(4, "", "0 0 10 10 re f");
    pdf
}

/// `(type, field 2, field 3)` rows for `/W [1 4 2]`.
fn rows(rows: &[(u8, u32, u16)]) -> Vec<u8> {
    let encode =
        |(t, a, b): &(u8, u32, u16)| [&[*t][..], &a.to_be_bytes(), &b.to_be_bytes()].concat();
    rows.iter().flat_map(encode).collect()
}

fn text(doc: &PdfDoc, page: &PageInfo) -> String {
    let parts = page
        .content_streams
        .iter()
        .map(|s| doc.stream_decoded_bytes(s).unwrap());
    String::from_utf8(parts.collect::<Vec<_>>().join(&b' ')).unwrap()
}

/// Mark `N` of a page created with `/Mark N`.
fn mark(page: &PageInfo) -> i64 {
    page.page_dict.get(b"Mark").unwrap().as_i64().unwrap()
}

#[test]
fn doc_is_shareable_between_threads() {
    fn check<T: Send + Sync>() {}
    check::<PdfDoc>();
}

#[test]
fn minimal_document() {
    let doc = open(minimal().finish());
    assert_eq!(doc.page_count(), 1);
    let page = doc.page(0).unwrap();
    assert_eq!(page.media_box, Rect::new(0.0, 0.0, 200.0, 100.0));
    assert_eq!(page.crop_box, page.media_box);
    assert_eq!(
        (page.rotate, page.user_unit, page.obj_ref),
        (0, 1.0, Some(ObjRef::new(3, 0)))
    );
    assert_eq!(text(&doc, &page), "0 0 10 10 re f");
    assert!(matches!(doc.page(1), Err(NovaError::InvalidPage(2))));
    assert!(matches!(
        doc.page(usize::MAX),
        Err(NovaError::InvalidPage(_))
    ));
    assert!(!doc.is_encrypted());
    // Undefined objects and wrong generations are null.
    assert_eq!(doc.get_object(ObjRef::new(77, 0)).unwrap(), PdfObj::Null);
    assert_eq!(doc.get_object(ObjRef::new(3, 1)).unwrap(), PdfObj::Null);
}

#[test]
fn open_from_file_matches_memory() {
    let mut pdf = minimal();
    pdf.stream(9, "", vec![b'x'; 200_000]); // spans several blocks
    let bytes = pdf.finish();
    let path = std::env::temp_dir().join(format!("nova-doc-{}.pdf", std::process::id()));
    std::fs::write(&path, &bytes).unwrap();
    let doc = PdfDoc::open(&path, Arc::new(NoopDecoder), Budget::default()).unwrap();
    let _ = std::fs::remove_file(&path);
    assert_eq!(text(&doc, &doc.page(0).unwrap()), "0 0 10 10 re f");
    let big = doc.get_object(ObjRef::new(9, 0)).unwrap();
    let big = big.as_stream().unwrap();
    assert_eq!(doc.stream_raw_bytes(big).unwrap(), vec![b'x'; 200_000]);
    let mut read = Vec::new();
    std::io::Read::read_to_end(&mut doc.stream_raw_reader(big), &mut read).unwrap();
    assert_eq!(read.len(), 200_000);
}

#[test]
fn indirect_length_and_multiple_contents() {
    let mut pdf = Pdf::new();
    pdf.obj(1, CATALOG)
        .obj(2, "<</Type/Pages/Kids[3 0 R]/Count 1>>")
        .obj(3, "<</Type/Page/Contents 8 0 R>>")
        .obj(4, "<</Length 7 0 R>>\nstream\r\nq endstream Q\r\nendstream")
        .stream(5, "", "second")
        .stream(6, "", "")
        .obj(7, "13")
        .obj(8, "[4 0 R 5 0 R 6 0 R 50 0 R 7 0 R]");
    let doc = open(pdf.finish());
    let page = doc.page(0).unwrap();
    assert_eq!(text(&doc, &page), "q endstream Q second ");
    assert_eq!(page.damaged_contents, 1); // object 7 is not a stream; object 50 is null
    assert_eq!(page.media_box, Rect::new(0.0, 0.0, 612.0, 792.0));
}

#[test]
fn inheritance_and_overrides() {
    let mut pdf = Pdf::new();
    pdf.obj(1, CATALOG)
        .obj(2, "<</Type/Pages/Kids[3 0 R 6 0 R]/Count 3/MediaBox 9 0 R/Rotate -90/Resources<</A 1>>>>")
        .obj(3, "<</Type/Pages/Kids[4 0 R 5 0 R]/Count 2/CropBox[50 50 5000 100]/Resources 8 0 R>>")
        .obj(4, "<</Type/Page/Mark 0>>")
        .obj(5, "<</Type/Page/Mark 1/Rotate 450.0/MediaBox[300 300 100 100]/UserUnit 2.5/Resources null>>")
        .obj(6, "<</Type/Page/Mark 2/CropBox[900 900 950 950]/Rotate 45/UserUnit -1/Resources 70 0 R>>")
        .obj(8, "<</B 2>>")
        .obj(9, "[0 0 400 10 0 R]")
        .obj(10, "600");
    let doc = open(pdf.finish());
    let p = [0, 1, 2].map(|i| doc.page(i).unwrap());
    assert_eq!(p[0].media_box, Rect::new(0.0, 0.0, 400.0, 600.0));
    assert_eq!(p[0].crop_box, Rect::new(50.0, 50.0, 400.0, 100.0));
    assert_eq!(p[0].rotate, 270);
    assert!(p[0].resources.contains_key(b"B") && !p[0].resources.contains_key(b"A"));
    assert_eq!(p[1].media_box, Rect::new(100.0, 100.0, 300.0, 300.0));
    assert_eq!(p[1].crop_box, p[1].media_box); // inherited crop box does not overlap
    assert_eq!((p[1].rotate, p[1].user_unit), (90, 2.5));
    assert!(p[1].resources.contains_key(b"B"));
    assert_eq!(p[2].crop_box, p[2].media_box);
    assert_eq!((p[2].rotate, p[2].user_unit), (0, 1.0));
    assert!(p[2].resources.contains_key(b"A")); // a reference to null counts as absent
}

#[test]
fn incremental_update_and_free_entries() {
    let mut pdf = minimal();
    pdf.obj(5, "(old)").obj(6, "(gone)");
    let first = pdf.xref("/Size 7/Root 1 0 R/Info 5 0 R");
    pdf.startxref(first).obj(5, "(new)");
    let at = pdf.buf.len();
    let offset = pdf.offsets[&5];
    pdf.raw(format!(
        "xref\n5 2\n{offset:010} 00000 n \n0000000000 00001 f \n"
    ));
    pdf.raw(format!("trailer<</Size 7/Root 1 0 R/Prev {first}>>\n"))
        .startxref(at);
    let doc = open(pdf.buf);
    assert_eq!(
        doc.get_object(ObjRef::new(5, 0)).unwrap().as_str_bytes(),
        Some(&b"new"[..])
    );
    assert!(doc.get_object(ObjRef::new(6, 0)).unwrap().is_null());
    assert!(doc.trailer().contains_key(b"Info")); // completed from the older trailer
    assert_eq!(doc.page_count(), 1);
}

#[test]
fn irregular_classic_tables() {
    // 19-byte entries, a count larger than the entries present, and numbering from 1.
    let mut pdf = minimal();
    let at = pdf.buf.len();
    pdf.raw("xref\n1 9\n0000000000 65535 f\n");
    for offset in pdf.offsets.clone().into_values() {
        pdf.raw(format!("{offset:010} 00000 n\n"));
    }
    pdf.raw("trailer\n<</Root 1 0 R>>\n").startxref(at);
    let doc = open(pdf.buf);
    assert_eq!(text(&doc, &doc.page(0).unwrap()), "0 0 10 10 re f");
}

#[test]
fn large_classic_table_is_read_lazily() {
    let mut pdf = minimal();
    for n in 5..10_000 {
        pdf.obj(n, format!("{n}"));
    }
    let doc = open(pdf.finish());
    assert!(doc.object_count() >= 10_000);
    for n in (5..10_000).step_by(7) {
        assert_eq!(
            doc.get_object(ObjRef::new(n, 0)).unwrap(),
            PdfObj::Int(i64::from(n))
        );
    }
}

/// Document whose page tree lives in object stream 5, with a cross-reference stream.
fn compressed(xref_entries: &str, extra_rows: &[(u8, u32, u16)]) -> Vec<u8> {
    let objects = [
        "<</Type/Catalog/Pages 2 0 R>>",
        "<</Type/Pages/Kids[3 0 R]/Count 1>>",
        "<</Type/Page/Contents 4 0 R/MediaBox[0 0 7 9]>>",
    ];
    let (mut header, mut body) = (String::new(), String::new());
    for (i, o) in objects.iter().enumerate() {
        header += &format!("{} {} ", i + 1, body.len());
        body += o;
        body += " ";
    }
    let mut pdf = Pdf::new();
    pdf.stream(4, "", "compressed!");
    pdf.stream(
        5,
        &format!("/Type/ObjStm/N 3/First {}", header.len()),
        header + &body,
    );
    let at = pdf.buf.len();
    let mut table = vec![(0, 0, 65535), (2, 5, 0), (2, 5, 1), (2, 5, 2)];
    table.extend([4, 5].map(|n| (1, pdf.offsets[&n] as u32, 0)));
    table.push((1, at as u32, 0));
    table.extend_from_slice(extra_rows);
    pdf.stream(
        6,
        &format!("/Type/XRef/Root 1 0 R/W[1 4 2]{xref_entries}"),
        rows(&table),
    );
    pdf.startxref(at);
    pdf.buf
}

#[test]
fn xref_stream_and_object_stream() {
    for index in [
        "/Size 7",
        "/Size 7/Index[0 7]",
        "/Size 7/Index[0 3 3 4]",
        "/Size 7/Index[0 7 50 0]",
    ] {
        let doc = open(compressed(index, &[]));
        let page = doc.page(0).unwrap();
        assert_eq!(page.media_box, Rect::new(0.0, 0.0, 7.0, 9.0), "{index}");
        assert_eq!(text(&doc, &page), "compressed!");
    }
}

#[test]
fn large_xref_stream_is_read_lazily() {
    let extra: Vec<_> = (7..20_000).map(|_| (1, 1, 0)).collect();
    let doc = open(compressed("/Size 20000/Index[0 7 1000 19993]", &extra));
    assert_eq!(doc.page_count(), 1);
    assert_eq!(doc.object_count(), 20_000);
}

#[test]
fn hostile_xref_stream_fields() {
    // The scan also finds everything, so these must open thanks to the repair path.
    for bad in [
        "/Size 7/Index[-1 7]",
        "/Size 7/Index[0 -7]",
        "/Size 7/Index[9223372036854775807 9223372036854775807]",
        "/Size 7/Index[4294967290 4294967290]",
        "/Size 7/Index[0]",
        "/Size 7/Index 3",
        "/Size -1",
        "/Size 99999999999999",
        "/Size 7/W[0 0 0]",
        "/Size 7/W[1 9 2]",
        "/Size 7/W[1 -4 2]",
        "/Size 7/W[1 9223372036854775807 9223372036854775807]",
        "/Size 7/W[1 4]",
    ] {
        assert_eq!(open(compressed(bad, &[])).page_count(), 1, "{bad}");
    }
    // Announcing more rows than present is harmless.
    assert_eq!(open(compressed("/Size 4294967296", &[])).page_count(), 1);
    // Entries with absurd offsets resolve to something without panicking.
    let wide = [
        (1, u32::MAX, 0),
        (2, u32::MAX, u16::MAX),
        (2, 7, 7),
        (9, 9, 9),
        (2, 6, 0),
    ];
    let doc = open(compressed("/Size 12", &wide));
    for n in 7..12 {
        let _ = doc.get_object(ObjRef::new(n, 0));
    }
}

#[test]
fn hostile_object_streams() {
    for (entries, data) in [
        ("/N 99999999999/First 8", "1 0 2 3 "),
        ("/N -1/First 8", "1 0 2 3 "),
        ("/N 2/First 9999999", "1 0 2 3 "),
        ("/N 2/First -5", "1 0 2 3 "),
        ("/N 2/First 8", "1 0 2 999999999 "),
        ("/N 2/First 8", "1 0 x y  "),
        ("/N 2", "1 0 2 3 "),
        ("/N 20 0 R/First 8", "20 0 2 3 5"),
    ] {
        let mut pdf = minimal();
        pdf.stream(5, &format!("/Type/ObjStm{entries}"), data);
        let at = pdf.buf.len();
        let mut table = vec![(0, 0, 0)];
        table.extend((1..=5).map(|n| (1, pdf.offsets[&n] as u32, 0)));
        table.extend([(1, at as u32, 0), (2, 5, 0), (2, 7, 0), (2, 5, 9)]);
        // Object 7 is in stream 5; object 8 is in object 7, which is itself compressed.
        pdf.stream(6, "/Type/XRef/Size 10/Root 1 0 R/W[1 4 2]", rows(&table))
            .startxref(at);
        let doc = open(pdf.buf);
        for n in 7..10 {
            assert!(
                doc.get_object(ObjRef::new(n, 0)).is_err()
                    || entries.contains("20 0 R")
                    || doc.get_object(ObjRef::new(n, 0)).unwrap().is_null()
            );
        }
        assert_eq!(doc.page_count(), 1);
    }
}

#[test]
fn self_containing_object_stream() {
    let mut pdf = minimal();
    pdf.stream(5, "/Type/ObjStm/N 1/First 4", "5 0 (x)");
    let at = pdf.buf.len();
    let mut table = vec![(0, 0, 0)];
    table.extend((1..=4).map(|n| (1, pdf.offsets[&n] as u32, 0)));
    table.extend([(2, 5, 0), (1, at as u32, 0)]);
    pdf.stream(6, "/Type/XRef/Size 7/Root 1 0 R/W[1 4 2]", rows(&table))
        .startxref(at);
    let doc = open(pdf.buf);
    let _ = doc.get_object(ObjRef::new(5, 0));
    assert_eq!(doc.page_count(), 1);
}

#[test]
fn hybrid_file_with_hidden_objects() {
    let build = |circular: bool| {
        let mut pdf = minimal();
        pdf.obj(5, "(hidden)");
        let hidden = pdf.offsets.remove(&5).unwrap() as u32;
        let stm = pdf.buf.len();
        let prev = if circular {
            format!("/Prev {stm}")
        } else {
            String::new()
        };
        // Its free entry for object 3 must not hide the classic one.
        let data = rows(&[(0, 0, 0), (1, hidden, 0)]);
        pdf.stream(
            6,
            &format!("/Type/XRef/Size 7/W[1 4 2]/Index[3 1 5 1]{prev}"),
            data,
        );
        pdf.offsets.remove(&6);
        let at = pdf.xref(&format!(
            "/Size 7/Root 1 0 R/XRefStm {stm}/Prev {}",
            if circular { stm } else { 0 }
        ));
        pdf.startxref(at);
        pdf.buf
    };
    for circular in [false, true] {
        let doc = open(build(circular));
        assert_eq!(
            doc.get_object(ObjRef::new(5, 0)).unwrap().as_str_bytes(),
            Some(&b"hidden"[..])
        );
        assert_eq!(text(&doc, &doc.page(0).unwrap()), "0 0 10 10 re f");
    }
}

#[test]
fn circular_prev_and_xrefstm() {
    let mut pdf = minimal();
    let at = pdf.buf.len();
    pdf.xref(&format!("/Root 1 0 R/Prev {at}/XRefStm {at}"));
    pdf.startxref(at);
    assert_eq!(open(pdf.buf).page_count(), 1);

    // Two sections pointing at each other; offsets are padded so both are known in advance.
    let mut pdf = minimal();
    let first = pdf.buf.len();
    let probe = minimal().xref("/Root 1 0 R/Prev 0000009999");
    assert_eq!(probe, first);
    let mut sized = minimal();
    sized.xref("/Root 1 0 R/Prev 0000009999");
    let second = sized.buf.len();
    pdf.xref(&format!("/Root 1 0 R/Prev {second:010}"));
    assert_eq!(pdf.buf.len(), second);
    pdf.xref(&format!("/Prev {first}"));
    pdf.startxref(second);
    assert_eq!(open(pdf.buf).page_count(), 1);
}

#[test]
fn bytes_before_header_shift_offsets() {
    let mut bytes = b"HTTP/1.1 200 OK\r\n\r\n".to_vec();
    bytes.extend(minimal().finish());
    let doc = open(bytes);
    assert_eq!(text(&doc, &doc.page(0).unwrap()), "0 0 10 10 re f");
}

#[test]
fn lying_length() {
    for length in [
        "2147483648",
        "9223372036854775807",
        "-5",
        "3",
        "0",
        "(x)",
        "99 0 R",
        "4 0 R",
        "",
    ] {
        let mut pdf = Pdf::new();
        let entry = if length.is_empty() {
            String::new()
        } else {
            format!("/Length {length}")
        };
        pdf.obj(1, CATALOG)
            .obj(2, "<</Type/Pages/Kids[3 0 R]/Count 1>>")
            .obj(3, "<</Type/Page/Contents 4 0 R>>")
            .obj(4, format!("<<{entry}>>\nstream\n1 0 0 rg\r\nendstream"));
        let doc = open(pdf.finish());
        assert_eq!(
            text(&doc, &doc.page(0).unwrap()),
            "1 0 0 rg",
            "/Length {length}"
        );
    }
    // No `endstream` anywhere: the data ends with the file.
    let mut pdf = minimal();
    let mut bytes = pdf.finish();
    let start = bytes.len();
    bytes.extend_from_slice(b"9 0 obj<</Length 2147483648>>stream\nabc");
    let at = bytes.len();
    bytes.extend_from_slice(
        format!("\nxref\n9 1\n{start:010} 00000 n \ntrailer<</Root 1 0 R/Prev ").as_bytes(),
    );
    let prev = crate::source::find_bytes(&bytes, b"xref\n0 1").unwrap();
    bytes.extend_from_slice(format!("{prev}>>\nstartxref\n{at}\n%%EOF").as_bytes());
    let doc = open(bytes);
    let object = doc.get_object(ObjRef::new(9, 0)).unwrap();
    let stream = object.as_stream().unwrap();
    assert_eq!(stream.data_offset + stream.data_len, doc.source().len());
}

#[test]
fn many_streams_without_endstream_scan_linearly() {
    let mut pdf = minimal();
    pdf.offsets.remove(&4);
    for n in 5..20_005 {
        pdf.obj(
            n,
            "<</Length 999999999>>stream\nxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx",
        );
    }
    let doc = open(pdf.finish());
    let start = Instant::now();
    for n in (5..20_005).rev() {
        assert!(
            doc.get_object(ObjRef::new(n, 0))
                .unwrap()
                .as_stream()
                .is_some()
        );
    }
    assert!(start.elapsed().as_secs() < 20, "quadratic endstream scan");
}

#[test]
fn deeply_nested_object_is_a_clean_error() {
    let mut pdf = minimal();
    pdf.obj(5, "[".repeat(10_000)).obj(6, "<</A".repeat(10_000));
    let doc = open(pdf.finish());
    for n in [5, 6] {
        for _ in 0..2 {
            // The second attempt is served from the cache of failures.
            let result = doc.get_object(ObjRef::new(n, 0));
            assert!(matches!(result, Err(NovaError::LimitExceeded(_))));
        }
    }
}

#[test]
fn circular_and_long_reference_chains() {
    let mut pdf = minimal();
    pdf.obj(5, "5 0 R")
        .obj(6, "7 0 R")
        .obj(7, "6 0 R")
        .obj(8, "9 0 R")
        .obj(9, "(end)");
    for n in 10..150 {
        pdf.obj(n, format!("{} 0 R", n + 1));
    }
    let doc = open(pdf.finish());
    let resolve = |n| doc.resolve(&PdfObj::Ref(ObjRef::new(n, 0)));
    for n in [5, 6, 7] {
        assert!(matches!(resolve(n), Err(NovaError::Parse(_))));
    }
    assert_eq!(resolve(8).unwrap().as_str_bytes(), Some(&b"end"[..]));
    assert!(matches!(resolve(10), Err(NovaError::LimitExceeded(_))));
}

#[test]
fn wide_dictionary_object() {
    let mut body = String::from("<<");
    for i in 0..5000 {
        body += &format!("/Key{i} {i} 0 R");
    }
    let mut pdf = minimal();
    pdf.obj(5, body + ">>");
    let doc = open(pdf.finish());
    let object = doc.get_shared(ObjRef::new(5, 0)).unwrap();
    let dict = object.as_dict().unwrap();
    assert_eq!(dict.len(), 5000);
    for i in 0..5000 {
        assert_eq!(
            dict.get(format!("Key{i}")).unwrap().as_ref(),
            Some(ObjRef::new(i, 0))
        );
    }
}

#[test]
fn repair_of_corrupted_xref() {
    let good = minimal().finish();
    let tail = crate::source::find_bytes(&good, b"startxref").unwrap();
    let table = crate::source::find_bytes(&good, b"xref\n0 1").unwrap();
    let mut variants = vec![good[..tail].to_vec(), good[..table].to_vec()];
    for bogus in [
        "startxref\n5\n%%EOF",
        "startxref\n99999999\n%%EOF",
        "startxref\n-3",
        "startxref",
    ] {
        variants.push([&good[..tail], bogus.as_bytes()].concat());
    }
    let mut scrambled = good.clone();
    for b in &mut scrambled[table + 30..tail - 60] {
        if b.is_ascii_digit() {
            *b = b'7';
        }
    }
    variants.push(scrambled);
    for (i, bytes) in variants.into_iter().enumerate() {
        let doc = try_open(bytes).unwrap_or_else(|e| panic!("variant {i}: {e}"));
        assert_eq!(
            text(&doc, &doc.page(0).unwrap()),
            "0 0 10 10 re f",
            "variant {i}"
        );
    }
}

#[test]
fn single_wrong_entry_falls_back_to_scan() {
    let mut pdf = minimal();
    pdf.offsets.insert(4, 12);
    let doc = open(pdf.finish());
    assert_eq!(text(&doc, &doc.page(0).unwrap()), "0 0 10 10 re f");
}

#[test]
fn repair_ignores_objects_inside_streams_and_keeps_newest() {
    let mut pdf = Pdf::new();
    let embedded = "3 0 obj<</Type/Page/Mark 666>>endobj trailer<</Root 66 0 R>>";
    pdf.obj(1, CATALOG)
        .obj(2, "<</Type/Pages/Kids[3 0 R]/Count 1>>")
        .obj(3, "<</Type/Page/Mark 1>>")
        .obj(3, "<</Type/Page/Mark 2/Contents 4 0 R>>")
        .stream(4, "", embedded)
        .obj(5, format!("<</Length 6 0 R>>stream\n{embedded}\nendstream"))
        .obj(6, format!("{}", embedded.len()));
    let doc = open(std::mem::take(&mut pdf.buf)); // no xref and no trailer: uses /Type /Catalog
    let page = doc.page(0).unwrap();
    assert_eq!(mark(&page), 2);
    assert_eq!(text(&doc, &page), embedded);
}

#[test]
fn repair_recovers_compressed_objects() {
    let bytes = compressed("/Size 7", &[]);
    let tail = crate::source::find_bytes(&bytes, b"startxref").unwrap();
    let xref = crate::source::find_bytes(&bytes, b"6 0 obj").unwrap();
    // With the root taken from the cross-reference stream, and from the object stream itself.
    for end in [tail, xref] {
        let doc = open(bytes[..end].to_vec());
        assert_eq!(text(&doc, &doc.page(0).unwrap()), "compressed!");
    }
}

#[test]
fn repair_of_many_objects_without_endobj_is_linear() {
    let mut bytes = minimal().buf;
    for n in 5..60_005 {
        bytes.extend_from_slice(format!("{n} 0 obj [1 2 (a) <</X/Y>>\n").as_bytes());
    }
    let start = Instant::now();
    let doc = open(bytes);
    assert_eq!(doc.page_count(), 1);
    assert!(doc.object_count() >= 60_000);
    assert!(start.elapsed().as_secs() < 20, "quadratic repair");
}

#[test]
fn hopeless_files_are_errors() {
    for bytes in [
        &b""[..],
        b"%PDF-1.7",
        b"garbage",
        b"1 0 obj",
        b"startxref\n0",
        b"%PDF-1.7\nxref\n0 1\n",
    ] {
        assert!(try_open(bytes.to_vec()).is_err());
    }
    let mut pdf = Pdf::new();
    pdf.obj(1, "<</Type/Catalog/Pages 1 0 R>>");
    assert!(try_open(pdf.finish()).is_err());
}

#[test]
fn truncations_and_mutations_never_panic() {
    let seeds = [minimal().finish(), compressed("/Size 7", &[])];
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut random = |n: usize| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state % n as u64) as usize
    };
    let exercise = |bytes: Vec<u8>| {
        if let Ok(doc) = try_open(bytes) {
            for i in 0..doc.page_count().min(3) {
                if let Ok(page) = doc.page(i) {
                    for s in &page.content_streams {
                        let _ = doc.stream_decoded_bytes(s);
                    }
                }
            }
            for n in 0..10 {
                let _ = doc.get_object(ObjRef::new(n, 0));
            }
        }
    };
    for seed in &seeds {
        for end in 0..seed.len() {
            exercise(seed[..end].to_vec());
        }
        for _ in 0..4000 {
            let mut bytes = seed.clone();
            for _ in 0..1 + random(4) {
                let at = random(bytes.len());
                bytes[at] = if random(2) == 0 {
                    b"0123456789<>[]()/ R"[random(19)]
                } else {
                    random(256) as u8
                };
            }
            exercise(bytes);
        }
    }
}

#[test]
fn filters_need_a_decoder() {
    let mut pdf = minimal();
    pdf.stream(5, "/Filter/FlateDecode", "x")
        .stream(6, "/Filter[]", "plain");
    let doc = open(pdf.finish());
    let get = |n| doc.get_object(ObjRef::new(n, 0)).unwrap();
    let result = doc.stream_decoded_bytes(get(5).as_stream().unwrap());
    assert!(matches!(result, Err(NovaError::Unsupported(_))));
    assert_eq!(
        doc.stream_raw_bytes(get(5).as_stream().unwrap()).unwrap(),
        b"x"
    );
    assert_eq!(
        doc.stream_decoded_bytes(get(6).as_stream().unwrap())
            .unwrap(),
        b"plain"
    );
}

/// Decoder that reports what it was asked to do.
struct Recorder;

impl StreamDecoder for Recorder {
    fn decode_stream(
        &self,
        raw: &[u8],
        names: &[&[u8]],
        parms: &[Option<&PdfDict>],
        _: &Budget,
    ) -> NovaResult<Vec<u8>> {
        assert_eq!(names.len(), parms.len());
        let names: Vec<_> = names.iter().map(|n| String::from_utf8_lossy(n)).collect();
        Ok(format!("{} {names:?} {parms:?}", raw.len()).into_bytes())
    }
}

#[test]
fn filter_and_parameter_forms() {
    let mut pdf = minimal();
    pdf.stream(5, "/Filter/A", "xx")
        .stream(6, "/Filter/A/DecodeParms<</K 9 0 R>>", "xx")
        .stream(7, "/Filter[/A 10 0 R]/DecodeParms[null 11 0 R]", "xx")
        .stream(8, "/Filter[/A/B]/DecodeParms[<</K 1>>]", "xx")
        .obj(9, "42")
        .obj(10, "/JBIG2Decode")
        .obj(11, "<</JBIG2Globals 12 0 R>>")
        .stream(12, "", "globals")
        .stream(13, "/Filter 9 0 R", "xx")
        .stream(
            14,
            "/Filter/JBIG2Decode/DecodeParms<</JBIG2Globals 14 0 R>>",
            "xx",
        );
    let doc = PdfDoc::from_bytes(pdf.finish(), Arc::new(Recorder), Budget::default()).unwrap();
    let decode = |n| {
        let object = doc.get_object(ObjRef::new(n, 0)).unwrap();
        doc.stream_decoded_bytes(object.as_stream().unwrap())
            .map(|b| String::from_utf8(b).unwrap())
    };
    assert_eq!(decode(5).unwrap(), r#"2 ["A"] [None]"#);
    assert_eq!(decode(6).unwrap(), r#"2 ["A"] [Some({"K": Int(42)})]"#);
    let globals = b"globals".to_vec();
    assert_eq!(
        decode(7).unwrap(),
        format!(r#"2 ["A", "JBIG2Decode"] [None, Some({{"JBIG2Globals": String({globals:?})}})]"#)
    );
    assert_eq!(
        decode(8).unwrap(),
        r#"2 ["A", "B"] [Some({"K": Int(1)}), None]"#
    );
    assert!(decode(13).is_err());
    assert!(decode(14).is_err()); // parameters that contain the stream itself
}

#[test]
fn decode_parms_hostile_repeated_and_unused_stream_refs() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct CountingDecoder {
        calls: AtomicUsize,
    }
    impl StreamDecoder for CountingDecoder {
        fn decode_stream(
            &self,
            raw: &[u8],
            names: &[&[u8]],
            _parms: &[Option<&PdfDict>],
            _budget: &Budget,
        ) -> NovaResult<Vec<u8>> {
            if names == [b"Custom"] {
                self.calls.fetch_add(1, Ordering::SeqCst);
            }
            Ok(raw.to_vec())
        }
    }

    // 1. Non-JBIG2 stream-valued parameters in /DecodeParms must NEVER be decoded.
    let mut pdf = minimal();
    let mut bogus_entries = String::from("<<");
    for i in 0..32 {
        bogus_entries.push_str(&format!("/Bogus{i} 50 0 R "));
    }
    bogus_entries.push_str(">>");
    pdf.stream(
        5,
        &format!("/Filter/FlateDecode/DecodeParms{bogus_entries}"),
        "xx",
    )
    .stream(50, "/Filter/Custom", vec![b'G'; 40]);

    // 2. Repeated /JBIG2Globals refs across filters deduplicate by ObjRef AND obey the
    // aggregate decoded-parameter byte budget (`max_stream_output_bytes`).
    pdf.stream(
        6,
        "/Filter[/JBIG2Decode /JBIG2Decode]/DecodeParms[<</JBIG2Globals 50 0 R>> <</JBIG2Globals 50 0 R>>]",
        "xx",
    )
    .stream(
        7,
        "/Filter[/JBIG2Decode /JBIG2Decode /JBIG2Decode]/DecodeParms[<</JBIG2Globals 50 0 R>> <</JBIG2Globals 50 0 R>> <</JBIG2Globals 50 0 R>>]",
        "xx",
    );

    let decoder = Arc::new(CountingDecoder {
        calls: AtomicUsize::new(0),
    });
    let budget = Budget {
        max_stream_output_bytes: 100,
        ..Budget::default()
    };
    let doc = PdfDoc::from_bytes(pdf.finish(), decoder.clone(), budget).unwrap();

    // Object 5 has 32 unused stream refs under /FlateDecode -> 0 decodes of stream 50.
    let obj5 = doc.get_object(ObjRef::new(5, 0)).unwrap();
    doc.stream_decoded_bytes(obj5.as_stream().unwrap()).unwrap();
    assert_eq!(decoder.calls.load(Ordering::SeqCst), 0);

    // Object 6 references stream 50 (40 bytes) twice -> 80 <= 100 bytes succeeds and decodes 50 ONCE.
    let obj6 = doc.get_object(ObjRef::new(6, 0)).unwrap();
    doc.stream_decoded_bytes(obj6.as_stream().unwrap()).unwrap();
    assert_eq!(decoder.calls.load(Ordering::SeqCst), 1);

    // Object 7 references stream 50 (40 bytes) three times -> 120 > 100 bytes rejects with LimitExceeded
    // while still decoding stream 50 only once for this call!
    decoder.calls.store(0, Ordering::SeqCst);
    let obj7 = doc.get_object(ObjRef::new(7, 0)).unwrap();
    let res = doc.stream_decoded_bytes(obj7.as_stream().unwrap());
    assert!(matches!(res, Err(NovaError::LimitExceeded(_))));
    assert_eq!(decoder.calls.load(Ordering::SeqCst), 1);
}

#[test]
fn stream_budgets() {
    let budget = Budget {
        max_stream_output_bytes: 100,
        ..Budget::default()
    };
    let mut pdf = minimal();
    pdf.stream(5, "", vec![0; 101])
        .stream(6, "/Filter/Crypt", vec![0; 101])
        .stream(7, "/Filter[/Crypt]", vec![0; 200])
        .stream(8, "/Filter/Crypt", vec![0; 100]);
    let doc = PdfDoc::from_bytes(pdf.finish(), Arc::new(NoopDecoder), budget).unwrap();
    for n in [5, 6, 7] {
        let object = doc.get_object(ObjRef::new(n, 0)).unwrap();
        let result = doc.stream_decoded_bytes(object.as_stream().unwrap());
        assert!(
            matches!(result, Err(NovaError::LimitExceeded(_))),
            "stream {n} should exceed max_stream_output_bytes, got {result:?}"
        );
    }
    let obj8 = doc.get_object(ObjRef::new(8, 0)).unwrap();
    assert_eq!(
        doc.stream_decoded_bytes(obj8.as_stream().unwrap())
            .unwrap()
            .len(),
        100
    );
}

#[test]
fn user_unit_non_finite_scaled_dimensions_fall_back_to_one() {
    let huge = format!("1{}.0", "0".repeat(308));
    let tiny = format!("0.{}1", "0".repeat(325));
    let mut pdf = Pdf::new();
    pdf.obj(1, CATALOG)
        .obj(2, "<</Type/Pages/Kids[3 0 R 4 0 R 5 0 R]/Count 3>>")
        .obj(
            3,
            format!("<</Type/Page/MediaBox[0 0 {huge} {huge}]/UserUnit 10000000000.0>>"),
        )
        .obj(
            4,
            format!("<</Type/Page/MediaBox[0 0 100 100]/UserUnit {tiny}>>"),
        )
        .obj(5, "<</Type/Page/MediaBox[0 0 100 100]/UserUnit 2.5>>");
    let doc = open(pdf.finish());
    assert_eq!(doc.page(0).unwrap().user_unit, 1.0);
    assert_eq!(doc.page(1).unwrap().user_unit, 1.0);
    assert_eq!(doc.page(2).unwrap().user_unit, 2.5);
}

// ---- Page trees ----

/// Comb of `depth` nested nodes, each with one page and the next node. Page `k` has `/Mark k`.
fn comb(depth: u32, page_first: bool) -> Vec<u8> {
    let mut pdf = Pdf::new();
    pdf.obj(1, CATALOG);
    for k in 0..depth {
        let (node, page) = (2 + 2 * k, 3 + 2 * k);
        let next = node + 2;
        let kids = match (k + 1 == depth, page_first) {
            (true, _) => format!("{page} 0 R"),
            (false, true) => format!("{page} 0 R {next} 0 R"),
            (false, false) => format!("{next} 0 R {page} 0 R"),
        };
        let extra = match k {
            0 => "/MediaBox[0 0 300 400]/Resources<</Top 1>>",
            _ if k == depth / 2 => "/Rotate 90/Resources<</Half 1>>",
            _ => "",
        };
        pdf.obj(
            node,
            format!("<</Type/Pages/Kids[{kids}]/Count {}{extra}>>", depth - k),
        );
        pdf.obj(page, format!("<</Type/Page/Mark {k}>>"));
    }
    pdf.finish()
}

fn check_comb(doc: &PdfDoc, depth: u32, page_first: bool, index: u32) {
    let page = doc.page(index as usize).unwrap();
    let k = if page_first { index } else { depth - 1 - index };
    assert_eq!(mark(&page), i64::from(k));
    assert_eq!(page.media_box, Rect::new(0.0, 0.0, 300.0, 400.0));
    let deep = k >= depth / 2;
    assert_eq!(page.rotate, if deep { 90 } else { 0 });
    assert!(
        page.resources
            .contains_key(if deep { "Half" } else { "Top" })
    );
}

#[test]
fn deep_degenerate_page_tree() {
    const DEPTH: u32 = 20_000;
    for page_first in [true, false] {
        let bytes = comb(DEPTH, page_first);
        // A small stack proves that nothing recurses along the tree.
        let run = move || {
            let doc = open(bytes);
            assert_eq!(doc.page_count(), DEPTH as usize);
            for index in [0, DEPTH - 1, DEPTH / 2, DEPTH / 2 - 1, 1, 777, DEPTH - 2] {
                check_comb(&doc, DEPTH, page_first, index);
            }
            // With checkpoints in place, random access must not walk from the root again.
            let start = Instant::now();
            for i in 0..DEPTH {
                check_comb(&doc, DEPTH, page_first, i * 7919 % DEPTH);
            }
            assert!(
                start.elapsed().as_secs() < 60,
                "page lookups are not resuming"
            );
        };
        std::thread::Builder::new()
            .stack_size(256 * 1024)
            .spawn(run)
            .unwrap()
            .join()
            .unwrap();
    }
}

#[test]
fn deep_tree_with_wrong_counts_is_recounted() {
    const DEPTH: u32 = 3000;
    let mut bytes = comb(DEPTH, true);
    // Same length, so offsets stay valid: node 1000 claims far fewer pages than it has.
    let from = format!("/Count {}>>", DEPTH - 1000);
    let at = crate::source::find_bytes(&bytes, from.as_bytes()).unwrap();
    bytes[at..at + from.len()].copy_from_slice(b"/Count 1000>>");
    let doc = open(bytes);
    for index in [0, 2999, 1500, 999, 1000, 1001] {
        check_comb(&doc, DEPTH, true, index);
    }
    assert_eq!(doc.page_count(), DEPTH as usize);
}

#[test]
fn step_budget_limits_deep_walks() {
    let budget = Budget {
        max_page_tree_steps: 1000,
        ..Budget::default()
    };
    let doc = PdfDoc::from_bytes(comb(5000, true), Arc::new(NoopDecoder), budget).unwrap();
    assert_eq!(mark(&doc.page(500).unwrap()), 500);
    assert!(matches!(doc.page(4999), Err(NovaError::LimitExceeded(_))));
}

#[test]
fn balanced_and_wide_trees() {
    // 40 nodes of 50 pages, with an empty node before each one.
    let mut pdf = Pdf::new();
    let kids: String = (0..40)
        .map(|n| format!("{} 0 R {} 0 R ", 9000 + n, 10 + n))
        .collect();
    pdf.obj(1, CATALOG)
        .obj(2, format!("<</Type/Pages/Count 2000/Kids[{kids}]>>"));
    for n in 0..40 {
        let kids: String = (0..50)
            .map(|p| format!("{} 0 R ", 1000 + n * 50 + p))
            .collect();
        pdf.obj(
            10 + n,
            format!(
                "<</Kids[{kids}]/Count 50/Type/Pages/Rotate {}>>",
                n % 4 * 90
            ),
        );
        pdf.obj(9000 + n, "<</Type/Pages/Kids[]/Count 0>>");
    }
    for p in 0..2000 {
        pdf.obj(1000 + p, format!("<</Type/Page/Mark {p}>>"));
    }
    let doc = open(pdf.finish());
    assert_eq!(doc.page_count(), 2000);
    for i in 0..2000usize {
        let index = i * 1213 % 2000;
        let page = doc.page(index).unwrap();
        assert_eq!(mark(&page), index as i64);
        assert_eq!(page.rotate, (index / 50 % 4 * 90) as i32);
    }
}

#[test]
fn small_trees_do_not_need_counts() {
    for count in ["", "/Count 0", "/Count -3", "/Count 9999", "/Count (x)"] {
        let mut pdf = Pdf::new();
        pdf.obj(1, CATALOG)
            .obj(2, format!("<</Type/Pages/Kids[3 0 R 6 0 R]{count}>>"))
            .obj(3, format!("<</Kids[4 0 R 5 0 R]{count}>>"))
            .obj(4, "<</Type/Page/Mark 0>>")
            .obj(5, "<</Mark 1>>")
            .obj(6, "<</Type/Page/Mark 2>>");
        let doc = open(pdf.finish());
        assert_eq!(doc.page_count(), 3, "{count}");
        for i in 0..3 {
            assert_eq!(mark(&doc.page(i).unwrap()), i as i64);
        }
    }
}

#[test]
fn circular_page_trees() {
    let mut pdf = Pdf::new();
    pdf.obj(1, CATALOG)
        .obj(2, "<</Type/Pages/Kids[2 0 R 3 0 R 4 0 R]/Count 7>>")
        .obj(3, "<</Type/Pages/Kids[2 0 R 3 0 R 5 0 R]/Count 3>>")
        .obj(4, "<</Type/Page/Mark 1>>")
        .obj(5, "<</Type/Page/Mark 0>>");
    let doc = open(pdf.finish());
    assert_eq!(doc.page_count(), 2);
    assert_eq!([0, 1].map(|i| mark(&doc.page(i).unwrap())), [0, 1]);

    // Nothing but a cycle.
    let mut pdf = Pdf::new();
    pdf.obj(1, CATALOG)
        .obj(2, "<</Type/Pages/Kids[3 0 R]/Count 5>>")
        .obj(3, "<</Type/Pages/Kids[2 0 R]/Count 5>>");
    let doc = open(pdf.finish());
    assert_eq!(doc.page_count(), 0);
    assert!(matches!(doc.page(0), Err(NovaError::InvalidPage(1))));
}

#[test]
fn large_circular_tree_terminates() {
    // Too large to be counted up front, and its deepest node leads back to the root.
    const DEPTH: u32 = 2000;
    let mut pdf = Pdf::new();
    pdf.obj(1, CATALOG);
    for k in 0..DEPTH {
        let next = if k + 1 == DEPTH { 2 } else { 3 + k };
        pdf.obj(2 + k, format!("<</Type/Pages/Kids[{next} 0 R]/Count 100>>"));
    }
    let doc = open(pdf.finish());
    assert_eq!(doc.page_count(), 100);
    assert!(matches!(doc.page(5), Err(NovaError::InvalidPage(6))));
    assert_eq!(doc.page_count(), 0);
}

#[test]
fn shared_subtrees_do_not_explode() {
    // 40 levels where each node lists the next one twice: 2^40 pages, saturating.
    let mut pdf = Pdf::new();
    pdf.obj(1, CATALOG);
    for k in 0..40 {
        pdf.obj(
            2 + k,
            format!("<</Type/Pages/Kids[{0} 0 R {0} 0 R]>>", 3 + k),
        );
    }
    pdf.obj(42, "<</Type/Page/Mark 0>>");
    let doc = open(pdf.finish());
    assert_eq!(doc.page_count(), u32::MAX as usize);
    assert_eq!(mark(&doc.page(123_456_789).unwrap()), 0);
}

#[test]
fn broken_kids_keep_page_numbers() {
    let mut pdf = Pdf::new();
    pdf.obj(1, CATALOG)
        .obj(
            2,
            "<</Type/Pages/Kids[3 0 R 50 0 R 7 <</Type/Page/Mark 3>> 4 0 R]/Count 5>>",
        )
        .obj(3, "<</Type/Page/Mark 0>>")
        .obj(4, "<</Type/Page/Mark 4>>");
    let doc = open(pdf.finish());
    assert_eq!(doc.page_count(), 5);
    for i in [0, 3, 4] {
        assert_eq!(mark(&doc.page(i).unwrap()), i as i64);
    }
    assert!(doc.page(1).is_err() && doc.page(2).is_err());
}

/// Scale check, meant for `cargo test --release -p nova-parse -- --ignored --nocapture`.
#[test]
#[ignore = "slow in debug builds"]
fn million_level_page_tree() {
    const DEPTH: u32 = 1_000_000;
    let path = std::env::temp_dir().join(format!("nova-comb-{}.pdf", std::process::id()));
    std::fs::write(&path, comb(DEPTH, true)).unwrap();
    let start = Instant::now();
    let doc = PdfDoc::open(&path, Arc::new(NoopDecoder), Budget::default()).unwrap();
    assert_eq!(doc.page_count(), DEPTH as usize);
    println!("open: {:?}", start.elapsed());
    for index in [0, DEPTH - 1, DEPTH / 2, 12_345, DEPTH - 7] {
        let start = Instant::now();
        check_comb(&doc, DEPTH, true, index);
        println!("page {index}: {:?}", start.elapsed());
    }
    let _ = std::fs::remove_file(&path);
}

#[test]
fn strict_dict_start_rejects_damaged_opening() {
    let mut pdf = minimal();
    pdf.obj(
        5,
        "E< /Type /Page /Parent 2 0 R /Contents 4 0 R /MediaBox [0 0 120 80] >>",
    )
    .obj(
        6,
        "junk<< /Type /Page /Parent 2 0 R /Contents 4 0 R /MediaBox [0 0 120 80] >>",
    )
    .obj(7, "E< >>")
    .obj(8, "E 1 2 3")
    .obj(9, "E<not_a_dict>");
    let doc = open(pdf.finish());
    for num in 5..=9 {
        assert!(
            doc.get_object(ObjRef::new(num, 0)).is_err(),
            "object {num} with invalid dictionary opening must fail to parse"
        );
    }
}

#[test]
fn omitted_v2_length_decrypts_as_forty_bits() {
    // Generated with nova-codec's legacy fixture helper for R=3, a 40-bit
    // file key, empty user password, owner password "owner" and P=-44.
    for length in ["", "/Length 40"] {
        let mut pdf = minimal();
        pdf.obj(5, "<916c7fd2>").obj(
            6,
            format!(
                "<< /Filter /Standard /V 2 /R 3 /P -44 {length} \
             /O <61840a4e66456bd408feb9a45fc05fce6d8f57574f1350bf0362c1836240898c> \
             /U <60e45879ce5f73eeff9e6d8e220df6d32a2a2a2a2a2a2a2a2a2a2a2a2a2a2a2a> >>"
            ),
        );
        let at = pdf
            .xref("/Size 7 /Root 1 0 R /Encrypt 6 0 R /ID [(0123456789abcdef)(0123456789abcdef)]");
        pdf.startxref(at);
        let doc = open(pdf.buf);
        assert!(doc.is_encrypted());
        assert_eq!(
            doc.get_object(ObjRef::new(5, 0)).unwrap().as_str_bytes(),
            Some(&b"nova"[..])
        );
    }
}

#[test]
fn damaged_or_non_dict_encrypt_opens_without_decryption() {
    let build_with_encrypt = |enc_obj: Option<&str>, trailer_enc: &str| {
        let mut pdf = minimal();
        if let Some(body) = enc_obj {
            pdf.obj(12, body);
        }
        let at = pdf.xref(&format!("/Size 13 /Root 1 0 R /Encrypt {trailer_enc}"));
        pdf.startxref(at);
        pdf.buf
    };

    // Damaged `/Encrypt` object syntax (`E<` instead of `<<`) is ignored cleanly.
    let damaged_enc = format!(
        "E< /V 5 /R 6 /Length 256 /P -4 /Filter /Standard \
         /O <{0}> /U <{0}> /OE <{1}> /UE <{1}> /Perms <{2}> \
         /CF << /StdCF << /CFM /AESV3 /Length 32 >> >> \
         /StmF /StdCF /StrF /StdCF >>",
        "aa".repeat(48),
        "bb".repeat(32),
        "cc".repeat(16),
    );
    let doc = open(build_with_encrypt(Some(&damaged_enc), "12 0 R"));
    assert_eq!(doc.page_count(), 1);
    assert_eq!(text(&doc, &doc.page(0).unwrap()), "0 0 10 10 re f");

    // Undefined `/Encrypt` reference (`99 0 R` -> null) and non-dict `/Encrypt` open cleanly.
    for (body, ref_str) in [(None, "99 0 R"), (Some("42"), "12 0 R"), (None, "null")] {
        let doc = open(build_with_encrypt(body, ref_str));
        assert_eq!(doc.page_count(), 1);
    }

    // Valid `/Encrypt` dictionary with unsupported `/Filter` must still fail.
    assert!(
        try_open(build_with_encrypt(
            Some("<< /Filter /Adobe.PubSec /V 4 /R 4 >>"),
            "12 0 R"
        ))
        .is_err()
    );

    // Streams that fail codec decoding under damaged `/Encrypt` yield empty bytes rather than
    // failing page rendering, while budget limits and unencrypted codec errors still propagate.
    struct FailingCodec(bool);
    impl StreamDecoder for FailingCodec {
        fn decode_stream(
            &self,
            _data: &[u8],
            _filters: &[&[u8]],
            _parms: &[Option<&PdfDict>],
            _budget: &Budget,
        ) -> NovaResult<Vec<u8>> {
            if self.0 {
                Err(NovaError::LimitExceeded("budget".into()))
            } else {
                Err(NovaError::Codec("ciphertext".into()))
            }
        }
    }
    let build_filtered = |enc_obj: Option<&str>, trailer_enc: Option<&str>| {
        let mut pdf = Pdf::new();
        pdf.obj(1, CATALOG)
            .obj(2, "<</Type/Pages/Kids[3 0 R]/Count 1>>")
            .obj(3, "<</Type/Page/Contents 4 0 R/MediaBox[0 0 200 50]>>")
            .stream(4, "/Filter /FlateDecode", "encrypted-bytes");
        if let Some(body) = enc_obj {
            pdf.obj(12, body);
        }
        let trailer = match trailer_enc {
            Some(e) => format!("/Size 13 /Root 1 0 R /Encrypt {e}"),
            None => "/Size 13 /Root 1 0 R".into(),
        };
        let at = pdf.xref(&trailer);
        pdf.startxref(at);
        pdf.buf
    };
    let doc_damaged = PdfDoc::from_bytes(
        build_filtered(Some(&damaged_enc), Some("12 0 R")),
        Arc::new(FailingCodec(false)),
        Budget::default(),
    )
    .unwrap();
    let page = doc_damaged.page(0).unwrap();
    assert!(
        doc_damaged
            .stream_decoded_bytes(&page.content_streams[0])
            .unwrap()
            .is_empty()
    );

    // Budget errors must never be swallowed even when `/Encrypt` is damaged.
    let doc_limit = PdfDoc::from_bytes(
        build_filtered(Some(&damaged_enc), Some("12 0 R")),
        Arc::new(FailingCodec(true)),
        Budget::default(),
    )
    .unwrap();
    let page = doc_limit.page(0).unwrap();
    assert!(matches!(
        doc_limit.stream_decoded_bytes(&page.content_streams[0]),
        Err(NovaError::LimitExceeded(_))
    ));

    // Normal unencrypted PDFs (or `/Encrypt null`) still report codec errors directly.
    for trailer_enc in [None, Some("null"), Some("99 0 R")] {
        let doc_plain = PdfDoc::from_bytes(
            build_filtered(None, trailer_enc),
            Arc::new(FailingCodec(false)),
            Budget::default(),
        )
        .unwrap();
        let page = doc_plain.page(0).unwrap();
        assert!(matches!(
            doc_plain.stream_decoded_bytes(&page.content_streams[0]),
            Err(NovaError::Codec(_))
        ));
    }
}

#[test]
fn encrypted_attachment_only_opens_without_password() {
    let build = |stmf: &str| {
        let mut pdf = minimal();
        // V=5 R=6 Standard /Encrypt with arbitrary non-empty-password O/U/OE/UE/Perms.
        pdf.obj(
            12,
            format!(
                "<< /V 5 /R 6 /Length 256 /P -4 /Filter /Standard \
                 /O <{0}> /U <{0}> /OE <{1}> /UE <{1}> /Perms <{2}> \
                 /CF << /StdCF << /CFM /AESV3 /Length 32 >> >> \
                 /StmF /{stmf} /StrF /Identity /EFF /StdCF >>",
                "aa".repeat(48),
                "bb".repeat(32),
                "cc".repeat(16),
            ),
        );
        let at = pdf.xref("/Size 13 /Root 1 0 R /Encrypt 12 0 R");
        pdf.startxref(at);
        pdf.buf
    };

    // Document strings & streams are /Identity -> opens cleanly without user password.
    let doc = open(build("Identity"));
    assert_eq!(doc.page_count(), 1);
    assert_eq!(text(&doc, &doc.page(0).unwrap()), "0 0 10 10 re f");

    // Document streams encrypted with /StdCF -> empty password must still fail authentication.
    assert!(try_open(build("StdCF")).is_err());
}

#[test]
fn catalog_pages_pointing_to_leaf_page() {
    // Case A: /Pages points to a /Page whose /Parent is a multi-page /Pages root.
    let mut pdf = Pdf::new();
    pdf.obj(1, "<</Type/Catalog/Pages 3 0 R>>")
        .obj(2, "<</Type/Pages/Kids[3 0 R 4 0 R]/Count 2>>")
        .obj(3, "<</Type/Page/Parent 2 0 R/Mark 0>>")
        .obj(4, "<</Type/Page/Parent 2 0 R/Mark 1>>");
    let doc = open(pdf.finish());
    assert_eq!(doc.page_count(), 2);
    assert_eq!(mark(&doc.page(0).unwrap()), 0);
    assert_eq!(mark(&doc.page(1).unwrap()), 1);

    // Case B: /Pages points to a standalone /Page with no /Parent.
    let mut pdf = Pdf::new();
    pdf.obj(1, "<</Type/Catalog/Pages 3 0 R>>")
        .obj(3, "<</Type/Page/Mark 7/MediaBox[0 0 150 250]>>");
    let doc = open(pdf.finish());
    assert_eq!(doc.page_count(), 1);
    let page = doc.page(0).unwrap();
    assert_eq!(page.obj_ref, Some(ObjRef::new(3, 0)));
    assert_eq!(mark(&page), 7);
    assert_eq!(page.media_box, Rect::new(0.0, 0.0, 150.0, 250.0));

    // Case C: /Pages points to a /Page with a circular /Parent chain.
    let mut pdf = Pdf::new();
    pdf.obj(1, "<</Type/Catalog/Pages 3 0 R>>")
        .obj(3, "<</Type/Page/Parent 3 0 R/Mark 9>>");
    let doc = open(pdf.finish());
    assert_eq!(doc.page_count(), 1);
    assert_eq!(mark(&doc.page(0).unwrap()), 9);
}

#[test]
fn medium_width_tree_prefetch_boundary() {
    // Nodes with 7, 8, 9, and 15 kids straddling MAX_PREFETCH_KIDS=8, with /Kids before /Count
    // and inheritable /Rotate placed after /Kids, above SMALL_TREE so descend trusts /Count.
    let widths = [7u32, 8, 9, 15];
    let groups = 12u32;
    let total: u32 = widths.iter().sum::<u32>() * groups;
    let mut pdf = Pdf::new();
    pdf.obj(1, CATALOG);
    let mut root_kids = String::new();
    let mut next_obj = 3u32;
    let mut mark_id = 0u32;
    for g in 0..groups {
        for (wi, &w) in widths.iter().enumerate() {
            let node_obj = next_obj;
            next_obj += 1;
            root_kids += &format!("{node_obj} 0 R ");
            let mut kids_str = String::new();
            for _ in 0..w {
                let page_obj = next_obj;
                next_obj += 1;
                kids_str += &format!("{page_obj} 0 R ");
                pdf.obj(page_obj, format!("<</Type/Page/Mark {mark_id}>>"));
                mark_id += 1;
            }
            let rot = ((g as usize + wi) % 4) * 90;
            // Alternate key order and put /Rotate after /Kids to verify prefetch never skips it.
            let body = if wi % 2 == 0 {
                format!("<</Kids[{kids_str}]/Type/Pages/Count {w}/Rotate {rot}>>")
            } else {
                format!("<</Type/Pages/Count {w}/Kids[{kids_str}]/Rotate {rot}>>")
            };
            pdf.obj(node_obj, body);
        }
    }
    pdf.obj(
        2,
        format!("<</Type/Pages/Kids[{root_kids}]/Count {total}>>"),
    );
    let doc = open(pdf.finish());
    assert_eq!(doc.page_count(), total as usize);
    let mut idx = 0usize;
    for g in 0..groups {
        for (wi, &w) in widths.iter().enumerate() {
            let want_rot = (((g as usize + wi) % 4) * 90) as i32;
            for _ in 0..w {
                let page = doc.page(idx).unwrap();
                assert_eq!(mark(&page), idx as i64);
                assert_eq!(page.rotate, want_rot);
                idx += 1;
            }
        }
    }
}

#[test]
fn objstm_header_comments_and_wrong_index_fallback() {
    let objects = [
        "<</Type/Catalog/Pages 2 0 R>>",
        "<</Type/Pages/Kids[3 0 R]/Count 1>>",
        "<</Type/Page/Contents 4 0 R/MediaBox[0 0 11 13]>>",
    ];
    let mut header = String::from("% comment in ObjStm header\n");
    let mut body = String::new();
    for (i, o) in objects.iter().enumerate() {
        header += &format!("{} {} ", i + 1, body.len());
        body += o;
        body += " ";
    }
    let mut pdf = Pdf::new();
    pdf.stream(4, "", "from-objstm");
    pdf.stream(
        5,
        &format!("/Type/ObjStm/N 3/First {}", header.len()),
        header + &body,
    );
    let at = pdf.buf.len();
    // Deliberately swap indices inside ObjStm 5 to exercise lazy by_number binary search.
    let table = vec![
        (0, 0, 65535),
        (2, 5, 2), // obj 1 actually at index 0
        (2, 5, 0), // obj 2 actually at index 1
        (2, 5, 1), // obj 3 actually at index 2
        (1, pdf.offsets[&4] as u32, 0),
        (1, pdf.offsets[&5] as u32, 0),
        (1, at as u32, 0),
    ];
    pdf.stream(6, "/Type/XRef/Root 1 0 R/W[1 4 2]/Size 7", rows(&table));
    pdf.startxref(at);
    let doc = open(pdf.buf);
    let page = doc.page(0).unwrap();
    assert_eq!(page.media_box, Rect::new(0.0, 0.0, 11.0, 13.0));
    assert_eq!(text(&doc, &page), "from-objstm");
}
