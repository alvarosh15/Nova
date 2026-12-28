//! Nova command line: renders pages to image files and reports each step as a line of JSON, for
//! other programs to drive it (docs/ARCHITECTURE.md §3).
//!
//! ```text
//! nova FILE.pdf SIDE_PX PREFIX PAGE [PAGE...]
//! nova --serve FILE.pdf
//! ```
//!
//! Emits one flushed JSON line per step on standard output and writes `<PREFIX>_p<N>.ppm` (binary
//! P6) for each page. Pages count from 1. Objects that could not be painted are reported on
//! standard error. It ends as soon as a line cannot be written, since nobody would know the rest.

#![forbid(unsafe_code)]

use nova_core::{Budget, NovaResult};
use nova_parse::PdfDoc;
use nova_render::{CodecStreamDecoder, RenderSession, RenderedPage};
use std::ffi::{OsStr, OsString};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

const MAX_REQUEST_BYTES: usize = 65_536;
const ENGINE_NAME: &str = "Nova";
const ENGINE_VERSION: &str = env!("CARGO_PKG_VERSION");

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write as _;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Writes one line at once.
fn emit(out: &mut impl Write, line: &str) -> io::Result<()> {
    writeln!(out, "{line}")?;
    out.flush()
}

fn engine_line() -> String {
    format!(
        "{{\"paso\":\"motor\",\"nombre\":{},\"version\":{}}}",
        json_escape(ENGINE_NAME),
        json_escape(ENGINE_VERSION)
    )
}

fn open_line(seconds: f64, pages: usize) -> String {
    format!("{{\"paso\":\"abrir\",\"s\":{seconds:.6},\"paginas\":{pages}}}")
}

fn open_error_line(message: &str) -> String {
    format!("{{\"paso\":\"abrir\",\"error\":{}}}", json_escape(message))
}

fn page_line(n: usize, seconds: f64, page: &RenderedPage) -> String {
    format!(
        "{{\"paso\":\"pagina\",\"n\":{n},\"s\":{seconds:.6},\"pt\":[{:.3},{:.3}],\"px\":[{},{}]}}",
        page.width_pt, page.height_pt, page.pixmap.width, page.pixmap.height
    )
}

fn page_error_line(n: usize, message: &str) -> String {
    format!(
        "{{\"paso\":\"pagina\",\"n\":{n},\"error\":{}}}",
        json_escape(message)
    )
}

fn render_to(
    session: &mut RenderSession<'_>,
    n: usize,
    side: u32,
    output: &Path,
) -> NovaResult<String> {
    let start = Instant::now();
    let (page, warnings) = session.render_page(n - 1, side)?;
    let seconds = start.elapsed().as_secs_f64();
    for warning in warnings {
        let _ = writeln!(io::stderr(), "page {n}: {warning}");
    }
    page.pixmap.write_ppm(output)?;
    Ok(page_line(n, seconds, &page))
}

/// File for page `n`. The prefix may be any path, even if it is not valid text.
fn output_path(prefix: &OsStr, n: usize) -> PathBuf {
    let mut path = prefix.to_os_string();
    path.push(format!("_p{n}.ppm"));
    path.into()
}

/// Opens a file and reports it, or why it could not be opened.
fn open(file: &OsStr, out: &mut impl Write) -> io::Result<Option<PdfDoc>> {
    let start = Instant::now();
    match PdfDoc::open(file, Arc::new(CodecStreamDecoder), Budget::default()) {
        Ok(doc) => {
            let seconds = start.elapsed().as_secs_f64();
            emit(out, &open_line(seconds, doc.page_count()))?;
            Ok(Some(doc))
        }
        Err(e) => {
            emit(out, &open_error_line(&e.to_string()))?;
            Ok(None)
        }
    }
}

/// Runs `body` with a session, and reports the failure of the session itself.
fn with_session<W: Write + Send>(
    doc: &PdfDoc,
    out: &mut W,
    body: impl FnOnce(&mut RenderSession<'_>, &mut W) -> io::Result<bool> + Send,
) -> io::Result<bool> {
    match RenderSession::run(doc, |session| body(session, out)) {
        Ok(result) => result,
        Err(e) => {
            emit(out, &page_error_line(0, &e.to_string()))?;
            Ok(false)
        }
    }
}

/// Path made of the bytes of a request.
#[cfg(unix)]
fn path_from_bytes(bytes: &[u8]) -> Option<&Path> {
    use std::os::unix::ffi::OsStrExt;
    Some(Path::new(OsStr::from_bytes(bytes)))
}

#[cfg(not(unix))]
fn path_from_bytes(bytes: &[u8]) -> Option<&Path> {
    std::str::from_utf8(bytes).ok().map(Path::new)
}

/// Page, side and output of a request. Numbers that are not valid are `None`.
fn parse_request(line: &[u8]) -> Option<(Option<usize>, Option<u32>, &Path)> {
    fn number<T: std::str::FromStr>(field: &[u8]) -> Option<T> {
        std::str::from_utf8(field).ok()?.trim().parse().ok()
    }
    let mut fields = line.splitn(3, |b| *b == b'\t');
    let (page, side) = (fields.next()?, fields.next()?);
    let output = path_from_bytes(fields.next()?)?;
    Some((number(page), number(side), output))
}

/// Interactive session mode (`nova --serve FILE.pdf`): keeps one `RenderSession` alive across
/// requests read from `input` (`<page>\t<side_px>\t<output.ppm>`), emitting one JSON line per step.
fn serve(
    file: &OsStr,
    mut input: impl BufRead + Send,
    out: &mut (impl Write + Send),
) -> io::Result<bool> {
    emit(out, &engine_line())?;
    let Some(doc) = open(file, out)? else {
        return Ok(false);
    };
    let count = doc.page_count();
    with_session(&doc, out, |session, out| {
        let mut buffer = Vec::new();
        loop {
            buffer.clear();
            // Read one extra byte to distinguish an exact-size request from a
            // truncated prefix. Never interpret the tail as another request.
            let n = input
                .by_ref()
                .take(MAX_REQUEST_BYTES as u64 + 1)
                .read_until(b'\n', &mut buffer)?;
            if n == 0 {
                return Ok(true);
            }
            if n > MAX_REQUEST_BYTES {
                emit(out, &page_error_line(0, "request too long"))?;
                return Ok(false);
            }
            let line = buffer.strip_suffix(b"\n").unwrap_or(&buffer);
            let line = line.strip_suffix(b"\r").unwrap_or(line);
            match line.trim_ascii() {
                b"" => continue,
                b"quit" => return Ok(true),
                _ => {}
            }
            let answer = match parse_request(line) {
                None => page_error_line(0, "invalid request"),
                Some((Some(n), Some(0), _)) => page_error_line(n, "invalid side in pixels"),
                Some((Some(n), Some(side), output)) if (1..=count).contains(&n) => {
                    render_to(session, n, side, output)
                        .unwrap_or_else(|e| page_error_line(n, &e.to_string()))
                }
                Some((Some(n), Some(_), _)) => page_error_line(n, "page out of range"),
                Some(_) => page_error_line(0, "invalid page or side"),
            };
            emit(out, &answer)?;
        }
    })
}

/// Renders some pages. Says whether all of them could be rendered.
fn render_pages(
    (file, side, prefix, pages): (&OsStr, &OsStr, &OsStr, &[OsString]),
    out: &mut (impl Write + Send),
) -> io::Result<bool> {
    emit(out, &engine_line())?;
    let side = side.to_str().and_then(|s| s.parse::<u32>().ok());
    let Some(side) = side.filter(|s| *s > 0) else {
        emit(out, &open_error_line("invalid side in pixels"))?;
        return Ok(false);
    };
    let Some(doc) = open(file, out)? else {
        return Ok(false);
    };
    let count = doc.page_count();
    // All the pages in the same session, which remembers what they share.
    with_session(&doc, out, |session, out| {
        let mut complete = true;
        for argument in pages {
            // The time covers the rendering only.
            let line = match argument.to_str().and_then(|s| s.parse::<usize>().ok()) {
                Some(n) if (1..=count).contains(&n) => {
                    render_to(session, n, side, &output_path(prefix, n))
                        .map_err(|e| page_error_line(n, &e.to_string()))
                }
                Some(n) => Err(page_error_line(n, "page out of range")),
                None => Err(page_error_line(0, "invalid page number")),
            };
            complete &= line.is_ok();
            emit(out, &line.unwrap_or_else(|error| error))?;
        }
        Ok(complete)
    })
}

fn main() -> ExitCode {
    let args: Vec<OsString> = std::env::args_os().collect();
    let out = &mut io::stdout();
    let result = match args.as_slice() {
        [_, flag, file] if flag == "--serve" => serve(file, BufReader::new(io::stdin()), out),
        [_, file, side, prefix, pages @ ..] if !pages.is_empty() => {
            render_pages((file, side, prefix, pages), out)
        }
        _ => {
            let _ = writeln!(
                io::stderr(),
                "Usage: nova <file.pdf> <side_px> <prefix> <page> [page...]"
            );
            let _ = writeln!(io::stderr(), "       nova --serve <file.pdf>");
            return ExitCode::from(2);
        }
    };
    match result {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(e) => {
            // Standard error can also be closed.
            let _ = writeln!(io::stderr(), "I/O error: {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nova_core::Pixmap;

    #[test]
    fn lines_follow_the_protocol() {
        assert_eq!(
            engine_line(),
            format!("{{\"paso\":\"motor\",\"nombre\":\"Nova\",\"version\":\"{ENGINE_VERSION}\"}}")
        );
        assert_eq!(
            open_line(0.002, 100),
            r#"{"paso":"abrir","s":0.002000,"paginas":100}"#
        );
        let page = RenderedPage {
            pixmap: Pixmap::new_white(773, 1000, 1 << 24).unwrap(),
            width_pt: 612.0,
            height_pt: 792.0,
        };
        assert_eq!(
            page_line(1, 0.015, &page),
            r#"{"paso":"pagina","n":1,"s":0.015000,"pt":[612.000,792.000],"px":[773,1000]}"#
        );
        assert_eq!(
            page_error_line(2, "a \"b\"\\\n"),
            r#"{"paso":"pagina","n":2,"error":"a \"b\"\\\u000a"}"#
        );
    }

    /// Folder that is deleted at the end, with a document of two pages of 100 by 50 points.
    struct Folder(PathBuf);

    impl Folder {
        fn new(name: &str) -> Self {
            let path = std::env::temp_dir().join(format!("nova-{}-{name}", std::process::id()));
            std::fs::create_dir_all(&path).unwrap();
            std::fs::write(path.join("a.pdf"), document()).unwrap();
            Self(path)
        }

        fn file(&self, name: impl AsRef<Path>) -> OsString {
            self.0.join(name).into_os_string()
        }
    }

    impl Drop for Folder {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn document() -> Vec<u8> {
        let page = "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 50] >>";
        let objects = [
            "<< /Type /Catalog /Pages 2 0 R >>",
            "<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>",
            page,
            page,
        ];
        let mut out = String::from("%PDF-1.7\n");
        let mut table = String::from("xref\n0 5\n0000000000 65535 f \n");
        for (i, body) in objects.iter().enumerate() {
            table.push_str(&format!("{:010} 00000 n \n", out.len()));
            out.push_str(&format!("{} 0 obj\n{body}\nendobj\n", i + 1));
        }
        let start = out.len();
        out.push_str(&table);
        out.push_str(&format!(
            "trailer\n<< /Size 5 /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n"
        ));
        out.into_bytes()
    }

    /// Output that breaks after some lines.
    struct Broken {
        lines: usize,
        when_flushed: bool,
    }

    impl Write for Broken {
        fn write(&mut self, data: &[u8]) -> io::Result<usize> {
            if self.lines == 0 && !self.when_flushed {
                return Err(io::ErrorKind::BrokenPipe.into());
            }
            Ok(data.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            if self.lines == 0 {
                return Err(io::ErrorKind::BrokenPipe.into());
            }
            self.lines -= 1;
            Ok(())
        }
    }

    fn pages(numbers: &[&str]) -> Vec<OsString> {
        numbers.iter().map(OsString::from).collect()
    }

    #[test]
    fn pages_are_written_and_reported() {
        let folder = Folder::new("pages");
        let (file, prefix) = (folder.file("a.pdf"), folder.file("out"));
        let run = |side: &str, numbers: &[&str]| {
            let mut out = Vec::new();
            let pages = pages(numbers);
            let request = (&*file, OsStr::new(side), &*prefix, &*pages);
            let complete = render_pages(request, &mut out).unwrap();
            (complete, String::from_utf8(out).unwrap())
        };
        let (complete, lines) = run("10", &["2", "1"]);
        assert!(complete && lines.lines().count() == 4, "{lines}");
        assert!(
            lines.contains("\"n\":2") && lines.contains("\"px\":[10,5]"),
            "{lines}"
        );
        for n in [1, 2] {
            let image = std::fs::read(folder.file(format!("out_p{n}.ppm"))).unwrap();
            assert_eq!(image, [&b"P6\n10 5\n255\n"[..], &[255; 150]].concat());
        }
        let (complete, lines) = run("10", &["3", "x", "1"]);
        assert!(!complete && lines.lines().count() == 5, "{lines}");
        assert!(!run("0", &["1"]).0);
    }

    #[test]
    fn an_output_that_breaks_is_a_failure() {
        let folder = Folder::new("broken");
        let (file, prefix) = (folder.file("a.pdf"), folder.file("out"));
        for when_flushed in [false, true] {
            for lines in 0..=4 {
                let mut out = Broken {
                    lines,
                    when_flushed,
                };
                let pages = pages(&["1", "2"]);
                let request = (&*file, OsStr::new("10"), &*prefix, &*pages);
                let result = render_pages(request, &mut out);
                assert_eq!(result.is_ok(), lines == 4, "{lines}");
                // Nothing else is rendered.
                let second = PathBuf::from(folder.file("out_p2.ppm"));
                assert_eq!(second.exists(), lines >= 3, "{lines}");
                let _ = std::fs::remove_file(second);
            }
            let mut out = Broken {
                lines: 2,
                when_flushed,
            };
            assert!(serve(&file, &b"quit\n"[..], &mut out).is_ok());
            out.lines = 2;
            assert!(serve(&file, &b"9\t9\tx\nquit\n"[..], &mut out).is_err());
        }
    }

    #[test]
    fn serve_caps_unterminated_lines() {
        let folder = Folder::new("cap");
        for extra in [0, 1, MAX_REQUEST_BYTES] {
            let bytes = vec![b' '; MAX_REQUEST_BYTES + extra];
            let mut input = io::Cursor::new(bytes);
            let mut out = Vec::new();
            assert_eq!(
                serve(&folder.file("a.pdf"), &mut input, &mut out).unwrap(),
                extra == 0
            );
            assert_eq!(input.position() as usize, MAX_REQUEST_BYTES + extra.min(1));
            assert_eq!(
                String::from_utf8(out).unwrap().contains("request too long"),
                extra != 0
            );
        }
    }

    #[test]
    fn requests_are_answered_one_by_one() {
        let folder = Folder::new("serve");
        let output = folder.file("with a space ");
        let mut input = b"1\t10\t".to_vec();
        input.extend(output.as_encoded_bytes());
        input.extend(b"\r\n\n1\t10\n1\t0\tx\n3\t10\tx\nz\t10\tx\nquit\n1\t10\tx\n");
        let mut out = Vec::new();
        assert!(serve(&folder.file("a.pdf"), &input[..], &mut out).unwrap());
        assert!(Path::new(&output).exists());
        let out = String::from_utf8(out).unwrap();
        let answers: Vec<&str> = out.lines().skip(3).collect();
        let expected = [
            page_error_line(0, "invalid request"),
            page_error_line(1, "invalid side in pixels"),
            page_error_line(3, "page out of range"),
            page_error_line(0, "invalid page or side"),
        ];
        assert_eq!(answers, expected);
    }

    #[cfg(unix)]
    #[test]
    fn paths_do_not_have_to_be_text() {
        use std::os::unix::ffi::{OsStrExt, OsStringExt};
        let prefix = OsString::from_vec(b"relative/a\xFF\xFEb".to_vec());
        let path = output_path(&prefix, 12);
        assert_eq!(path.as_os_str().as_bytes(), b"relative/a\xFF\xFEb_p12.ppm");
        let (page, side, path) = parse_request(b"3\t100\trelative/\xFF\t.ppm").unwrap();
        assert_eq!((page, side), (Some(3), Some(100)));
        assert_eq!(path.as_os_str().as_bytes(), b"relative/\xFF\t.ppm");
    }
}
