//! NovaPDF command line, which speaks the adapter protocol of PDF Arena (docs/ARCHITECTURE.md §3):
//!
//! ```text
//! novapdf FILE.pdf SIDE_PX PREFIX PAGE [PAGE...]
//! ```
//!
//! Emits one flushed JSON line per step on standard output and writes `<PREFIX>_p<N>.ppm` (binary
//! P6) for each page. Pages count from 1. Objects that could not be painted are reported on
//! standard error.

#![forbid(unsafe_code)]

use nova_core::{Budget, NovaResult};
use nova_parse::PdfDoc;
use nova_render::{CodecStreamDecoder, RenderSession, RenderedPage};
use std::io::{self, BufRead, Write};
use std::path::Path;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

const ENGINE_NAME: &str = "NovaPDF";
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

/// Writes one line. A closed standard output leaves nobody to report the failure to.
fn emit(line: &str) {
    let mut out = io::stdout().lock();
    let _ = writeln!(out, "{line}").and_then(|()| out.flush());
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
        eprintln!("page {n}: {warning}");
    }
    page.pixmap.write_ppm(output)?;
    Ok(page_line(n, seconds, &page))
}

/// Renders page `n`, counting from 1, and returns its line. The time covers the rendering only.
fn render(
    session: &mut RenderSession<'_>,
    n: usize,
    side: u32,
    prefix: &str,
) -> NovaResult<String> {
    let output = format!("{prefix}_p{n}.ppm");
    render_to(session, n, side, Path::new(&output))
}

/// Interactive session mode (`novapdf --serve FILE.pdf`): keeps one `RenderSession` alive across
/// requests read from stdin (`<page>\t<side_px>\t<output.ppm>`), emitting one JSON line per step.
fn run_serve(file: &str) -> ExitCode {
    emit(&engine_line());
    let start = Instant::now();
    let doc = match PdfDoc::open(file, Arc::new(CodecStreamDecoder), Budget::default()) {
        Ok(doc) => doc,
        Err(e) => {
            emit(&open_error_line(&e.to_string()));
            return ExitCode::FAILURE;
        }
    };
    let count = doc.page_count();
    emit(&open_line(start.elapsed().as_secs_f64(), count));

    let res = RenderSession::run(&doc, |session| {
        let stdin = io::stdin();
        for line in stdin.lock().lines() {
            let Ok(line) = line else {
                break;
            };
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if trimmed == "quit" {
                break;
            }
            let mut parts = trimmed.splitn(3, '\t');
            let Some(page_s) = parts.next() else {
                emit(&page_error_line(0, "invalid request"));
                continue;
            };
            let Some(side_s) = parts.next() else {
                emit(&page_error_line(0, "invalid request"));
                continue;
            };
            let Some(out_s) = parts.next() else {
                emit(&page_error_line(0, "invalid request"));
                continue;
            };
            let line_out = match (page_s.parse::<usize>(), side_s.parse::<u32>()) {
                (Ok(n), Ok(side)) if (1..=count).contains(&n) && side > 0 => {
                    render_to(session, n, side, Path::new(out_s))
                        .map_err(|e| page_error_line(n, &e.to_string()))
                }
                (Ok(n), Ok(0)) => Err(page_error_line(n, "invalid side in pixels")),
                (Ok(n), Ok(_)) => Err(page_error_line(n, "page out of range")),
                _ => Err(page_error_line(0, "invalid page or side")),
            };
            emit(&line_out.unwrap_or_else(|error| error));
        }
    });
    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            emit(&page_error_line(0, &e.to_string()));
            ExitCode::FAILURE
        }
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args_os()
        .map(|a| a.to_string_lossy().into_owned())
        .collect();
    if let [_, flag, file] = args.as_slice()
        && flag == "--serve"
    {
        return run_serve(file);
    }
    let [_, file, side, prefix, pages @ ..] = args.as_slice() else {
        eprintln!("Usage: novapdf <file.pdf> <side_px> <prefix> <page> [page...]");
        return ExitCode::from(2);
    };
    if pages.is_empty() {
        eprintln!("Usage: novapdf <file.pdf> <side_px> <prefix> <page> [page...]");
        return ExitCode::from(2);
    }

    emit(&engine_line());
    let Some(side) = side.parse::<u32>().ok().filter(|s| *s > 0) else {
        emit(&open_error_line("invalid side in pixels"));
        return ExitCode::FAILURE;
    };

    let start = Instant::now();
    let doc = match PdfDoc::open(file, Arc::new(CodecStreamDecoder), Budget::default()) {
        Ok(doc) => doc,
        Err(e) => {
            emit(&open_error_line(&e.to_string()));
            return ExitCode::FAILURE;
        }
    };
    let count = doc.page_count();
    emit(&open_line(start.elapsed().as_secs_f64(), count));

    // All the pages in the same session, which remembers what they share.
    let complete = RenderSession::run(&doc, |session| {
        let mut complete = true;
        for argument in pages {
            let line = match argument.parse::<usize>() {
                Ok(n) if (1..=count).contains(&n) => {
                    render(session, n, side, prefix).map_err(|e| page_error_line(n, &e.to_string()))
                }
                Ok(n) => Err(page_error_line(n, "page out of range")),
                Err(_) => Err(page_error_line(0, "invalid page number")),
            };
            emit(&line.unwrap_or_else(|error| {
                complete = false;
                error
            }));
        }
        complete
    });
    match complete {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(e) => {
            emit(&page_error_line(0, &e.to_string()));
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
            format!(
                "{{\"paso\":\"motor\",\"nombre\":\"NovaPDF\",\"version\":\"{ENGINE_VERSION}\"}}"
            )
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
}
