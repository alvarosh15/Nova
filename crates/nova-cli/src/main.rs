//! NovaPDF CLI binary speaking the PDF Arena adapter protocol (`comun.h`):
//!
//!   novapdf FILE.pdf SIDE_PX PREFIX PAGE [PAGE...]
//!
//! Emits one flushed JSON line per step to stdout and writes `<PREFIX>_p<N>.ppm` (binary P6).

use std::io::{self, Write};
use std::process::ExitCode;

const MOTOR_NAME: &str = "NovaPDF";
const MOTOR_VERSION: &str = env!("CARGO_PKG_VERSION");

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

fn emit_motor() {
    let mut out = io::stdout().lock();
    let _ = writeln!(
        out,
        "{{\"paso\":\"motor\",\"nombre\":{},\"version\":{}}}",
        json_escape(MOTOR_NAME),
        json_escape(MOTOR_VERSION)
    );
    let _ = out.flush();
}

fn emit_error(paso: &str, page: Option<usize>, msg: &str) {
    let mut out = io::stdout().lock();
    match page {
        Some(n) => {
            let _ = writeln!(
                out,
                "{{\"paso\":{},\"n\":{n},\"error\":{}}}",
                json_escape(paso),
                json_escape(msg)
            );
        }
        None => {
            let _ = writeln!(
                out,
                "{{\"paso\":{},\"error\":{}}}",
                json_escape(paso),
                json_escape(msg)
            );
        }
    }
    let _ = out.flush();
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 5 {
        eprintln!("Usage: novapdf <file.pdf> <side_px> <prefix> <page> [page...]");
        return ExitCode::from(2);
    }

    emit_motor();

    let _pdf_path = &args[1];
    let _side_px: u32 = match args[2].parse() {
        Ok(v) if v > 0 => v,
        _ => {
            emit_error("abrir", None, "invalid side_px");
            return ExitCode::from(1);
        }
    };
    let _prefix = &args[3];
    let _pages: Vec<usize> = args[4..]
        .iter()
        .filter_map(|s| s.parse::<usize>().ok())
        .collect();

    emit_error("abrir", None, "NovaPDF engine not yet implemented (Phase 0 skeleton)");
    ExitCode::from(1)
}
