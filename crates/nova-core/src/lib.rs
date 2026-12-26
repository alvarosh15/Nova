//! Core types, error handling, resource budgets, 2D geometry (`f64`), pixmap/PPM I/O,
//! and bounded worker-pool primitives shared across all NovaPDF crates.

#![forbid(unsafe_code)]

pub mod path;
pub mod pool;

use std::fmt;
use std::io::{self, IoSlice, Write};
use std::path::Path;

pub type NovaResult<T> = Result<T, NovaError>;

/// Unified error type across the entire NovaPDF engine.
/// Malformed or hostile PDFs MUST return a clean `NovaError` rather than panicking.
#[derive(Debug)]
pub enum NovaError {
    Io(io::Error),
    Parse(String),
    Codec(String),
    Font(String),
    Color(String),
    Function(String),
    Render(String),
    Unsupported(String),
    LimitExceeded(String),
    InvalidPage(usize),
}

impl fmt::Display for NovaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "I/O error: {e}"),
            Self::Parse(m) => write!(f, "parse error: {m}"),
            Self::Codec(m) => write!(f, "codec error: {m}"),
            Self::Font(m) => write!(f, "font error: {m}"),
            Self::Color(m) => write!(f, "color error: {m}"),
            Self::Function(m) => write!(f, "function error: {m}"),
            Self::Render(m) => write!(f, "render error: {m}"),
            Self::Unsupported(m) => write!(f, "unsupported feature: {m}"),
            Self::LimitExceeded(m) => write!(f, "resource limit exceeded: {m}"),
            Self::InvalidPage(n) => write!(f, "invalid page number: {n}"),
        }
    }
}

impl std::error::Error for NovaError {}

impl From<io::Error> for NovaError {
    fn from(value: io::Error) -> Self {
        Self::Io(value)
    }
}

/// Explicit safety limits to protect against hostile PDFs (zip bombs, cycles, huge allocations).
#[derive(Debug, Clone, Copy)]
pub struct Budget {
    pub max_memory_bytes: usize,
    pub max_recursion_depth: usize,
    pub max_stream_output_bytes: usize,
    pub max_image_pixels: u64,
    pub max_page_tree_steps: usize,
    pub max_ps_stack: usize,
    pub max_ps_ops: usize,
}

impl Default for Budget {
    fn default() -> Self {
        Self {
            max_memory_bytes: 4 * 1024 * 1024 * 1024, // 4 GiB default working budget (arena ceiling is 24 GiB)
            max_recursion_depth: 64,
            max_stream_output_bytes: 512 * 1024 * 1024,
            max_image_pixels: 4_000_000_000, // supports streaming gigapixel (~2.15e9 px) safely
            max_page_tree_steps: 2_000_000,  // supports 1M degenerate page tree iteratively
            max_ps_stack: 4096,
            max_ps_ops: 2_000_000,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Point {
    pub x: f64,
    pub y: f64,
}

impl Point {
    pub const fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rect {
    pub x0: f64,
    pub y0: f64,
    pub x1: f64,
    pub y1: f64,
}

impl Rect {
    pub fn new(x0: f64, y0: f64, x1: f64, y1: f64) -> Self {
        Self {
            x0: x0.min(x1),
            y0: y0.min(y1),
            x1: x0.max(x1),
            y1: y0.max(y1),
        }
    }

    pub fn width(self) -> f64 {
        (self.x1 - self.x0).max(0.0)
    }

    pub fn height(self) -> f64 {
        (self.y1 - self.y0).max(0.0)
    }

    pub fn intersect(self, other: Self) -> Option<Self> {
        let x0 = self.x0.max(other.x0);
        let y0 = self.y0.max(other.y0);
        let x1 = self.x1.min(other.x1);
        let y1 = self.y1.min(other.y1);
        if x1 > x0 && y1 > y0 {
            Some(Self { x0, y0, x1, y1 })
        } else {
            None
        }
    }
}

/// 2D affine transform matrix `[a b c d e f]` in PDF row-vector convention:
/// `x' = a*x + c*y + e`, `y' = b*x + d*y + f`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Matrix {
    pub a: f64,
    pub b: f64,
    pub c: f64,
    pub d: f64,
    pub e: f64,
    pub f: f64,
}

impl Matrix {
    pub const IDENTITY: Self = Self {
        a: 1.0,
        b: 0.0,
        c: 0.0,
        d: 1.0,
        e: 0.0,
        f: 0.0,
    };

    pub const fn new(a: f64, b: f64, c: f64, d: f64, e: f64, f: f64) -> Self {
        Self { a, b, c, d, e, f }
    }

    #[inline]
    pub fn transform_point(self, p: Point) -> Point {
        Point {
            x: self.a * p.x + self.c * p.y + self.e,
            y: self.b * p.x + self.d * p.y + self.f,
        }
    }

    /// Concatenates `self` (applied first) followed by `next` (`self * next` in PDF row-vector order).
    #[inline]
    pub fn concat(self, next: Self) -> Self {
        Self {
            a: self.a * next.a + self.b * next.c,
            b: self.a * next.b + self.b * next.d,
            c: self.c * next.a + self.d * next.c,
            d: self.c * next.b + self.d * next.d,
            e: self.e * next.a + self.f * next.c + next.e,
            f: self.e * next.b + self.f * next.d + next.f,
        }
    }

    #[inline]
    pub fn determinant(self) -> f64 {
        self.a * self.d - self.b * self.c
    }

    pub fn invert(self) -> Option<Self> {
        let det = self.determinant();
        if !det.is_finite() || det.abs() < 1e-30 {
            return None;
        }
        let inv = 1.0 / det;
        Some(Self {
            a: self.d * inv,
            b: -self.b * inv,
            c: -self.c * inv,
            d: self.a * inv,
            e: (self.c * self.f - self.d * self.e) * inv,
            f: (self.b * self.e - self.a * self.f) * inv,
        })
    }
}

/// Computes target pixel dimensions fitting the longest side to `max_side` (matching `comun.h::encajar`).
pub fn fit_dimensions(w_pt: f64, h_pt: f64, max_side: u32) -> NovaResult<(u32, u32)> {
    if !w_pt.is_finite() || !h_pt.is_finite() || w_pt <= 0.0 || h_pt <= 0.0 || max_side == 0 {
        return Err(NovaError::Render(format!(
            "invalid page dimensions: {w_pt}x{h_pt}, max_side={max_side}"
        )));
    }
    let side = f64::from(max_side);
    let (wpx, hpx) = if w_pt >= h_pt {
        (max_side, (side * h_pt / w_pt + 0.5) as u32)
    } else {
        ((side * w_pt / h_pt + 0.5) as u32, max_side)
    };
    Ok((wpx.max(1), hpx.max(1)))
}

/// Packed 8-bit RGB output buffer (row-major, top-down).
#[derive(Debug, Clone)]
pub struct Pixmap {
    pub width: u32,
    pub height: u32,
    pub rgb: Vec<u8>,
}

impl Pixmap {
    pub fn new_white(width: u32, height: u32, max_bytes: usize) -> NovaResult<Self> {
        let len = (width as usize)
            .checked_mul(height as usize)
            .and_then(|px| px.checked_mul(3))
            .ok_or_else(|| NovaError::LimitExceeded("pixmap size overflow".into()))?;
        if len > max_bytes {
            return Err(NovaError::LimitExceeded(format!(
                "pixmap allocation {len} exceeds budget {max_bytes}"
            )));
        }
        Ok(Self {
            width,
            height,
            rgb: vec![255u8; len],
        })
    }

    pub fn write_ppm(&self, path: &Path) -> NovaResult<()> {
        let mut file = std::fs::File::create(path)?;
        let mut hdr_buf = [0u8; 64];
        let hdr_len = {
            let mut cursor = io::Cursor::new(&mut hdr_buf[..]);
            write!(cursor, "P6\n{} {}\n255\n", self.width, self.height)?;
            cursor.position() as usize
        };
        // Combine the stack-formatted header and packed RGB buffer in a single vectored write
        // loop (zero extra heap buffer allocation, single `writev` syscall in the common case).
        let mut hdr = &hdr_buf[..hdr_len];
        let mut rgb = self.rgb.as_slice();
        while !hdr.is_empty() || !rgb.is_empty() {
            let written = if !hdr.is_empty() {
                let bufs = [IoSlice::new(hdr), IoSlice::new(rgb)];
                file.write_vectored(&bufs)
            } else {
                file.write(rgb)
            };
            match written {
                Ok(0) => {
                    return Err(NovaError::Io(io::Error::new(
                        io::ErrorKind::WriteZero,
                        "failed to write whole PPM file",
                    )));
                }
                Ok(n) => {
                    if n >= hdr.len() {
                        let rem = n - hdr.len();
                        hdr = &[];
                        rgb = &rgb[rem..];
                    } else {
                        hdr = &hdr[n..];
                    }
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(NovaError::Io(e)),
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fit_dimensions_matches_arena_protocol() {
        assert_eq!(fit_dimensions(612.0, 792.0, 1000).unwrap(), (773, 1000));
        assert_eq!(fit_dimensions(1000.0, 1000.0, 992).unwrap(), (992, 992));
        assert_eq!(fit_dimensions(2000.0, 1.0, 1000).unwrap(), (1000, 1));
    }

    #[test]
    fn matrix_invert_roundtrip() {
        let m = Matrix::new(2.0, 0.5, -0.25, 3.0, 10.0, -4.0);
        let inv = m.invert().unwrap();
        let id = m.concat(inv);
        assert!((id.a - 1.0).abs() < 1e-12);
        assert!((id.b).abs() < 1e-12);
        assert!((id.c).abs() < 1e-12);
        assert!((id.d - 1.0).abs() < 1e-12);
        assert!((id.e).abs() < 1e-12);
        assert!((id.f).abs() < 1e-12);
    }

    #[test]
    fn pixmap_write_ppm_emits_exact_p6_bytes() {
        let mut pm = Pixmap::new_white(3, 2, 1024).unwrap();
        pm.rgb[0] = 10;
        pm.rgb[1] = 20;
        pm.rgb[2] = 30;
        let last = pm.rgb.len() - 1;
        pm.rgb[last] = 42;

        let path = std::env::temp_dir().join(format!(
            "nova_core_ppm_test_{}_{}.ppm",
            std::process::id(),
            pm.rgb.len()
        ));
        pm.write_ppm(&path).unwrap();
        let written = std::fs::read(&path).unwrap();
        let _ = std::fs::remove_file(&path);

        let mut expected = b"P6\n3 2\n255\n".to_vec();
        expected.extend_from_slice(&pm.rgb);
        assert_eq!(written, expected);
    }
}
