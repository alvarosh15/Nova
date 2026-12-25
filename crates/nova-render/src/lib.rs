//! PDF page renderer (ISO 32000-1).
//!
//! [`render_page`] interprets the content of one page of a [`PdfDoc`] and returns its pixels. The
//! document must have been opened with [`CodecStreamDecoder`] so that its streams can be decoded.
//!
//! | Module | Contents |
//! |---|---|
//! | [`codec_bridge`] | Stream filters, on top of `nova-codec` |
//! | [`resources`] | Functions, colour spaces, shadings and graphics state dictionaries |
//! | [`ocg`] | Visibility of optional content |
//! | [`state`] | Graphics state, its stack and the clip |
//! | [`raster`] | Surfaces and exact-coverage rasterizer |
//! | [`shading`] | Shadings of types 1 to 7 |
//! | [`transparency`] | Groups, knockout and soft masks |
//! | [`work`] | Deterministic limit on the work of a page |

#![forbid(unsafe_code)]

pub mod codec_bridge;
mod dash;
mod image;
mod interpreter;
pub mod ocg;
mod pattern;
pub mod raster;
pub mod resources;
pub mod shading;
pub mod state;
mod text;
pub mod transparency;
pub mod work;

pub use codec_bridge::CodecStreamDecoder;
pub use nova_core::{Budget, NovaError, NovaResult, Pixmap};

use interpreter::Renderer;
use nova_core::{Matrix, Rect, fit_dimensions};
use nova_parse::{PageInfo, PdfDoc};
use raster::IRect;

/// Nested forms, patterns and groups recurse, so pages are rendered with a stack of this size.
const STACK_BYTES: usize = 64 << 20;

/// A page turned into pixels.
#[derive(Debug, Clone)]
pub struct RenderedPage {
    pub pixmap: Pixmap,
    /// Size of the visible page in points, after applying `/Rotate` and `/UserUnit`.
    pub width_pt: f64,
    pub height_pt: f64,
}

/// Renders a page so that its longest side measures `max_side_px` pixels.
///
/// The visible area is the intersection of `/CropBox` and `/MediaBox`, turned by `/Rotate`.
pub fn render_page(
    doc: &PdfDoc,
    page_index_0_based: usize,
    max_side_px: u32,
) -> NovaResult<RenderedPage> {
    render_page_with_warnings(doc, page_index_0_based, max_side_px).map(|(page, _)| page)
}

/// Like [`render_page`], together with a description of the objects that could not be painted.
pub fn render_page_with_warnings(
    doc: &PdfDoc,
    page_index_0_based: usize,
    max_side_px: u32,
) -> NovaResult<(RenderedPage, Vec<String>)> {
    std::thread::scope(|scope| {
        std::thread::Builder::new()
            .name("nova-render".into())
            .stack_size(STACK_BYTES)
            .spawn_scoped(scope, || render(doc, page_index_0_based, max_side_px))?
            .join()
            .unwrap_or_else(|_| Err(NovaError::Render("internal error in the renderer".into())))
    })
}

fn render(doc: &PdfDoc, index: usize, max_side_px: u32) -> NovaResult<(RenderedPage, Vec<String>)> {
    let page = doc.page(index)?;
    let (width, height) = rotated_size(&page);
    let (wpx, hpx) = fit_dimensions(width, height, max_side_px)?;
    let (Ok(w), Ok(h)) = (i32::try_from(wpx), i32::try_from(hpx)) else {
        return Err(NovaError::LimitExceeded("page image too large".into()));
    };
    let ctm = page_matrix(
        page.crop_box,
        page.rotate.into(),
        f64::from(w),
        f64::from(h),
    );
    let mut renderer = Renderer::new(doc, IRect::new(0, 0, w, h))?;
    renderer.page(&page, ctm)?;
    let warnings = std::mem::take(&mut renderer.warnings);
    let (canvas, _) = renderer.layer.finish();
    let pixmap = canvas.to_pixmap(doc.budget().max_memory_bytes)?;
    let page = RenderedPage {
        pixmap,
        width_pt: width * page.user_unit,
        height_pt: height * page.user_unit,
    };
    Ok((page, warnings))
}

/// Size of the visible page in default user space units, after `/Rotate`.
fn rotated_size(page: &PageInfo) -> (f64, f64) {
    let (w, h) = (page.crop_box.width(), page.crop_box.height());
    if i64::from(page.rotate) % 180 == 0 {
        (w, h)
    } else {
        (h, w)
    }
}

/// Default user space to pixels, with row 0 at the top. `rotate` is clockwise (Table 30).
fn page_matrix(crop: Rect, rotate: i64, w: f64, h: f64) -> Matrix {
    let origin = Matrix::new(1.0, 0.0, 0.0, 1.0, -crop.x0, -crop.y0);
    // To a unit square with `y` pointing down, already turned.
    let (kx, ky) = (1.0 / crop.width(), 1.0 / crop.height());
    let turn = match rotate {
        90 => Matrix::new(0.0, kx, ky, 0.0, 0.0, 0.0),
        180 => Matrix::new(-kx, 0.0, 0.0, ky, 1.0, 0.0),
        270 => Matrix::new(0.0, -kx, -ky, 0.0, 1.0, 1.0),
        _ => Matrix::new(kx, 0.0, 0.0, -ky, 0.0, 1.0),
    };
    let scale = Matrix::new(w, 0.0, 0.0, h, 0.0, 0.0);
    origin.concat(turn).concat(scale)
}

#[cfg(test)]
mod tests {
    use super::*;
    use nova_core::Point;

    #[test]
    fn rotation_is_clockwise() {
        let crop = Rect::new(10.0, 20.0, 110.0, 220.0);
        // Pixel where the lower-left corner of the page ends up.
        for (rotate, (w, h), expected) in [
            (0, (100.0, 200.0), (0.0, 200.0)),
            (90, (200.0, 100.0), (0.0, 0.0)),
            (180, (100.0, 200.0), (100.0, 0.0)),
            (270, (200.0, 100.0), (200.0, 100.0)),
        ] {
            let m = page_matrix(crop, rotate, w, h);
            let p = m.transform_point(Point::new(10.0, 20.0));
            assert!(
                (p.x - expected.0).abs() < 1e-9 && (p.y - expected.1).abs() < 1e-9,
                "{rotate}: {p:?}"
            );
        }
    }
}
