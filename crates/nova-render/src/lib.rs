//! PDF page renderer (ISO 32000-1).
//!
//! [`render_page`] interprets the content of one page of a [`PdfDoc`] and returns its pixels. To
//! render several, a [`RenderSession`] keeps the fonts, images and forms that they share. The
//! document must have been opened with [`CodecStreamDecoder`] so that its streams can be decoded.
//!
//! | Module | Contents |
//! |---|---|
//! | [`codec_bridge`] | Stream filters, on top of `nova-codec` |
//! | [`inspect`] | Outline, links, words and search |
//! | [`resources`] | Functions, colour spaces, shadings and graphics state dictionaries |
//! | [`ocg`] | Visibility of optional content |
//! | [`state`] | Graphics state, its stack and the clip |
//! | [`raster`] | Surfaces and exact-coverage rasterizer |
//! | [`shading`] | Shadings of types 1 to 7 |
//! | [`transparency`] | Groups, knockout and soft masks |
//! | [`work`] | Deterministic limit on the work of a page |

#![forbid(unsafe_code)]

mod ahead;
mod apart;
mod background;
mod batch;
mod clip;
pub mod codec_bridge;
mod content;
mod curve;
mod dash;
mod dots;
mod gallery;
mod gradient;
mod icc;
mod image;
mod ink;
mod inline_scan;
pub mod inspect;
mod interpreter;
mod knockout;
mod mix;
mod mosaic;
pub mod ocg;
mod op;
mod paper;
mod pattern;
mod picture;
mod pool;
mod press;
pub mod raster;
pub mod resources;
mod reuse;
mod rope;
mod scan;
pub mod shading;
mod shape;
mod stamp;
pub mod state;
mod stream;
mod stroke;
mod sweep;
mod tally;
mod tape;
mod text;
mod texture;
pub mod transparency;
mod upright;
pub mod work;

pub use codec_bridge::CodecStreamDecoder;
pub use nova_core::{Budget, NovaError, NovaResult, Pixmap};

use inspect::{Inspector, OutlineItem, PageLink, SearchMatch, TextSpan};
use interpreter::Renderer;
use nova_core::{Matrix, Rect, fit_dimensions};
use nova_parse::{PageInfo, PdfDoc};
use paper::Paper;
use raster::IRect;
use std::panic::{AssertUnwindSafe, catch_unwind};
use transparency::Layer;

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
    RenderSession::run(doc, |session| {
        session.render_page(page_index_0_based, max_side_px)
    })?
}

/// Maximum recycled RGB pixmap buffer retained across pages in a session.
const MAX_RECYCLED_PIXMAP_BYTES: usize = 64 << 20;

/// Renders pages of one document, reusing what they have in common.
///
/// A page comes out the same whether or not others were rendered before it.
pub struct RenderSession<'a> {
    doc: &'a PdfDoc,
    /// `None` until the first page, and after an internal error.
    renderer: Option<Renderer<'a>>,
    /// `None` until something other than pixels is asked for, and after an internal error.
    inspector: Option<Inspector<'a>>,
    /// Recycled RGB pixel buffer returned by the caller for reuse on the next page.
    recycled_rgb: Option<Vec<u8>>,
}

impl<'a> RenderSession<'a> {
    /// Calls `f` with a new session, in a thread with enough stack for any page. The thread ends
    /// before this function returns.
    pub fn run<T: Send>(
        doc: &'a PdfDoc,
        f: impl FnOnce(&mut RenderSession<'a>) -> T + Send,
    ) -> NovaResult<T> {
        std::thread::scope(|scope| {
            std::thread::Builder::new()
                .name("nova-render".into())
                .stack_size(STACK_BYTES)
                .spawn_scoped(scope, || {
                    f(&mut RenderSession {
                        doc,
                        renderer: None,
                        inspector: None,
                        recycled_rgb: None,
                    })
                })?
                .join()
                .map_err(|_| internal_error())
        })
    }

    /// Returns a previously rendered pixmap so the next page can reuse its allocation instead of
    /// allocating and page-faulting a fresh buffer.
    pub fn recycle_pixmap(&mut self, pixmap: Pixmap) {
        if pixmap.rgb.capacity() <= MAX_RECYCLED_PIXMAP_BYTES {
            self.recycled_rgb = Some(pixmap.rgb);
        }
    }

    /// Like [`render_page_with_warnings`].
    pub fn render_page(
        &mut self,
        page_index_0_based: usize,
        max_side_px: u32,
    ) -> NovaResult<(RenderedPage, Vec<String>)> {
        // The renderer only comes back if it is in good order.
        let renderer = self.renderer.take();
        let recycled_rgb = self.recycled_rgb.take();
        let render = || {
            render(
                self.doc,
                renderer,
                recycled_rgb,
                page_index_0_based,
                max_side_px,
            )
        };
        let (renderer, result) = catch_unwind(AssertUnwindSafe(render))
            .unwrap_or_else(|_| (None, Err(internal_error())));
        self.renderer = renderer;
        result
    }

    /// Entries of the outline of the document, in reading order.
    pub fn outline(&mut self) -> NovaResult<Vec<OutlineItem>> {
        self.inspect(|inspector| Ok(inspector.outline()))
    }

    /// Links of a page to other pages and to URIs.
    pub fn links(&mut self, page_index_0_based: usize) -> NovaResult<Vec<PageLink>> {
        self.inspect(|inspector| inspector.links(page_index_0_based))
    }

    /// Words of a page, in reading order.
    pub fn text(&mut self, page_index_0_based: usize) -> NovaResult<Vec<TextSpan>> {
        self.inspect(|inspector| inspector.text(page_index_0_based))
    }

    /// Pages that contain `query`, whatever its case, among the first ones of the document.
    pub fn search(&mut self, query: &str) -> NovaResult<Vec<SearchMatch>> {
        self.inspect(|inspector| Ok(inspector.search(query)))
    }

    fn inspect<T>(&mut self, f: impl FnOnce(&Inspector<'a>) -> NovaResult<T>) -> NovaResult<T> {
        // Like the renderer, it only comes back if it is in good order.
        let inspector = self.inspector.take();
        let answer = || {
            let inspector = inspector.unwrap_or_else(|| Inspector::new(self.doc));
            let result = f(&inspector);
            (Some(inspector), result)
        };
        let (inspector, result) = catch_unwind(AssertUnwindSafe(answer))
            .unwrap_or_else(|_| (None, Err(internal_error())));
        self.inspector = inspector;
        result
    }
}

fn internal_error() -> NovaError {
    NovaError::Render("internal error in the renderer".into())
}

/// Renders a page with the renderer of the previous one, if any, and gives it back.
fn render<'a>(
    doc: &'a PdfDoc,
    mut renderer: Option<Renderer<'a>>,
    recycled_rgb: Option<Vec<u8>>,
    index: usize,
    max_side_px: u32,
) -> (
    Option<Renderer<'a>>,
    NovaResult<(RenderedPage, Vec<String>)>,
) {
    let result = render_with(doc, &mut renderer, recycled_rgb, index, max_side_px);
    // After an error it may still hold the surfaces of a page that needed too much of something.
    (renderer.filter(|_| result.is_ok()), result)
}

fn render_with<'a>(
    doc: &'a PdfDoc,
    renderer: &mut Option<Renderer<'a>>,
    recycled_rgb: Option<Vec<u8>>,
    index: usize,
    max_side_px: u32,
) -> NovaResult<(RenderedPage, Vec<String>)> {
    let page = doc.page(index)?;
    let (width, height) = rotated_size(&page);
    let (wpx, hpx) = fit_dimensions(width, height, max_side_px)?;
    let (width_pt, height_pt) = size_in_points((width, height), page.user_unit)?;
    let (Ok(w), Ok(h)) = (i32::try_from(wpx), i32::try_from(hpx)) else {
        return Err(NovaError::LimitExceeded("page image too large".into()));
    };
    let scale = f64::from(max_side_px) / width.max(height);
    let ctm = page_matrix(page.crop_box, page.rotate.into(), scale);
    let device = IRect::new(0, 0, w, h);
    let renderer = match renderer {
        Some(renderer) => {
            renderer.start_page(device)?;
            renderer
        }
        None => renderer.insert(Renderer::new(doc, device)?),
    };
    let paper = Paper::with_recycled(
        w as usize,
        h as usize,
        renderer.budget.max_memory_bytes,
        recycled_rgb,
    );
    let result = renderer.page(&page, ctm);
    // Which error is reported does not depend on how fast each thread is.
    renderer.layer.settle().and(result)?;
    let warnings = std::mem::take(&mut renderer.warnings);
    let empty = Layer::isolated(IRect::EMPTY, &renderer.budget)?;
    let layer = std::mem::replace(&mut renderer.layer, empty);
    let pixmap = layer.print_with_pool(paper, &renderer.budget, &renderer.work, &renderer.pool)?;
    let page = RenderedPage {
        pixmap,
        width_pt,
        height_pt,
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

/// Size of a page in points, from its size in units.
fn size_in_points((width, height): (f64, f64), unit: f64) -> NovaResult<(f64, f64)> {
    let size = (width * unit, height * unit);
    if size.0.is_finite() && size.1.is_finite() {
        Ok(size)
    } else {
        Err(NovaError::Render(
            "the size of the page is not finite".into(),
        ))
    }
}

/// Default user space to pixels, with row 0 at the top. `rotate` is clockwise (Table 30).
///
/// A unit measures the same on both axes (§8.3.2.3), so the short side of the page may end part of
/// a pixel away from the edge of the image, whose size is a whole number. Stretching the page to
/// fill it would move everything far from the origin by up to half a pixel.
fn page_matrix(crop: Rect, rotate: i64, scale: f64) -> Matrix {
    let (w, h) = (crop.width() * scale, crop.height() * scale);
    let origin = Matrix::new(1.0, 0.0, 0.0, 1.0, -crop.x0, -crop.y0);
    let turn = match rotate {
        90 => Matrix::new(0.0, scale, scale, 0.0, 0.0, 0.0),
        180 => Matrix::new(-scale, 0.0, 0.0, scale, w, 0.0),
        270 => Matrix::new(0.0, -scale, -scale, 0.0, h, w),
        _ => Matrix::new(scale, 0.0, 0.0, -scale, 0.0, h),
    };
    origin.concat(turn)
}

#[cfg(test)]
mod tests {
    use super::*;
    use nova_core::Point;

    #[test]
    fn rotation_is_clockwise() {
        let crop = Rect::new(10.0, 20.0, 110.0, 220.0);
        // Pixel where the lower-left corner of the page ends up.
        for (rotate, expected) in [
            (0, (0.0, 400.0)),
            (90, (0.0, 0.0)),
            (180, (200.0, 0.0)),
            (270, (400.0, 200.0)),
        ] {
            let m = page_matrix(crop, rotate, 2.0);
            let p = m.transform_point(Point::new(10.0, 20.0));
            assert!(
                (p.x - expected.0).abs() < 1e-9 && (p.y - expected.1).abs() < 1e-9,
                "{rotate}: {p:?}"
            );
        }
    }

    #[test]
    fn sizes_in_points_are_finite() {
        assert_eq!(
            size_in_points((612.0, 792.0), 2.0).unwrap(),
            (1224.0, 1584.0)
        );
        for (size, unit) in [
            ((612.0, 1.0), 1e307),
            ((1.0, 1e300), 1e10),
            ((1.0, 1.0), f64::NAN),
        ] {
            let result = size_in_points(size, unit);
            assert!(matches!(result, Err(NovaError::Render(_))), "{size:?}");
        }
    }
}
