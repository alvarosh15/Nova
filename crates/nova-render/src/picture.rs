//! Images placed on the device.
//!
//! A [`Picture`] is an image and everything needed to know the colour of any of the pixels that it
//! covers: the mean of the samples under each one. It is computed by parts, when they are painted
//! and by who paints them, so that nothing of the size of the page is stored on the way.
//!
//! Samples are added up by columns first, as bytes, and then along the row that results. That way
//! nearly all the work is done on whole rows, where a processor can add many bytes at a time.

use crate::image::{Block, Data, Image, Source};
use crate::pool::{bands, take, try_par_jobs};
use crate::raster::{Canvas, CoverageMask, IRect, Winding, rasterize_mask, threads_for};
use crate::work::WorkMeter;
use nova_core::path::{FillRule, Path};
use nova_core::{Budget, Matrix, NovaError, NovaResult, Point, Rect};
use nova_parse::PdfDoc;
use std::collections::VecDeque;
use std::ops::Range;
use std::sync::{Arc, Mutex, PoisonError};

/// Rows of samples that are added up with 16 bits.
const MAX_WHOLE_ROWS: u32 = 257;
/// Part of the memory that each thread may use to add up samples: as if there were this many.
const MEMORY_SHARES: usize = 16;

// ---- Placement --------------------------------------------------------------------------------

/// Source coordinate as a linear function of the device coordinate.
#[derive(Clone, Copy)]
struct Linear {
    origin: f64,
    step: f64,
}

impl Linear {
    fn at(self, v: f64) -> f64 {
        self.origin + v * self.step
    }

    /// The same position measured in samples, of which there are `extent` from side to side.
    fn in_samples(self, extent: f64) -> Self {
        Self {
            origin: self.origin * extent,
            step: self.step * extent,
        }
    }
}

/// How the unit square of the image lies on the device.
enum Placement {
    /// Sides parallel to the axes; `swap` when the rows of the image run vertically. `u` and `v`
    /// give the position across and along the rows, from 0 to 1.
    Aligned {
        swap: bool,
        u: Linear,
        v: Linear,
        extent: Rect,
    },
    /// Device to unit square.
    Free(Matrix, Rect),
}

impl Placement {
    fn new(ctm: Matrix) -> Option<Self> {
        let corners = unit_corners(ctm);
        if corners.iter().any(|p| !p.x.is_finite() || !p.y.is_finite()) {
            return None;
        }
        let fold = |f: fn(f64, f64) -> f64, v: [f64; 4]| v.into_iter().reduce(f).unwrap_or(0.0);
        let (xs, ys) = (corners.map(|p| p.x), corners.map(|p| p.y));
        let extent = Rect {
            x0: fold(f64::min, xs),
            y0: fold(f64::min, ys),
            x1: fold(f64::max, xs),
            y1: fold(f64::max, ys),
        };
        // Deviations that move no corner by a visible amount are ignored.
        const SLACK: f64 = 1.0 / 512.0;
        let inverse = |scale: f64, offset: f64| Linear {
            origin: -offset / scale,
            step: 1.0 / scale,
        };
        // Row 0 of the samples is at the top of the unit square.
        let from_top = |l: Linear| Linear {
            origin: 1.0 - l.origin,
            step: -l.step,
        };
        if ctm.b.abs() < SLACK && ctm.c.abs() < SLACK && ctm.a != 0.0 && ctm.d != 0.0 {
            return Some(Self::Aligned {
                swap: false,
                u: inverse(ctm.a, ctm.e),
                v: from_top(inverse(ctm.d, ctm.f)),
                extent,
            });
        }
        if ctm.a.abs() < SLACK && ctm.d.abs() < SLACK && ctm.b != 0.0 && ctm.c != 0.0 {
            return Some(Self::Aligned {
                swap: true,
                u: inverse(ctm.b, ctm.f),
                v: from_top(inverse(ctm.c, ctm.e)),
                extent,
            });
        }
        ctm.invert().map(|inv| Self::Free(inv, extent))
    }

    /// Choose whole pixels by centre for abutting strips and pattern tiles (§10.6.4).
    /// As a visibility fallback for subpixel strips that contain no centre, keep
    /// both sides of a crossed boundary instead of arbitrarily favouring one.
    fn snap(&mut self, tiled: bool) -> bool {
        let Self::Aligned { swap, u, v, extent } = self else {
            return false;
        };
        if !tiled && extent.width() >= 4.0 && extent.height() >= 4.0 {
            return false;
        }
        let axis = |lo: &mut f64, hi: &mut f64, map: &mut Linear| {
            let (a, b) = ((*lo - 0.5).ceil(), (*hi - 0.5).ceil());
            if a < b {
                (*lo, *hi) = (a, b);
            } else {
                (*lo, *hi) = (lo.floor(), hi.ceil());
            }
            // A repeated tile must map its entire sample range onto the snapped
            // footprint, before clipping. Otherwise the first or last samples can
            // be lost on each copy. Separate strips share the original sample grid.
            if tiled && *hi > *lo {
                let (start, end) = if map.step < 0.0 {
                    (*hi, *lo)
                } else {
                    (*lo, *hi)
                };
                map.step = 1.0 / (end - start);
                map.origin = -start * map.step;
            }
        };
        let (x, y) = if *swap { (v, u) } else { (u, v) };
        axis(&mut extent.x0, &mut extent.x1, x);
        axis(&mut extent.y0, &mut extent.y1, y);
        true
    }

    fn pixels(&self) -> IRect {
        match self {
            Self::Aligned { extent, .. } | Self::Free(_, extent) => IRect::covering(*extent),
        }
    }
}

/// Corners of the unit square on the device, around it.
fn unit_corners(ctm: Matrix) -> [Point; 4] {
    [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
        .map(|(x, y)| ctm.transform_point(Point::new(x, y)))
}

/// Source samples under one device pixel in one axis, with their weights.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct Span {
    first: usize,
    last: usize,
    first_weight: f32,
    last_weight: f32,
    /// Fraction of the pixel that the image covers.
    coverage: f32,
    /// Reciprocal of the sum of weights.
    scale: f32,
}

impl Span {
    /// Samples under the device interval `at..at + 1` of an axis with `size` samples.
    fn new(map: Linear, at: f64, size: usize, whole: bool, smooth: bool) -> Self {
        let max = size as f64;
        let single = |sample: usize, coverage: f32| Self {
            first: sample,
            last: sample,
            first_weight: 1.0,
            last_weight: 0.0,
            coverage,
            scale: 1.0,
        };
        if smooth && map.step.abs() < 1.0 {
            // Linear interpolation between the centres of the samples.
            let p = (map.at(at + 0.5) - 0.5).clamp(0.0, max - 1.0);
            let first = p as usize;
            let t = (p - first as f64) as f32;
            return Self {
                last: (first + 1).min(size - 1),
                first_weight: 1.0 - t,
                last_weight: t,
                ..single(first, 1.0)
            };
        }
        let (a, b) = (map.at(at), map.at(at + 1.0));
        let (lo, hi) = (a.min(b), a.max(b));
        let (from, to) = (lo.clamp(0.0, max), hi.clamp(0.0, max));
        let length = to - from;
        if length <= 1e-9 * (hi - lo) {
            return match whole {
                true => single((from as usize).min(size - 1), 1.0),
                false => Self::default(),
            };
        }
        let coverage = match whole {
            true => 1.0,
            false => (length / (hi - lo)) as f32,
        };
        let first = (from as usize).min(size - 1);
        let last = ((to.ceil() as usize).max(1) - 1).clamp(first, size - 1);
        if first == last {
            return single(first, coverage);
        }
        Self {
            first,
            last,
            first_weight: ((first + 1) as f64 - from) as f32,
            last_weight: (to - last as f64) as f32,
            coverage,
            scale: (1.0 / length) as f32,
        }
    }

    /// Samples from `first` on, `count` at most, of an axis with `size`.
    fn block(first: usize, count: usize, size: usize) -> Self {
        let last = (first + count).min(size) - 1;
        Self {
            first,
            last,
            first_weight: 1.0,
            last_weight: if last > first { 1.0 } else { 0.0 },
            coverage: 1.0,
            scale: 1.0 / (last - first + 1) as f32,
        }
    }

    /// Calls `f` with each sample and its weight.
    fn for_each(&self, mut f: impl FnMut(usize, f32)) {
        f(self.first, self.first_weight);
        if self.last > self.first {
            for i in self.first + 1..self.last {
                f(i, 1.0);
            }
            f(self.last, self.last_weight);
        }
    }

    /// Samples that some spans need.
    fn used(spans: &[Self]) -> Range<usize> {
        let used = spans.iter().filter(|c| c.coverage > 0.0);
        let first = used.clone().map(|c| c.first).min().unwrap_or(0);
        let end = used.map(|c| c.last + 1).max().unwrap_or(0);
        first..end.max(first)
    }
}

/// Samples needed along one axis with `size` of them, given the range of positions that is visible
/// and how far they advance per pixel. The reduction keeps at least two samples per pixel.
fn crop_axis(range: (f64, f64), per_pixel: f64, size: usize) -> ((usize, usize), usize) {
    let n = size as f64;
    let (lo, hi) = (range.0.min(range.1), range.0.max(range.1));
    let start = (lo - 2.0).clamp(0.0, n - 1.0) as usize;
    let end = (hi + 3.0).clamp(start as f64 + 1.0, n) as usize;
    let reduce = (per_pixel.abs() / 2.0).clamp(1.0, n) as usize;
    ((start, end), reduce)
}

// ---- Samples ----------------------------------------------------------------------------------

/// What is taken from an image.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Part {
    Colors,
    /// Colours weighted by the alpha of a mask with the same dimensions.
    Masked,
    /// Values of its mask.
    Mask,
    /// Where a stencil paints.
    Stencil,
}

/// How samples are read, and what is added up.
enum Format {
    /// Bytes of gray, or of RGB, as they are in the data.
    Stored(usize),
    /// Gray by the byte in the data.
    Levels(Box<[u8; 256]>),
    /// Gray of the eight samples of one bit in a byte.
    Bits(Box<[[u8; 8]; 256]>),
    /// Any other single value.
    Value,
    /// Any other colour, with a useless alpha.
    Opaque,
    /// RGBA. The colours are multiplied by the alpha before adding them up.
    Alpha,
}

/// Part of an image copied to memory, reduced by whole factors.
struct Window {
    width: usize,
    height: usize,
    pixels: Vec<[u8; 4]>,
    is_opaque: bool,
}

struct Samples {
    image: Arc<Image>,
    part: Part,
    format: Format,
}

/// Memory that each thread reuses.
#[derive(Default)]
pub(crate) struct Scratch {
    row: RowBuffer,
    whole: Vec<u16>,
    sums: Vec<f32>,
    /// Pixels of a mask.
    opacity: Vec<f32>,
}

/// Last row of samples that had to be converted.
#[derive(Default)]
struct RowBuffer {
    /// Its number, first sample and length.
    held: Option<(usize, usize, usize)>,
    bytes: Vec<u8>,
    pixels: Vec<[u8; 4]>,
    wide: Vec<u16>,
    /// Why some row could not be converted. Nothing else is added up until it is reported.
    failure: Option<NovaError>,
}

impl Scratch {
    /// The error of what has been added up since the last time, if there was one.
    fn report(&mut self) -> NovaResult<()> {
        self.row.held = self.row.held.filter(|_| self.row.failure.is_none());
        self.row.failure.take().map_or(Ok(()), Err)
    }
}

enum Row<'a> {
    Bytes(&'a [u8]),
    /// Products of colour and alpha, and 255 times the alpha.
    Wide(&'a [u16]),
}

impl Samples {
    fn new(image: &Arc<Image>, part: Part) -> Self {
        let own = match (part, &image.mask) {
            (Part::Mask, Some(mask)) => &mask.image,
            _ => image,
        };
        let level = |px: &[u8; 4]| if own.stencil { px[3] } else { px[0] };
        let is_gray = |t: &[[u8; 4]]| t.iter().all(|&[r, g, b, a]| r == g && g == b && a == 255);
        let format = match part {
            Part::Masked => Format::Alpha,
            Part::Colors if own.stencil || own.key.is_some() || !own.is_complete() => Format::Alpha,
            _ => match own.table() {
                Some(table) if part != Part::Colors || is_gray(table) => match own.bits {
                    8 if (0..=255).zip(table).all(|(i, px)| level(px) == i) => Format::Stored(1),
                    8 => Format::Levels(Box::new(std::array::from_fn(|i| level(&table[i])))),
                    1 => Format::Bits(Box::new(std::array::from_fn(|byte| {
                        std::array::from_fn(|i| level(&table[byte >> (7 - i) & 1]))
                    }))),
                    _ => Format::Value,
                },
                None if part == Part::Colors && own.is_plain_rgb() => Format::Stored(3),
                _ if part == Part::Colors => Format::Opaque,
                _ => Format::Value,
            },
        };
        Self {
            image: Arc::clone(image),
            part,
            format,
        }
    }

    fn source(&self) -> Source<'_> {
        let image = &*self.image;
        match (self.part, &image.mask) {
            (Part::Masked, Some(mask)) => Source::Masked(image, mask),
            (Part::Mask, Some(mask)) => Source::Values(&mask.image),
            (Part::Stencil, _) => Source::Values(image),
            _ => Source::Image(image),
        }
    }

    fn is_opaque(&self) -> bool {
        !matches!(self.format, Format::Alpha)
    }

    /// Values of each sample in the rows.
    fn channels(&self) -> usize {
        match self.format {
            Format::Stored(channels) => channels,
            Format::Levels(_) | Format::Bits(_) | Format::Value => 1,
            Format::Opaque | Format::Alpha => 4,
        }
    }

    /// Memory that a thread needs to add up `n` columns of samples.
    fn scratch_bytes(&self, n: usize) -> usize {
        let sums = self.channels() * (size_of::<f32>() + size_of::<u16>());
        let row = match self.format {
            Format::Stored(channels) => channels,
            Format::Levels(_) | Format::Bits(_) => 1,
            Format::Value => 5,
            Format::Opaque => 4,
            // Products, and perhaps the pixels of a mask.
            Format::Alpha => 4 + 8 + 4,
        };
        n.saturating_mul(sums + row)
    }

    /// Checks that every thread has memory to add up `n` columns of samples.
    fn check_columns(&self, n: usize, budget: &Budget) -> NovaResult<()> {
        match self.scratch_bytes(n) <= budget.max_memory_bytes / MEMORY_SHARES {
            true => Ok(()),
            false => Err(NovaError::LimitExceeded("image row too long".into())),
        }
    }

    /// Reads `n` samples of a row from column `x` on. Those of images that are not in memory come
    /// from `block`. If that is not possible the reason is left in the buffer.
    fn row<'a>(
        &'a self,
        block: &'a Block,
        y: usize,
        x: usize,
        n: usize,
        buffer: &'a mut RowBuffer,
    ) -> Row<'a> {
        let (source, format) = (self.source(), &self.format);
        let own = source.main();
        if let Format::Stored(channels) = format
            && let Some(row) = source.stored(block, 0, own, y)
        {
            return Row::Bytes(&row[x * channels..(x + n) * channels]);
        }
        if buffer.held != Some((y, x, n)) {
            buffer.held = Some((y, x, n));
            let RowBuffer {
                bytes,
                pixels,
                wide,
                failure,
                ..
            } = buffer;
            match format {
                Format::Stored(_) | Format::Levels(_) | Format::Bits(_) => {
                    let data = source.stored(block, 0, own, y);
                    fill_levels(format, data, x, n, bytes);
                }
                Format::Value | Format::Opaque | Format::Alpha => {
                    pixels.resize(n, [0; 4]);
                    if let Err(e) = source.read(block, y, x, pixels) {
                        failure.get_or_insert(e);
                    }
                    match format {
                        Format::Value => {
                            bytes.clear();
                            bytes.extend(pixels.iter().map(|px| px[0]));
                        }
                        Format::Alpha => multiply(pixels, wide),
                        _ => {}
                    }
                }
            }
        }
        match format {
            Format::Alpha => Row::Wide(&buffer.wide),
            Format::Opaque => Row::Bytes(buffer.pixels.as_flattened()),
            _ => Row::Bytes(&buffer.bytes),
        }
    }

    /// Weight of row `y` inside `span`, assuming `y in span.first..=span.last`.
    #[inline(always)]
    fn row_weight(span: &Span, y: usize) -> f32 {
        if y == span.first {
            span.first_weight
        } else if y == span.last {
            span.last_weight
        } else {
            1.0
        }
    }

    /// Adds up in `scratch.whole` the `n` columns of samples from `x` on when every active row in
    /// `rows` has unit weight and comes directly from `Format::Stored`. Returns `true` if handled.
    fn add_rows_whole_u16(
        &self,
        block: &Block,
        rows: &Range<usize>,
        span: &Span,
        x: usize,
        n: usize,
        scratch: &mut Scratch,
    ) -> bool {
        let Format::Stored(channels) = self.format else {
            return false;
        };
        if rows.is_empty() || scratch.row.failure.is_some() {
            return false;
        }
        let lo = span.first.max(rows.start);
        let hi = span.last.min(rows.end - 1);
        if lo > hi {
            return false;
        }
        let count = hi - lo + 1;
        if count > MAX_WHOLE_ROWS as usize {
            return false;
        }
        if (lo == span.first && span.first_weight != 1.0)
            || (hi == span.last && span.last_weight != 1.0)
        {
            return false;
        }
        let source = self.source();
        let own = source.main();
        let start = x * channels;
        let end = (x + n) * channels;
        let length = n * channels;
        let Some(first_row) = source.stored(block, 0, own, lo) else {
            return false;
        };
        let whole = &mut scratch.whole;
        if whole.len() < length {
            whole.resize(length, 0);
        }
        let whole_slice = &mut whole[..length];
        for (w, &v) in whole_slice.iter_mut().zip(&first_row[start..end]) {
            *w = u16::from(v);
        }
        for y in lo + 1..=hi {
            let Some(row) = source.stored(block, 0, own, y) else {
                return false;
            };
            for (w, &v) in whole_slice.iter_mut().zip(&row[start..end]) {
                *w += u16::from(v);
            }
        }
        true
    }

    /// Adds up in `scratch.sums` the `n` columns of samples from `x` on, along a span of rows. Only
    /// those in `rows` count.
    fn add_rows(
        &self,
        block: &Block,
        rows: &Range<usize>,
        span: &Span,
        x: usize,
        n: usize,
        scratch: &mut Scratch,
    ) {
        /// From this many rows on it pays to add them up as whole numbers.
        const MIN_WHOLE_ROWS: usize = 3;
        let Scratch {
            row: buffer,
            whole,
            sums,
            ..
        } = scratch;
        let channels = self.channels();
        let length = n * channels;

        // Fast zero-bzero fused path for 1..=3 active rows of directly stored bytes.
        if let Format::Stored(ch) = self.format
            && !rows.is_empty()
            && buffer.failure.is_none()
        {
            let lo = span.first.max(rows.start);
            let hi = span.last.min(rows.end - 1);
            if lo <= hi && hi - lo < 3 {
                let source = self.source();
                let own = source.main();
                let start = x * ch;
                let end = (x + n) * ch;
                match hi - lo {
                    0 => {
                        let w0 = Self::row_weight(span, lo);
                        if w0 > 0.0
                            && let Some(r0) = source.stored(block, 0, own, lo)
                        {
                            if sums.len() < length + 1 {
                                sums.resize(length + 1, 0.0);
                            }
                            sums[length] = 0.0;
                            let r0 = &r0[start..end];
                            if w0 == 1.0 {
                                for (s, &v) in sums[..length].iter_mut().zip(r0) {
                                    *s = f32::from(v);
                                }
                            } else {
                                for (s, &v) in sums[..length].iter_mut().zip(r0) {
                                    *s = f32::from(v) * w0;
                                }
                            }
                            return;
                        }
                    }
                    1 => {
                        let w0 = Self::row_weight(span, lo);
                        let w1 = Self::row_weight(span, hi);
                        if w0 > 0.0
                            && w1 > 0.0
                            && let (Some(r0), Some(r1)) = (
                                source.stored(block, 0, own, lo),
                                source.stored(block, 0, own, hi),
                            )
                        {
                            if sums.len() < length + 1 {
                                sums.resize(length + 1, 0.0);
                            }
                            sums[length] = 0.0;
                            let (r0, r1) = (&r0[start..end], &r1[start..end]);
                            for ((s, &a), &b) in sums[..length].iter_mut().zip(r0).zip(r1) {
                                *s = f32::from(a) * w0 + f32::from(b) * w1;
                            }
                            return;
                        }
                    }
                    2 => {
                        let w0 = Self::row_weight(span, lo);
                        let w2 = Self::row_weight(span, hi);
                        if w0 > 0.0
                            && w2 > 0.0
                            && let (Some(r0), Some(r1), Some(r2)) = (
                                source.stored(block, 0, own, lo),
                                source.stored(block, 0, own, lo + 1),
                                source.stored(block, 0, own, hi),
                            )
                        {
                            if sums.len() < length + 1 {
                                sums.resize(length + 1, 0.0);
                            }
                            sums[length] = 0.0;
                            let (r0, r1, r2) = (&r0[start..end], &r1[start..end], &r2[start..end]);
                            for (((s, &a), &b), &c) in
                                sums[..length].iter_mut().zip(r0).zip(r1).zip(r2)
                            {
                                *s = f32::from(a) * w0 + f32::from(b) + f32::from(c) * w2;
                            }
                            return;
                        }
                    }
                    _ => {}
                }
            }
        }

        sums.clear();
        // One more, because `opaque_row` reads them in groups of four.
        sums.resize(length + 1, 0.0);
        let with_whole = span.last - span.first > MIN_WHOLE_ROWS;
        let mut count = 0;
        let flush = |whole: &mut Vec<u16>, sums: &mut [f32]| {
            for (s, w) in sums[..length].iter_mut().zip(&mut whole[..length]) {
                *s += f32::from(std::mem::take(w));
            }
        };
        span.for_each(|y, weight| {
            if weight <= 0.0 || !rows.contains(&y) || buffer.failure.is_some() {
                return;
            }
            match self.row(block, y, x, n, buffer) {
                Row::Bytes(row) if with_whole && weight == 1.0 => {
                    if count == 0 {
                        if whole.len() < length {
                            whole.resize(length, 0);
                        }
                        for (w, &v) in whole[..length].iter_mut().zip(row) {
                            *w = u16::from(v);
                        }
                    } else {
                        for (w, &v) in whole[..length].iter_mut().zip(row) {
                            *w += u16::from(v);
                        }
                    }
                    count += 1;
                    if count == MAX_WHOLE_ROWS {
                        flush(whole, sums);
                        count = 0;
                    }
                }
                Row::Bytes(row) => {
                    for (s, &v) in sums[..length].iter_mut().zip(row) {
                        *s += f32::from(v) * weight;
                    }
                }
                Row::Wide(row) => {
                    for (s, &v) in sums[..length].iter_mut().zip(row) {
                        *s += f32::from(v) * weight;
                    }
                }
            }
        });
        if count > 0 {
            flush(whole, sums);
        }
    }
}

/// Bytes of gray for `n` samples from `x` on. Missing data count as zeros.
fn fill_levels(format: &Format, data: Option<&[u8]>, x: usize, n: usize, out: &mut Vec<u8>) {
    out.clear();
    match (format, data) {
        (Format::Levels(levels), Some(data)) => {
            let samples = data[x..x + n].iter();
            out.extend(samples.map(|v| levels[usize::from(*v)]));
        }
        (Format::Bits(levels), Some(data)) => {
            let bytes = data[x / 8..(x + n).div_ceil(8)].iter();
            bytes.for_each(|b| out.extend_from_slice(&levels[usize::from(*b)]));
            out.drain(..x % 8);
            out.truncate(n);
        }
        (Format::Stored(channels), _) => out.resize(n * channels, 0),
        _ => out.resize(n, 0),
    }
}

/// Multiplies colours by their alpha.
fn multiply(pixels: &[[u8; 4]], out: &mut Vec<u16>) {
    out.clear();
    out.resize(pixels.len() * 4, 0);
    for (out, px) in out.chunks_exact_mut(4).zip(pixels) {
        let a = u16::from(px[3]);
        out[0] = u16::from(px[0]) * a;
        out[1] = u16::from(px[1]) * a;
        out[2] = u16::from(px[2]) * a;
        out[3] = 255 * a;
    }
}

/// Weighted means along a row of `sums`, which starts at the sample `left`. `scale` is that of the
/// rows.
#[inline(always)]
fn means<const C: usize>(
    sums: &[f32],
    left: usize,
    columns: &[Span],
    scale: f32,
    mut to: impl FnMut(usize, [f32; C], f32),
) {
    for (i, column) in columns.iter().enumerate() {
        if column.coverage <= 0.0 {
            continue;
        }
        let from = (column.first - left) * C;
        let k = column.scale * scale;
        let mut mean = [0.0f32; C];
        if column.first == column.last {
            let sample = &sums[from..from + C];
            for (m, v) in mean.iter_mut().zip(sample) {
                *m = v * k;
            }
        } else {
            let samples = &sums[from..(column.last + 1 - left) * C];
            let (first, rest) = samples.split_at(C);
            let (middle, last) = rest.split_at(rest.len() - C);
            for c in 0..C {
                mean[c] = first[c] * column.first_weight + last[c] * column.last_weight;
            }
            for sample in middle.chunks_exact(C) {
                for (m, v) in mean.iter_mut().zip(sample) {
                    *m += v;
                }
            }
            for m in &mut mean {
                *m *= k;
            }
        }
        to(i, mean, column.coverage);
    }
}

/// Weighted means along a row of `u16` sums (unit-weight rows), avoiding an intermediate `f32`
/// row buffer.
#[inline(always)]
fn means_u16<const C: usize>(
    whole: &[u16],
    left: usize,
    columns: &[Span],
    mut to: impl FnMut(usize, [f32; C]),
) {
    for (i, column) in columns.iter().enumerate() {
        if column.coverage <= 0.0 {
            continue;
        }
        let from = (column.first - left) * C;
        let k = column.scale;
        let mut mean = [0.0f32; C];
        if column.first == column.last {
            let sample = &whole[from..from + C];
            for c in 0..C {
                mean[c] = f32::from(sample[c]) * k;
            }
        } else {
            let samples = &whole[from..(column.last + 1 - left) * C];
            let (first, rest) = samples.split_at(C);
            let (middle, last) = rest.split_at(rest.len() - C);
            let mut mid = [0u32; C];
            for sample in middle.chunks_exact(C) {
                for c in 0..C {
                    mid[c] += u32::from(sample[c]);
                }
            }
            let (a, b) = (column.first_weight, column.last_weight);
            for c in 0..C {
                mean[c] = (f32::from(first[c]) * a + f32::from(last[c]) * b + mid[c] as f32) * k;
            }
        }
        to(i, mean);
    }
}

/// Opaque pixels from the same means, when the image covers all of them.
fn opaque_row<const C: usize>(
    sums: &[f32],
    left: usize,
    columns: &[Span],
    scale: f32,
    out: &mut [f32],
) {
    let scale_byte = scale * BYTE;
    if C == 1 {
        for (px, column) in out.chunks_exact_mut(4).zip(columns) {
            let from = column.first - left;
            let to = column.last - left;
            let sum = if from == to {
                sums[from]
            } else if from + 1 == to {
                sums[from] * column.first_weight + sums[to] * column.last_weight
            } else {
                let mut acc = sums[from] * column.first_weight + sums[to] * column.last_weight;
                for &v in &sums[from + 1..to] {
                    acc += v;
                }
                acc
            };
            let v = sum * (column.scale * scale_byte);
            px.copy_from_slice(&[v, v, v, 1.0]);
        }
        return;
    }
    for (px, column) in out.chunks_exact_mut(4).zip(columns) {
        let from = (column.first - left) * C;
        let to = (column.last - left) * C;
        let (mut r, mut g, mut b) = if from == to {
            let s = &sums[from..from + 3];
            (s[0], s[1], s[2])
        } else if from + C == to {
            let s0 = &sums[from..from + 3];
            let s1 = &sums[to..to + 3];
            let (a, bw) = (column.first_weight, column.last_weight);
            (
                s0[0] * a + s1[0] * bw,
                s0[1] * a + s1[1] * bw,
                s0[2] * a + s1[2] * bw,
            )
        } else {
            let s0 = &sums[from..from + 3];
            let s1 = &sums[to..to + 3];
            let (a, bw) = (column.first_weight, column.last_weight);
            let mut r = s0[0] * a + s1[0] * bw;
            let mut g = s0[1] * a + s1[1] * bw;
            let mut b = s0[2] * a + s1[2] * bw;
            for sample in sums[from + C..to].chunks_exact(C) {
                r += sample[0];
                g += sample[1];
                b += sample[2];
            }
            (r, g, b)
        };
        let k = column.scale * scale_byte;
        r *= k;
        g *= k;
        b *= k;
        px.copy_from_slice(&[r, g, b, 1.0]);
    }
}

/// Opaque pixels written down column `j` (`swap == true`), when the image covers all of them.
fn opaque_column<const C: usize>(
    sums: &[f32],
    left: usize,
    columns: &[Span],
    scale: f32,
    out: &mut [f32],
    pitch: usize,
    j: usize,
) {
    let scale_byte = scale * BYTE;
    if C == 1 {
        for (i, column) in columns.iter().enumerate() {
            let from = column.first - left;
            let to = column.last - left;
            let sum = if from == to {
                sums[from]
            } else if from + 1 == to {
                sums[from] * column.first_weight + sums[to] * column.last_weight
            } else {
                let mut acc = sums[from] * column.first_weight + sums[to] * column.last_weight;
                for &v in &sums[from + 1..to] {
                    acc += v;
                }
                acc
            };
            let v = sum * (column.scale * scale_byte);
            let at = (i * pitch + j) * 4;
            out[at..at + 4].copy_from_slice(&[v, v, v, 1.0]);
        }
        return;
    }
    for (i, column) in columns.iter().enumerate() {
        let from = (column.first - left) * C;
        let to = (column.last - left) * C;
        let (r, g, b) = if from == to {
            let s = &sums[from..from + 3];
            (s[0], s[1], s[2])
        } else if from + C == to {
            let s0 = &sums[from..from + 3];
            let s1 = &sums[to..to + 3];
            let (a, bw) = (column.first_weight, column.last_weight);
            (
                s0[0] * a + s1[0] * bw,
                s0[1] * a + s1[1] * bw,
                s0[2] * a + s1[2] * bw,
            )
        } else {
            let s0 = &sums[from..from + 3];
            let s1 = &sums[to..to + 3];
            let (a, bw) = (column.first_weight, column.last_weight);
            let mut r = s0[0] * a + s1[0] * bw;
            let mut g = s0[1] * a + s1[1] * bw;
            let mut b = s0[2] * a + s1[2] * bw;
            for sample in sums[from + C..to].chunks_exact(C) {
                r += sample[0];
                g += sample[1];
                b += sample[2];
            }
            (r, g, b)
        };
        let k = column.scale * scale_byte;
        let at = (i * pitch + j) * 4;
        out[at..at + 4].copy_from_slice(&[r * k, g * k, b * k, 1.0]);
    }
}

/// Of bytes, to numbers from zero to one.
const BYTE: f32 = 1.0 / 255.0;

/// From means of bytes to a colour with straight alpha.
#[inline(always)]
fn pixel<const C: usize>(mean: [f32; C], is_opaque: bool) -> [f32; 4] {
    if C == 1 {
        let v = mean[0] * BYTE;
        return [v, v, v, 1.0];
    }
    let [r, g, b] = [mean[0], mean[1], mean[2]];
    if is_opaque {
        return [r * BYTE, g * BYTE, b * BYTE, 1.0];
    }
    let alpha = mean.last().copied().unwrap_or(0.0);
    if alpha <= 0.0 {
        return [0.0; 4];
    }
    // The colours are 255 times smaller than the alpha when it is complete.
    let color = |v: f32| (v / alpha).min(1.0);
    [
        color(r),
        color(g),
        color(b),
        (alpha * (BYTE * BYTE)).min(1.0),
    ]
}

/// Image whose sides are parallel to the axes of the device.
struct Aligned {
    samples: Samples,
    /// Rows of samples under each row of the device, or under each column if `swap`.
    lines: Vec<Span>,
    /// Columns of samples under each column of the device, or under each row if `swap`.
    columns: Vec<Span>,
    swap: bool,
}

impl Aligned {
    /// Samples that have to be added up.
    fn cost(&self) -> usize {
        let columns = Span::used(&self.columns).len();
        let rows = self.lines.iter().filter(|l| l.coverage > 0.0);
        rows.map(|l| (l.last - l.first + 1).saturating_mul(columns))
            .fold(0, usize::saturating_add)
    }

    /// Whether every pixel in `area` is completely covered by opaque samples.
    fn covers_all(&self, area: IRect) -> bool {
        let across = area.x0 as usize..area.x1 as usize;
        let down = area.y0 as usize..area.y1 as usize;
        let (lines, columns) = match self.swap {
            false => (&self.lines[down], &self.columns[across]),
            true => (&self.lines[across], &self.columns[down]),
        };
        lines.iter().all(|l| l.coverage > 0.0) && columns.iter().all(|c| c.coverage > 0.0)
    }

    /// Computes the pixels of `area`, given relative to the first one of the image. The ones that
    /// it does not touch stay as they are. There are `pitch` pixels from one row of `out` to the
    /// next one.
    fn render(&self, area: IRect, scratch: &mut Scratch, out: &mut [f32], pitch: usize) {
        match self.samples.channels() {
            1 => self.render_with::<1>(area, scratch, out, pitch),
            3 => self.render_with::<3>(area, scratch, out, pitch),
            _ => self.render_with::<4>(area, scratch, out, pitch),
        }
    }

    fn render_with<const C: usize>(
        &self,
        area: IRect,
        scratch: &mut Scratch,
        out: &mut [f32],
        pitch: usize,
    ) {
        let across = area.x0 as usize..area.x1 as usize;
        let down = area.y0 as usize..area.y1 as usize;
        let (lines, columns) = match self.swap {
            false => (&self.lines[down], &self.columns[across]),
            true => (&self.lines[across], &self.columns[down]),
        };
        let used = Span::used(columns);
        if used.is_empty() {
            return;
        }
        let is_opaque = self.samples.is_opaque();
        let is_whole = is_opaque && columns.iter().all(|c| c.coverage == 1.0);
        let width = area.width();
        let block = Block::default();
        let every_row = 0..usize::MAX;
        for (j, line) in lines.iter().enumerate() {
            if line.coverage <= 0.0 {
                continue;
            }
            if j > 0 && *line == lines[j - 1] {
                // Enlarged images repeat them.
                match self.swap {
                    false => {
                        let from = (j - 1) * pitch * 4;
                        out.copy_within(from..from + width * 4, from + pitch * 4);
                    }
                    true => out.chunks_mut(pitch * 4).for_each(|row| {
                        row.copy_within((j - 1) * 4..j * 4, j * 4);
                    }),
                }
                continue;
            }
            let (left, n) = (used.start, used.len());
            self.samples
                .add_rows(&block, &every_row, line, left, n, scratch);
            let sums = &scratch.sums;
            let color = |mean: [f32; C], coverage: f32| {
                let mut px = pixel(mean, is_opaque);
                px[3] *= coverage * line.coverage;
                px
            };
            match self.swap {
                false => {
                    let out = &mut out[j * pitch * 4..][..width * 4];
                    if is_whole && line.coverage == 1.0 {
                        opaque_row::<C>(sums, left, columns, line.scale, out);
                        continue;
                    }
                    means(sums, left, columns, line.scale, |i, mean, coverage| {
                        out[i * 4..i * 4 + 4].copy_from_slice(&color(mean, coverage));
                    });
                }
                true => {
                    if is_whole && line.coverage == 1.0 {
                        opaque_column::<C>(sums, left, columns, line.scale, out, pitch, j);
                        continue;
                    }
                    means(sums, left, columns, line.scale, |i, mean, coverage| {
                        let at = (i * pitch + j) * 4;
                        out[at..at + 4].copy_from_slice(&color(mean, coverage));
                    });
                }
            }
        }
    }
}

/// Image with any other orientation: means over a grid of points in each pixel.
struct Free {
    window: Window,
    /// From the first pixel of the image to samples of the window.
    matrix: Matrix,
    /// Where the image is, in samples of the window.
    limits: Rect,
    /// Points of the grid relative to the corner of the pixel, in samples, and their bounds.
    points: Vec<Point>,
    reach: Rect,
    smooth: bool,
}

impl Free {
    fn new(window: Window, matrix: Matrix, limits: Rect, smooth: bool) -> Self {
        let across = matrix.a.hypot(matrix.c).max(matrix.b.hypot(matrix.d));
        let smooth = smooth && across < 1.0;
        let grid = match smooth {
            true => 4,
            false => (1.5 * across).ceil().clamp(4.0, 16.0) as usize,
        };
        let at = |i: usize| (i as f64 + 0.5) / grid as f64;
        let point = |i: usize| {
            let (x, y) = (at(i % grid), at(i / grid));
            Point::new(x * matrix.a + y * matrix.c, x * matrix.b + y * matrix.d)
        };
        let points: Vec<Point> = (0..grid * grid).map(point).collect();
        let mut reach = Rect::new(0.0, 0.0, 0.0, 0.0);
        for p in &points {
            reach.x0 = reach.x0.min(p.x);
            reach.y0 = reach.y0.min(p.y);
            reach.x1 = reach.x1.max(p.x);
            reach.y1 = reach.y1.max(p.y);
        }
        Self {
            window,
            matrix,
            limits,
            points,
            reach,
            smooth,
        }
    }

    fn render(&self, area: IRect, out: &mut [f32]) {
        let (width, limits, reach) = (area.width(), self.limits, self.reach);
        for (row, out) in out.chunks_exact_mut(width * 4).enumerate() {
            let y = f64::from(area.y0) + row as f64;
            for (column, px) in out.chunks_exact_mut(4).enumerate() {
                let x = f64::from(area.x0) + column as f64;
                let at = self.matrix.transform_point(Point::new(x, y));
                let is_inside = at.x + reach.x0 >= limits.x0
                    && at.x + reach.x1 < limits.x1
                    && at.y + reach.y0 >= limits.y0
                    && at.y + reach.y1 < limits.y1;
                let points = self
                    .points
                    .iter()
                    .map(|p| Point::new(at.x + p.x, at.y + p.y));
                let seen = |p: &Point| {
                    is_inside
                        || (limits.x0..limits.x1).contains(&p.x)
                            && (limits.y0..limits.y1).contains(&p.y)
                };
                let points = points.filter(seen);
                let (sums, count) = match self.smooth {
                    true => self.window.blend(points),
                    false => self.window.add(points),
                };
                if count > 0 {
                    let mean = sums.map(|s| s / count as f32);
                    px.copy_from_slice(&pixel(mean, self.window.is_opaque));
                }
            }
        }
    }
}

impl Window {
    /// Sums of the samples at some points, and how many they are. The colours of windows that are
    /// not opaque are multiplied by their alpha.
    #[inline(always)]
    fn add(&self, points: impl Iterator<Item = Point>) -> ([f32; 4], u32) {
        let mut sums = [0u32; 4];
        let mut count = 0;
        for p in points {
            let column = (p.x as usize).min(self.width - 1); // negative values become 0
            let line = (p.y as usize).min(self.height - 1);
            let [r, g, b, a] = self.pixels[line * self.width + column].map(u32::from);
            let k = if self.is_opaque { 1 } else { a };
            sums[0] += r * k;
            sums[1] += g * k;
            sums[2] += b * k;
            sums[3] += 255 * k;
            count += 1;
        }
        (sums.map(|s| s as f32), count)
    }

    /// The same with interpolation between samples.
    fn blend(&self, points: impl Iterator<Item = Point>) -> ([f32; 4], u32) {
        let pixel = |x: usize, y: usize| {
            let at = y.min(self.height - 1) * self.width + x.min(self.width - 1);
            let [r, g, b, a] = self.pixels[at].map(f32::from);
            let k = if self.is_opaque { 1.0 } else { a };
            [r * k, g * k, b * k, 255.0 * k]
        };
        let mut sums = [0.0; 4];
        let mut count = 0;
        for p in points {
            let (x, y) = ((p.x - 0.5).max(0.0), (p.y - 0.5).max(0.0));
            let (tx, ty) = (x.fract() as f32, y.fract() as f32);
            let (x, y) = (x as usize, y as usize);
            let corners = [
                (pixel(x, y), (1.0 - tx) * (1.0 - ty)),
                (pixel(x + 1, y), tx * (1.0 - ty)),
                (pixel(x, y + 1), (1.0 - tx) * ty),
                (pixel(x + 1, y + 1), tx * ty),
            ];
            for (color, weight) in corners {
                for (s, c) in sums.iter_mut().zip(color) {
                    *s += c * weight;
                }
            }
            count += 1;
        }
        (sums, count)
    }
}

// ---- Pictures ---------------------------------------------------------------------------------

enum Plane {
    Aligned(Aligned),
    Free(Free),
    /// Pixels of an image that had to be decoded to compute them.
    Done(Vec<[u8; 4]>),
}

/// Image placed on the device.
pub(crate) struct Picture {
    /// Pixels that it may touch, inside the area that was asked for.
    pub(crate) rect: IRect,
    colors: Plane,
    /// Opacity, when it comes from a mask with other dimensions.
    opacity: Option<Plane>,
    /// Exact outline, unless it is `rect`.
    pub(crate) outline: Option<Path>,
    /// Whether it only has coverage, and takes the current colour (§8.9.6.2).
    pub(crate) is_stencil: bool,
    /// Whether there is no transparency at all.
    pub(crate) is_opaque: bool,
    /// Estimation of the time that computing all of it takes, in pixels painted.
    pub(crate) cost: usize,
    byte_size: usize,
}

/// Colours whose alpha is opacity, and their shape.
pub(crate) struct Drawn {
    pub(crate) colors: Canvas,
    pub(crate) coverage: CoverageMask,
}

/// What placing an image needs to know.
#[derive(Clone, Copy)]
pub(crate) struct Place<'a> {
    pub(crate) ctm: Matrix,
    /// Pixels that matter.
    pub(crate) bounds: IRect,
    /// Whether this image is one of several repeated tiles of a tiling pattern.
    pub(crate) tiled: bool,
    pub(crate) doc: &'a PdfDoc,
    pub(crate) budget: &'a Budget,
    pub(crate) work: &'a WorkMeter,
}

impl Picture {
    /// `None` if nothing of the image is seen.
    pub(crate) fn new(image: &Arc<Image>, at: &Place<'_>) -> NovaResult<Option<Self>> {
        let Some(mut placement) = Placement::new(at.ctm) else {
            return Ok(None);
        };
        let snap = !image.stencil && placement.snap(at.tiled);
        let rect = placement.pixels().intersect(at.bounds);
        if rect.is_empty() {
            return Ok(None);
        }
        let job = Resampling {
            placement: &placement,
            rect,
            at,
        };
        let (colors, opacity) = match &image.mask {
            _ if image.stencil => (job.plane(image, Part::Stencil)?, None),
            None => (job.plane(image, Part::Colors)?, None),
            Some(mask) if mask.image.extent() == image.extent() => {
                (job.plane(image, Part::Masked)?, None)
            }
            Some(_) => {
                let colors = job.plane(image, Part::Colors)?;
                (colors, Some(job.plane(image, Part::Mask)?))
            }
        };
        let needs_outline = !image.stencil
            && !snap
            && match placement {
                Placement::Free(..) => true,
                Placement::Aligned { extent, .. } => {
                    let is_int = |v: f64| (v - v.round()).abs() <= 1e-6;
                    !(is_int(extent.x0)
                        && is_int(extent.y0)
                        && is_int(extent.x1)
                        && is_int(extent.y1))
                }
            };
        let outline = needs_outline.then(|| {
            let mut outline = Path::new();
            let [a, b, c, d] = unit_corners(at.ctm);
            outline.move_to(a.x, a.y);
            [b, c, d].iter().for_each(|p| outline.line_to(p.x, p.y));
            outline.close();
            outline
        });
        let planes = || [Some(&colors), opacity.as_ref()].into_iter().flatten();
        let cost: usize = planes()
            .map(|p| p.cost(rect.area()))
            .fold(0, usize::saturating_add);
        let own: usize = planes().map(Plane::byte_size).sum();
        Ok(Some(Self {
            rect,
            is_stencil: image.stencil,
            is_opaque: !image.stencil && opacity.is_none() && colors.is_opaque(),
            outline,
            cost: cost / 8 + rect.area() * 2,
            byte_size: own + image.byte_size(),
            colors,
            opacity,
        }))
    }

    /// Estimation of the memory it keeps in use.
    pub(crate) fn byte_size(&self) -> usize {
        self.byte_size
    }

    /// Whether [`Picture::render_opaque`] can be used.
    pub(crate) fn is_opaque_rect(&self) -> bool {
        self.is_opaque && self.outline.is_none() && !matches!(self.colors, Plane::Free(_))
    }

    /// Like [`Picture::render`], over whatever there is in `out`, with `pitch` pixels from one of
    /// its rows to the next one.
    pub(crate) fn render_opaque(
        &self,
        area: IRect,
        scratch: &mut Scratch,
        out: &mut [f32],
        pitch: usize,
    ) -> NovaResult<()> {
        let (x, y) = (self.rect.x0, self.rect.y0);
        let area = IRect::new(area.x0 - x, area.y0 - y, area.x1 - x, area.y1 - y);
        let width = self.rect.width();
        self.colors.render(area, width, scratch, out, pitch);
        scratch.report()
    }

    /// Colours of the pixels of `area`, which lies inside `rect`: RGBA with straight alpha. In
    /// stencils only the alpha means something. The outline is not taken into account.
    pub(crate) fn render(
        &self,
        area: IRect,
        scratch: &mut Scratch,
        out: &mut [f32],
    ) -> NovaResult<()> {
        let area = IRect {
            x0: area.x0 - self.rect.x0,
            y0: area.y0 - self.rect.y0,
            x1: area.x1 - self.rect.x0,
            y1: area.y1 - self.rect.y0,
        };
        let width = self.rect.width();
        let skip_zero = matches!(&self.colors, Plane::Aligned(plane) if plane.covers_all(area))
            || matches!(&self.colors, Plane::Done(_));
        if !skip_zero {
            out.fill(0.0);
        }
        self.colors.render(area, width, scratch, out, area.width());
        if self.is_stencil {
            out.chunks_exact_mut(4).for_each(|px| px[3] *= px[0]);
        }
        if let Some(opacity) = &self.opacity {
            let mut values = std::mem::take(&mut scratch.opacity);
            values.clear();
            values.resize(out.len(), 0.0);
            opacity.render(area, width, scratch, &mut values, area.width());
            for (px, v) in out.chunks_exact_mut(4).zip(values.chunks_exact(4)) {
                px[3] *= v[0] * v[3];
            }
            scratch.opacity = values;
        }
        scratch.report()
    }

    /// The whole picture.
    pub(crate) fn draw(&self, budget: &Budget) -> NovaResult<Drawn> {
        let max = budget.max_memory_bytes;
        let mut colors = Canvas::transparent(self.rect, max)?;
        let mut rest = &mut colors.data[..];
        let jobs: Vec<(IRect, &mut [f32])> = bands(self.rect)
            .map(|band| (band, take(&mut rest, band.area() * 4)))
            .collect();
        let threads = threads_for(self.cost);
        try_par_jobs(jobs, threads, Scratch::default, |scratch, (band, out)| {
            self.render(band, scratch, out)
        })?;
        let coverage = match &self.outline {
            None => CoverageMask::filled(self.rect, 1.0, max)?,
            Some(outline) => {
                let origin = [Point::new(0.0, 0.0)];
                let rule = Winding::Fill(FillRule::NonZero);
                let exact = rasterize_mask(outline, &origin, rule, self.rect, budget)?;
                let mut coverage = CoverageMask::filled(self.rect, 0.0, max)?;
                let r = exact.rect;
                if !r.is_empty() {
                    let width = self.rect.width();
                    let left = (r.x0 - self.rect.x0) as usize;
                    for y in r.y0..r.y1 {
                        let start = (y - self.rect.y0) as usize * width + left;
                        let out = &mut coverage.alpha[start..start + r.width()];
                        out.copy_from_slice(exact.row(y, r.x0, r.x1));
                    }
                }
                coverage
            }
        };
        Ok(Drawn { colors, coverage })
    }

    /// Where a stencil paints.
    pub(crate) fn coverage(&self, budget: &Budget) -> NovaResult<CoverageMask> {
        let Drawn {
            colors,
            mut coverage,
        } = self.draw(budget)?;
        for (c, px) in coverage.alpha.iter_mut().zip(colors.data.chunks_exact(4)) {
            *c *= px[3];
        }
        Ok(coverage)
    }
}

impl Plane {
    fn is_opaque(&self) -> bool {
        match self {
            Self::Aligned(plane) => plane.samples.is_opaque(),
            Self::Free(plane) => plane.window.is_opaque,
            Self::Done(pixels) => pixels.iter().all(|px| px[3] == 255),
        }
    }

    /// Samples that have to be added up for an area of some pixels.
    fn cost(&self, area: usize) -> usize {
        match self {
            Self::Aligned(plane) => plane.cost(),
            Self::Free(plane) => area.saturating_mul(plane.points.len() * 4),
            Self::Done(_) => 0,
        }
    }

    fn byte_size(&self) -> usize {
        let pixels = match self {
            Self::Aligned(_) => return 0,
            Self::Free(plane) => &plane.window.pixels,
            Self::Done(pixels) => pixels,
        };
        pixels.len() * 4
    }

    /// `area` is relative to the first pixel of the picture, which is `width` pixels wide. There
    /// are `pitch` pixels from one row of `out` to the next one, which only matters if the picture
    /// is aligned.
    fn render(
        &self,
        area: IRect,
        width: usize,
        scratch: &mut Scratch,
        out: &mut [f32],
        pitch: usize,
    ) {
        scratch.row.held = None;
        match self {
            Self::Aligned(plane) => plane.render(area, scratch, out, pitch),
            Self::Free(plane) => plane.render(area, out),
            Self::Done(pixels) => {
                let rows = pixels.chunks_exact(width).skip(area.y0 as usize);
                for (row, out) in rows.take(area.height()).zip(out.chunks_mut(pitch * 4)) {
                    let row = &row[area.x0 as usize..area.x1 as usize];
                    for (px, out) in row.iter().zip(out.chunks_exact_mut(4)) {
                        out.copy_from_slice(&px.map(|v| f32::from(v) * (1.0 / 255.0)));
                    }
                }
            }
        }
    }
}

// ---- Resampling -------------------------------------------------------------------------------

struct Resampling<'a> {
    placement: &'a Placement,
    rect: IRect,
    at: &'a Place<'a>,
}

/// Range of source samples, `start..end` in each axis, and how many are averaged into one.
#[derive(Clone, Copy)]
struct Crop {
    x: (usize, usize),
    y: (usize, usize),
    reduce: (usize, usize),
}

impl Crop {
    /// Each axis has the range of positions that is visible, how far they advance per pixel, and its
    /// number of samples.
    fn new(x: ((f64, f64), f64, usize), y: ((f64, f64), f64, usize)) -> Self {
        let (x, rx) = crop_axis(x.0, x.1, x.2);
        let (y, ry) = crop_axis(y.0, y.1, y.2);
        Self {
            x,
            y,
            reduce: (rx, ry),
        }
    }
}

impl Resampling<'_> {
    fn plane(&self, image: &Arc<Image>, part: Part) -> NovaResult<Plane> {
        let samples = Samples::new(image, part);
        let source = samples.source();
        let ((w, h), work) = (source.size(), self.at.work);
        let extent = source.main().extent();
        work.charge(self.rect.area() as u64 * 4)?;
        for image in source.parts().into_iter().flatten() {
            if let Data::Stream(rows) = &image.data {
                work.charge(rows.len() as u64 / 16)?;
            }
        }
        let whole = !image.stencil;
        let smooth = source.main().interpolate && whole;
        let (x0, x1) = (f64::from(self.rect.x0), f64::from(self.rect.x1));
        let (y0, y1) = (f64::from(self.rect.y0), f64::from(self.rect.y1));
        match *self.placement {
            Placement::Aligned { swap, u, v, .. } => {
                let (u, v) = (u.in_samples(extent.0), v.in_samples(extent.1));
                let spans = |map: Linear, from: i32, to: i32, size: usize| -> Vec<Span> {
                    let span = |at| Span::new(map, f64::from(at), size, whole, smooth);
                    (from..to).map(span).collect()
                };
                let r = self.rect;
                let (lines, columns) = match swap {
                    false => (spans(v, r.y0, r.y1, h), spans(u, r.x0, r.x1, w)),
                    true => (spans(v, r.x0, r.x1, h), spans(u, r.y0, r.y1, w)),
                };
                let plane = Aligned {
                    samples,
                    lines,
                    columns,
                    swap,
                };
                work.charge(plane.cost() as u64 / 4)?;
                if plane.samples.source().is_streamed() {
                    return self.decode(&plane).map(Plane::Done);
                }
                let columns = Span::used(&plane.columns).len();
                plane.samples.check_columns(columns, self.at.budget)?;
                Ok(Plane::Aligned(plane))
            }
            Placement::Free(inverse, _) => {
                let corners = [(x0, y0), (x1, y0), (x0, y1), (x1, y1)]
                    .map(|(x, y)| inverse.transform_point(Point::new(x, y)));
                let range = |extent: f64, f: &dyn Fn(&Point) -> f64| {
                    let values = corners.iter().map(f);
                    (
                        values.clone().fold(f64::INFINITY, f64::min) * extent,
                        values.fold(f64::NEG_INFINITY, f64::max) * extent,
                    )
                };
                let across = (inverse.a.hypot(inverse.c), inverse.b.hypot(inverse.d));
                let crop = Crop::new(
                    (range(extent.0, &|p| p.x), across.0 * extent.0, w),
                    (range(extent.1, &|p| 1.0 - p.y), across.1 * extent.1, h),
                );
                let window = self.window(&samples, crop)?;
                // Unit square to samples of the window, with row 0 at the top.
                let (rx, ry) = (crop.reduce.0 as f64, crop.reduce.1 as f64);
                let (kx, ky) = (extent.0 / rx, extent.1 / ry);
                let origin = (crop.x.0 as f64 / rx, crop.y.0 as f64 / ry);
                let to_samples = Matrix::new(kx, 0.0, 0.0, -ky, -origin.0, ky - origin.1);
                let from_first = Matrix::new(1.0, 0.0, 0.0, 1.0, x0, y0);
                let matrix = from_first.concat(inverse).concat(to_samples);
                let limits = Rect::new(-origin.0, -origin.1, kx - origin.0, ky - origin.1);
                let plane = Free::new(window, matrix, limits, smooth);
                let points = plane.points.len() as u64;
                work.charge(self.rect.area() as u64 * points / 4)?;
                Ok(Plane::Free(plane))
            }
        }
    }

    /// Copies part of an image.
    fn window(&self, samples: &Samples, crop: Crop) -> NovaResult<Window> {
        let (rx, ry) = crop.reduce;
        let (w, h) = (crop.x.1 - crop.x.0, crop.y.1 - crop.y.0);
        let count = w as u64 * h as u64;
        self.at.work.charge(count / 4)?;
        let (width, height) = (w.div_ceil(rx), h.div_ceil(ry));
        let limit = self.at.budget.max_memory_bytes / 32;
        let area = width.checked_mul(height).filter(|n| *n <= limit);
        let area = area.ok_or_else(|| NovaError::LimitExceeded("image too large".into()))?;
        let is_opaque = samples.is_opaque();
        let columns: Vec<Span> = (0..width)
            .map(|i| Span::block(crop.x.0 + i * rx, rx, crop.x.1))
            .collect();
        let lines: Vec<Span> = (0..height)
            .map(|j| Span::block(crop.y.0 + j * ry, ry, crop.y.1))
            .collect();
        if samples.source().is_streamed() {
            let pixels = self.sums(samples, &lines, &columns)?;
            return Ok(Window {
                width,
                height,
                pixels,
                is_opaque,
            });
        }
        samples.check_columns(w, self.at.budget)?;
        let mut pixels = vec![[0u8; 4]; area];
        let threads = threads_for(count as usize);
        let mut rest = &mut pixels[..];
        let mut jobs = Vec::new();
        for lines in lines.chunks(16) {
            jobs.push((lines, take(&mut rest, lines.len() * width)));
        }
        let every_row = 0..usize::MAX;
        try_par_jobs(jobs, threads, Scratch::default, |scratch, (lines, out)| {
            for (line, out) in lines.iter().zip(out.chunks_exact_mut(width)) {
                let block = Block::default();
                samples.add_rows(&block, &every_row, line, crop.x.0, w, scratch);
                scratch.report()?;
                let put = |i: usize, px: [f32; 4]| out[i] = to_bytes(px);
                samples.colors(&scratch.sums, crop.x.0, &columns, line.scale, put);
            }
            Ok(())
        })?;
        Ok(Window {
            width,
            height,
            pixels,
            is_opaque,
        })
    }

    /// Pixels of an image that is not in memory, as they are decoded.
    fn decode(&self, plane: &Aligned) -> NovaResult<Vec<[u8; 4]>> {
        let pixels = self.sums(&plane.samples, &plane.lines, &plane.columns)?;
        if !plane.swap {
            return Ok(pixels);
        }
        let height = plane.columns.len();
        let column = |y: usize| pixels.iter().skip(y).step_by(height);
        Ok((0..height).flat_map(column).copied().collect())
    }

    /// Decodes an image once to compute the means of some lines, one after another in either
    /// direction, along some columns.
    fn sums(
        &self,
        samples: &Samples,
        lines: &[Span],
        columns: &[Span],
    ) -> NovaResult<Vec<[u8; 4]>> {
        let (rows, used) = (Span::used(lines), Span::used(columns));
        let width = columns.len();
        let mut out = vec![[0u8; 4]; width * lines.len()];
        // In the order of the rows.
        let mut order: Vec<usize> = (0..lines.len()).collect();
        order.retain(|i| lines[*i].coverage > 0.0);
        order.sort_by_key(|i| lines[*i].first);
        // Reuse scratch buffers across decoded blocks (freed when `sums` returns).
        let scratch_pool: Mutex<Vec<Scratch>> = Mutex::new(Vec::new());
        // Sums of the samples in a block of rows for each line that needs them.
        let add = |block: &Block, range: Range<usize>| {
            let first = order.partition_point(|i| lines[*i].last < range.start);
            let end = order.partition_point(|i| lines[*i].first < range.end);
            let mut scratch = scratch_pool
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .pop()
                .unwrap_or_default();
            scratch.row.held = None;
            let result: NovaResult<Vec<_>> = order[first..end.max(first)]
                .iter()
                .map(|&i| {
                    let line = &lines[i];
                    let mut sums = vec![[0.0f32; 4]; width];
                    if samples.add_rows_whole_u16(
                        block,
                        &range,
                        line,
                        used.start,
                        used.len(),
                        &mut scratch,
                    ) {
                        samples.means_u16(&scratch.whole, used.start, columns, |col, mean| {
                            sums[col] = mean;
                        });
                    } else {
                        samples.add_rows(block, &range, line, used.start, used.len(), &mut scratch);
                        scratch.report()?;
                        samples.means(&scratch.sums, used.start, columns, 1.0, |col, mean| {
                            sums[col] = mean;
                        });
                    }
                    Ok((i, sums))
                })
                .collect();
            scratch_pool
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(scratch);
            result
        };
        let scratch_bytes = samples.scratch_bytes(used.len());
        // Lines that are not complete.
        let mut open: VecDeque<(usize, Vec<[f32; 4]>)> = VecDeque::new();
        let mut close = |(i, sums): (usize, Vec<[f32; 4]>)| {
            let line = &lines[i];
            let row = &mut out[i * width..(i + 1) * width];
            for ((out, sum), column) in row.iter_mut().zip(sums).zip(columns) {
                let mut px = samples.color(sum.map(|s| s * line.scale));
                px[3] *= line.coverage * column.coverage;
                *out = to_bytes(px);
            }
        };
        let from = (self.at.doc, self.at.budget);
        samples
            .source()
            .decode(from, rows, scratch_bytes, add, |range, parts: Vec<_>| {
                for (i, sums) in parts {
                    match open.iter_mut().find(|(j, _)| *j == i) {
                        None => open.push_back((i, sums)),
                        Some((_, total)) => {
                            for (t, s) in total.iter_mut().zip(sums) {
                                t.iter_mut().zip(s).for_each(|(t, s)| *t += s);
                            }
                        }
                    }
                }
                while open
                    .front()
                    .is_some_and(|(i, _)| lines[*i].last < range.end)
                {
                    open.pop_front().into_iter().for_each(&mut close);
                }
            })?;
        open.into_iter().for_each(&mut close);
        Ok(out)
    }
}

impl Samples {
    /// Means along a row of `u16` sums, with zeros in the channels that these samples do not have.
    fn means_u16(
        &self,
        whole: &[u16],
        left: usize,
        columns: &[Span],
        mut to: impl FnMut(usize, [f32; 4]),
    ) {
        match self.channels() {
            1 => means_u16::<1>(whole, left, columns, |i, [v]| {
                to(i, [v, 0.0, 0.0, 0.0]);
            }),
            3 => means_u16::<3>(whole, left, columns, |i, [r, g, b]| {
                to(i, [r, g, b, 0.0]);
            }),
            _ => means_u16::<4>(whole, left, columns, to),
        }
    }

    /// Means along a row of sums, with zeros in the channels that these samples do not have.
    fn means(
        &self,
        sums: &[f32],
        left: usize,
        columns: &[Span],
        scale: f32,
        mut to: impl FnMut(usize, [f32; 4]),
    ) {
        match self.channels() {
            1 => means::<1>(sums, left, columns, scale, |i, [v], _| {
                to(i, [v, 0.0, 0.0, 0.0]);
            }),
            3 => means::<3>(sums, left, columns, scale, |i, [r, g, b], _| {
                to(i, [r, g, b, 0.0]);
            }),
            _ => means::<4>(sums, left, columns, scale, |i, mean, _| to(i, mean)),
        }
    }

    /// Colour of some means.
    fn color(&self, mean: [f32; 4]) -> [f32; 4] {
        match self.channels() {
            1 => pixel([mean[0]], true),
            _ => pixel(mean, self.is_opaque()),
        }
    }

    fn colors(
        &self,
        sums: &[f32],
        left: usize,
        columns: &[Span],
        scale: f32,
        mut to: impl FnMut(usize, [f32; 4]),
    ) {
        self.means(sums, left, columns, scale, |i, mean| {
            to(i, self.color(mean))
        });
    }
}

fn to_bytes(px: [f32; 4]) -> [u8; 4] {
    px.map(|v| (v * 255.0 + 0.5) as u8)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::tests::{document, draw, load, noise};

    const W: usize = 23;
    const H: usize = 17;
    const BOUNDS: IRect = IRect {
        x0: 0,
        y0: 0,
        x1: 60,
        y1: 50,
    };

    /// Bytes of colour, and of alpha, of a sample.
    type Sample = ([f64; 3], f64);

    /// An image of each kind, with the colour of its samples by column and row.
    fn cases() -> Vec<(PdfDoc, Vec<Sample>)> {
        let dict = |space: &str, bits: usize, more: &str| {
            format!(
                "/Subtype /Image /Width {W} /Height {H} /ColorSpace {space} /BitsPerComponent \
                 {bits} {more}"
            )
        };
        let gray = |v: u8| ([f64::from(v); 3], 1.0);
        let bytes = noise(W * H * 3, 5);
        let mut cases = Vec::new();
        let mut add = |streams: &[(String, Vec<u8>)], samples: Vec<Sample>| {
            cases.push((document(streams), samples));
        };
        let levels = bytes[..W * H].to_vec();
        let as_gray = levels.iter().map(|v| gray(*v)).collect();
        add(&[(dict("/DeviceGray", 8, ""), levels.clone())], as_gray);
        let inverted = levels.iter().map(|v| gray(255 - v)).collect();
        add(
            &[(dict("/DeviceGray", 8, "/Decode [1 0]"), levels)],
            inverted,
        );
        let row = W.div_ceil(8);
        let bit = |i: usize| bytes[i / W * row + i % W / 8] >> (7 - i % W % 8) & 1;
        let bits = (0..W * H).map(|i| gray(bit(i) * 255)).collect();
        add(
            &[(dict("/DeviceGray", 1, ""), bytes[..row * H].to_vec())],
            bits,
        );
        let rgb = |i: usize| [0, 1, 2].map(|c| f64::from(bytes[i * 3 + c]));
        let colors = (0..W * H).map(|i| (rgb(i), 1.0)).collect();
        add(&[(dict("/DeviceRGB", 8, ""), bytes.clone())], colors);
        let alphas = noise(W * H, 6);
        let alpha = |i: usize| f64::from(alphas[i]) / 255.0;
        let colors = (0..W * H).map(|i| (rgb(i), alpha(i))).collect();
        add(
            &[
                (dict("/DeviceRGB", 8, "/SMask 3 0 R"), bytes.clone()),
                (dict("/DeviceGray", 8, ""), alphas.clone()),
            ],
            colors,
        );
        cases
    }

    /// What the unit square of an image takes of each pixel, by the definition: the mean of what
    /// lies under it.
    fn expected(samples: &[Sample], inverse: Matrix, x: i32, y: i32) -> [f64; 4] {
        // Interval of a pixel in samples of an axis.
        let corners = [(x, y), (x + 1, y + 1)];
        let corners = corners.map(|(x, y)| inverse.transform_point(Point::new(x.into(), y.into())));
        let interval = |a: f64, b: f64, n: usize| {
            let n = n as f64;
            (a.min(b).max(0.0) * n, a.max(b).min(1.0) * n)
        };
        let u = interval(corners[0].x, corners[1].x, W);
        let v = interval(1.0 - corners[0].y, 1.0 - corners[1].y, H);
        let overlap =
            |i: usize, (lo, hi): (f64, f64)| (hi.min(i as f64 + 1.0) - lo.max(i as f64)).max(0.0);
        let (mut sums, mut total) = ([0.0; 4], 0.0);
        for (i, (color, alpha)) in samples.iter().enumerate() {
            let weight = overlap(i % W, u) * overlap(i / W, v);
            for (s, c) in sums.iter_mut().zip(color) {
                *s += c / 255.0 * alpha * weight;
            }
            sums[3] += alpha * weight;
            total += weight;
        }
        sums.map(|s| s / total)
    }

    #[test]
    fn pixels_are_the_mean_of_what_lies_under_them() {
        let matrices = [
            Matrix::new(7.0, 0.0, 0.0, -6.0, 3.0, 11.0),
            Matrix::new(-9.0, 0.0, 0.0, 8.0, 14.0, 5.0),
            Matrix::new(40.0, 0.0, 0.0, 35.0, 8.0, 7.0),
            Matrix::new(3.0, 0.0, 0.0, -39.0, 21.0, 44.0),
            Matrix::new(0.0, 9.0, 7.0, 0.0, 12.0, 13.0),
            Matrix::new(0.0, -38.0, 5.0, 0.0, 15.0, 45.0),
            // Seen in part.
            Matrix::new(200.0, 0.0, 0.0, -150.0, -70.0, 100.0),
        ];
        for (n, (doc, samples)) in cases().iter().enumerate() {
            for ctm in matrices {
                let inverse = ctm.invert().unwrap();
                let Drawn { colors, coverage } = draw(load(doc), ctm, BOUNDS, doc).unwrap();
                assert!(coverage.alpha.iter().all(|v| *v == 1.0));
                let r = colors.rect;
                for (i, px) in colors.data.chunks_exact(4).enumerate() {
                    let (x, y) = (i % r.width(), i / r.width());
                    let wanted = expected(samples, inverse, r.x0 + x as i32, r.y0 + y as i32);
                    let got = [px[0] * px[3], px[1] * px[3], px[2] * px[3], px[3]];
                    for (a, b) in got.iter().zip(wanted) {
                        let error = (f64::from(*a) - b).abs();
                        assert!(error < 1e-4, "{n} {ctm:?} {x} {y}: {got:?} {wanted:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn halving_the_resolution_moves_nothing() {
        // The last samples of an odd side are half outside.
        for (w, h) in [(61, 45), (60, 45), (61, 44), (64, 40)] {
            let level = |i: usize| ((i % w + i / w) * 2) as u8;
            let dict = format!(
                "/Subtype /Image /Width {w} /Height {h} /ColorSpace /DeviceGray /BitsPerComponent 8"
            );
            let doc = document(&[(dict, (0..w * h).map(level).collect())]);
            // The edges of a turned one, where there are few points of each pixel, vary more.
            for (ctm, most) in [
                (Matrix::new(12.3, 0.0, 0.0, -9.4, 3.2, 21.0), 1.0),
                (Matrix::new(0.0, 11.0, 13.0, 0.0, 2.5, 3.1), 1.0),
                (Matrix::new(30.0, 11.0, -9.0, 25.0, 14.0, 6.0), 8.0),
            ] {
                let [a, b] = [load(&doc), load(&doc).halved()]
                    .map(|image| draw(image, ctm, BOUNDS, &doc).unwrap());
                assert_eq!(a.colors.data.len(), b.colors.data.len());
                let pixels = a
                    .colors
                    .data
                    .chunks_exact(4)
                    .zip(b.colors.data.chunks_exact(4))
                    .zip(&a.coverage.alpha);
                let pixels = pixels.filter(|((a, b), c)| a[3].min(b[3]) * **c > 0.0);
                let errors: Vec<f32> = pixels
                    .map(|((a, b), c)| (a[0] - b[0]) * *c * 255.0)
                    .collect();
                let mean = errors.iter().sum::<f32>() / errors.len() as f32;
                let worst = errors.iter().fold(0.0, |m: f32, e| m.max(e.abs()));
                assert!(errors.len() > 100 && mean.abs() < 0.25, "{w} {h}: {mean}");
                assert!(worst < most, "{w} {h} {ctm:?}: {worst}");
            }
        }
    }

    #[test]
    fn a_turn_of_an_image_is_like_its_aligned_ones() {
        // Turned so little that it is almost aligned, but not enough to be taken as such.
        let (c, s) = (0.004f64.cos(), 0.004f64.sin());
        for (doc, _) in &cases() {
            let turned = Matrix::new(6.0 * c, 6.0 * s, 5.0 * s, -5.0 * c, 2.0, 9.0);
            let aligned = Matrix::new(6.0, 0.0, 0.0, -5.0, 2.0, 9.0);
            let [a, b] = [turned, aligned].map(|m| draw(load(doc), m, BOUNDS, doc).unwrap());
            for (x, y) in [(3, 5), (4, 6), (5, 7), (6, 6)] {
                let at = |d: &Drawn| {
                    let r = d.colors.rect;
                    let i = (y - r.y0) as usize * r.width() + (x - r.x0) as usize;
                    let px = &d.colors.data[i * 4..i * 4 + 4];
                    [px[0] * px[3], px[1] * px[3], px[2] * px[3], px[3]]
                };
                let (a, b) = (at(&a), at(&b));
                let error = a.iter().zip(b).map(|(a, b)| (a - b).abs());
                assert!(error.fold(0.0, f32::max) < 0.12, "{a:?} {b:?}");
            }
        }
    }

    #[test]
    fn parts_of_a_picture_add_up_to_it() {
        let matrices = [
            Matrix::new(31.0, 0.0, 0.0, -28.0, 3.0, 40.0),
            Matrix::new(0.0, 33.0, 37.0, 0.0, 2.0, 3.0),
            Matrix::new(31.0, 0.0, 0.0, -28.4, 3.2, 40.0),
            Matrix::new(30.0, 11.0, -9.0, 25.0, 14.0, 6.0),
            // Many samples for each pixel.
            Matrix::new(9.0, 0.0, 0.0, 11.0, 4.0, 8.0),
        ];
        let mut opaque = 0;
        for (doc, _) in &cases() {
            let image = Arc::new(load(doc));
            for ctm in matrices {
                let place = Place {
                    ctm,
                    bounds: BOUNDS,
                    tiled: false,
                    doc,
                    budget: doc.budget(),
                    work: &WorkMeter::default(),
                };
                let picture = Picture::new(&image, &place).unwrap().unwrap();
                let whole = picture.draw(doc.budget()).unwrap().colors;
                let r = whole.rect;
                let mut scratch = Scratch::default();
                let middle = (r.x0 + 7, r.y0 + 10);
                for (x0, x1) in [(r.x0, middle.0), (middle.0, r.x1)] {
                    for (y0, y1) in [(r.y0, middle.1), (middle.1, r.y1)] {
                        let area = IRect::new(x0, y0, x1, y1);
                        let mut out = vec![9.0; area.area() * 4];
                        picture.render(area, &mut scratch, &mut out).unwrap();
                        for (row, y) in out.chunks_exact(area.width() * 4).zip(y0..) {
                            let start = (y - r.y0) as usize * r.width() + (x0 - r.x0) as usize;
                            assert_eq!(row, &whole.data[start * 4..start * 4 + row.len()]);
                        }
                        if !picture.is_opaque_rect() {
                            continue;
                        }
                        opaque += 1;
                        // Over something else, where the rows are longer.
                        let pitch = area.width() + 3;
                        let length = (pitch * (area.height() - 1) + area.width()) * 4;
                        let mut wide = vec![9.0; length];
                        picture
                            .render_opaque(area, &mut scratch, &mut wide, pitch)
                            .unwrap();
                        let rows = out.chunks_exact(area.width() * 4);
                        for (row, wide) in rows.zip(wide.chunks(pitch * 4)) {
                            assert_eq!(row, &wide[..row.len()]);
                            assert!(wide[row.len()..].iter().all(|v| *v == 9.0));
                        }
                    }
                }
            }
        }
        // Those without alpha and with integer-aligned bounds.
        assert_eq!(opaque, 4 * 3 * 4);
    }

    #[test]
    fn subpixel_strips_without_a_pixel_centre_keep_both_sides_of_a_boundary() {
        let dict = "/Subtype /Image /Width 1 /Height 2 /ColorSpace /DeviceGray /BitsPerComponent 8";
        let doc = document(&[
            (format!("{dict} /SMask 3 0 R"), vec![0; 2]),
            (dict.into(), vec![255, 0]),
        ]);
        for (x, width, left, right) in [(2.8, 0.4, 2, 4), (3.2, -0.4, 2, 4), (3.1, 0.2, 3, 4)] {
            let ctm = Matrix::new(width, 0.0, 0.0, 6.0, x, 7.0);
            let drawn = draw(load(&doc), ctm, BOUNDS, &doc).unwrap();
            assert_eq!(drawn.colors.rect, IRect::new(left, 7, right, 13));
            assert!(drawn.coverage.alpha.iter().all(|&a| a == 1.0));
            let row = drawn.colors.rect.width();
            for (i, px) in drawn.colors.data.chunks_exact(4).enumerate() {
                assert_eq!(px[3], if i / row < 3 { 0.0 } else { 1.0 });
            }
        }
    }

    #[test]
    fn clipped_and_turned_tiles_sample_the_whole_snapped_grid() {
        let dict = "/Subtype /Image /Width 3 /Height 1 /ColorSpace /DeviceGray /BitsPerComponent 8";
        let doc = document(&[(dict.into(), vec![0, 128, 255])]);
        let image = Arc::new(load(&doc));
        for (length, y, last) in [(2.6, 1.2, 1.0), (-2.6, 3.8, 0.0)] {
            let place = Place {
                ctm: Matrix::new(0.0, length, 2.0, 0.0, 0.0, y),
                bounds: IRect::new(0, 2, 1, 4),
                tiled: true,
                doc: &doc,
                budget: doc.budget(),
                work: &WorkMeter::default(),
            };
            let picture = Picture::new(&image, &place).unwrap().unwrap();
            let drawn = picture.draw(doc.budget()).unwrap();
            assert_eq!(drawn.colors.rect, place.bounds);
            assert!((drawn.colors.data[0] - 128.0 / 255.0).abs() < 1e-5);
            assert!((drawn.colors.data[4] - last).abs() < 1e-5);
        }
    }

    #[test]
    fn aligned_fractional_edges_have_exact_coverage() {
        let dict =
            "/Subtype /Image /Width 10 /Height 10 /ColorSpace /DeviceGray /BitsPerComponent 8";
        let doc = document(&[(dict.into(), vec![128; 100])]);
        let ctm = Matrix::new(9.8, 0.0, 0.0, 9.8, 4.6, 4.6); // [4.6, 14.4] x [4.6, 14.4]
        let Drawn { colors, coverage } = draw(load(&doc), ctm, BOUNDS, &doc).unwrap();
        assert_eq!(colors.rect, IRect::new(4, 4, 15, 15));
        assert!((coverage.get(4, 9) - 0.4).abs() < 1e-5);
        assert!((coverage.get(14, 9) - 0.4).abs() < 1e-5);
        assert!((coverage.get(9, 4) - 0.4).abs() < 1e-5);
        assert!((coverage.get(9, 14) - 0.4).abs() < 1e-5);
        assert!((coverage.get(4, 4) - 0.16).abs() < 1e-5);
        assert!((coverage.get(9, 9) - 1.0).abs() < 1e-5);
    }

    #[test]
    fn only_the_samples_that_are_seen_count() {
        // Position in samples of the first pixel, samples per pixel.
        let map = |origin: f64, step: f64| Linear { origin, step };
        let span = Span::new(map(1.5, 2.25), 1.0, 10, true, false);
        assert_eq!((span.first, span.last), (3, 5));
        assert_eq!((span.first_weight, span.last_weight), (0.25, 1.0));
        assert_eq!(span.scale, 1.0 / 2.25);
        // Half of a pixel of a stencil is outside.
        let span = Span::new(map(-1.0, 2.0), 0.0, 10, false, false);
        assert_eq!((span.first, span.last, span.coverage), (0, 0, 0.5));
        assert_eq!(
            Span::new(map(20.0, 2.0), 0.0, 10, false, false).coverage,
            0.0
        );
        // Images take the nearest sample.
        let span = Span::new(map(20.0, 2.0), 0.0, 10, true, false);
        assert_eq!((span.first, span.coverage), (9, 1.0));
        assert_eq!(crop_axis((250.0, 750.0), 10.0, 1000), ((248, 753), 5));
        assert_eq!(crop_axis((-3000.0, 4000.0), 0.1, 1000), ((0, 1000), 1));
    }

    #[test]
    fn u16_whole_row_fast_path_matches_f32_path() {
        let dict = format!(
            "/Subtype /Image /Width {W} /Height {H} /ColorSpace /DeviceRGB /BitsPerComponent 8"
        );
        let bytes = noise(W * H * 3, 42);
        let doc = document(&[(dict, bytes)]);
        let image = Arc::new(load(&doc));
        let samples = Samples::new(&image, Part::Colors);
        let block = Block::default();
        // Unit-weight span of rows 2..=12 intersected with block range 3..9.
        let line = Span {
            first: 2,
            last: 12,
            first_weight: 0.4,
            last_weight: 0.6,
            coverage: 1.0,
            scale: 1.0 / 10.0,
        };
        let range = 3..9;
        let columns: Vec<Span> = (0..5)
            .map(|i| {
                Span::new(
                    Linear {
                        origin: 0.0,
                        step: 4.5,
                    },
                    i as f64,
                    W,
                    true,
                    false,
                )
            })
            .collect();
        let used = Span::used(&columns);
        let mut s_u16 = Scratch::default();
        let mut s_f32 = Scratch::default();
        assert!(samples.add_rows_whole_u16(
            &block,
            &range,
            &line,
            used.start,
            used.len(),
            &mut s_u16
        ));
        samples.add_rows(&block, &range, &line, used.start, used.len(), &mut s_f32);
        let mut out_u16 = vec![[0.0f32; 4]; columns.len()];
        let mut out_f32 = vec![[0.0f32; 4]; columns.len()];
        samples.means_u16(&s_u16.whole, used.start, &columns, |i, m| out_u16[i] = m);
        samples.means(&s_f32.sums, used.start, &columns, 1.0, |i, m| {
            out_f32[i] = m
        });
        for (a, b) in out_u16.iter().zip(&out_f32) {
            for (x, y) in a.iter().zip(b) {
                assert!((x - y).abs() < 1e-4, "{a:?} vs {b:?}");
            }
        }
    }
}
