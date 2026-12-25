//! Sampled images and stencil masks (ISO 32000-1 §8.9).
//!
//! Images are never enlarged or materialized at their own size to combine them with a mask:
//! the image and its mask are each resampled directly to the device pixels they cover, so the cost
//! depends on the page and on the stored samples, never on the product of both sizes.

use crate::codec_bridge::{CodecStreamDecoder, ImageFilter, dct_params};
use crate::raster::{Canvas, CoverageMask, IRect, Winding, rasterize_mask, threads_for};
use crate::resources::{ResourceLoader, Resources};
use crate::work::WorkMeter;
use nova_codec::{JpxColorSpace, decode_dct_image, decode_jpx_image};
use nova_color::ColorSpace;
use nova_core::path::{FillRule, Path};
use nova_core::pool::par_chunks_mut;
use nova_core::{Budget, Matrix, NovaError, NovaResult, Point, Rect};
use nova_parse::{PdfDict, PdfObj, PdfStream, StreamDecoder};
use std::sync::Arc;

fn bad(message: &str) -> NovaError {
    NovaError::Render(format!("image: {message}"))
}

/// Where the samples of an image are stored.
#[derive(Clone, Copy)]
pub(crate) enum ImageData<'a> {
    Stream(&'a PdfStream),
    /// Inline image: its data still encoded, and its dictionary with unabbreviated keys.
    Inline(&'a PdfDict, &'a [u8]),
}

impl<'a> ImageData<'a> {
    fn dict(self) -> &'a PdfDict {
        match self {
            Self::Stream(s) => &s.dict,
            Self::Inline(dict, _) => dict,
        }
    }

    /// Size of the data once decoded.
    pub(crate) fn decoded_len(self, loader: &ResourceLoader<'_>) -> NovaResult<usize> {
        let filters = Filters::read(loader, self.dict())?;
        Ok(self.decode(loader, &filters, filters.names.len())?.len())
    }

    /// Data after applying the first `count` filters.
    fn decode(
        self,
        loader: &ResourceLoader<'_>,
        filters: &Filters,
        count: usize,
    ) -> NovaResult<Vec<u8>> {
        match self {
            Self::Stream(stream) if count == filters.names.len() => {
                loader.doc.stream_decoded_bytes(stream)
            }
            Self::Stream(stream) => {
                let array = |items: &[PdfObj]| PdfObj::Array(items[..count].to_vec());
                let names: Vec<PdfObj> = filters.names.iter().cloned().map(PdfObj::Name).collect();
                let parms: Vec<PdfObj> = filters
                    .parms
                    .iter()
                    .map(|p| p.clone().map_or(PdfObj::Null, PdfObj::Dict))
                    .collect();
                let mut partial = stream.clone();
                partial.dict.insert("Filter", array(&names));
                partial.dict.insert("DecodeParms", array(&parms));
                loader.doc.stream_decoded_bytes(&partial)
            }
            Self::Inline(_, data) => {
                let names: Vec<&[u8]> = filters.names[..count].iter().map(Vec::as_slice).collect();
                let parms: Vec<Option<&PdfDict>> =
                    filters.parms[..count].iter().map(Option::as_ref).collect();
                CodecStreamDecoder.decode_stream(data, &names, &parms, &loader.budget)
            }
        }
    }
}

/// Dimensions of the samples of an image.
#[derive(Clone, Copy)]
struct Layout {
    width: usize,
    height: usize,
    components: usize,
    bits: usize,
}

impl Layout {
    fn read(
        loader: &ResourceLoader<'_>,
        dict: &PdfDict,
        space: Option<&ColorSpace>,
        stencil: bool,
        codec: Option<ImageFilter>,
    ) -> NovaResult<Self> {
        let side = |key: &str| {
            let value = loader.number(dict, key);
            let value = value.filter(|v| (1.0..=4.0e9).contains(v));
            value
                .map(|v| v as usize)
                .ok_or_else(|| bad(&format!("invalid /{key}")))
        };
        let bilevel = matches!(codec, Some(ImageFilter::Ccitt | ImageFilter::Jbig2));
        Ok(Self {
            width: side("Width")?,
            height: side("Height")?,
            components: match space {
                _ if stencil => 1,
                Some(space) => space.num_components(),
                None => return Err(bad("missing /ColorSpace")),
            },
            bits: match loader.integer(dict, "BitsPerComponent") {
                _ if stencil || bilevel => 1,
                Some(b @ (1 | 2 | 4 | 8 | 16)) => b as usize,
                None => 8,
                Some(_) => return Err(bad("invalid /BitsPerComponent")),
            },
        })
    }

    /// Rows start at byte boundaries.
    fn row_bytes(&self) -> Option<usize> {
        let samples = self.width.checked_mul(self.components)?;
        Some(samples.checked_mul(self.bits)?.div_ceil(8))
    }
}

struct Samples {
    layout: Layout,
    data: Vec<u8>,
    /// Opacity channel stored with the colours.
    alpha: Option<Vec<u8>>,
}

impl Samples {
    /// Decodes formats whose data tell their own dimensions, which prevail over the dictionary.
    fn self_described(
        codec: ImageFilter,
        encoded: &[u8],
        parms: Option<&PdfDict>,
        color_channels: Option<usize>,
        budget: &Budget,
    ) -> NovaResult<Self> {
        // Covers the coefficients and the samples of images that are large once decoded.
        let max = budget.max_memory_bytes / 2;
        let layout = |width: u32, height: u32, components: usize| Layout {
            width: width as usize,
            height: height as usize,
            components,
            bits: 8,
        };
        if codec == ImageFilter::Dct {
            let jpeg = decode_dct_image(encoded, &dct_params(parms), max)?;
            return Ok(Self {
                layout: layout(jpeg.width, jpeg.height, usize::from(jpeg.components)),
                data: jpeg.data,
                alpha: None,
            });
        }
        let jpx = decode_jpx_image(encoded, max)?;
        let channels = usize::from(jpx.components);
        let own = match jpx.color_space {
            JpxColorSpace::Gray => 1,
            JpxColorSpace::Rgb | JpxColorSpace::Srgb | JpxColorSpace::Sycc => 3,
            JpxColorSpace::Cmyk => 4,
            JpxColorSpace::Unknown if channels == 2 => 1,
            JpxColorSpace::Unknown => channels.min(3),
        };
        let colors = color_channels.unwrap_or(own);
        if colors == channels {
            return Ok(Self {
                layout: layout(jpx.width, jpx.height, channels),
                data: jpx.data,
                alpha: None,
            });
        }
        if colors > channels {
            return Err(bad("JPEG 2000 data with too few channels"));
        }
        let pixels = jpx.data.chunks_exact(channels);
        let alpha = pixels.clone().map(|p| p[colors]).collect();
        let data = pixels.flat_map(|p| &p[..colors]).copied().collect();
        Ok(Self {
            layout: layout(jpx.width, jpx.height, colors),
            data,
            alpha: Some(alpha),
        })
    }
}

fn device_space_of(components: usize) -> Option<ColorSpace> {
    match components {
        1 => Some(ColorSpace::DeviceGray),
        3 => Some(ColorSpace::DeviceRGB),
        4 => Some(ColorSpace::DeviceCMYK),
        _ => None,
    }
}

/// `/Filter` and `/DecodeParms` as lists of the same length.
struct Filters {
    names: Vec<Vec<u8>>,
    parms: Vec<Option<PdfDict>>,
}

impl Filters {
    fn read(loader: &ResourceLoader<'_>, dict: &PdfDict) -> NovaResult<Self> {
        let list = |key: &str| -> NovaResult<Vec<PdfObj>> {
            Ok(match loader.doc.dict_get(dict, key)? {
                PdfObj::Null => Vec::new(),
                PdfObj::Array(items) => items,
                single => vec![single],
            })
        };
        let names = list("Filter")?
            .iter()
            .map(|f| {
                let name = loader.doc.resolve(f)?.as_name().map(<[u8]>::to_vec);
                name.ok_or_else(|| bad("invalid /Filter"))
            })
            .collect::<NovaResult<Vec<_>>>()?;
        let mut parms: Vec<Option<PdfDict>> = list("DecodeParms")?
            .iter()
            .map(|p| Ok(loader.doc.resolve(p)?.as_dict().cloned()))
            .collect::<NovaResult<_>>()?;
        parms.resize(names.len(), None);
        Ok(Self { names, parms })
    }
}

/// Image ready to be drawn.
pub(crate) struct Image {
    pub(crate) width: usize,
    pub(crate) height: usize,
    /// Stencil masks only have coverage and take the current colour (§8.9.6.2).
    pub(crate) stencil: bool,
    interpolate: bool,
    bits: usize,
    components: usize,
    row_bytes: usize,
    data: Vec<u8>,
    colors: Converter,
    /// Colour key: range of samples of each component that are not painted (§8.9.6.4).
    key: Option<Vec<(u32, u32)>>,
    mask: Option<Mask>,
}

struct Mask {
    image: Arc<Image>,
    /// Colour that the samples were preblended with, in sRGB (§11.6.5.3).
    matte: Option<[f32; 3]>,
    /// From `/SMask` instead of `/Mask`.
    soft: bool,
}

/// From raw samples to RGBA.
enum Converter {
    /// Single component of at most 8 bits.
    Table(Vec<[u8; 4]>),
    /// Three bytes that are already RGB.
    Rgb,
    /// Bytes of DeviceRGB or DeviceCMYK, after `/Decode`.
    Device(Vec<[f32; 256]>),
    /// Any other space: `(minimum, step per unit)` of each component.
    General(Box<ColorSpace>, Vec<(f64, f64)>, Budget),
}

impl Image {
    pub(crate) fn byte_size(&self) -> usize {
        self.data.len() + self.mask.as_ref().map_or(0, |m| m.image.byte_size())
    }

    pub(crate) fn load(
        loader: &ResourceLoader<'_>,
        source: ImageData<'_>,
        resources: Option<&Resources>,
    ) -> NovaResult<Self> {
        Self::load_as(loader, source, resources, Role::Image)
    }

    fn load_as(
        loader: &ResourceLoader<'_>,
        source: ImageData<'_>,
        resources: Option<&Resources>,
        role: Role,
    ) -> NovaResult<Self> {
        let budget = &loader.budget;
        let dict = source.dict();
        let stencil = match role {
            Role::Image => loader.boolean(dict, "ImageMask") == Some(true),
            Role::ExplicitMask => true,
            Role::SoftMask => false,
        };
        let filters = Filters::read(loader, dict)?;
        let last = filters.names.last().and_then(|n| ImageFilter::from_name(n));

        let mut space = match (stencil, dict.get("ColorSpace")) {
            (true, _) => Some(ColorSpace::DeviceGray),
            (false, None) => None,
            (false, Some(cs)) => Some((*loader.color_space(cs, resources)?).clone()),
        };
        while let Some(ColorSpace::IccBased { alternate, .. }) = space {
            space = Some(*alternate);
        }
        if matches!(space, Some(ColorSpace::Pattern { .. })) {
            return Err(bad("invalid colour space"));
        }

        let samples = match last {
            Some(codec @ (ImageFilter::Dct | ImageFilter::Jpx)) => {
                let encoded = source.decode(loader, &filters, filters.names.len() - 1)?;
                let parms = filters.parms.last().and_then(Option::as_ref);
                let color_channels = space.as_ref().map(ColorSpace::num_components);
                Samples::self_described(codec, &encoded, parms, color_channels, budget)?
            }
            _ => {
                let layout = Layout::read(loader, dict, space.as_ref(), stencil, last)?;
                let pixels = (layout.width as u64).saturating_mul(layout.height as u64);
                if pixels > budget.max_image_pixels {
                    return Err(NovaError::LimitExceeded("image has too many pixels".into()));
                }
                Samples {
                    layout,
                    data: source.decode(loader, &filters, filters.names.len())?,
                    alpha: None,
                }
            }
        };
        let Samples {
            layout,
            data,
            alpha,
        } = samples;
        let Layout {
            width,
            height,
            components,
            bits,
        } = layout;
        let row_bytes = layout
            .row_bytes()
            .ok_or_else(|| NovaError::LimitExceeded("image row too long".into()))?;

        let space = match space {
            Some(s) if s.num_components() == components => s,
            _ => device_space_of(components).ok_or_else(|| bad("unknown number of components"))?,
        };
        let decode = loader
            .numbers(dict, "Decode")
            .filter(|d| d.len() >= components * 2);
        let colors = if stencil {
            // A sample of 0 marks the page, unless `/Decode [1 0]` swaps the meaning.
            let zero_paints = decode.as_ref().is_none_or(|d| d[0] <= d[1]);
            let alpha = if zero_paints { [255, 0] } else { [0, 255] };
            Converter::Table(alpha.map(|a| [0, 0, 0, a]).to_vec())
        } else {
            Converter::new(space.clone(), bits, decode.as_deref(), budget)?
        };

        let (mut key, mut mask) = (None, None);
        if role == Role::Image && !stencil {
            let soft = loader.doc.dict_get(dict, "SMask")?;
            let hard = loader.doc.dict_get(dict, "Mask")?;
            let embedded = loader.integer(dict, "SMaskInData").unwrap_or(0);
            if let (Some(alpha), 1 | 2) = (alpha, embedded) {
                // Opacity stored with the JPEG 2000 samples (§11.6.5.3).
                let image = Self::gray(width, height, alpha, budget)?;
                mask = Some(Mask {
                    image: Arc::new(image),
                    matte: (embedded == 2).then_some([0.0; 3]),
                    soft: true,
                });
            } else if let PdfObj::Stream(soft) = &soft {
                let data = ImageData::Stream(soft);
                let image = Self::load_as(loader, data, None, Role::SoftMask)?;
                // `/Matte` is a colour in the space of the image.
                let matte = loader.numbers(&soft.dict, "Matte");
                let matte = matte.filter(|m| m.len() == components);
                let matte = matte.map(|m| space.to_rgb(&m, budget)).transpose()?;
                mask = Some(Mask {
                    image: Arc::new(image),
                    matte: matte.map(|m| m.map(|c| c as f32)),
                    soft: true,
                });
            } else if let PdfObj::Stream(hard) = &hard {
                let data = ImageData::Stream(hard);
                let image = Self::load_as(loader, data, None, Role::ExplicitMask)?;
                mask = Some(Mask {
                    image: Arc::new(image),
                    matte: None,
                    soft: false,
                });
            } else if hard.as_array().is_some() {
                key = loader
                    .numbers(dict, "Mask")
                    .filter(|m| m.len() >= components * 2)
                    .map(|m| {
                        let range = |p: &[f64]| (p[0].max(0.0) as u32, p[1].max(0.0) as u32);
                        m.chunks_exact(2).take(components).map(range).collect()
                    });
            }
        }
        Ok(Self {
            width,
            height,
            stencil,
            interpolate: loader.boolean(dict, "Interpolate") == Some(true),
            bits,
            components,
            row_bytes,
            data,
            colors,
            key,
            mask,
        })
    }

    /// Opaque 8-bit gray image.
    fn gray(width: usize, height: usize, data: Vec<u8>, budget: &Budget) -> NovaResult<Self> {
        Ok(Self {
            width,
            height,
            stencil: false,
            interpolate: false,
            bits: 8,
            components: 1,
            row_bytes: width,
            data,
            colors: Converter::new(ColorSpace::DeviceGray, 8, None, budget)?,
            key: None,
            mask: None,
        })
    }

    /// Whether the image has its own soft mask, which replaces that of the graphics state.
    pub(crate) fn has_soft_mask(&self) -> bool {
        self.mask.as_ref().is_some_and(|m| m.soft)
    }

    /// Size of the decoded data that a dictionary implies. `None` if only the data can tell.
    pub(crate) fn expected_bytes(
        loader: &ResourceLoader<'_>,
        dict: &PdfDict,
        resources: Option<&Resources>,
    ) -> Option<usize> {
        let filters = Filters::read(loader, dict).ok()?;
        let last = filters.names.last().and_then(|n| ImageFilter::from_name(n));
        if matches!(last, Some(ImageFilter::Dct | ImageFilter::Jpx)) {
            return None;
        }
        let stencil = loader.boolean(dict, "ImageMask") == Some(true);
        let space = dict.get("ColorSpace").filter(|_| !stencil);
        let space = space.and_then(|cs| loader.color_space(cs, resources).ok());
        let layout = Layout::read(loader, dict, space.as_deref(), stencil, last).ok()?;
        layout.row_bytes()?.checked_mul(layout.height)
    }

    /// Raw sample number `i` of a row.
    fn sample(&self, row: &[u8], i: usize) -> u32 {
        match self.bits {
            8 => u32::from(row[i]),
            16 => u32::from(row[i * 2]) << 8 | u32::from(row[i * 2 + 1]),
            bits => {
                let byte = row[i * bits / 8];
                let shift = 8 - bits - (i * bits) % 8;
                u32::from(byte >> shift) & ((1 << bits) - 1)
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Role {
    Image,
    SoftMask,
    ExplicitMask,
}

fn to_byte(v: f64) -> u8 {
    (v * 255.0 + 0.5) as u8 // saturates
}

impl Converter {
    fn new(
        space: ColorSpace,
        bits: usize,
        decode: Option<&[f64]>,
        budget: &Budget,
    ) -> NovaResult<Self> {
        let max = f64::from((1u32 << bits) - 1);
        let ranges: Vec<(f64, f64)> = match decode {
            Some(d) => d.chunks_exact(2).map(|p| (p[0], p[1])).collect(),
            // The samples of an indexed image are the indices themselves (Table 90).
            None if matches!(space, ColorSpace::Indexed { .. }) => vec![(0.0, max)],
            None => space.component_ranges(),
        };
        let n = space.num_components();
        let steps: Vec<(f64, f64)> = ranges
            .iter()
            .take(n)
            .map(|&(lo, hi)| (lo, (hi - lo) / max))
            .collect();
        // Detects here the errors that do not depend on the samples.
        let first: Vec<f64> = steps.iter().map(|s| s.0).collect();
        space.to_rgb(&first, budget)?;

        if n == 1 && bits <= 8 {
            let (lo, step) = steps[0];
            let table = (0..1u32 << bits).map(|v| {
                let rgb = space.to_rgb(&[lo + f64::from(v) * step], budget);
                let [r, g, b] = rgb.unwrap_or_default().map(to_byte);
                [r, g, b, 255]
            });
            return Ok(Self::Table(table.collect()));
        }
        if bits == 8 && matches!(space, ColorSpace::DeviceRGB | ColorSpace::DeviceCMYK) {
            if n == 3 && ranges[..3].iter().all(|r| *r == (0.0, 1.0)) {
                return Ok(Self::Rgb);
            }
            let table = |&(lo, step): &(f64, f64)| {
                std::array::from_fn(|v| (lo + v as f64 * step).clamp(0.0, 1.0) as f32)
            };
            return Ok(Self::Device(steps.iter().map(table).collect()));
        }
        Ok(Self::General(Box::new(space), steps, *budget))
    }
}

/// Source of RGBA rows for the resampler.
trait Rows: Sync {
    fn size(&self) -> (usize, usize);
    /// Pixels of row `y` starting at column `x`.
    fn read(&self, y: usize, x: usize, out: &mut [[u8; 4]]);
}

impl Rows for Image {
    fn size(&self) -> (usize, usize) {
        (self.width, self.height)
    }

    fn read(&self, y: usize, x: usize, out: &mut [[u8; 4]]) {
        let start = y * self.row_bytes;
        let Some(row) = self.data.get(start..start + self.row_bytes) else {
            // Data that ends early leaves the rest of the image unpainted.
            out.fill([0; 4]);
            return;
        };
        match &self.colors {
            Converter::Table(table) => {
                for (i, px) in out.iter_mut().enumerate() {
                    *px = table[self.sample(row, x + i) as usize];
                }
            }
            Converter::Rgb => {
                for (px, s) in out.iter_mut().zip(row[x * 3..].chunks_exact(3)) {
                    *px = [s[0], s[1], s[2], 255];
                }
            }
            Converter::Device(tables) if tables.len() == 3 => {
                for (px, s) in out.iter_mut().zip(row[x * 3..].chunks_exact(3)) {
                    let at = |i: usize| (tables[i][usize::from(s[i])] * 255.0 + 0.5) as u8;
                    *px = [at(0), at(1), at(2), 255];
                }
            }
            Converter::Device(tables) => {
                for (px, s) in out.iter_mut().zip(row[x * 4..].chunks_exact(4)) {
                    let white = 1.0 - tables[3][usize::from(s[3])];
                    let at = |i: usize| {
                        ((1.0 - tables[i][usize::from(s[i])]) * white * 255.0 + 0.5) as u8
                    };
                    *px = [at(0), at(1), at(2), 255];
                }
            }
            Converter::General(space, steps, budget) => {
                let mut raw = vec![u32::MAX; steps.len()];
                let mut components = vec![0.0; steps.len()];
                let mut last = [0u8; 4];
                for (i, px) in out.iter_mut().enumerate() {
                    let mut same = true;
                    for (c, old) in raw.iter_mut().enumerate() {
                        let v = self.sample(row, (x + i) * steps.len() + c);
                        same &= v == *old;
                        *old = v;
                    }
                    if !same {
                        for ((c, v), (lo, step)) in components.iter_mut().zip(&raw).zip(steps) {
                            *c = lo + f64::from(*v) * step;
                        }
                        let rgb = space.to_rgb(&components, budget).unwrap_or_default();
                        let [r, g, b] = rgb.map(to_byte);
                        last = [r, g, b, 255];
                    }
                    *px = last;
                }
            }
        }
        if let Some(key) = &self.key {
            for (i, px) in out.iter_mut().enumerate() {
                let masked = key.iter().enumerate().all(|(c, (lo, hi))| {
                    let v = self.sample(row, (x + i) * self.components + c);
                    (*lo..=*hi).contains(&v)
                });
                if masked {
                    px[3] = 0;
                }
            }
        }
    }
}

/// Image whose mask has the same dimensions: colours are weighted by the alpha of each sample.
struct Masked<'a> {
    image: &'a Image,
    mask: &'a Mask,
}

impl Rows for Masked<'_> {
    fn size(&self) -> (usize, usize) {
        self.image.size()
    }

    fn read(&self, y: usize, x: usize, out: &mut [[u8; 4]]) {
        self.image.read(y, x, out);
        let mut alphas = vec![[0u8; 4]; out.len()];
        AlphaAsGray(&self.mask.image).read(y, x, &mut alphas);
        for (px, a) in out.iter_mut().zip(&alphas) {
            if let (Some(matte), 1..) = (self.mask.matte, a[0]) {
                // c = m + (c' - m) / alpha
                let alpha = f32::from(a[0]) / 255.0;
                for (c, m) in px.iter_mut().zip(matte) {
                    let v = m + (f32::from(*c) / 255.0 - m) / alpha;
                    *c = (v * 255.0 + 0.5) as u8;
                }
            }
            px[3] = (u16::from(px[3]) * u16::from(a[0]) / 255) as u8;
        }
    }
}

/// Values of a mask as an opaque gray image.
struct AlphaAsGray<'a>(&'a Image);

impl Rows for AlphaAsGray<'_> {
    fn size(&self) -> (usize, usize) {
        self.0.size()
    }

    fn read(&self, y: usize, x: usize, out: &mut [[u8; 4]]) {
        self.0.read(y, x, out);
        for px in out {
            let v = if self.0.stencil { px[3] } else { px[0] };
            *px = [v, v, v, 255];
        }
    }
}

/// Part of an image copied to memory, reduced by whole factors and possibly transposed.
struct Window {
    width: usize,
    height: usize,
    pixels: Vec<[u8; 4]>,
}

impl Rows for Window {
    fn size(&self) -> (usize, usize) {
        (self.width, self.height)
    }

    fn read(&self, y: usize, x: usize, out: &mut [[u8; 4]]) {
        let start = y * self.width + x;
        out.copy_from_slice(&self.pixels[start..start + out.len()]);
    }
}

/// Range of source samples, `start..end` in each axis, and how many are averaged into one.
#[derive(Clone, Copy)]
struct Crop {
    x: (usize, usize),
    y: (usize, usize),
    reduce: (usize, usize),
}

impl Window {
    fn copy(rows: &dyn Rows, crop: Crop, transpose: bool, budget: &Budget) -> NovaResult<Self> {
        let (rx, ry) = crop.reduce;
        let source_width = crop.x.1 - crop.x.0;
        let (w, h) = (
            source_width.div_ceil(rx),
            (crop.y.1 - crop.y.0).div_ceil(ry),
        );
        let limit = budget.max_memory_bytes / 8;
        let area = w.checked_mul(h).filter(|n| *n <= limit / 4);
        let area = area.ok_or_else(|| NovaError::LimitExceeded("image too large".into()))?;
        let mut pixels = vec![[0u8; 4]; area];
        let threads = threads_for(source_width.saturating_mul(crop.y.1 - crop.y.0));
        par_chunks_mut(&mut pixels, w, threads, |j, out| {
            let first = crop.y.0 + j * ry;
            if (rx, ry) == (1, 1) {
                rows.read(first, crop.x.0, out);
                return;
            }
            let mut row = vec![[0u8; 4]; source_width];
            // Colours weighted by alpha, alpha, and number of samples.
            let mut sums = vec![[0u64; 5]; w];
            for y in first..(first + ry).min(crop.y.1) {
                rows.read(y, crop.x.0, &mut row);
                for (sum, block) in sums.iter_mut().zip(row.chunks(rx)) {
                    for px in block {
                        let a = u64::from(px[3]);
                        for c in 0..3 {
                            sum[c] += u64::from(px[c]) * a;
                        }
                        sum[3] += a;
                        sum[4] += 1;
                    }
                }
            }
            for (px, s) in out.iter_mut().zip(&sums) {
                let half = s[3] / 2;
                let color = |c: usize| (s[c] + half).checked_div(s[3]).unwrap_or(0) as u8;
                let alpha = (s[3] + s[4] / 2) / s[4].max(1);
                *px = [color(0), color(1), color(2), alpha as u8];
            }
        });
        if !transpose {
            return Ok(Self {
                width: w,
                height: h,
                pixels,
            });
        }
        let mut turned = vec![[0u8; 4]; area];
        for (y, row) in pixels.chunks_exact(w).enumerate() {
            for (x, px) in row.iter().enumerate() {
                turned[x * h + y] = *px;
            }
        }
        Ok(Self {
            width: h,
            height: w,
            pixels: turned,
        })
    }
}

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

    /// The same position measured in samples of a window: `(position * size - start) / reduce`.
    fn in_samples(self, size: usize, start: usize, reduce: usize) -> Self {
        let k = size as f64 / reduce as f64;
        Self {
            origin: self.origin * k - start as f64 / reduce as f64,
            step: self.step * k,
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
        let corners = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)]
            .map(|(x, y)| ctm.transform_point(Point::new(x, y)));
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

    /// Pixels to paint. Images aligned with the device paint whole pixels, those whose centre is
    /// inside (§10.6.5), and at least one: strips of a divided image leave no seams between them.
    /// Stencils and rotated images have fractional coverage at their edges.
    fn pixels(&self, whole: bool) -> IRect {
        match self {
            Self::Aligned { extent, .. } if whole => {
                let span = |lo: f64, hi: f64| {
                    let (a, b) = ((lo - 0.5).ceil(), (hi - 0.5).ceil());
                    if a < b {
                        (a, b)
                    } else {
                        let middle = (0.5 * (lo + hi)).floor();
                        (middle, middle + 1.0)
                    }
                };
                let ((x0, x1), (y0, y1)) = (span(extent.x0, extent.x1), span(extent.y0, extent.y1));
                IRect::covering(Rect { x0, y0, x1, y1 })
            }
            Self::Aligned { extent, .. } | Self::Free(_, extent) => IRect::covering(*extent),
        }
    }
}

/// Source samples under one device pixel in one axis, with their weights.
#[derive(Clone, Copy, Default)]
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
        if smooth && map.step.abs() < 1.0 {
            // Linear interpolation between the centres of the samples.
            let p = (map.at(at + 0.5) - 0.5).clamp(0.0, max - 1.0);
            let first = p as usize;
            let t = (p - first as f64) as f32;
            return Self {
                first,
                last: (first + 1).min(size - 1),
                first_weight: 1.0 - t,
                last_weight: t,
                coverage: 1.0,
                scale: 1.0,
            };
        }
        let (a, b) = (map.at(at), map.at(at + 1.0));
        let (lo, hi) = (a.min(b), a.max(b));
        let (from, to) = (lo.clamp(0.0, max), hi.clamp(0.0, max));
        let length = to - from;
        if length <= 1e-9 * (hi - lo) {
            if !whole {
                return Self::default();
            }
            let nearest = (from as usize).min(size - 1);
            return Self {
                first: nearest,
                last: nearest,
                first_weight: 1.0,
                last_weight: 0.0,
                coverage: 1.0,
                scale: 1.0,
            };
        }
        let first = (from as usize).min(size - 1);
        let last = ((to.ceil() as usize).max(1) - 1).clamp(first, size - 1);
        let (first_weight, last_weight) = if first == last {
            (length, 0.0)
        } else {
            ((first + 1) as f64 - from, to - last as f64)
        };
        Self {
            first,
            last,
            first_weight: first_weight as f32,
            last_weight: last_weight as f32,
            coverage: if whole {
                1.0
            } else {
                (length / (hi - lo)) as f32
            },
            scale: (1.0 / length) as f32,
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
}

/// Samples needed along one axis, given the range of positions (0 to 1) that is visible and how
/// far the position advances per pixel. The reduction keeps at least four samples per pixel.
fn crop_axis(range: (f64, f64), per_pixel: f64, size: usize) -> ((usize, usize), usize) {
    let n = size as f64;
    let (lo, hi) = (range.0.min(range.1) * n, range.0.max(range.1) * n);
    let start = (lo - 2.0).clamp(0.0, n - 1.0) as usize;
    let end = (hi + 3.0).clamp(start as f64 + 1.0, n) as usize;
    let reduce = (per_pixel.abs() * n / 4.0).clamp(1.0, n) as usize;
    ((start, end), reduce)
}

/// Mean colour, with straight alpha, of the image under each pixel of an area. The alpha leaves
/// out the part of the pixel that is outside the image, which is in `coverage`.
struct Resampled {
    colors: Canvas,
    coverage: CoverageMask,
}

/// Image drawn on the device: colours whose alpha is opacity, and their shape.
pub(crate) struct Drawn {
    pub(crate) colors: Canvas,
    pub(crate) coverage: CoverageMask,
}

impl Image {
    /// Colours of the image placed by `ctm`, inside `bounds`.
    pub(crate) fn draw(
        &self,
        ctm: Matrix,
        bounds: IRect,
        budget: &Budget,
        work: &WorkMeter,
    ) -> NovaResult<Option<Drawn>> {
        let Some(placement) = Placement::new(ctm) else {
            return Ok(None);
        };
        let area = placement.pixels(true).intersect(bounds);
        if area.is_empty() {
            return Ok(None);
        }
        let job = Resampling {
            placement: &placement,
            area,
            whole: true,
            smooth: self.interpolate,
            budget,
            work,
        };
        let Some(mask) = &self.mask else {
            let Resampled { colors, coverage } = job.run(self)?;
            return Ok(Some(Drawn { colors, coverage }));
        };
        if mask.image.size() == self.size() {
            let rows = Masked { image: self, mask };
            let Resampled { colors, coverage } = job.run(&rows)?;
            return Ok(Some(Drawn { colors, coverage }));
        }
        let Resampled {
            mut colors,
            coverage,
        } = job.run(self)?;
        let values = Resampling {
            smooth: mask.image.interpolate,
            ..job
        }
        .run(&AlphaAsGray(&mask.image))?
        .colors;
        for (px, m) in colors
            .data
            .chunks_exact_mut(4)
            .zip(values.data.chunks_exact(4))
        {
            px[3] *= m[0] * m[3];
        }
        Ok(Some(Drawn { colors, coverage }))
    }

    /// Coverage of a stencil mask placed by `ctm`, inside `bounds`.
    pub(crate) fn stencil_coverage(
        &self,
        ctm: Matrix,
        bounds: IRect,
        budget: &Budget,
        work: &WorkMeter,
    ) -> NovaResult<CoverageMask> {
        let Some(placement) = Placement::new(ctm) else {
            return Ok(CoverageMask::empty());
        };
        let area = placement.pixels(false).intersect(bounds);
        if area.is_empty() {
            return Ok(CoverageMask::empty());
        }
        let job = Resampling {
            placement: &placement,
            area,
            whole: false,
            smooth: false,
            budget,
            work,
        };
        let Resampled {
            colors,
            mut coverage,
        } = job.run(self)?;
        for (c, px) in coverage.alpha.iter_mut().zip(colors.data.chunks_exact(4)) {
            *c *= px[3];
        }
        Ok(coverage)
    }
}

struct Resampling<'a> {
    placement: &'a Placement,
    area: IRect,
    whole: bool,
    smooth: bool,
    budget: &'a Budget,
    work: &'a WorkMeter,
}

impl Resampling<'_> {
    fn run(&self, rows: &dyn Rows) -> NovaResult<Resampled> {
        let (w, h) = rows.size();
        self.work.charge(self.area.area() as u64 * 4)?;
        let (x0, x1) = (f64::from(self.area.x0), f64::from(self.area.x1));
        let (y0, y1) = (f64::from(self.area.y0), f64::from(self.area.y1));
        match *self.placement {
            Placement::Aligned {
                swap: false, u, v, ..
            } => self.aligned(rows, u.in_samples(w, 0, 1), v.in_samples(h, 0, 1)),
            Placement::Aligned {
                swap: true, u, v, ..
            } => {
                // Columns of samples become rows: `v` advances with x and `u` with y.
                let (x, rx) = crop_axis((u.at(y0), u.at(y1)), u.step, w);
                let (y, ry) = crop_axis((v.at(x0), v.at(x1)), v.step, h);
                let crop = Crop {
                    x,
                    y,
                    reduce: (rx, ry),
                };
                let window = self.window(rows, crop, true)?;
                self.aligned(&window, v.in_samples(h, y.0, ry), u.in_samples(w, x.0, rx))
            }
            Placement::Free(inverse, _) => {
                let corners = [(x0, y0), (x1, y0), (x0, y1), (x1, y1)]
                    .map(|(x, y)| inverse.transform_point(Point::new(x, y)));
                let range = |f: &dyn Fn(&Point) -> f64| {
                    let values = corners.iter().map(f);
                    (
                        values.clone().fold(f64::INFINITY, f64::min),
                        values.fold(f64::NEG_INFINITY, f64::max),
                    )
                };
                let across = (inverse.a.hypot(inverse.c), inverse.b.hypot(inverse.d));
                let (x, rx) = crop_axis(range(&|p| p.x), across.0, w);
                let (y, ry) = crop_axis(range(&|p| 1.0 - p.y), across.1, h);
                let crop = Crop {
                    x,
                    y,
                    reduce: (rx, ry),
                };
                let window = self.window(rows, crop, false)?;
                // Unit square to samples of the window, with row 0 at the top.
                let (kx, ky) = (w as f64 / rx as f64, h as f64 / ry as f64);
                let origin = (x.0 as f64 / rx as f64, y.0 as f64 / ry as f64);
                let to_samples = Matrix::new(kx, 0.0, 0.0, -ky, -origin.0, ky - origin.1);
                self.free(&window, inverse, inverse.concat(to_samples))
            }
        }
    }

    fn window(&self, rows: &dyn Rows, crop: Crop, transpose: bool) -> NovaResult<Window> {
        let samples = (crop.x.1 - crop.x.0) as u64 * (crop.y.1 - crop.y.0) as u64;
        self.work.charge(samples / 4)?;
        Window::copy(rows, crop, transpose, self.budget)
    }

    /// Averages of the samples under each pixel, when both sides are parallel to the axes. `u` and
    /// `v` give the column and the row of the samples.
    fn aligned(&self, rows: &dyn Rows, u: Linear, v: Linear) -> NovaResult<Resampled> {
        const BAND: usize = 16;
        let max = self.budget.max_memory_bytes;
        let (area, (w, h)) = (self.area, rows.size());
        let columns: Vec<Span> = (area.x0..area.x1)
            .map(|x| Span::new(u, f64::from(x), w, self.whole, self.smooth))
            .collect();
        let lines: Vec<Span> = (area.y0..area.y1)
            .map(|y| Span::new(v, f64::from(y), h, self.whole, self.smooth))
            .collect();
        let used = columns.iter().filter(|c| c.coverage > 0.0);
        let left = used.clone().map(|c| c.first).min().unwrap_or(0);
        let right = used.map(|c| c.last + 1).max().unwrap_or(0).max(left);

        let mut colors = Canvas::transparent(area, max)?;
        let mut coverage = CoverageMask::filled(area, 1.0, max)?;
        let width = area.width();
        if !self.whole {
            for (row, line) in coverage.alpha.chunks_exact_mut(width).zip(&lines) {
                for (c, column) in row.iter_mut().zip(&columns) {
                    *c = line.coverage * column.coverage;
                }
            }
        }
        let samples = lines
            .iter()
            .map(|l| (l.last - l.first + 1).saturating_mul(right - left))
            .fold(0, usize::saturating_add);
        self.work.charge(samples as u64 / 4)?;
        let threads = threads_for(samples.saturating_add(area.area()));
        par_chunks_mut(&mut colors.data, width * 4 * BAND, threads, |band, out| {
            let mut source = vec![[0u8; 4]; right - left];
            // Last row of samples averaged by columns. The next line uses it again when enlarging.
            let mut averaged = vec![0.0f32; width * 4];
            let mut averaged_row = usize::MAX;
            let lines = lines[band * BAND..].iter();
            for (line, out) in lines.zip(out.chunks_exact_mut(width * 4)) {
                if line.coverage <= 0.0 {
                    continue;
                }
                line.for_each(|y, weight| {
                    if weight <= 0.0 {
                        return;
                    }
                    if y != averaged_row {
                        averaged_row = y;
                        rows.read(y, left, &mut source);
                        average_columns(&source, left, &columns, &mut averaged);
                    }
                    let k = weight * line.scale;
                    for (o, a) in out.iter_mut().zip(&averaged) {
                        *o += a * k;
                    }
                });
                out.chunks_exact_mut(4).for_each(unpremultiply);
            }
        });
        Ok(Resampled { colors, coverage })
    }

    /// Means over a grid of points in each pixel, for rotated or skewed images. `inverse` takes the
    /// device to the unit square and `m` to the samples of `window`.
    fn free(&self, window: &Window, inverse: Matrix, m: Matrix) -> NovaResult<Resampled> {
        let area = self.area;
        let max = self.budget.max_memory_bytes;
        let mut colors = Canvas::transparent(area, max)?;
        let across = m.a.hypot(m.c).max(m.b.hypot(m.d));
        let smooth = self.smooth && across < 1.0;
        let grid = if smooth {
            4
        } else {
            (2.0 * across).ceil().clamp(4.0, 16.0) as usize
        };
        let step = 1.0 / grid as f64;
        let points = (grid * grid) as u64;
        self.work.charge(area.area() as u64 * points / 4)?;
        let width = area.width();
        let threads = threads_for(area.area().saturating_mul(grid * grid));
        par_chunks_mut(&mut colors.data, width * 4, threads, |row, out| {
            let y = f64::from(area.y0) + row as f64;
            for (column, px) in out.chunks_exact_mut(4).enumerate() {
                let x = f64::from(area.x0) + column as f64;
                let mut sum = [0.0f32; 4];
                let mut count = 0.0f32;
                for i in 0..grid * grid {
                    let dx = ((i % grid) as f64 + 0.5) * step;
                    let dy = ((i / grid) as f64 + 0.5) * step;
                    let at = Point::new(x + dx, y + dy);
                    let unit = inverse.transform_point(at);
                    if !(0.0..1.0).contains(&unit.x) || !(0.0..1.0).contains(&unit.y) {
                        continue;
                    }
                    let p = m.transform_point(at);
                    let c = window.sample(p.x, p.y, smooth);
                    for (s, v) in sum.iter_mut().zip(c) {
                        *s += v;
                    }
                    count += 1.0;
                }
                if count > 0.0 {
                    for (p, s) in px.iter_mut().zip(sum) {
                        *p = s / count;
                    }
                    unpremultiply(px);
                }
            }
        });

        // The outline is known exactly, whatever the grid.
        let mut coverage = CoverageMask::filled(area, 0.0, max)?;
        if let Some(to_device) = inverse.invert() {
            let mut square = Path::new();
            square.push_rect(0.0, 0.0, 1.0, 1.0);
            let exact = rasterize_mask(
                &square.transform(to_device),
                &[Point::new(0.0, 0.0)],
                Winding::Fill(FillRule::NonZero),
                area,
                self.budget,
            )?;
            for (i, c) in coverage.alpha.iter_mut().enumerate() {
                let (x, y) = ((i % width) as i32, (i / width) as i32);
                *c = exact.get(area.x0 + x, area.y0 + y);
            }
        }
        Ok(Resampled { colors, coverage })
    }
}

impl Window {
    /// Colour premultiplied by alpha at a point given in samples, from 0 to 1.
    fn sample(&self, x: f64, y: f64, smooth: bool) -> [f32; 4] {
        let pixel = |x: f64, y: f64| {
            let column = (x as usize).min(self.width - 1); // negative values become 0
            let line = (y as usize).min(self.height - 1);
            let [r, g, b, a] =
                self.pixels[line * self.width + column].map(|v| f32::from(v) / 255.0);
            [r * a, g * a, b * a, a]
        };
        if !smooth {
            return pixel(x, y);
        }
        let (x, y) = ((x - 0.5).max(0.0), (y - 0.5).max(0.0));
        let (tx, ty) = (x.fract() as f32, y.fract() as f32);
        let corners = [
            (pixel(x, y), (1.0 - tx) * (1.0 - ty)),
            (pixel(x + 1.0, y), tx * (1.0 - ty)),
            (pixel(x, y + 1.0), (1.0 - tx) * ty),
            (pixel(x + 1.0, y + 1.0), tx * ty),
        ];
        let mut out = [0.0; 4];
        for (color, weight) in corners {
            for (o, c) in out.iter_mut().zip(color) {
                *o += c * weight;
            }
        }
        out
    }
}

/// Weighted mean of `source` under each column, premultiplied by alpha, from 0 to 1.
fn average_columns(source: &[[u8; 4]], left: usize, columns: &[Span], out: &mut [f32]) {
    for (column, out) in columns.iter().zip(out.chunks_exact_mut(4)) {
        if column.coverage <= 0.0 {
            out.fill(0.0);
            continue;
        }
        let mut sum = [0.0f32; 4];
        column.for_each(|x, weight| {
            let px = &source[x - left];
            let a = f32::from(px[3]) * weight;
            for (s, c) in sum.iter_mut().zip(&px[..3]) {
                *s += f32::from(*c) * a;
            }
            sum[3] += a;
        });
        let k = column.scale / 255.0;
        for (o, s) in out.iter_mut().zip(&sum[..3]) {
            *o = s * k / 255.0;
        }
        out[3] = sum[3] * k;
    }
}

fn unpremultiply(px: &mut [f32]) {
    let a = px[3];
    if a > 0.0 {
        for c in &mut px[..3] {
            *c = (*c / a).min(1.0);
        }
        px[3] = a.min(1.0);
    }
}
