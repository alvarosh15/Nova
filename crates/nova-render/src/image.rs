//! Sampled images and stencil masks (ISO 32000-1 §8.9).
//!
//! Images are never enlarged or materialized at their own size to combine them with a mask:
//! the image and its mask are each resampled directly to the device pixels they cover, so the cost
//! depends on the page and on the stored samples, never on the product of both sizes.
//!
//! Very large images are resampled as they are decoded (see [`crate::stream`]), with the same
//! result as from memory.

use crate::codec_bridge::{CodecStreamDecoder, ImageFilter, dct_params, filter_spec};
use crate::raster::{Canvas, CoverageMask, IRect, Winding, rasterize_mask, threads_for};
use crate::resources::{ResourceLoader, Resources};
use crate::stream::{RowBlock, RowReader, StreamedRows, in_order};
use crate::work::WorkMeter;
use nova_codec::{
    FilterSpec, JpxColorSpace, decode_dct_image, decode_jpx_image, decode_jpx_indexed,
};
use nova_color::{ColorSpace, linear_to_srgb, swop_ink_coverage, swop_inks_to_linear};
use nova_core::path::{FillRule, Path};
use nova_core::pool::{default_threads, par_chunks_mut};
use nova_core::{Budget, Matrix, NovaError, NovaResult, Point, Rect};
use nova_parse::{PdfDict, PdfDoc, PdfObj, PdfStream, StreamDecoder};
use std::ops::Range;
use std::sync::Arc;

/// Images with more pixels are not decoded into memory the first time they are drawn.
const MAX_PIXELS_IN_MEMORY: usize = 16_000_000;
/// Samples of an image, or of an image and its mask, that are processed at once while decoding.
const BLOCK_BYTES: usize = 1 << 20;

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
    data: Data,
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
        indexed: bool,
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
                data: Data::Memory(jpeg.data),
                alpha: None,
            });
        }
        let jpx = if indexed {
            decode_jpx_indexed(encoded, max)?
        } else {
            decode_jpx_image(encoded, max)?
        };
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
                data: Data::Memory(jpx.data),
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
            data: Data::Memory(data),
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
pub(crate) struct Filters {
    names: Vec<Vec<u8>>,
    parms: Vec<Option<PdfDict>>,
}

impl Filters {
    /// The only filter, `Some(None)` if there is none at all, or `None` if there are several.
    pub(crate) fn single(&self) -> Option<Option<FilterSpec>> {
        match &self.names[..] {
            [] => Some(None),
            [name] => Some(Some(filter_spec(name, self.parms[0].as_ref()))),
            _ => None,
        }
    }

    pub(crate) fn read(loader: &ResourceLoader<'_>, dict: &PdfDict) -> NovaResult<Self> {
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
    data: Data,
    colors: Converter,
    /// Colour key: range of samples of each component that are not painted (§8.9.6.4).
    key: Option<Vec<(u32, u32)>>,
    mask: Option<Mask>,
    /// Whether its colour space was looked up by name in the resources of who draws it.
    pub(crate) needs_resources: bool,
}

#[derive(Clone)]
enum Data {
    Memory(Vec<u8>),
    Stream(StreamedRows),
}

#[derive(Clone)]
struct Mask {
    image: Arc<Image>,
    /// Colour that the samples were preblended with, in sRGB (§11.6.5.3).
    matte: Option<[f32; 3]>,
    /// From `/SMask` instead of `/Mask`.
    soft: bool,
}

/// From raw samples to RGBA.
#[derive(Clone)]
enum Converter {
    /// Single component of at most 8 bits.
    Table(Vec<[u8; 4]>),
    /// Three bytes that are already RGB.
    Rgb,
    /// Bytes of DeviceRGB, after `/Decode`.
    Device(Vec<[u8; 256]>),
    /// Bytes of DeviceCMYK: how much paper each ink covers, after `/Decode`, and bytes of sRGB by
    /// linear light.
    Inks(Vec<[f64; 256]>, Vec<u8>),
    /// Any other space: `(minimum, step per unit)` of each component.
    General(Box<ColorSpace>, Vec<(f64, f64)>, Budget),
}

impl Image {
    pub(crate) fn byte_size(&self) -> usize {
        let own = match &self.data {
            Data::Memory(data) => data.len(),
            Data::Stream(_) => 0,
        };
        size_of::<Self>() + own + self.mask.as_ref().map_or(0, |m| m.image.byte_size())
    }

    /// Bytes needed to have in memory what is decoded each time that the image is drawn. `None` if
    /// everything is already there.
    pub(crate) fn streamed_bytes(&self) -> Option<usize> {
        let own = match &self.data {
            Data::Memory(_) => None,
            Data::Stream(rows) => Some(rows.len()),
        };
        let mask = self.mask.as_ref().and_then(|m| m.image.streamed_bytes());
        match (own, mask) {
            (None, None) => None,
            (a, b) => Some(a.unwrap_or(0).saturating_add(b.unwrap_or(0))),
        }
    }

    /// The same image, decoded.
    pub(crate) fn in_memory(&self, doc: &PdfDoc) -> NovaResult<Self> {
        let data = match &self.data {
            Data::Memory(data) => data.clone(),
            Data::Stream(rows) => doc.stream_decoded_bytes(rows.stream())?,
        };
        let mask = match &self.mask {
            Some(mask) if mask.image.streamed_bytes().is_some() => Some(Mask {
                image: Arc::new(mask.image.in_memory(doc)?),
                ..*mask
            }),
            other => other.clone(),
        };
        Ok(Self {
            data: Data::Memory(data),
            mask,
            colors: self.colors.clone(),
            key: self.key.clone(),
            ..*self
        })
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

        let mut names_used = false;
        let mut space = match (stencil, dict.get("ColorSpace")) {
            (true, _) => Some(ColorSpace::DeviceGray),
            (false, None) => None,
            (false, Some(cs)) => {
                loader.names_used.set(false);
                let space = loader.color_space(cs, resources)?;
                names_used = loader.names_used.get();
                Some((*space).clone())
            }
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
                let indexed = matches!(space, Some(ColorSpace::Indexed { .. }));
                Samples::self_described(codec, &encoded, parms, color_channels, indexed, budget)?
            }
            _ => {
                let layout = Layout::read(loader, dict, space.as_ref(), stencil, last)?;
                let pixels = (layout.width as u64).saturating_mul(layout.height as u64);
                if pixels > budget.max_image_pixels {
                    return Err(NovaError::LimitExceeded("image has too many pixels".into()));
                }
                let data = match streamed(loader, source, &filters, &layout) {
                    Some(rows) => Data::Stream(rows),
                    None => Data::Memory(source.decode(loader, &filters, filters.names.len())?),
                };
                Samples {
                    layout,
                    data,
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
                // Without `/ImageMask true`, which is required (§8.9.6.3), it is an ordinary image.
                // Viewers take its samples as opacity then: white paints, unlike in a stencil.
                let role = match loader.boolean(&hard.dict, "ImageMask") {
                    Some(true) => Role::ExplicitMask,
                    _ if hard.dict.contains_key("ColorSpace") => Role::SoftMask,
                    _ => Role::ExplicitMask,
                };
                let image = Self::load_as(loader, data, None, role)?;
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
            needs_resources: names_used,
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
            data: Data::Memory(data),
            colors: Converter::new(ColorSpace::DeviceGray, 8, None, budget)?,
            key: None,
            mask: None,
            needs_resources: false,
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

/// The samples of a large image, if they can be decoded in pieces.
fn streamed(
    loader: &ResourceLoader<'_>,
    source: ImageData<'_>,
    filters: &Filters,
    layout: &Layout,
) -> Option<StreamedRows> {
    let ImageData::Stream(stream) = source else {
        return None;
    };
    if layout.width.checked_mul(layout.height)? <= MAX_PIXELS_IN_MEMORY {
        return None;
    }
    let filter = filters.single()?;
    StreamedRows::new(
        loader.doc,
        stream,
        filter.as_ref(),
        layout.row_bytes()?,
        layout.height,
    )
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
        if bits == 8 && space == ColorSpace::DeviceRGB {
            if ranges[..3].iter().all(|r| *r == (0.0, 1.0)) {
                return Ok(Self::Rgb);
            }
            let table = |&(lo, step): &(f64, f64)| {
                std::array::from_fn(|v| to_byte((lo + v as f64 * step).clamp(0.0, 1.0)))
            };
            return Ok(Self::Device(steps.iter().map(table).collect()));
        }
        if bits == 8 && space == ColorSpace::DeviceCMYK {
            let table = |&(lo, step): &(f64, f64)| {
                std::array::from_fn(|v| swop_ink_coverage(lo + v as f64 * step))
            };
            // Fine enough to be less than one level off in the shadows, where the curve is steepest.
            const LEVELS: u32 = 4096;
            let light = |v| to_byte(linear_to_srgb(f64::from(v) / f64::from(LEVELS)));
            return Ok(Self::Inks(
                steps.iter().map(table).collect(),
                (0..=LEVELS).map(light).collect(),
            ));
        }
        Ok(Self::General(Box::new(space), steps, *budget))
    }
}

/// Source of RGBA rows for the resampler.
trait Rows: Sync {
    fn size(&self) -> (usize, usize);
    /// Pixels of row `y` starting at column `x`.
    fn read(&self, y: usize, x: usize, out: &mut [[u8; 4]]);
    /// The source, when its rows cannot be read in any order.
    fn streamed(&self) -> Option<Source<'_>> {
        None
    }
}

impl Image {
    fn size(&self) -> (usize, usize) {
        (self.width, self.height)
    }

    /// Converts the samples of a row from column `x` on.
    fn convert(&self, row: Option<&[u8]>, x: usize, out: &mut [[u8; 4]]) {
        let Some(row) = row else {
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
            Converter::Device(tables) => {
                for (px, s) in out.iter_mut().zip(row[x * 3..].chunks_exact(3)) {
                    let at = |i: usize| tables[i][usize::from(s[i])];
                    *px = [at(0), at(1), at(2), 255];
                }
            }
            Converter::Inks(tables, light) => {
                let levels = (light.len() - 1) as f64;
                let mut last: (&[u8], [u8; 4]) = (&[], [0; 4]);
                for (px, s) in out.iter_mut().zip(row[x * 4..].chunks_exact(4)) {
                    if s != last.0 {
                        let inks = std::array::from_fn(|i| tables[i][usize::from(s[i])]);
                        let [r, g, b] =
                            swop_inks_to_linear(inks).map(|v| light[(v * levels + 0.5) as usize]);
                        last = (s, [r, g, b, 255]);
                    }
                    *px = last.1;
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

/// What is resampled.
#[derive(Clone, Copy)]
enum Source<'a> {
    Image(&'a Image),
    /// Image whose mask has the same dimensions: colours are weighted by the alpha of each sample.
    Masked(&'a Image, &'a Mask),
    /// Values of a mask as an opaque gray image.
    Values(&'a Image),
}

/// Decoded rows of the parts of a source that are not in memory.
#[derive(Default)]
struct Block {
    rows: Range<usize>,
    data: [RowBlock; 2],
}

impl<'a> Source<'a> {
    /// The image and its mask.
    fn parts(self) -> [Option<&'a Image>; 2] {
        match self {
            Self::Image(image) | Self::Values(image) => [Some(image), None],
            Self::Masked(image, mask) => [Some(image), Some(&mask.image)],
        }
    }

    fn is_streamed(self) -> bool {
        let streamed = |i: &Image| matches!(i.data, Data::Stream(_));
        self.parts().into_iter().flatten().any(streamed)
    }

    /// Pixels of row `y` starting at column `x`. Those of images that are not in memory come from
    /// `block`.
    fn read(self, block: &Block, y: usize, x: usize, out: &mut [[u8; 4]]) {
        let row = |part: usize, image: &'a Image| -> Option<&[u8]> {
            let (data, y): (&[u8], usize) = match &image.data {
                Data::Memory(data) => (data, y),
                Data::Stream(_) => {
                    let y = y.checked_sub(block.rows.start)?;
                    (block.data[part].samples(), y)
                }
            };
            let start = y * image.row_bytes;
            data.get(start..start + image.row_bytes)
        };
        let values = |part: usize, image: &'a Image, out: &mut [[u8; 4]]| {
            image.convert(row(part, image), x, out);
            for px in out {
                let v = if image.stencil { px[3] } else { px[0] };
                *px = [v, v, v, 255];
            }
        };
        match self {
            Self::Image(image) => image.convert(row(0, image), x, out),
            Self::Values(image) => values(0, image, out),
            Self::Masked(image, mask) => {
                image.convert(row(0, image), x, out);
                let mut alphas = vec![[0u8; 4]; out.len()];
                values(1, &mask.image, &mut alphas);
                for (px, a) in out.iter_mut().zip(&alphas) {
                    if let (Some(matte), 1..) = (mask.matte, a[0]) {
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
    }

    /// Decodes the image once and hands its rows in `needed` to `process`, by blocks and in
    /// parallel. The results reach `combine` in the order of the rows.
    ///
    /// All the data are decoded, needed or not, because damaged images are not painted.
    fn decode<T: Send>(
        self,
        doc: &PdfDoc,
        needed: Range<usize>,
        process: impl Fn(&dyn Rows, Range<usize>) -> T + Sync,
        mut combine: impl FnMut(Range<usize>, T) + Send,
    ) -> NovaResult<()> {
        std::thread::scope(|scope| {
            let mut readers = self.parts().map(|part| match part?.data {
                Data::Memory(_) => None,
                Data::Stream(ref rows) => Some(rows.open(doc, scope)),
            });
            for reader in readers.iter_mut().flatten() {
                reader.skip(needed.start)?;
            }
            self.decode_with(&mut readers, needed, process, &mut combine)?;
            readers
                .into_iter()
                .flatten()
                .try_for_each(RowReader::finish)
        })
    }

    fn decode_with<T: Send>(
        self,
        readers: &mut [Option<RowReader>; 2],
        needed: Range<usize>,
        process: impl Fn(&dyn Rows, Range<usize>) -> T + Sync,
        combine: &mut (impl FnMut(Range<usize>, T) + Send),
    ) -> NovaResult<()> {
        let parts = self.parts().into_iter().flatten();
        let row_bytes: usize = parts.map(|image| image.row_bytes).sum();
        let at_once = (BLOCK_BYTES / row_bytes.max(1)).max(1);
        let mut next = needed.start;
        in_order(
            default_threads(),
            |block: &mut Block| {
                block.rows = next..needed.end.min(next + at_once);
                next = block.rows.end;
                for (reader, data) in readers.iter_mut().zip(&mut block.data) {
                    if let Some(reader) = reader {
                        reader.read(block.rows.len(), data)?;
                    }
                }
                Ok(!block.rows.is_empty())
            },
            |block| {
                block.data.iter_mut().for_each(RowBlock::complete);
                let rows = &Decoded {
                    source: self,
                    block,
                };
                process(rows, block.rows.clone())
            },
            |block, result| combine(block.rows.clone(), result),
        )
    }
}

impl Rows for Source<'_> {
    fn size(&self) -> (usize, usize) {
        self.parts()[0].map_or((0, 0), Image::size)
    }

    fn read(&self, y: usize, x: usize, out: &mut [[u8; 4]]) {
        (*self).read(&Block::default(), y, x, out);
    }

    fn streamed(&self) -> Option<Source<'_>> {
        self.is_streamed().then_some(*self)
    }
}

/// Part of a source that has just been decoded.
struct Decoded<'a> {
    source: Source<'a>,
    block: &'a Block,
}

impl Rows for Decoded<'_> {
    fn size(&self) -> (usize, usize) {
        self.source.size()
    }

    fn read(&self, y: usize, x: usize, out: &mut [[u8; 4]]) {
        self.source.read(self.block, y, x, out);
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

/// Totals of a block of samples: colours weighted by alpha, alpha, and number of samples.
type Sums = [u64; 5];

/// Adds a row of samples to the blocks of `rx` columns.
fn add_row(row: &[[u8; 4]], rx: usize, sums: &mut [Sums]) {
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

fn block_means(sums: &[Sums], out: &mut [[u8; 4]]) {
    for (px, s) in out.iter_mut().zip(sums) {
        let half = s[3] / 2;
        let color = |c: usize| (s[c] + half).checked_div(s[3]).unwrap_or(0) as u8;
        let alpha = (s[3] + s[4] / 2) / s[4].max(1);
        *px = [color(0), color(1), color(2), alpha as u8];
    }
}

impl Window {
    fn copy(
        rows: &dyn Rows,
        crop: Crop,
        transpose: bool,
        doc: &PdfDoc,
        budget: &Budget,
    ) -> NovaResult<Self> {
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
        if let Some(source) = rows.streamed() {
            // Sums of whole numbers do not depend on how the rows are divided.
            let sum = |rows: &dyn Rows, range: Range<usize>| {
                let mut row = vec![[0u8; 4]; source_width];
                let mut blocks: Vec<(usize, Vec<Sums>)> = Vec::new();
                for y in range {
                    let j = (y - crop.y.0) / ry;
                    if blocks.last().is_none_or(|b| b.0 != j) {
                        blocks.push((j, vec![[0; 5]; w]));
                    }
                    rows.read(y, crop.x.0, &mut row);
                    if let Some((_, sums)) = blocks.last_mut() {
                        add_row(&row, rx, sums);
                    }
                }
                blocks
            };
            let mut open: (usize, Vec<Sums>) = (0, vec![[0; 5]; w]);
            let mut lines = pixels.chunks_exact_mut(w);
            source.decode(doc, crop.y.0..crop.y.1, sum, |_, blocks| {
                for (j, sums) in blocks {
                    if j != open.0 {
                        if let Some(line) = lines.next() {
                            block_means(&open.1, line);
                        }
                        open = (j, vec![[0; 5]; w]);
                    }
                    for (total, s) in open.1.iter_mut().zip(&sums) {
                        total.iter_mut().zip(s).for_each(|(t, v)| *t += v);
                    }
                }
            })?;
            if let Some(line) = lines.next() {
                block_means(&open.1, line);
            }
            return Ok(Self::turned(w, h, pixels, transpose));
        }
        par_chunks_mut(&mut pixels, w, threads, |j, out| {
            let first = crop.y.0 + j * ry;
            if (rx, ry) == (1, 1) {
                rows.read(first, crop.x.0, out);
                return;
            }
            let mut row = vec![[0u8; 4]; source_width];
            let mut sums = vec![[0; 5]; w];
            for y in first..(first + ry).min(crop.y.1) {
                rows.read(y, crop.x.0, &mut row);
                add_row(&row, rx, &mut sums);
            }
            block_means(&sums, out);
        });
        Ok(Self::turned(w, h, pixels, transpose))
    }

    fn turned(w: usize, h: usize, pixels: Vec<[u8; 4]>, transpose: bool) -> Self {
        if !transpose {
            return Self {
                width: w,
                height: h,
                pixels,
            };
        }
        let mut turned = vec![[0u8; 4]; w * h];
        for (y, row) in pixels.chunks_exact(w).enumerate() {
            for (x, px) in row.iter().enumerate() {
                turned[x * h + y] = *px;
            }
        }
        Self {
            width: h,
            height: w,
            pixels: turned,
        }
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

    /// Weight of one of the samples.
    fn weight(&self, i: usize) -> f32 {
        if i == self.first {
            self.first_weight
        } else if i == self.last {
            self.last_weight
        } else {
            1.0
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
        doc: &PdfDoc,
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
            doc,
            budget,
            work,
        };
        let Some(mask) = &self.mask else {
            let Resampled { colors, coverage } = job.run(&Source::Image(self))?;
            return Ok(Some(Drawn { colors, coverage }));
        };
        if mask.image.size() == self.size() {
            let Resampled { colors, coverage } = job.run(&Source::Masked(self, mask))?;
            return Ok(Some(Drawn { colors, coverage }));
        }
        let Resampled {
            mut colors,
            coverage,
        } = job.run(&Source::Image(self))?;
        let values = Resampling {
            smooth: mask.image.interpolate,
            ..job
        }
        .run(&Source::Values(&mask.image))?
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
        doc: &PdfDoc,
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
            doc,
            budget,
            work,
        };
        let Resampled {
            colors,
            mut coverage,
        } = job.run(&Source::Image(self))?;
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
    doc: &'a PdfDoc,
    budget: &'a Budget,
    work: &'a WorkMeter,
}

impl Resampling<'_> {
    fn run(&self, rows: &Source<'_>) -> NovaResult<Resampled> {
        let (w, h) = rows.size();
        self.work.charge(self.area.area() as u64 * 4)?;
        for image in rows.parts().into_iter().flatten() {
            if let Data::Stream(rows) = &image.data {
                self.work.charge(rows.len() as u64 / 16)?;
            }
        }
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
        Window::copy(rows, crop, transpose, self.doc, self.budget)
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
        if let Some(source) = rows.streamed() {
            // Like below, but each row of samples goes to the lines that need it.
            let mut order: Vec<usize> = (0..lines.len()).collect();
            order.retain(|i| lines[*i].coverage > 0.0);
            order.sort_by_key(|i| lines[*i].first);
            let first = order.first().map_or(0, |i| lines[*i].first);
            let last = order.last().map_or(0, |i| lines[*i].last + 1);
            let average = |rows: &dyn Rows, range: Range<usize>| {
                let mut source = vec![[0u8; 4]; right - left];
                let mut averaged = vec![0.0f32; range.len() * width * 4];
                for (y, averaged) in range.zip(averaged.chunks_exact_mut(width * 4)) {
                    rows.read(y, left, &mut source);
                    average_columns(&source, left, &columns, averaged);
                }
                averaged
            };
            let mut done = 0;
            source.decode(self.doc, first..last, average, |range, averaged| {
                for (y, averaged) in range.zip(averaged.chunks_exact(width * 4)) {
                    while order.get(done).is_some_and(|i| lines[*i].last < y) {
                        done += 1;
                    }
                    for &i in &order[done..] {
                        let line = &lines[i];
                        if line.first > y {
                            break;
                        }
                        let weight = line.weight(y);
                        if weight > 0.0 {
                            let k = weight * line.scale;
                            let out = &mut colors.data[i * width * 4..(i + 1) * width * 4];
                            out.iter_mut().zip(averaged).for_each(|(o, a)| *o += a * k);
                        }
                    }
                }
            })?;
            colors.data.chunks_exact_mut(4).for_each(unpremultiply);
            return Ok(Resampled { colors, coverage });
        }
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

#[cfg(test)]
mod tests {
    use super::*;

    /// zlib data with uncompressed blocks.
    fn stored(data: &[u8]) -> Vec<u8> {
        let mut out = vec![0x78, 0x01];
        let blocks = data.chunks(1000).count();
        for (i, block) in data.chunks(1000).enumerate() {
            let n = block.len() as u16;
            out.push(u8::from(i + 1 == blocks));
            out.extend(n.to_le_bytes());
            out.extend((!n).to_le_bytes());
            out.extend(block);
        }
        let (mut a, mut b) = (1u32, 0u32);
        for v in data {
            a = (a + u32::from(*v)) % 65521;
            b = (b + a) % 65521;
        }
        out.extend((b << 16 | a).to_be_bytes());
        out
    }

    fn noise(n: usize, seed: u64) -> Vec<u8> {
        let mut state = seed;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 56) as u8
        };
        (0..n).map(|_| next()).collect()
    }

    /// Document whose object 2 is the image, and object 3 its mask if there is one.
    fn document(streams: &[(String, Vec<u8>)]) -> PdfDoc {
        let mut file =
            b"%PDF-1.7\n1 0 obj\n<< /Type /Catalog /Pages << /Type /Pages /Count 1 /Kids \
                         [<< /Type /Page /MediaBox [0 0 9 9] >>] >> >>\nendobj\n"
                .to_vec();
        let mut table = String::from("0000000000 65535 f \n0000000009 00000 n \n");
        for (i, (dict, data)) in streams.iter().enumerate() {
            table.push_str(&format!("{:010} 00000 n \n", file.len()));
            let header = format!(
                "{} 0 obj\n<< {dict} /Length {} >> stream\n",
                i + 2,
                data.len()
            );
            file.extend(header.bytes());
            file.extend(data);
            file.extend(b"\nendstream\nendobj\n");
        }
        let (start, count) = (file.len(), streams.len() + 2);
        file.extend(
            format!(
                "xref\n0 {count}\n{table}trailer\n<< /Size {count} /Root 1 0 R >>\nstartxref\n{start}\n%%EOF"
            )
            .bytes(),
        );
        PdfDoc::from_bytes(file, Arc::new(CodecStreamDecoder), Budget::default()).unwrap()
    }

    /// The image of object 2 and the same one decoded in pieces.
    fn both(doc: &PdfDoc) -> (Image, Image) {
        let loader = ResourceLoader::new(doc, *doc.budget());
        let object = doc
            .resolve(&PdfObj::Ref(nova_parse::ObjRef::new(2, 0)))
            .unwrap();
        let stream = object.as_stream().unwrap();
        let image = Image::load(&loader, ImageData::Stream(stream), None).unwrap();
        let in_pieces = |image: &Image, stream: &PdfStream| {
            let filters = Filters::read(&loader, &stream.dict).unwrap();
            let filter = filters.names.first();
            let filter = filter.map(|name| filter_spec(name, filters.parms[0].as_ref()));
            let (row, rows) = (image.row_bytes, image.height);
            let rows = StreamedRows::new(doc, stream, filter.as_ref(), row, rows);
            Data::Stream(rows.expect("it can be decoded in pieces"))
        };
        let mut other = image.in_memory(doc).unwrap();
        other.data = in_pieces(&image, stream);
        if let Some(mask) = &mut other.mask {
            let object = doc
                .resolve(&PdfObj::Ref(nova_parse::ObjRef::new(3, 0)))
                .unwrap();
            let data = in_pieces(&mask.image, object.as_stream().unwrap());
            let decoded = mask.image.in_memory(doc).unwrap();
            mask.image = Arc::new(Image { data, ..decoded });
        }
        assert!(image.streamed_bytes().is_none() && other.streamed_bytes().is_some());
        (image, other)
    }

    #[test]
    fn decoding_in_pieces_changes_nothing() {
        const W: usize = 157;
        const H: usize = 211;
        let flate = "/Filter /FlateDecode";
        let png = |colors: usize, bits: usize| {
            format!(
                "{flate} /DecodeParms << /Predictor 15 /Colors {colors} /BitsPerComponent {bits} \
                 /Columns {W} >>"
            )
        };
        let tiff = format!("{flate} /DecodeParms << /Predictor 2 /Colors 3 /Columns {W} >>");
        // Extra entries, colour space, components, bits.
        let cases = [
            (String::new(), "/DeviceGray", 1, 8),
            (flate.to_owned(), "/DeviceRGB", 3, 8),
            (png(3, 8), "/DeviceRGB", 3, 8),
            (tiff, "/DeviceRGB", 3, 8),
            (png(4, 8), "/DeviceCMYK", 4, 8),
            (
                png(1, 4),
                "[/Indexed /DeviceRGB 15 (abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUV)]",
                1,
                4,
            ),
            (png(1, 16) + " /Decode [1 0]", "/DeviceGray", 1, 16),
            (png(3, 8) + " /Mask [0 90 0 255 0 255]", "/DeviceRGB", 3, 8),
            (png(3, 8) + " /SMask 3 0 R", "/DeviceRGB", 3, 8),
        ];
        let matrices = [
            Matrix::new(40.0, 0.0, 0.0, -40.0, 3.3, 44.6),
            Matrix::new(37.7, 0.0, 0.0, 29.1, 4.0, 5.5),
            Matrix::new(0.0, 31.3, 44.4, 0.0, 2.0, 7.7),
            Matrix::new(30.0, 11.0, -9.0, 25.0, 14.0, 6.0),
            // Enlarged, seen in part.
            Matrix::new(900.0, 0.0, 0.0, -700.0, -300.0, 500.0),
            Matrix::new(500.0, 90.0, 80.0, -400.0, -200.0, 200.0),
        ];
        let bounds = IRect::new(0, 0, 50, 48);
        for (seed, (extra, space, components, bits)) in cases.into_iter().enumerate() {
            let row = (W * components * bits).div_ceil(8);
            let mut data = Vec::new();
            for (y, samples) in noise(row * H, seed as u64).chunks(row).enumerate() {
                if extra.contains("/Predictor 15") {
                    data.push((y * 7 % 5) as u8);
                }
                data.extend(samples);
            }
            let data = match extra.contains(flate) {
                true => stored(&data),
                false => data,
            };
            let image = format!(
                "/Subtype /Image /Width {W} /Height {H} /BitsPerComponent {bits} /ColorSpace \
                 {space} {extra}"
            );
            let mask = format!(
                "/Subtype /Image /Width {W} /Height {H} /BitsPerComponent 8 /ColorSpace \
                 /DeviceGray /Matte [0.1 0.2 0.3]"
            );
            let doc = document(&[(image, data), (mask, noise(W * H, 99))]);
            let (whole, pieces) = both(&doc);
            for ctm in matrices {
                let draw = |image: &Image| {
                    let work = WorkMeter::default();
                    let drawn = image.draw(ctm, bounds, &doc, doc.budget(), &work);
                    drawn.unwrap().unwrap()
                };
                let (a, b) = (draw(&whole), draw(&pieces));
                assert_eq!(a.colors.rect, b.colors.rect, "{space} {extra} {ctm:?}");
                assert!(a.colors.data == b.colors.data, "{space} {extra} {ctm:?}");
                assert!(
                    a.coverage.alpha == b.coverage.alpha,
                    "{space} {extra} {ctm:?}"
                );
                assert!(a.colors.data.iter().any(|v| *v > 0.0));
            }
        }
    }

    #[test]
    fn damage_is_noticed_wherever_it_is() {
        let dict = "/Subtype /Image /Width 40 /Height 40 /BitsPerComponent 8 /ColorSpace \
                    /DeviceGray /Filter /FlateDecode";
        let good = stored(&noise(1600, 1));
        let mut broken = good.clone();
        broken[1010] ^= 0x55; // length of the second block
        // Rows from the first half only.
        let (ctm, bounds) = (
            Matrix::new(10.0, 0.0, 0.0, -10.0, 0.0, 10.0),
            IRect::new(0, 0, 10, 4),
        );
        for (data, fails) in [
            (good.clone(), false),
            (broken, true),
            (good[..900].to_vec(), true),
            (stored(&noise(1500, 1)), true),
            // Some excess is harmless.
            (stored(&noise(1700, 1)), false),
        ] {
            let doc = document(&[(dict.to_owned(), good.clone())]);
            let (_, mut image) = both(&doc);
            let other = document(&[(dict.to_owned(), data)]);
            let loader = ResourceLoader::new(&other, *other.budget());
            let object = other.resolve(&PdfObj::Ref(nova_parse::ObjRef::new(2, 0)));
            let object = object.unwrap();
            let stream = object.as_stream().unwrap();
            let filters = Filters::read(&loader, &stream.dict).unwrap();
            let filter = filter_spec(&filters.names[0], None);
            let rows = StreamedRows::new(&other, stream, Some(&filter), 40, 40).unwrap();
            image.data = Data::Stream(rows);
            let work = WorkMeter::default();
            let result = image.draw(ctm, bounds, &other, other.budget(), &work);
            assert_eq!(result.is_err(), fails);
        }
    }

    #[test]
    fn only_simple_streams_are_decoded_in_pieces() {
        let dict =
            "/Subtype /Image /Width 40 /Height 40 /BitsPerComponent 8 /ColorSpace /DeviceGray";
        let doc = document(&[(dict.to_owned(), noise(1600, 1))]);
        let object = doc
            .resolve(&PdfObj::Ref(nova_parse::ObjRef::new(2, 0)))
            .unwrap();
        let stream = object.as_stream().unwrap();
        let accepts = |name: &[u8], predictor: i64, colors: i64, columns: i64| {
            let mut parms = PdfDict::new();
            parms.insert("Predictor", PdfObj::Int(predictor));
            parms.insert("Colors", PdfObj::Int(colors));
            parms.insert("Columns", PdfObj::Int(columns));
            let filter = filter_spec(name, Some(&parms));
            StreamedRows::new(&doc, stream, Some(&filter), 40, 40).is_some()
        };
        assert!(StreamedRows::new(&doc, stream, None, 40, 40).is_some());
        assert!(accepts(b"FlateDecode", 1, 9, 9));
        assert!(accepts(b"FlateDecode", 15, 1, 40));
        assert!(accepts(b"FlateDecode", 2, 4, 10)); // same bytes per row
        assert!(!accepts(b"FlateDecode", 15, 1, 41));
        assert!(!accepts(b"FlateDecode", 3, 1, 40));
        assert!(!accepts(b"LZWDecode", 1, 1, 40));
        assert!(!accepts(b"ASCII85Decode", 1, 1, 40));
    }
}
