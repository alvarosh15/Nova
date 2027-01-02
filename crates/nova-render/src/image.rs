//! Sampled images and stencil masks (ISO 32000-1 §8.9).
//!
//! Images are never enlarged or materialized at their own size to combine them with a mask:
//! the image and its mask are each resampled directly to the device pixels they cover (see
//! [`crate::picture`]), so the cost depends on the page and on the stored samples, never on the
//! product of both sizes.
//!
//! Very large images are resampled as they are decoded (see [`crate::stream`]), with the same
//! result as from memory.

use crate::codec_bridge::{CodecStreamDecoder, ImageFilter, dct_params, filter_spec};
use crate::icc::Additive;
use crate::interpreter::is_fatal;
use crate::press::Press;
use crate::resources::{ResourceLoader, Resources};
use crate::stream::{RowBlock, RowReader, StreamedRows, blocks_at_once, in_order};
use nova_codec::{
    FilterSpec, JpxColorSpace, decode_dct_image_scaled, decode_jpx_image, decode_jpx_image_scaled,
    decode_jpx_indexed,
};
use nova_color::{ColorSpace, linear_to_srgb};
use nova_core::pool::default_threads;
use nova_core::{Budget, Matrix, NovaError, NovaResult};
use nova_parse::{PdfDict, PdfDoc, PdfObj, PdfStream, StreamDecoder};
use std::ops::Range;
use std::sync::Arc;

/// Images with more pixels are not decoded into memory the first time they are drawn.
const MAX_PIXELS_IN_MEMORY: usize = 16_000_000;
/// Samples of an image, or of an image and its mask, that are processed at once while decoding.
const BLOCK_BYTES: usize = 2 << 20;
/// Most times that the resolution of a JPEG image may be halved while it is decoded, if it is drawn
/// small, and the samples that have to be left for each pixel along each axis: at least one. The
/// decoder can do it up to three times.
const MAX_HALVINGS: u8 = 3;
const MIN_SAMPLES_PER_PIXEL: f64 = 1.0;

fn bad(message: &str) -> NovaError {
    NovaError::Render(format!("image: {message}"))
}

/// The colour of a sample. Those that cannot be computed are black, unless the reason is a limit or
/// the file: the rest of the page would not be reliable either.
fn known_color(rgb: NovaResult<[f64; 3]>) -> NovaResult<[f64; 3]> {
    match rgb {
        Err(e) if is_fatal(&e) => Err(e),
        other => Ok(other.unwrap_or_default()),
    }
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
    /// JPEG and JPEG 2000 images can have their resolution halved some times meanwhile.
    fn self_described(
        codec: ImageFilter,
        encoded: &[u8],
        parms: Option<&PdfDict>,
        (color_channels, indexed): (Option<usize>, bool),
        budget: &Budget,
        halvings: u8,
        min_dims: Option<(usize, usize)>,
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
            let jpeg = decode_dct_image_scaled(encoded, &dct_params(parms), max, halvings)?;
            return Ok(Self {
                layout: layout(jpeg.width, jpeg.height, usize::from(jpeg.components)),
                data: Data::Memory(jpeg.data),
                alpha: None,
            });
        }
        let jpx = if indexed {
            decode_jpx_indexed(encoded, max)?
        } else if let Some((min_w, min_h)) = min_dims.filter(|_| halvings > 0) {
            decode_jpx_image_scaled(
                encoded,
                max.min(budget.max_stream_output_bytes),
                min_w,
                min_h,
            )?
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
        // Compact colour channels in place to avoid holding another
        // interleaved image while extracting the opacity plane.
        let mut data = jpx.data;
        let alpha = data.chunks_exact(channels).map(|p| p[colors]).collect();
        let pixels = data.len() / channels;
        for i in 0..pixels {
            let at = i * channels;
            data.copy_within(at..at + colors, i * colors);
        }
        data.truncate(pixels * colors);
        data.shrink_to_fit();
        Ok(Self {
            layout: layout(jpx.width, jpx.height, colors),
            data: Data::Memory(data),
            alpha: Some(alpha),
        })
    }
}

/// Samples from side to side of an image whose resolution has been halved some times, unless its
/// size is not the one that the dictionary says.
fn extent_of_halved(
    loader: &ResourceLoader<'_>,
    dict: &PdfDict,
    layout: &Layout,
    halvings: u8,
    exact_halvings: bool,
) -> Option<(f64, f64)> {
    let whole_w = usize::try_from(loader.integer(dict, "Width")?).ok()?;
    let whole_h = usize::try_from(loader.integer(dict, "Height")?).ok()?;
    let match_level = |r: u8| {
        let scale = f64::from(1u32 << r);
        let ew = whole_w as f64 / scale;
        let eh = whole_h as f64 / scale;
        (ew.ceil() as usize == layout.width && eh.ceil() as usize == layout.height)
            .then_some((ew, eh))
    };
    if exact_halvings {
        match_level(halvings)
    } else {
        (0..=halvings).rev().find_map(match_level)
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
    /// The filters with their parameters.
    pub(crate) fn specs(&self) -> Vec<FilterSpec> {
        let filters = self.names.iter().zip(&self.parms);
        filters
            .map(|(name, parms)| filter_spec(name, parms.as_ref()))
            .collect()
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
    /// How many samples there are from one side of the image to the other. They may not fill the
    /// last one if the resolution has been halved.
    extent: (f64, f64),
    /// Stencil masks only have coverage and take the current colour (§8.9.6.2).
    pub(crate) stencil: bool,
    pub(crate) interpolate: bool,
    pub(crate) bits: usize,
    components: usize,
    row_bytes: usize,
    pub(crate) data: Data,
    colors: Converter,
    /// Colour key: range of samples of each component that are not painted (§8.9.6.4).
    pub(crate) key: Option<Vec<(u32, u32)>>,
    pub(crate) mask: Option<Mask>,
    /// Whether its colour space was looked up by name in the resources of who draws it.
    pub(crate) needs_resources: bool,
}

#[derive(Clone)]
pub(crate) enum Data {
    Memory(Vec<u8>),
    Stream(StreamedRows),
}

#[derive(Clone)]
pub(crate) struct Mask {
    pub(crate) image: Arc<Image>,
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
    /// Bytes of DeviceCMYK.
    Inks(Box<Press>),
    /// Bytes of an RGB space whose components add up: the light of each one, after `/Decode`, as
    /// positions in a table with the bytes of sRGB.
    Light(Vec<[[f32; 3]; 256]>, Vec<u8>),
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

    /// Bytes needed to cache the reusable parts of a streamed image.
    /// `None` when nothing more should be materialized on repeated draws.
    pub(crate) fn streamed_bytes(&self) -> Option<usize> {
        let own = match &self.data {
            Data::Memory(_) => None,
            Data::Stream(rows) => rows.cacheable_stream().map(|_| rows.len()),
        };
        let mask = self.mask.as_ref().and_then(|m| m.image.streamed_bytes());
        match (own, mask) {
            (None, None) => None,
            (a, b) => Some(a.unwrap_or(0).saturating_add(b.unwrap_or(0))),
        }
    }

    /// Decode cacheable streams, preserving the others for row-wise replay.
    pub(crate) fn in_memory(&self, doc: &PdfDoc) -> NovaResult<Self> {
        let data = if let Data::Stream(rows) = &self.data
            && let Some(stream) = rows.cacheable_stream()
        {
            Data::Memory(doc.stream_decoded_bytes(stream)?)
        } else {
            self.data.clone()
        };
        let mask = match &self.mask {
            Some(mask) if mask.image.streamed_bytes().is_some() => Some(Mask {
                image: Arc::new(mask.image.in_memory(doc)?),
                ..*mask
            }),
            other => other.clone(),
        };
        Ok(Self {
            data,
            mask,
            colors: self.colors.clone(),
            key: self.key.clone(),
            ..*self
        })
    }

    /// How many times the resolution of an image can be halved while it is decoded, because `ctm`
    /// draws it so small that at least one sample per pixel is left along each axis.
    pub(crate) fn halvings(loader: &ResourceLoader<'_>, dict: &PdfDict, ctm: Matrix) -> u8 {
        let side = |key: &str| loader.number(dict, key).unwrap_or(0.0);
        let across = side("Width") / ctm.a.hypot(ctm.b);
        let along = side("Height") / ctm.c.hypot(ctm.d);
        let most = across.min(along) / MIN_SAMPLES_PER_PIXEL;
        let is_enough = |times: &u8| f64::from(1u32 << times) <= most;
        let times = (0..=MAX_HALVINGS).rev().find(is_enough).unwrap_or(0);
        if times == 0 {
            return 0;
        }
        let filters = Filters::read(loader, dict).ok();
        let last = filters.as_ref().and_then(|f| f.names.last());
        let is_scalable = last.is_some_and(|n| {
            matches!(
                ImageFilter::from_name(n),
                Some(ImageFilter::Dct | ImageFilter::Jpx)
            )
        });
        // A colour key or a matte needs the original paired samples.
        // Picture can resample an independent soft mask on its own grid.
        if !is_scalable || !matches!(loader.doc.dict_get(dict, "Mask"), Ok(PdfObj::Null)) {
            return 0;
        }
        match loader.doc.dict_get(dict, "SMask") {
            Ok(PdfObj::Null) => times,
            Ok(PdfObj::Stream(mask)) if !mask.dict.contains_key("Matte") => {
                // Keep at least two colour samples per device pixel.
                (1..=times)
                    .rev()
                    .find(|r| f64::from(1u32 << r) * 2.0 <= most)
                    .unwrap_or(0)
            }
            _ => 0,
        }
    }

    /// Decodes an image, with its resolution halved some times if it has `halvings`.
    pub(crate) fn load(
        loader: &ResourceLoader<'_>,
        source: ImageData<'_>,
        resources: Option<&Resources>,
        halvings: u8,
    ) -> NovaResult<Self> {
        Self::load_as(loader, source, resources, Role::Image, halvings)
    }

    fn load_as(
        loader: &ResourceLoader<'_>,
        source: ImageData<'_>,
        resources: Option<&Resources>,
        role: Role,
        halvings: u8,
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
        // The decoder averages samples, not the colours that they stand for.
        let halvings = match &space {
            Some(space) if !loader.has_mean_colors(space) => 0,
            _ => halvings,
        };
        while let Some(ColorSpace::IccBased { alternate, .. }) = space {
            space = Some(*alternate);
        }
        if matches!(space, Some(ColorSpace::Pattern { .. })) {
            return Err(bad("invalid colour space"));
        }

        let mut extent = None;
        let samples = match last {
            Some(codec @ (ImageFilter::Dct | ImageFilter::Jpx)) => {
                let encoded = source.decode(loader, &filters, filters.names.len() - 1)?;
                let parms = filters.parms.last().and_then(Option::as_ref);
                let color_channels = space.as_ref().map(ColorSpace::num_components);
                let indexed = matches!(space, Some(ColorSpace::Indexed { .. }));
                let channels = (color_channels, indexed);
                let min_dims = if codec == ImageFilter::Jpx && halvings > 0 {
                    let w = loader
                        .integer(dict, "Width")
                        .and_then(|v| usize::try_from(v).ok());
                    let h = loader
                        .integer(dict, "Height")
                        .and_then(|v| usize::try_from(v).ok());
                    w.zip(h)
                        .map(|(w, h)| (w.div_ceil(1 << halvings), h.div_ceil(1 << halvings)))
                } else {
                    None
                };
                let decode = |halvings| {
                    let dims = min_dims.filter(|_| halvings > 0);
                    Samples::self_described(
                        codec, &encoded, parms, channels, budget, halvings, dims,
                    )
                };
                let samples = decode(halvings)?;
                if halvings > 0 {
                    extent = extent_of_halved(
                        loader,
                        dict,
                        &samples.layout,
                        halvings,
                        codec == ImageFilter::Dct,
                    );
                }
                match extent {
                    // The dictionary was wrong about its size.
                    None if halvings > 0 => decode(0)?,
                    _ => samples,
                }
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
        // Formats that tell their own layout may give anything (§8.9.6.2).
        if stencil && (components, bits) != (1, 1) {
            return Err(bad("a stencil mask needs one bit per sample"));
        }
        let row_bytes = layout
            .row_bytes()
            .ok_or_else(|| NovaError::LimitExceeded("image row too long".into()))?;

        let space = match space {
            Some(s) if s.num_components() == components => s,
            _ => device_space_of(components).ok_or_else(|| bad("unknown number of components"))?,
        };
        // ISO 32000-1 §7.4.9: For JPXDecode, `/Decode` shall be ignored except when the
        // image is treated as a mask (stencil / explicit / soft mask).
        let decode = if last == Some(ImageFilter::Jpx) && role == Role::Image && !stencil {
            None
        } else {
            loader
                .numbers(dict, "Decode")
                .filter(|d| d.len() >= components * 2)
        };
        let colors = if stencil {
            // A sample of 0 marks the page, unless `/Decode [1 0]` swaps the meaning.
            let zero_paints = decode.as_ref().is_none_or(|d| d[0] <= d[1]);
            let alpha = if zero_paints { [255, 0] } else { [0, 255] };
            Converter::Table(alpha.map(|a| [0, 0, 0, a]).to_vec())
        } else {
            let additive = loader.additive(&space);
            Converter::new(
                space.clone(),
                additive.as_deref(),
                bits,
                decode.as_deref(),
                budget,
            )?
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
                let image = Self::load_as(loader, data, None, Role::SoftMask, 0)?;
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
                let image = Self::load_as(loader, data, None, role, 0)?;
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
            extent: extent.unwrap_or((width as f64, height as f64)),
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
            extent: (width as f64, height as f64),
            stencil: false,
            interpolate: false,
            bits: 8,
            components: 1,
            row_bytes: width,
            data: Data::Memory(data),
            colors: Converter::new(ColorSpace::DeviceGray, None, 8, None, budget)?,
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
    StreamedRows::new(
        loader.doc,
        stream,
        &filters.specs(),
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
    /// `additive` is the definition of `space`, if it is known.
    fn new(
        space: ColorSpace,
        additive: Option<&Additive>,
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
                let [r, g, b] = known_color(rgb)?.map(to_byte);
                Ok([r, g, b, 255])
            });
            return Ok(Self::Table(table.collect::<NovaResult<_>>()?));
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
        // Fine enough to be less than one level off in the shadows, where the curve is steepest.
        const LEVELS: u32 = 4096;
        let encoded = || {
            let light = |v| to_byte(linear_to_srgb(f64::from(v) / f64::from(LEVELS)));
            (0..=LEVELS).map(light).collect()
        };
        if bits == 8 && space == ColorSpace::DeviceCMYK {
            return Ok(Self::Inks(Box::new(Press::new(&steps, encoded()))));
        }
        if let (8, 3, Some(additive)) = (bits, n, additive) {
            let table = |(c, &(lo, step)): (usize, &(f64, f64))| {
                std::array::from_fn(|v| {
                    let light = additive.light(c, lo + v as f64 * step);
                    light.map(|v| (v * f64::from(LEVELS)) as f32)
                })
            };
            let tables = steps.iter().enumerate().map(table).collect();
            return Ok(Self::Light(tables, encoded()));
        }
        Ok(Self::General(Box::new(space), steps, *budget))
    }
}

impl Image {
    pub(crate) fn size(&self) -> (usize, usize) {
        (self.width, self.height)
    }

    /// The same image, of one byte per sample, with its resolution halved as a decoder would do.
    #[cfg(test)]
    pub(crate) fn halved(&self) -> Self {
        let Data::Memory(data) = &self.data else {
            panic!("the image must be in memory");
        };
        let (width, height) = (self.width.div_ceil(2), self.height.div_ceil(2));
        let mean = |i: usize| {
            let (x, y) = (i % width * 2, i / width * 2);
            let rows = data.chunks_exact(self.width).skip(y).take(2);
            let samples = rows.flat_map(|row| &row[x..self.width.min(x + 2)]);
            let count = samples.clone().count() as f64;
            (samples.map(|v| f64::from(*v)).sum::<f64>() / count).round() as u8
        };
        Self {
            width,
            height,
            extent: (self.extent.0 / 2.0, self.extent.1 / 2.0),
            row_bytes: width,
            data: Data::Memory((0..width * height).map(mean).collect()),
            colors: self.colors.clone(),
            key: None,
            mask: None,
            ..*self
        }
    }

    /// Samples from one side of the image to the other, in each axis.
    pub(crate) fn extent(&self) -> (f64, f64) {
        self.extent
    }

    /// Whether there are data for all the samples.
    pub(crate) fn is_complete(&self) -> bool {
        match &self.data {
            Data::Memory(data) => data.len() / self.row_bytes.max(1) >= self.height,
            // Otherwise decoding them fails.
            Data::Stream(_) => true,
        }
    }

    /// Colour of each sample, if it is a single number of 8 bits at most.
    pub(crate) fn table(&self) -> Option<&[[u8; 4]]> {
        match &self.colors {
            Converter::Table(table) => Some(table),
            _ => None,
        }
    }

    /// Whether the data are bytes of RGB.
    pub(crate) fn is_plain_rgb(&self) -> bool {
        matches!(self.colors, Converter::Rgb)
    }

    /// Converts the samples of a row from column `x` on.
    fn convert(&self, row: Option<&[u8]>, x: usize, out: &mut [[u8; 4]]) -> NovaResult<()> {
        let Some(row) = row else {
            // Data that ends early leaves the rest of the image unpainted.
            out.fill([0; 4]);
            return Ok(());
        };
        match &self.colors {
            Converter::Table(table) => {
                if self.bits == 8 {
                    for (px, &s) in out.iter_mut().zip(&row[x..]) {
                        *px = table[usize::from(s)];
                    }
                } else {
                    for (i, px) in out.iter_mut().enumerate() {
                        *px = table[self.sample(row, x + i) as usize];
                    }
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
            Converter::Inks(press) => press.convert(&row[x * 4..], out),
            Converter::Light(tables, light) => {
                let last = light.len() - 1;
                for (px, s) in out.iter_mut().zip(row[x * 3..].chunks_exact(3)) {
                    let [r, g, b] = [0, 1, 2].map(|i| &tables[i][usize::from(s[i])]);
                    // Colours outside sRGB saturate.
                    let at = |i: usize| light[((r[i] + g[i] + b[i] + 0.5) as usize).min(last)];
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
                        let rgb = known_color(space.to_rgb(&components, budget))?;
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
        Ok(())
    }
}

/// What is resampled.
#[derive(Clone, Copy)]
pub(crate) enum Source<'a> {
    Image(&'a Image),
    /// Image whose mask has the same dimensions: colours are weighted by the alpha of each sample.
    Masked(&'a Image, &'a Mask),
    /// Values of a mask as an opaque gray image.
    Values(&'a Image),
}

/// Decoded rows of the parts of a source that are not in memory.
#[derive(Default)]
pub(crate) struct Block {
    rows: Range<usize>,
    data: [RowBlock; 2],
}

impl<'a> Source<'a> {
    /// The image and its mask.
    pub(crate) fn parts(self) -> [Option<&'a Image>; 2] {
        match self {
            Self::Image(image) | Self::Values(image) => [Some(image), None],
            Self::Masked(image, mask) => [Some(image), Some(&mask.image)],
        }
    }

    pub(crate) fn main(self) -> &'a Image {
        match self {
            Self::Image(image) | Self::Values(image) | Self::Masked(image, _) => image,
        }
    }

    pub(crate) fn size(self) -> (usize, usize) {
        self.main().size()
    }

    pub(crate) fn is_streamed(self) -> bool {
        let streamed = |i: &Image| matches!(i.data, Data::Stream(_));
        self.parts().into_iter().flatten().any(streamed)
    }

    /// Data of row `y` of an image, which is one of the parts. Those that are not in memory come
    /// from `block`. `None` if they are missing.
    pub(crate) fn stored<'b>(
        self,
        block: &'b Block,
        part: usize,
        image: &'b Image,
        y: usize,
    ) -> Option<&'b [u8]> {
        let (data, y): (&[u8], usize) = match &image.data {
            Data::Memory(data) => (data, y),
            Data::Stream(_) => {
                let y = y.checked_sub(block.rows.start)?;
                (block.data[part].samples(), y)
            }
        };
        let start = y * image.row_bytes;
        data.get(start..start + image.row_bytes)
    }

    /// Pixels of row `y` starting at column `x`.
    pub(crate) fn read(
        self,
        block: &Block,
        y: usize,
        x: usize,
        out: &mut [[u8; 4]],
    ) -> NovaResult<()> {
        let values = |part: usize, image: &Image, out: &mut [[u8; 4]]| {
            image.convert(self.stored(block, part, image, y), x, out)?;
            for px in out {
                let v = if image.stencil { px[3] } else { px[0] };
                *px = [v, v, v, 255];
            }
            Ok(())
        };
        match self {
            Self::Image(image) => image.convert(self.stored(block, 0, image, y), x, out),
            Self::Values(image) => values(0, image, out),
            Self::Masked(image, mask) => {
                image.convert(self.stored(block, 0, image, y), x, out)?;
                let mut alphas = vec![[0u8; 4]; out.len()];
                values(1, &mask.image, &mut alphas)?;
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
                Ok(())
            }
        }
    }

    /// Decodes the image once and hands its rows in `needed` to `process`, by blocks and in
    /// parallel. The results reach `combine` in the order of the rows.
    ///
    /// All the data are decoded, needed or not, because damaged images are not painted.
    ///
    /// `scratch_bytes` is what each thread needs for `process`. If there is no memory for the
    /// blocks of all of them there are fewer threads, and an error if not even one can do it.
    pub(crate) fn decode<T: Send>(
        self,
        (doc, budget): (&PdfDoc, &Budget),
        needed: Range<usize>,
        scratch_bytes: usize,
        process: impl Fn(&Block, Range<usize>) -> NovaResult<T> + Sync,
        mut combine: impl FnMut(Range<usize>, T) + Send,
    ) -> NovaResult<()> {
        let fits = |threads: &usize| {
            self.decoding_bytes(*threads, needed.len(), scratch_bytes) <= budget.max_memory_bytes
        };
        let threads = (1..=default_threads()).rev().find(fits);
        let threads = threads
            .ok_or_else(|| NovaError::LimitExceeded("image rows need too much memory".into()))?;
        std::thread::scope(|scope| {
            let mut readers = self.parts().map(|part| match part?.data {
                Data::Memory(_) => None,
                Data::Stream(ref rows) => Some(rows.open(doc, scope)),
            });
            for reader in readers.iter_mut().flatten() {
                reader.skip(needed.start)?;
            }
            self.decode_with(threads, &mut readers, needed, process, &mut combine)?;
            readers
                .into_iter()
                .flatten()
                .try_for_each(RowReader::finish)
        })
    }

    /// Rows that are processed at once.
    fn rows_at_once(self) -> usize {
        let parts = self.parts().into_iter().flatten();
        let row_bytes = parts.fold(0, |n: usize, image| n.saturating_add(image.row_bytes));
        // Single-channel coverage is cheap to process. Keep a smaller
        // queue of these rows alongside the already decoded colour plane.
        let bytes = if matches!(self, Self::Values(_)) {
            BLOCK_BYTES / 8
        } else {
            BLOCK_BYTES
        };
        (bytes / row_bytes.max(1)).max(1)
    }

    /// Memory that it takes to decode the image with some threads, of which `needed` rows are used.
    fn decoding_bytes(self, threads: usize, needed: usize, scratch_bytes: usize) -> usize {
        let at_once = self.rows_at_once();
        let blocks = blocks_at_once(threads).min(needed.div_ceil(at_once)).max(1);
        let streams = self.parts().into_iter().flatten();
        let streams = streams.filter_map(|image| match &image.data {
            Data::Memory(_) => None,
            Data::Stream(rows) => Some(rows),
        });
        let reading = streams.fold(0, |n: usize, rows| {
            let blocks = rows.block_bytes(at_once).saturating_mul(blocks);
            n.saturating_add(rows.reader_bytes()).saturating_add(blocks)
        });
        let busy = threads.saturating_sub(1).clamp(1, blocks);
        reading.saturating_add(scratch_bytes.saturating_mul(busy))
    }

    fn decode_with<T: Send>(
        self,
        threads: usize,
        readers: &mut [Option<RowReader>; 2],
        needed: Range<usize>,
        process: impl Fn(&Block, Range<usize>) -> NovaResult<T> + Sync,
        combine: &mut (impl FnMut(Range<usize>, T) + Send),
    ) -> NovaResult<()> {
        let at_once = self.rows_at_once();
        let mut next = needed.start;
        in_order(
            threads,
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
                process(block, block.rows.clone())
            },
            |block, result| combine(block.rows.clone(), result),
        )
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::picture::{Drawn, Picture, Place};
    use crate::raster::{Canvas, IRect};
    use crate::work::WorkMeter;
    use nova_core::Matrix;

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

    pub(crate) fn ascii85(data: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        for (i, chunk) in data.chunks(4).enumerate() {
            let mut group = [0; 4];
            group[..chunk.len()].copy_from_slice(chunk);
            let value = u32::from_be_bytes(group);
            if value == 0 && chunk.len() == 4 {
                out.push(b'z');
            } else {
                let digits = [4, 3, 2, 1, 0].map(|i| b'!' + (value / 85u32.pow(i) % 85) as u8);
                out.extend(&digits[..=chunk.len()]);
            }
            if i % 24 == 23 {
                out.push(b'\n');
            }
        }
        out.extend(b"~>");
        out
    }

    pub(crate) fn noise(n: usize, seed: u64) -> Vec<u8> {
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
    pub(crate) fn document(streams: &[(String, Vec<u8>)]) -> PdfDoc {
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

    /// The image of object 2.
    pub(crate) fn load(doc: &PdfDoc) -> Image {
        let loader = ResourceLoader::new(doc, *doc.budget());
        let object = doc.resolve(&PdfObj::Ref(nova_parse::ObjRef::new(2, 0)));
        let object = object.unwrap();
        let stream = object.as_stream().unwrap();
        Image::load(&loader, ImageData::Stream(stream), None, 0).unwrap()
    }

    /// The image of object 2 and the same one decoded in pieces.
    fn both(doc: &PdfDoc) -> (Image, Image) {
        let image = load(doc);
        let loader = ResourceLoader::new(doc, *doc.budget());
        let object = doc
            .resolve(&PdfObj::Ref(nova_parse::ObjRef::new(2, 0)))
            .unwrap();
        let stream = object.as_stream().unwrap();
        let in_pieces = |image: &Image, stream: &PdfStream| {
            let filters = Filters::read(&loader, &stream.dict).unwrap();
            let (row, rows) = (image.row_bytes, image.height);
            let rows = StreamedRows::new(doc, stream, &filters.specs(), row, rows);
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
        assert!(image.streamed_bytes().is_none());
        assert!(Source::Image(&other).is_streamed());
        (image, other)
    }

    pub(crate) fn draw(
        image: Image,
        ctm: Matrix,
        bounds: IRect,
        doc: &PdfDoc,
    ) -> NovaResult<Drawn> {
        let place = Place {
            ctm,
            bounds,
            tiled: false,
            doc,
            budget: doc.budget(),
            work: &WorkMeter::default(),
        };
        let picture = Picture::new(&Arc::new(image), &place)?;
        picture.expect("it is seen").draw(doc.budget())
    }

    fn literal_runs(data: &[u8]) -> Vec<u8> {
        let mut encoded = Vec::new();
        for run in data.chunks(128) {
            encoded.push((run.len() - 1) as u8);
            encoded.extend(run);
        }
        encoded.push(128);
        encoded
    }

    #[test]
    fn scaled_jpx_with_independent_run_length_mask() {
        // A 4096-square single tile with one decomposition, no nonzero
        // coefficients. The grayscale soft mask exceeds the streaming threshold.
        let mut jpx = vec![255, 79, 255, 81, 0, 41, 0, 0];
        for n in [4096u32, 4096, 0, 0, 4096, 4096, 0, 0] {
            jpx.extend(n.to_be_bytes());
        }
        jpx.extend([
            0, 1, 7, 1, 1, 255, 82, 0, 12, 0, 0, 0, 1, 0, 1, 4, 4, 0, 1, 255, 92, 0, 7, 32, 64, 72,
            72, 80, 255, 144, 0, 10, 0, 0, 0, 0, 0, 14, 0, 1, 255, 147, 255, 217,
        ]);
        let common =
            "/Subtype /Image /Width 4096 /Height 4096 /BitsPerComponent 8 /ColorSpace /DeviceGray";
        let color = format!("{common} /Filter /JPXDecode /SMask 3 0 R");
        let mask = format!("{common} /Filter /RunLengthDecode");
        let mut runs = [129, 64].repeat(4096 * 4096 / 128);
        runs.push(128);
        let doc = document(&[(color, jpx), (mask, runs)]);
        let loader = ResourceLoader::new(&doc, *doc.budget());
        let obj = doc
            .resolve(&PdfObj::Ref(nova_parse::ObjRef::new(2, 0)))
            .unwrap();
        let stream = obj.as_stream().unwrap();
        let ctm = Matrix::new(32., 0., 0., -32., 0., 32.);
        let halves = Image::halvings(&loader, &stream.dict, ctm);
        assert_eq!(halves, 3);
        let image = Image::load(&loader, ImageData::Stream(stream), None, halves).unwrap();
        assert_eq!(image.size(), (2048, 2048));
        let mask = &image.mask.as_ref().unwrap().image;
        assert!(matches!(&mask.data, Data::Stream(rows) if rows.len() == 4096 * 4096));
        assert_eq!(image.streamed_bytes(), None);
        let cached = image.in_memory(&doc).unwrap();
        assert!(matches!(cached.mask.unwrap().image.data, Data::Stream(_)));
        let drawn = draw(image, ctm, IRect::new(0, 0, 32, 32), &doc).unwrap();
        assert!(
            drawn
                .colors
                .data
                .chunks_exact(4)
                .all(|p| (p[3] - 64. / 255.).abs() < 0.001)
        );
    }

    #[test]
    fn scaling_respects_mask_alignment_and_sampling() {
        for (extra, matte, expected) in [
            ("/SMask 3 0 R", "", 2),
            ("/SMask 3 0 R", "/Matte [0]", 0),
            ("/Mask [0 0]", "", 0),
            ("/Mask 3 0 R", "", 0),
        ] {
            let dict = format!("/Width 80 /Height 80 /Filter /DCTDecode {extra}");
            let doc = document(&[(dict, vec![]), (matte.into(), vec![])]);
            let loader = ResourceLoader::new(&doc, *doc.budget());
            let obj = doc
                .resolve(&PdfObj::Ref(nova_parse::ObjRef::new(2, 0)))
                .unwrap();
            let ctm = Matrix::new(10., 0., 0., 10., 0., 0.);
            assert_eq!(
                Image::halvings(&loader, &obj.as_stream().unwrap().dict, ctm),
                expected
            );
        }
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
        // The same as `png`, with ASCII85 before.
        let encoded = |colors: usize| {
            let png = png(colors, 8).replace("/DecodeParms <<", "/DecodeParms [null <<");
            png.replace(
                "/Filter /FlateDecode",
                "/Filter [/ASCII85Decode /FlateDecode]",
            ) + "]"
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
            ("/Filter /ASCII85Decode".into(), "/DeviceRGB", 3, 8),
            (encoded(3), "/DeviceRGB", 3, 8),
            (encoded(1) + " /SMask 3 0 R", "/DeviceGray", 1, 8),
            (
                "/Filter /RunLengthDecode /SMask 3 0 R".into(),
                "/DeviceRGB",
                3,
                8,
            ),
            (
                "/Filter [/ASCII85Decode /RunLengthDecode]".into(),
                "/DeviceGray",
                1,
                8,
            ),
            (
                "/Filter [/FlateDecode /RunLengthDecode]".into(),
                "/DeviceRGB",
                3,
                8,
            ),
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
            let rle = extra.contains("/RunLengthDecode");
            let data = if rle { literal_runs(&data) } else { data };
            let data = match extra.contains("/FlateDecode") {
                true => stored(&data),
                false => data,
            };
            let data = match extra.contains("/ASCII85Decode") {
                true => ascii85(&data),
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
            let alpha = noise(W * H, 99);
            let mask = if rle {
                (mask + " /Filter /RunLengthDecode", literal_runs(&alpha))
            } else {
                (mask, alpha)
            };
            let doc = document(&[(image, data), mask]);
            for ctm in matrices {
                let (whole, pieces) = both(&doc);
                let [a, b] = [whole, pieces].map(|i| draw(i, ctm, bounds, &doc).unwrap());
                let case = format!("{space} {extra} {ctm:?}");
                assert_eq!(a.colors.rect, b.colors.rect, "{case}");
                assert!(a.coverage.alpha == b.coverage.alpha, "{case}");
                // Pixels computed while decoding are kept as bytes.
                let shown = |c: &Canvas| -> Vec<f32> {
                    let pixels = c.data.chunks_exact(4);
                    pixels
                        .flat_map(|p| [p[0] * p[3], p[1] * p[3], p[2] * p[3], p[3]])
                        .collect()
                };
                let (a, b) = (shown(&a.colors), shown(&b.colors));
                let differences = a.iter().zip(&b).map(|(a, b)| (a - b).abs());
                let most = differences.fold(0.0, f32::max);
                assert!(most <= 1.01 / 255.0, "{case}: {most}");
                assert!(a.iter().any(|v| *v > 0.0));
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
        let damaged = [
            (good.clone(), false),
            (broken, true),
            (good[..900].to_vec(), true),
            (stored(&noise(1500, 1)), true),
            // Some excess is harmless.
            (stored(&noise(1700, 1)), false),
        ];
        let encoded = dict.replace("/FlateDecode", "[/ASCII85Decode /FlateDecode]");
        let mut wrong = ascii85(&good);
        wrong[700] = b'x';
        let damaged = damaged.into_iter().flat_map(|(data, fails)| {
            let again = (encoded.clone(), ascii85(&data), fails);
            [(dict.to_owned(), data, fails), again]
        });
        for (dict, data, fails) in damaged.chain([(encoded.clone(), wrong, true)]) {
            let doc = document(&[(dict.clone(), good.clone())]);
            let doc = match dict.contains("/ASCII85Decode") {
                true => document(&[(dict.clone(), ascii85(&good))]),
                false => doc,
            };
            let (_, mut image) = both(&doc);
            let other = document(&[(dict, data)]);
            let loader = ResourceLoader::new(&other, *other.budget());
            let object = other.resolve(&PdfObj::Ref(nova_parse::ObjRef::new(2, 0)));
            let object = object.unwrap();
            let stream = object.as_stream().unwrap();
            let filters = Filters::read(&loader, &stream.dict).unwrap();
            let rows = StreamedRows::new(&other, stream, &filters.specs(), 40, 40).unwrap();
            image.data = Data::Stream(rows);
            let result = draw(image, ctm, bounds, &other);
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
            StreamedRows::new(&doc, stream, &[filter], 40, 40).is_some()
        };
        assert!(StreamedRows::new(&doc, stream, &[], 40, 40).is_some());
        assert!(accepts(b"FlateDecode", 1, 9, 9));
        assert!(accepts(b"FlateDecode", 15, 1, 40));
        assert!(accepts(b"FlateDecode", 2, 4, 10)); // same bytes per row
        assert!(!accepts(b"FlateDecode", 15, 1, 41));
        assert!(!accepts(b"FlateDecode", 3, 1, 40));
        assert!(!accepts(b"LZWDecode", 1, 1, 40));
        assert!(!accepts(b"ASCIIHexDecode", 1, 1, 40));
        assert!(accepts(b"ASCII85Decode", 1, 1, 40));
        let accepts = |names: &[&[u8]]| {
            let filters: Vec<_> = names.iter().map(|name| filter_spec(name, None)).collect();
            StreamedRows::new(&doc, stream, &filters, 40, 40).is_some()
        };
        assert!(accepts(&[b"ASCII85Decode", b"FlateDecode"]));
        assert!(accepts(&[b"FlateDecode", b"ASCII85Decode"]));
        assert!(accepts(&[b"FlateDecode", b"FlateDecode"]));
        assert!(accepts(&[b"ASCII85Decode", b"FlateDecode", b"FlateDecode"]));
        assert!(!accepts(&[b"FlateDecode", b"LZWDecode"]));
    }
}
