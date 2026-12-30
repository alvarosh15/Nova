//! JP2 boxes and channel composition (T.800 Annex I).
use super::markers::Precision;
use super::{Grid, JpxColorSpace, Limits, MAX_COMPONENTS, NovaResult, Reader, Tile, invalid};

fn next_box<'a>(input: &mut Reader<'a>) -> NovaResult<(&'a [u8], Reader<'a>)> {
    let len = input.word()?;
    let name = input.take(4)?;
    let (size, header) = match len {
        0 => return Ok((name, Reader(input.take(input.0.len())?))),
        1 => (
            (u64::from(input.word()?) << 32) | u64::from(input.word()?),
            16,
        ),
        n => (u64::from(n), 8),
    };
    let n = size
        .checked_sub(header)
        .and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| invalid("invalid JP2 box length"))?;
    Ok((name, Reader(input.take(n)?)))
}

struct Column {
    precision: Precision,
    values: Vec<u8>,
}
pub(super) struct Channel {
    source: usize,
    column: Option<usize>,
}
#[derive(Default)]
pub(super) struct Mapping {
    indexed: bool,
    header: Option<(u32, u32, u16, u8)>,
    bpcc: Vec<u8>,
    color: Option<JpxColorSpace>,
    palette: Vec<Column>,
    pub(super) channels: Vec<Channel>,
    definitions: Vec<(usize, u16, u16)>,
}

pub(super) fn parse<'a>(data: &'a [u8], limits: &mut Limits) -> NovaResult<(&'a [u8], Mapping)> {
    let mut map = Mapping::default();
    if data.starts_with(&[0xff, 0x4f]) {
        return Ok((data, map));
    }
    let mut file = Reader(data);
    let (name, sig) = next_box(&mut file)?;
    if name != b"jP  " || sig.0 != b"\r\n\x87\n" {
        return Err(invalid("invalid JP2 signature"));
    }
    let (name, ftyp) = next_box(&mut file)?;
    if name != b"ftyp"
        || ftyp.0.len() < 12
        || !ftyp.0.len().is_multiple_of(4)
        || !ftyp.0[8..]
            .chunks_exact(4)
            .any(|s| matches!(s, b"jp2 " | b"jpx " | b"jpxb"))
    {
        return Err(invalid("invalid JP2 file type"));
    }
    let mut code = None;
    while !file.0.is_empty() {
        let (name, mut payload) = next_box(&mut file)?;
        match name {
            b"jp2h" if map.header.is_none() && code.is_none() => {
                let (name, mut ihdr) = next_box(&mut payload)?;
                if name != b"ihdr" {
                    return Err(invalid("missing JP2 image header"));
                }
                map.header = Some((ihdr.word()?, ihdr.word()?, ihdr.short()?, ihdr.byte()?));
                if ihdr.byte()? != 7 || ihdr.byte()? > 1 || ihdr.byte()? > 1 {
                    return Err(invalid("invalid JP2 compression or flags"));
                }
                ihdr.done()?;
                while !payload.0.is_empty() {
                    let (kind, body) = next_box(&mut payload)?;
                    map.read(kind, body, limits)?;
                }
            }
            b"jp2c" if map.header.is_some() && code.is_none() => code = Some(payload.0),
            b"jp2h" | b"jp2c" | b"ftyp" | b"jP  " => return Err(invalid("misplaced JP2 box")),
            _ => {}
        }
    }
    Ok((code.ok_or_else(|| invalid("missing JP2 codestream"))?, map))
}

impl Mapping {
    fn read(&mut self, kind: &[u8], mut b: Reader<'_>, limits: &mut Limits) -> NovaResult<()> {
        match kind {
            b"bpcc" if self.bpcc.is_empty() && (1..=MAX_COMPONENTS).contains(&b.0.len()) => {
                self.bpcc = b.take(b.0.len())?.to_vec()
            }
            b"colr" => {
                let method = b.byte()?;
                b.take(2)?;
                let color = match method {
                    1 => match b.word()? {
                        12 => JpxColorSpace::Cmyk,
                        16 => JpxColorSpace::Srgb,
                        17 => JpxColorSpace::Gray,
                        18 => JpxColorSpace::Sycc,
                        _ => JpxColorSpace::Unknown,
                    },
                    // Retain the ICC input space. Profile conversion belongs to
                    // the color pipeline and cannot be inferred from its name.
                    2 | 3 => match b.take(b.0.len())?.get(16..20) {
                        Some(b"GRAY") => JpxColorSpace::Gray,
                        Some(b"RGB ") => JpxColorSpace::Rgb,
                        Some(b"CMYK") => JpxColorSpace::Cmyk,
                        _ => JpxColorSpace::Unknown,
                    },
                    _ => return Ok(()),
                };
                if self.color.is_none() || self.color == Some(JpxColorSpace::Unknown) {
                    self.color = Some(color);
                }
            }
            b"pclr" if self.palette.is_empty() => {
                let rows = b.short()? as usize;
                let cols = b.byte()? as usize;
                if !(1..=1024).contains(&rows) || !(1..=MAX_COMPONENTS).contains(&cols) {
                    return Err(invalid("invalid JP2 palette size"));
                }
                limits.charge(rows * cols)?;
                for &p in b.take(cols)? {
                    self.palette.push(Column {
                        precision: Precision::new(p)?,
                        values: Vec::with_capacity(rows),
                    });
                }
                for _ in 0..rows {
                    for col in &mut self.palette {
                        let depth = col.precision.bits;
                        let mut value = 0i64;
                        for &byte in b.take(depth.div_ceil(8) as usize)? {
                            value = (value << 8) | i64::from(byte);
                        }
                        value &= (1i64 << depth) - 1;
                        if col.precision.signed {
                            value ^= 1i64 << (depth - 1);
                        }
                        col.values.push(scale(value, depth));
                    }
                }
            }
            b"cmap"
                if self.channels.is_empty()
                    && !b.0.is_empty()
                    && b.0.len() <= 4 * MAX_COMPONENTS =>
            {
                while !b.0.is_empty() {
                    let source = b.short()? as usize;
                    let column = match (b.byte()?, b.byte()?) {
                        (0, 0) => None,
                        (1, n) => Some(n as usize),
                        _ => return Err(invalid("invalid JP2 channel mapping")),
                    };
                    self.channels.push(Channel { source, column });
                }
            }
            b"cdef" if self.definitions.is_empty() => {
                let count = b.short()? as usize;
                if !(1..=MAX_COMPONENTS * MAX_COMPONENTS).contains(&count) {
                    return Err(invalid("invalid JP2 channel count"));
                }
                for _ in 0..count {
                    self.definitions
                        .push((b.short()? as usize, b.short()?, b.short()?));
                }
            }
            b"ihdr" | b"bpcc" | b"pclr" | b"cmap" | b"cdef" => {
                return Err(invalid("invalid or duplicate JP2 header box"));
            }
            _ => return Ok(()),
        }
        b.done()
    }

    pub(super) fn use_pdf_palette(&mut self, grid: &Grid) -> NovaResult<()> {
        if grid.components.len() != 1 || grid.components[0].precision.bits > 8 {
            return Err(invalid(
                "expected a single JPX index component of at most 8 bits",
            ));
        }
        // Keep ihdr/bpcc validation, but replace JP2 channel composition
        // with the single codestream component addressed by the PDF palette.
        self.palette.clear();
        self.channels.clear();
        self.definitions.clear();
        self.color = Some(JpxColorSpace::Unknown);
        self.indexed = true;
        self.validate(grid)
    }

    pub(super) fn validate(&mut self, grid: &Grid) -> NovaResult<()> {
        let count = grid.components.len();
        if let Some((h, w, n, p)) = self.header {
            if h as usize != grid.image.height()
                || w as usize != grid.image.width()
                || n as usize != count
                || (p == 255 && self.bpcc.len() != count)
            {
                return Err(invalid("JP2 image header disagrees with SIZ"));
            }
            for (i, c) in grid.components.iter().enumerate() {
                if Precision::new(if p == 255 { self.bpcc[i] } else { p })? != c.precision {
                    return Err(invalid("JP2 precision disagrees with SIZ"));
                }
            }
        }
        if self.channels.is_empty() {
            if !self.palette.is_empty() {
                return Err(invalid("JP2 palette without cmap"));
            }
            self.channels.extend((0..count).map(|source| Channel {
                source,
                column: None,
            }));
        }
        let n = self.channels.len();
        for ch in &self.channels {
            if ch.source >= count || ch.column.is_some_and(|j| j >= self.palette.len()) {
                return Err(invalid("JP2 channel out of bounds"));
            }
        }
        let mut order = [0u32; MAX_COMPONENTS];

        for &(i, kind, association) in &self.definitions {
            if i >= n {
                return Err(invalid("invalid JP2 channel definition"));
            }
            match kind {
                0 if (1..=n as u16).contains(&association) => order[i] = u32::from(association),
                0 | 65535 => {}
                1 | 2 => {
                    order[i] = u32::MAX;
                }
                _ => return Err(invalid("invalid JP2 channel type")),
            }
        }
        // Keep unspecified channels in their original relative order.
        let mut original: Vec<_> = self.channels.drain(..).enumerate().collect();
        original.sort_by_key(|(i, _)| {
            if order[*i] == 0 {
                *i as u32 + 1
            } else {
                order[*i]
            }
        });
        self.channels.extend(original.into_iter().map(|(_, ch)| ch));
        let colors = order[..n].iter().filter(|&&key| key != u32::MAX).count();
        let inferred = match colors {
            1 => JpxColorSpace::Gray,
            3 => JpxColorSpace::Rgb,
            4 => JpxColorSpace::Cmyk,
            _ => JpxColorSpace::Unknown,
        };
        let color = self.color.get_or_insert(inferred);
        let needed = match color {
            JpxColorSpace::Srgb | JpxColorSpace::Rgb | JpxColorSpace::Sycc => 3,
            JpxColorSpace::Cmyk => 4,
            _ => 1,
        };
        if colors < needed {
            return Err(invalid("too few JP2 color channels"));
        }
        Ok(())
    }

    pub(super) fn write(
        &self,
        image: super::Rect,
        tile: &Tile<'_>,
        planes: &[Vec<f64>],
        out: &mut [u8],
    ) {
        if tile.bounds.area() == 0 {
            return;
        }

        // With full-resolution 8-bit components, one source sample maps
        // to exactly one pixel. Preserve signed rounding before the bias.
        if let [ch] = self.channels.as_slice() {
            let src = tile.components[ch.source].source;
            if !self.indexed
                && ch.column.is_none()
                && src.precision.bits == 8
                && src.dx == 1
                && src.dy == 1
            {
                let w = tile.bounds.width();
                let start = (tile.bounds.y0 - image.y0) as usize * image.width()
                    + (tile.bounds.x0 - image.x0) as usize;
                for (y, row) in planes[ch.source].chunks_exact(w).enumerate() {
                    let at = start + y * image.width();
                    for (dst, v) in out[at..at + w].iter_mut().zip(row) {
                        *dst = (v.round() + 128.) as u8;
                    }
                }
                return;
            }
        }
        if !self.indexed
            && matches!(self.channels.len(), 3 | 4)
            && self.channels.iter().all(|ch| {
                let src = tile.components[ch.source].source;
                ch.column.is_none() && src.precision.bits == 8 && src.dx == 1 && src.dy == 1
            })
        {
            let [r, g, b] = [0, 1, 2].map(|i| &planes[self.channels[i].source]);
            let w = tile.bounds.width();
            let start = (tile.bounds.y0 - image.y0) as usize * image.width()
                + (tile.bounds.x0 - image.x0) as usize;
            if self.channels.len() == 4 {
                let a = &planes[self.channels[3].source];
                for y in 0..tile.bounds.height() {
                    let at = (start + y * image.width()) * 4;
                    for (x, pixel) in out[at..at + w * 4].chunks_exact_mut(4).enumerate() {
                        let i = y * w + x;
                        pixel.copy_from_slice(
                            &[r[i], g[i], b[i], a[i]].map(|v| (v.round() + 128.) as u8),
                        );
                    }
                }
                return;
            }
            for y in 0..tile.bounds.height() {
                let at = (start + y * image.width()) * 3;
                for (x, pixel) in out[at..at + w * 3].chunks_exact_mut(3).enumerate() {
                    let i = y * w + x;
                    pixel.copy_from_slice(&[r[i], g[i], b[i]].map(|v| (v.round() + 128.) as u8));
                }
            }
            return;
        }
        for (i, plane) in planes.iter().enumerate() {
            self.write_plane(image, tile, i, plane, out);
        }
    }

    pub(super) fn write_plane(
        &self,
        image: super::Rect,
        tile: &Tile<'_>,
        i: usize,
        samples: &[f64],
        out: &mut [u8],
    ) {
        let c = &tile.components[i];
        if samples.is_empty() {
            return;
        }
        for (k, ch) in self
            .channels
            .iter()
            .enumerate()
            .filter(|(_, ch)| ch.source == i)
        {
            if !self.indexed
                && ch.column.is_none()
                && c.source.precision.bits == 8
                && c.bounds == tile.bounds
                && c.source.dx == 1
                && c.source.dy == 1
            {
                let w = c.bounds.width();
                let start = (c.bounds.y0 - image.y0) as usize * image.width()
                    + (c.bounds.x0 - image.x0) as usize;
                let n = self.channels.len();
                for (y, row) in samples.chunks_exact(w).enumerate() {
                    let at = (start + y * image.width()) * n;
                    for (dst, v) in out[at..at + w * n].chunks_exact_mut(n).zip(row) {
                        dst[k] = (v.round() + 128.) as u8;
                    }
                }
                continue;
            }
            let p = c.source.precision;
            let bias = 1i64 << (p.bits - 1);
            let palette = ch.column.map(|i| &self.palette[i].values);
            let (dx, dy) = (c.source.dx, c.source.dy);
            let bounds = c.bounds;
            // Expand in reference-grid coordinates. A sample may cover the
            // left edge of the following tile when its grid is subsampled.
            for sy in bounds.y0..bounds.y1 {
                let y0 = if sy == image.y0.div_ceil(dy) {
                    image.y0
                } else {
                    sy * dy
                };
                let y1 = ((sy + 1) * dy).min(image.y1);
                for sx in bounds.x0..bounds.x1 {
                    let x0 = if sx == image.x0.div_ceil(dx) {
                        image.x0
                    } else {
                        sx * dx
                    };
                    let x1 = ((sx + 1) * dx).min(image.x1);
                    let index =
                        (sy - bounds.y0) as usize * bounds.width() + (sx - bounds.x0) as usize;
                    let sample = (samples[index].round() as i64).clamp(-bias, bias - 1);
                    let value = if self.indexed {
                        if p.signed {
                            sample.max(0) as u8
                        } else {
                            (sample + bias) as u8
                        }
                    } else if let Some(table) = palette {
                        let idx = if p.signed { sample } else { sample + bias };
                        table[idx.clamp(0, table.len() as i64 - 1) as usize]
                    } else {
                        scale(sample + bias, p.bits)
                    };
                    for y in y0..y1 {
                        let row = (y - image.y0) as usize * image.width();
                        for x in x0..x1 {
                            out[(row + (x - image.x0) as usize) * self.channels.len() + k] = value;
                        }
                    }
                }
            }
        }
    }
    pub(super) fn finish(&self, out: &mut [u8]) -> JpxColorSpace {
        let color = self.color.unwrap_or(JpxColorSpace::Unknown);
        if color != JpxColorSpace::Sycc {
            return color;
        }
        for pixel in out.chunks_exact_mut(self.channels.len()) {
            let (y, cb, cr) = (
                pixel[0] as f64,
                pixel[1] as f64 - 128.,
                pixel[2] as f64 - 128.,
            );
            pixel[0] = (y + 1.402 * cr).round() as u8;
            pixel[1] = (y - 0.344136 * cb - 0.714136 * cr).round() as u8;
            pixel[2] = (y + 1.772 * cb).round() as u8;
        }
        JpxColorSpace::Rgb
    }
}

fn scale(value: i64, bits: u8) -> u8 {
    let max = (1i64 << bits) - 1;
    ((value * 255 + max / 2) / max) as u8
}
