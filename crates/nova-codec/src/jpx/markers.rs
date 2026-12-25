//! Codestream headers, marker precedence and reference grids (Annexes A, B).
use super::{Limits, MAX_COMPONENTS, MAX_TILES, NovaResult, Reader, invalid};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Precision {
    pub bits: u8,
    pub signed: bool,
}
impl Precision {
    pub(super) fn new(p: u8) -> NovaResult<Self> {
        let bits = (p & 127) + 1;
        if bits > 38 {
            return Err(invalid("invalid JPX precision"));
        }
        Ok(Self {
            bits,
            signed: p & 128 != 0,
        })
    }
}

// Grid fields come from u32. Widen before computing endpoints, precinct
// positions, aligned cell boundaries and differences at nonzero origins.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Rect {
    pub x0: u64,
    pub y0: u64,
    pub x1: u64,
    pub y1: u64,
}
impl Rect {
    pub(super) fn width(self) -> usize {
        (self.x1 - self.x0) as usize
    }
    pub(super) fn height(self) -> usize {
        (self.y1 - self.y0) as usize
    }
    pub(super) fn area(self) -> u64 {
        (self.x1 - self.x0) * (self.y1 - self.y0)
    }
    pub(super) fn scale(self, x: u64, y: u64) -> Self {
        Self {
            x0: self.x0.div_ceil(x),
            x1: self.x1.div_ceil(x),
            y0: self.y0.div_ceil(y),
            y1: self.y1.div_ceil(y),
        }
    }
    pub(super) fn band(self, orientation: u8) -> Self {
        let x = u64::from(orientation & 1 == 0);
        let y = u64::from(orientation & 2 == 0);
        Self {
            x0: (self.x0 + x) / 2,
            x1: (self.x1 + x) / 2,
            y0: (self.y0 + y) / 2,
            y1: (self.y1 + y) / 2,
        }
    }
    pub(super) fn cell(self, x: u64, y: u64, dx: u64, dy: u64) -> Self {
        Self {
            x0: self.x0.max(x),
            y0: self.y0.max(y),
            x1: self.x1.min(x + dx),
            y1: self.y1.min(y + dy),
        }
    }
}
#[derive(Clone, Copy)]
pub(super) struct Source {
    pub precision: Precision,
    pub dx: u64,
    pub dy: u64,
}
pub(super) struct Grid {
    pub image: Rect,
    pub components: Vec<Source>,
    tx: u64,
    ty: u64,
    tw: u64,
    th: u64,
    cols: u64,
    count: usize,
}
impl Grid {
    fn tile(&self, i: usize) -> Rect {
        let x = self.tx + (i as u64 % self.cols) * self.tw;
        let y = self.ty + (i as u64 / self.cols) * self.th;
        self.image.cell(x, y, self.tw, self.th)
    }
}

impl<'a> Reader<'a> {
    fn marker(&mut self) -> NovaResult<u8> {
        if self.byte()? != 0xff {
            return Err(invalid("expected JPX marker"));
        }
        let mut code = self.byte()?;
        while code == 0xff {
            code = self.byte()?;
        }
        if code == 0x51 {
            return Err(invalid("duplicate JPX SIZ"));
        }
        Ok(code)
    }
    fn segment(&mut self) -> NovaResult<Self> {
        let n = self
            .short()?
            .checked_sub(2)
            .ok_or_else(|| invalid("invalid JPX marker length"))?;
        Ok(Self(self.take(n as usize)?))
    }
    fn coordinate(&mut self) -> NovaResult<u64> {
        Ok(self.word()? as u64)
    }
}

pub(super) fn size(input: &mut Reader<'_>) -> NovaResult<Grid> {
    if input.take(4)? != [0xff, 0x4f, 0xff, 0x51] {
        return Err(invalid("missing JPX SOC/SIZ"));
    }
    let mut b = input.segment()?;
    let _capabilities = b.short()?;
    let image = Rect {
        x1: b.coordinate()?,
        y1: b.coordinate()?,
        x0: b.coordinate()?,
        y0: b.coordinate()?,
    };
    let (tw, th, tx, ty) = (
        b.coordinate()?,
        b.coordinate()?,
        b.coordinate()?,
        b.coordinate()?,
    );
    if image.x0 >= image.x1
        || image.y0 >= image.y1
        || tx > image.x0
        || ty > image.y0
        || tw == 0
        || th == 0
        || tx + tw <= image.x0
        || ty + th <= image.y0
    {
        return Err(invalid("invalid JPX image or tile grid"));
    }
    let cols = (image.x1 - tx).div_ceil(tw);
    let count = cols * (image.y1 - ty).div_ceil(th);
    if count > MAX_TILES as u64 {
        return Err(invalid("too many JPX tiles"));
    }
    let n = b.short()? as usize;
    if !(1..=MAX_COMPONENTS).contains(&n) {
        return Err(invalid("invalid JPX component count"));
    }
    let mut components = Vec::with_capacity(n);
    for _ in 0..n {
        let precision = Precision::new(b.byte()?)?;
        let (dx, dy) = (u64::from(b.byte()?), u64::from(b.byte()?));
        if dx == 0 || dy == 0 || image.scale(dx, dy).area() == 0 {
            return Err(invalid("empty JPX component"));
        }
        components.push(Source { precision, dx, dy });
    }
    b.done()?;
    Ok(Grid {
        image,
        components,
        tx,
        ty,
        tw,
        th,
        cols,
        count: count as usize,
    })
}

#[derive(Clone, Copy)]
pub(super) struct Coding {
    pub levels: u8,
    pub bx: u8,
    pub by: u8,
    pub style: u8,
    pub reversible: bool,
    pub precincts: [u8; 33],
}
impl Coding {
    fn read(b: &mut Reader<'_>, custom: bool) -> NovaResult<Self> {
        let (levels, x, y, style, transform) =
            (b.byte()?, b.byte()?, b.byte()?, b.byte()?, b.byte()?);
        if levels > 32 || x > 8 || y > 8 || x + y > 8 || style > 63 || transform > 1 {
            return Err(invalid("invalid JPX coding parameters"));
        }
        let mut precincts = [0xff; 33];
        if custom {
            for r in 0..=levels {
                let v = b.byte()?;
                if r > 0 && (v & 15 == 0 || v >> 4 == 0) {
                    return Err(invalid("invalid JPX precinct size"));
                }
                precincts[r as usize] = v;
            }
        }
        Ok(Self {
            levels,
            bx: x + 2,
            by: y + 2,
            style,
            reversible: transform == 1,
            precincts,
        })
    }
}
#[derive(Clone, Copy)]
struct DefaultCoding {
    coding: Coding,
    order: u8,
    layers: u16,
    mct: bool,
    flags: u8,
}

#[derive(Clone, Copy)]
struct Quant<'a> {
    mode: u8,
    guard: u8,
    values: &'a [u8],
}
impl<'a> Quant<'a> {
    fn read(b: &mut Reader<'a>) -> NovaResult<Self> {
        let flags = b.byte()?;
        let mode = flags & 31;
        let values = b.take(b.0.len())?;
        let len = values.len();
        if !match mode {
            0 => (1..=97).contains(&len) && len % 3 == 1,
            1 => len == 2,
            2 => (2..=194).contains(&len) && len % 6 == 2,
            _ => false,
        } {
            return Err(invalid("bad JPX quantization table"));
        }
        Ok(Self {
            mode,
            guard: flags >> 5,
            values,
        })
    }
}

#[derive(Clone, Copy)]
pub(super) struct Step {
    pub planes: u16,
    pub delta: f64,
    pub roi: u8,
    pub reversible: bool,
}
pub(super) struct Component<'a> {
    pub bounds: Rect,
    pub source: Source,
    pub coding: Coding,
    quant: Quant<'a>,
    roi: u8,
}
impl Component<'_> {
    pub(super) fn step(&self, r: u8, orientation: u8) -> NovaResult<Step> {
        let q = self.quant;
        let index = if r == 0 {
            0
        } else {
            3 * (r - 1) as usize + orientation as usize
        };
        let missing = || invalid("missing JPX subband quantization");
        let (exp, mantissa) = if q.mode == 0 {
            (*q.values.get(index).ok_or_else(missing)? >> 3, 0)
        } else {
            let offset = if q.mode == 1 { 0 } else { 2 * index };
            let pair = q.values.get(offset..offset + 2).ok_or_else(missing)?;
            let raw = u16::from_be_bytes([pair[0], pair[1]]);
            let reduction = if q.mode == 1 { r.saturating_sub(1) } else { 0 };
            (((raw >> 11) as u8).saturating_sub(reduction), raw & 2047)
        };
        let planes = (u16::from(exp) + u16::from(q.guard)).saturating_sub(1) + u16::from(self.roi);
        let gain = orientation.count_ones() as i32;
        let range = i32::from(self.source.precision.bits) + gain;
        let delta = if self.coding.reversible {
            1.0
        } else {
            2f64.powi(range - i32::from(exp)) * (1.0 + f64::from(mantissa) / 2048.0)
        };
        Ok(Step {
            planes,
            delta,
            roi: self.roi,
            reversible: self.coding.reversible,
        })
    }
}

#[derive(Clone, Copy)]
pub(super) struct Progression {
    pub r0: u8,
    pub c0: u8,
    pub layers: u16,
    pub r1: u8,
    pub c1: u8,
    pub order: u8,
}
pub(super) struct Part<'a> {
    pub body: &'a [u8],
    pub packed: Option<Vec<u8>>,
}
pub(super) struct Tile<'a> {
    pub bounds: Rect,
    pub components: Vec<Component<'a>>,
    pub mct: bool,
    pub flags: u8,
    pub layers: u16,
    pub progression: Vec<Progression>,
    pub parts: Vec<Part<'a>>,
    total: u8,
}

#[derive(Default)]
struct Params<'a> {
    cod: Option<DefaultCoding>,
    coc: [Option<Coding>; MAX_COMPONENTS],
    qcd: Option<Quant<'a>>,
    qcc: [Option<Quant<'a>>; MAX_COMPONENTS],
    roi: [Option<u8>; MAX_COMPONENTS],
    poc: Vec<Progression>,
    packed: Option<Vec<u8>>,
    packed_index: u16,
    plm_remaining: usize,
}
fn once<T>(slot: &mut Option<T>, value: T) -> NovaResult<()> {
    if slot.replace(value).is_some() {
        return Err(invalid("duplicate JPX coding marker"));
    }
    Ok(())
}

impl<'a> Params<'a> {
    fn read(
        &mut self,
        code: u8,
        mut b: Reader<'a>,
        n: usize,
        main: bool,
        limits: &mut Limits,
    ) -> NovaResult<()> {
        let i = if matches!(code, 0x53 | 0x5d | 0x5e) {
            let i = b.byte()? as usize;
            if i >= n {
                return Err(invalid("JPX component index out of bounds"));
            }
            i
        } else {
            0
        };
        match code {
            0x52 => {
                let (flags, order, layers, mct) = (b.byte()?, b.byte()?, b.short()?, b.byte()?);
                if flags > 7 || order > 4 || layers == 0 || mct > 1 || (mct == 1 && n < 3) {
                    return Err(invalid("invalid JPX COD"));
                }
                let coding = Coding::read(&mut b, flags & 1 != 0)?;
                once(
                    &mut self.cod,
                    DefaultCoding {
                        coding,
                        order,
                        layers,
                        mct: mct != 0,
                        flags,
                    },
                )?;
            }
            0x53 => {
                let flags = b.byte()?;
                if flags > 1 {
                    return Err(invalid("invalid JPX COC"));
                }
                once(&mut self.coc[i], Coding::read(&mut b, flags == 1)?)?;
            }
            0x5c => once(&mut self.qcd, Quant::read(&mut b)?)?,
            0x5d => once(&mut self.qcc[i], Quant::read(&mut b)?)?,
            0x5e => {
                if b.byte()? != 0 {
                    return Err(invalid("unsupported JPX ROI style"));
                }
                once(&mut self.roi[i], b.byte()?)?;
            }
            0x5f => {
                if !self.poc.is_empty() || b.0.is_empty() {
                    return Err(invalid("invalid JPX POC"));
                }
                limits.charge(b.0.len() * 2)?;
                while !b.0.is_empty() {
                    let p = Progression {
                        r0: b.byte()?,
                        c0: b.byte()?,
                        layers: b.short()?,
                        r1: b.byte()?,
                        c1: b.byte()?,
                        order: b.byte()?,
                    };
                    if p.r0 >= p.r1
                        || p.r1 > 33
                        || p.c0 >= p.c1
                        || p.c1 as usize > n
                        || p.layers == 0
                        || p.order > 4
                    {
                        return Err(invalid("invalid JPX progression"));
                    }
                    self.poc.push(p);
                }
            }
            0x60 | 0x61 if main == (code == 0x60) => {
                if u16::from(b.byte()?) != self.packed_index {
                    return Err(invalid("out of order JPX packed headers"));
                }
                self.packed_index += 1;
                limits.charge(2 * b.0.len())?;
                self.packed
                    .get_or_insert_with(Vec::new)
                    .extend_from_slice(b.take(b.0.len())?);
            }
            // Optional length indexes are redundant for sequential decoding.
            0x55 if main => {
                b.byte()?;
                let style = b.byte()?;
                let index = (style >> 4) & 3;
                let stride = index + if style & 64 != 0 { 4 } else { 2 };
                if index == 3 || style & 0x8f != 0 || !b.0.len().is_multiple_of(stride as usize) {
                    return Err(invalid("bad JPX TLM"));
                }
                return Ok(());
            }
            0x57 if main => {
                b.byte()?;
                while !b.0.is_empty() {
                    if self.plm_remaining == 0 {
                        self.plm_remaining = b.byte()? as usize;
                    }
                    // A tile-part's length list can continue in another PLM.
                    let len = self.plm_remaining.min(b.0.len());
                    let lengths = b.take(len)?;
                    if lengths.last().is_some_and(|&last| last >= 128) {
                        return Err(invalid("incomplete JPX PLM packet length"));
                    }
                    self.plm_remaining -= len;
                }
            }
            0x58 if !main => {
                b.byte()?;
                if b.0.last().is_none_or(|&last| last >= 128) {
                    return Err(invalid("incomplete JPX PLT packet length"));
                }
                return Ok(());
            }
            0x63 if main => {
                b.take(4 * n)?;
            }
            0x64 => {
                b.short()?;
                return Ok(());
            }
            _ => return Err(invalid("unexpected JPX marker")),
        }
        b.done()
    }

    fn tile(
        &self,
        local: &mut Self,
        grid: &Grid,
        id: usize,
        limits: &mut Limits,
    ) -> NovaResult<Tile<'a>> {
        let base = self.cod.ok_or_else(|| invalid("missing JPX COD"))?;
        let qcd = self.qcd.ok_or_else(|| invalid("missing JPX QCD"))?;
        let cod = local.cod.unwrap_or(base);
        let bounds = grid.tile(id);
        let n = grid.components.len();
        limits.charge(n * size_of::<Component>())?;
        let mut components = Vec::with_capacity(n);
        for (i, &source) in grid.components.iter().enumerate() {
            let coding = local.coc[i]
                .or(local.cod.map(|d| d.coding))
                .or(self.coc[i])
                .unwrap_or(base.coding);
            let quant = local.qcc[i].or(local.qcd).or(self.qcc[i]).unwrap_or(qcd);
            let roi = local.roi[i].or(self.roi[i]).unwrap_or(0);
            let rect = bounds.scale(source.dx, source.dy);
            components.push(Component {
                bounds: rect,
                source,
                coding,
                quant,
                roi,
            });
        }
        if cod.mct
            && components[1..3].iter().any(|c| {
                let first = &components[0];
                first.source.dx != c.source.dx
                    || first.source.dy != c.source.dy
                    || first.coding.reversible != c.coding.reversible
            })
        {
            return Err(invalid("incompatible JPX MCT components"));
        }
        let progression = if !local.poc.is_empty() {
            std::mem::take(&mut local.poc)
        } else if !self.poc.is_empty() {
            limits.charge(self.poc.len() * size_of::<Progression>())?;
            self.poc.clone()
        } else {
            vec![Progression {
                r0: 0,
                c0: 0,
                r1: 33,
                c1: n as u8,
                layers: cod.layers,
                order: cod.order,
            }]
        };
        Ok(Tile {
            bounds,
            components,
            mct: cod.mct,
            flags: cod.flags,
            layers: cod.layers,
            progression,
            parts: Vec::new(),
            total: 0,
        })
    }
}

pub(super) fn headers<'a>(
    mut data: Reader<'a>,
    grid: &Grid,
    limits: &mut Limits,
) -> NovaResult<Vec<Tile<'a>>> {
    let n = grid.components.len();
    let mut main = Params::default();
    let mut code = data.marker()?;
    while code != 0x90 {
        if matches!(code, 0x4f | 0x93 | 0xd9) {
            return Err(invalid("missing JPX tile"));
        }
        if !(0x30..=0x3f).contains(&code) {
            main.read(code, data.segment()?, n, true, limits)?;
        }
        code = data.marker()?;
    }
    if main.plm_remaining != 0 {
        return Err(invalid("short JPX PLM list"));
    }
    let mut ppm = main.packed.as_deref().map(Reader);
    limits.charge(grid.count * size_of::<Tile>() * 2)?;
    let mut tiles: Vec<Option<Tile>> = (0..grid.count).map(|_| None).collect();
    while code == 0x90 {
        let mut sot = data.segment()?;
        let (id, len, part, total) = (
            sot.short()? as usize,
            sot.word()? as usize,
            sot.byte()?,
            sot.byte()?,
        );
        sot.done()?;
        if id >= grid.count || (total != 0 && part > total) || part == 255 {
            return Err(invalid("invalid JPX tile-part index"));
        }
        // Psot includes the 12-byte SOT. Zero denotes the last tile-part.
        let remaining = if len == 0 {
            data.0.len().checked_sub(2)
        } else {
            len.checked_sub(12)
        }
        .ok_or_else(|| invalid("short JPX tile-part"))?;
        let mut body = Reader(data.take(remaining)?);
        let mut local = Params::default();
        loop {
            let tag = body.marker()?;
            if tag == 0x93 {
                break;
            }
            if part != 0 && matches!(tag, 0x52 | 0x53 | 0x5c..=0x5e) {
                return Err(invalid("late JPX coding marker"));
            }
            if !(0x30..=0x3f).contains(&tag) {
                local.read(tag, body.segment()?, n, false, limits)?;
            }
        }
        if part == 0 {
            if tiles[id].is_some() {
                return Err(invalid("duplicate JPX tile-part"));
            }
            tiles[id] = Some(main.tile(&mut local, grid, id, limits)?);
        }
        let t = tiles[id]
            .as_mut()
            .ok_or_else(|| invalid("missing JPX first tile-part"))?;
        if part as usize != t.parts.len() || (t.total != 0 && total != 0 && total != t.total) {
            return Err(invalid("out of order JPX tile-part"));
        }
        // Some encoders put the final zero-based index in TNsot.
        // Accept that last part only after a contiguous sequence with
        // the same declared total. Still require the exact count at EOC.
        let declared = t.total.max(total);
        if declared != 0 && part >= declared && !(part == declared && total == t.total) {
            return Err(invalid("invalid JPX tile-part index"));
        }
        t.total = declared;
        if !local.poc.is_empty() {
            limits.charge(local.poc.len() * size_of::<Progression>())?;
            t.progression.extend(local.poc);
        }
        let packed = if let Some(source) = &mut ppm {
            if local.packed.is_some() {
                return Err(invalid("JPX PPM and PPT together"));
            }
            let count = source.word()? as usize;
            limits.charge(count)?;
            Some(source.take(count)?.to_vec())
        } else {
            local.packed
        };
        limits.charge(4 * size_of::<Part>())?;
        t.parts.push(Part {
            body: body.0,
            packed,
        });
        code = data.marker()?;
    }
    if code != 0xd9 {
        return Err(invalid("missing JPX EOC"));
    }
    if let Some(headers) = ppm {
        headers.done()?;
    }
    tiles
        .into_iter()
        .map(|t| {
            t.filter(|t| {
                t.total == 0 || (t.total as usize..=t.total as usize + 1).contains(&t.parts.len())
            })
            .ok_or_else(|| invalid("incomplete JPX tile sequence"))
        })
        .collect()
}
