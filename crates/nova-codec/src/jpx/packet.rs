//! T.800 Annex B. Partition the reference grid, then read packet contributions
//! in progression order. Tier 1 sees complete codeword segments across layers.
use super::markers::{Part, Step};
use super::{Component, Limits, NovaResult, Reader, Rect, Tile, filled, invalid, limit, tier1};
use nova_core::pool;
use std::sync::OnceLock;

struct Resolution {
    r: u8,
    scale: u64,
    rect: Rect,
    pw: u64,
    ph: u64,
    bw: u64,
    bh: u64,
}

fn resolutions<'a>(c: &'a Component<'_>) -> impl Iterator<Item = Resolution> + 'a {
    let cod = c.coding;
    (0..=cod.levels).map(move |r| {
        let scale = 1u64 << (cod.levels - r);
        let precinct = cod.precincts[r as usize];
        let pw = 1u64 << (precinct & 15);
        let ph = 1u64 << (precinct >> 4);
        let shift = u8::from(r != 0);
        Resolution {
            r,
            scale,
            rect: c.bounds.scale(scale, scale),
            pw,
            ph,
            bw: (1u64 << cod.bx).min(pw >> shift),
            bh: (1u64 << cod.by).min(ph >> shift),
        }
    })
}
fn bands(r: u8) -> std::ops::RangeInclusive<u8> {
    if r == 0 { 0..=0 } else { 1..=3 }
}
fn subband(rect: Rect, orientation: u8) -> Rect {
    if orientation == 0 {
        rect
    } else {
        rect.band(orientation)
    }
}
fn counts(rect: Rect, w: u64, h: u64) -> (u64, u64) {
    if rect.area() == 0 {
        (0, 0)
    } else {
        (
            rect.x1.div_ceil(w) - rect.x0 / w,
            rect.y1.div_ceil(h) - rect.y0 / h,
        )
    }
}

// A large tile without a multiple-component transform can reuse a
// single wavelet plane. Smaller tiles benefit from block parallelism.
pub(super) fn separate_planes(tile: &Tile<'_>, reduce: u8) -> bool {
    let factor = 1u64 << reduce;
    !tile.mct && tile.bounds.scale(factor, factor).area() >= 1 << 20
}

#[derive(Default)]
struct Layout {
    precincts: u64,
    blocks: u64,
    samples: u64,
    longest: u64,
    max_block: u64,
}
impl Layout {
    fn measure(tile: &Tile<'_>, reduce: u8) -> NovaResult<Self> {
        let mut layout = Self::default();
        for c in &tile.components {
            // Only retained planes undergo synthesis. Headers and tag
            // trees below still span every resolution of the codestream.
            let factor = 1u64 << reduce;
            let bounds = c.bounds.scale(factor, factor);
            if separate_planes(tile, reduce) {
                layout.samples = layout.samples.max(bounds.area());
            } else {
                layout.samples += bounds.area();
            }
            if c.coding.levels > reduce && bounds.area() != 0 {
                layout.longest = layout
                    .longest
                    .max(bounds.width().max(bounds.height()) as u64);
            }
            for res in resolutions(c) {
                let (nx, ny) = counts(res.rect, res.pw, res.ph);
                layout.precincts += nx * ny;
                for o in bands(res.r) {
                    c.step(res.r, o)?;
                    let rect = subband(res.rect, o);
                    let (nx, ny) = counts(rect, res.bw, res.bh);
                    layout.blocks += nx * ny;
                    layout.max_block = layout
                        .max_block
                        .max(res.bw.min(rect.width() as u64) * res.bh.min(rect.height() as u64));
                }
            }
        }
        Ok(layout)
    }
    fn bytes(&self, layers: u16) -> NovaResult<usize> {
        // Includes tag-tree ancestors, contribution vectors, segment offsets,
        // one Tier-1 workspace and one scratch row/column for inverse lifting.
        let bytes = (self.samples + self.longest) * 8
            + self.max_block * 80
            + self.blocks * 256
            + self.precincts * (512 + u64::from(layers) * 8);
        usize::try_from(bytes).map_err(|_| limit())
    }
}
// Upper bound for retaining a tile through synthesis. Without BYPASS
// or TERMALL no segment-end vectors are built. Packet contributions
// consume disjoint parts of the bodies and are charged twice their size.
pub(super) fn batch_bytes(tile: &Tile<'_>, reduce: u8) -> Option<usize> {
    if separate_planes(tile, reduce) || tile.components.iter().any(|c| c.coding.style & 5 != 0) {
        return None;
    }
    let base = Layout::measure(tile, reduce)
        .ok()?
        .bytes(tile.layers)
        .ok()?;
    tile.parts.iter().try_fold(base, |n, part| {
        n.checked_add(part.body.len().checked_mul(2)?)
    })
}

pub(super) fn preflight(tile: &Tile<'_>, reduce: u8, limits: &mut Limits) -> NovaResult<()> {
    let l = Layout::measure(tile, reduce)?;
    limits.blocks = limits.blocks.checked_sub(l.blocks).ok_or_else(limit)?;
    limits.packets = limits
        .packets
        .checked_sub(l.precincts * u64::from(tile.layers))
        .ok_or_else(limit)?;
    limits.visits = limits
        .visits
        .checked_sub(l.precincts * tile.progression.len() as u64)
        .ok_or_else(limit)?;
    if l.bytes(tile.layers)? > limits.memory {
        return Err(limit());
    }
    Ok(())
}

#[derive(Clone, Copy, Default)]
struct Node {
    low: u16,
    known: bool,
}
struct Tree {
    nodes: Vec<Node>,
    width: usize,
    height: usize,
}
impl Tree {
    fn new(width: usize, height: usize) -> Self {
        let (mut w, mut h) = (width, height);
        let mut len = 1;
        while w * h > 1 {
            len += w * h;
            w = w.div_ceil(2);
            h = h.div_ceil(2);
        }
        Self {
            nodes: vec![Node::default(); len],
            width,
            height,
        }
    }
    // A node's lower bound is shared by all descendants, across packets.
    fn read(&mut self, leaf: usize, threshold: u16, bits: &mut Bits<'_>) -> NovaResult<u16> {
        let (mut w, mut h) = (self.width, self.height);
        let (mut x, mut y) = (leaf % w, leaf / w);
        let mut path = [0usize; 20]; // <= 262144 leaves, 19 levels
        let mut level = 0;
        let mut offset = 0;
        loop {
            path[level] = offset + y * w + x;
            if w * h == 1 {
                break;
            }
            offset += w * h;
            w = w.div_ceil(2);
            h = h.div_ceil(2);
            x /= 2;
            y /= 2;
            level += 1;
        }
        let mut low = 0;
        for &idx in path[..=level].iter().rev() {
            let node = &mut self.nodes[idx];
            node.low = node.low.max(low);
            while !node.known && node.low < threshold {
                if bits.bit()? {
                    node.known = true;
                } else {
                    node.low += 1;
                }
            }
            low = node.low;
            if low >= threshold {
                break;
            }
        }
        Ok(low)
    }
}

struct Bits<'a> {
    source: Reader<'a>,
    byte: u8,
    left: u8,
}
impl<'a> Bits<'a> {
    fn bit(&mut self) -> NovaResult<bool> {
        if self.left == 0 {
            self.left = if self.byte == 255 { 7 } else { 8 };
            self.byte = self.source.byte()?;
            if self.left == 7 && self.byte >= 128 {
                return Err(invalid("bad JPX packet bit stuffing"));
            }
        }
        self.left -= 1;
        Ok(self.byte & (1 << self.left) != 0)
    }
    fn value(&mut self, n: u32) -> NovaResult<u32> {
        if n > 32 {
            return Err(invalid("JPX packet field too large"));
        }
        let mut value = 0;
        for _ in 0..n {
            value = (value << 1) | u32::from(self.bit()?);
        }
        Ok(value)
    }
    fn passes(&mut self) -> NovaResult<u16> {
        if !self.bit()? {
            return Ok(1);
        }
        if !self.bit()? {
            return Ok(2);
        }
        let v = self.value(2)?;
        if v < 3 {
            return Ok(3 + v as u16);
        }
        let v = self.value(5)?;
        if v < 31 {
            return Ok(6 + v as u16);
        }
        Ok(37 + self.value(7)? as u16)
    }
    fn finish(mut self, eph: bool) -> NovaResult<Reader<'a>> {
        if self.byte == 255 && self.source.byte()? != 0 {
            return Err(invalid("bad JPX header padding"));
        }
        if eph && self.source.short()? != 0xff92 {
            return Err(invalid("missing JPX EPH"));
        }
        Ok(self.source)
    }
}

#[derive(Default)]
pub(super) struct Block {
    pub offset: usize,
    pub w: usize,
    pub h: usize,
    pub passes: u16,
    pub planes: u16,
    pub ends: Vec<usize>,
    pub bytes: Vec<u8>,
    pending: usize,
    lblock: u32,
}

// Index of the first pass in the next segment (D.4 and D.6).
pub(super) fn boundary(style: u8, pass: u16) -> u16 {
    if style & 4 != 0 {
        pass + 1
    } else if style & 1 == 0 {
        u16::MAX
    } else if pass < 10 {
        10
    } else {
        pass + if pass % 3 == 1 { 2 } else { 1 }
    }
}
impl Block {
    fn lengths(&mut self, bits: &mut Bits<'_>, style: u8, limits: &mut Limits) -> NovaResult<()> {
        let end = self.passes + bits.passes()?;
        if end > self.planes * 3 - 2 {
            return Err(invalid("too many JPX coding passes"));
        }
        while bits.bit()? {
            self.lblock += 1;
            if self.lblock > 32 {
                return Err(invalid("JPX Lblock overflow"));
            }
        }
        while self.passes < end {
            let next = boundary(style, self.passes);
            let stop = end.min(next);
            let length = bits.value(self.lblock + (stop - self.passes).ilog2())? as usize;
            self.pending = self.pending.checked_add(length).ok_or_else(limit)?;
            self.passes = stop;
            if stop == next {
                limits.charge(2 * size_of::<usize>())?;
                self.ends.push(
                    self.bytes
                        .len()
                        .checked_add(self.pending)
                        .ok_or_else(limit)?,
                );
            }
        }
        Ok(())
    }
}
struct Group {
    blocks: Vec<Block>,
    include: Tree,
    zero: Tree,
    step: Step,
    orientation: u8,
}
impl Group {
    fn build(c: &Component<'_>, res: &Resolution, area: Rect, o: u8) -> NovaResult<Option<Self>> {
        let region = subband(area, o);
        if region.area() == 0 {
            return Ok(None);
        }
        let band = subband(res.rect, o);
        let low = res.rect.band(0);
        let ox = if o & 1 != 0 { low.width() } else { 0 };
        let oy = if o & 2 != 0 { low.height() } else { 0 };
        let (nx, ny) = counts(region, res.bw, res.bh);
        let (w, h) = (nx as usize, ny as usize);
        let mut blocks = Vec::with_capacity(w * h);
        for y in 0..ny {
            for x in 0..nx {
                let cell = region.cell(
                    (region.x0 / res.bw + x) * res.bw,
                    (region.y0 / res.bh + y) * res.bh,
                    res.bw,
                    res.bh,
                );
                let col = ox + (cell.x0 - band.x0) as usize;
                let row = oy + (cell.y0 - band.y0) as usize;
                let offset = row * c.bounds.width() + col;
                blocks.push(Block {
                    offset,
                    w: cell.width(),
                    h: cell.height(),
                    lblock: 3,
                    ..Block::default()
                });
            }
        }
        Ok(Some(Self {
            blocks,
            include: Tree::new(w, h),
            zero: Tree::new(w, h),
            step: c.step(res.r, o)?,
            orientation: o,
        }))
    }
    fn header(
        &mut self,
        layer: u16,
        style: u8,
        bits: &mut Bits<'_>,
        limits: &mut Limits,
    ) -> NovaResult<()> {
        limits.work(self.blocks.len() as u64)?;
        for (i, b) in self.blocks.iter_mut().enumerate() {
            if b.passes == 0 {
                if self.include.read(i, layer + 1, bits)? > layer {
                    continue;
                }
                let zeros = self.zero.read(i, self.step.planes, bits)?;
                if zeros >= self.step.planes {
                    return Err(invalid("invalid JPX zero planes"));
                }
                b.planes = self.step.planes - zeros;
            } else if !bits.bit()? {
                continue;
            }
            b.lengths(bits, style, limits)?;
        }
        Ok(())
    }
}

struct Precinct {
    x: u64,
    y: u64,
    c: usize,
    r: u8,
    groups: Vec<Group>,
    next: u16,
}
fn precincts(tile: &Tile<'_>, count: usize) -> NovaResult<Vec<Precinct>> {
    let mut list = Vec::with_capacity(count);
    for (i, c) in tile.components.iter().enumerate() {
        for res in resolutions(c) {
            let (nx, ny) = counts(res.rect, res.pw, res.ph);
            for row in 0..ny {
                for col in 0..nx {
                    let px = (res.rect.x0 / res.pw + col) * res.pw;
                    let py = (res.rect.y0 / res.ph + row) * res.ph;
                    let rect = res.rect.cell(px, py, res.pw, res.ph);
                    let mut groups = Vec::with_capacity(if res.r == 0 { 1 } else { 3 });
                    for o in bands(res.r) {
                        if let Some(group) = Group::build(c, &res, rect, o)? {
                            groups.push(group);
                        }
                    }
                    // First precincts start at the clipped tile boundary, even
                    // when the component grid starts part way into a cell.
                    let x = if col == 0 {
                        tile.bounds.x0
                    } else {
                        px * res.scale * c.source.dx
                    };
                    let y = if row == 0 {
                        tile.bounds.y0
                    } else {
                        py * res.scale * c.source.dy
                    };
                    list.push(Precinct {
                        x,
                        y,
                        c: i,
                        r: res.r,
                        groups,
                        next: 0,
                    });
                }
            }
        }
    }
    Ok(list)
}

type Packet = (u32, u16);
fn schedule(tile: &Tile<'_>, list: &mut [Precinct]) -> NovaResult<Vec<Packet>> {
    let mut packets = Vec::with_capacity(list.len() * tile.layers as usize);
    for p in &tile.progression {
        if p.layers > tile.layers {
            return Err(invalid("JPX POC layer out of range"));
        }
        let start = packets.len();
        for (i, q) in list.iter_mut().enumerate() {
            if (p.r0..p.r1).contains(&q.r) && (p.c0..p.c1).contains(&(q.c as u8)) {
                packets.extend((q.next..p.layers).map(|l| (i as u32, l)));
                q.next = q.next.max(p.layers);
            }
        }
        packets[start..].sort_unstable_by_key(|&(i, l)| {
            let q = &list[i as usize];
            let (l, r, c, y, x) = (u64::from(l), u64::from(q.r), q.c as u64, q.y, q.x);
            match p.order {
                0 => [l, r, c, y, x],
                1 => [r, l, c, y, x],
                2 => [r, y, x, c, l],
                3 => [y, x, c, r, l],
                _ => [c, y, x, r, l],
            }
        });
    }
    Ok(packets)
}

fn read_part(
    tile: &Tile<'_>,
    part: &Part<'_>,
    reduce: u8,
    list: &mut [Precinct],
    packets: &mut std::slice::Iter<'_, Packet>,
    limits: &mut Limits,
) -> NovaResult<()> {
    let mut body = Reader(part.body);
    let mut headers = part.packed.as_deref().map(Reader);
    while !headers.unwrap_or(body).0.is_empty() {
        let &(index, layer) = packets
            .next()
            .ok_or_else(|| invalid("too many JPX packets"))?;
        let q = &mut list[index as usize];
        if tile.flags & 2 != 0 && body.0.starts_with(&[0xff, 0x91]) {
            body.take(2)?;
            if body.short()? != 4 {
                return Err(invalid("invalid JPX SOP"));
            }
            body.short()?;
        }
        let mut bits = Bits {
            source: headers.unwrap_or(body),
            byte: 0,
            left: 0,
        };
        let included = bits.bit()?;
        if included {
            for group in &mut q.groups {
                group.header(layer, tile.components[q.c].coding.style, &mut bits, limits)?;
            }
        }
        let next = bits.finish(tile.flags & 4 != 0)?;
        if headers.is_some() {
            headers = Some(next);
        } else {
            body = next;
        }
        if included {
            for b in q.groups.iter_mut().flat_map(|g| &mut g.blocks) {
                if b.pending != 0 {
                    let bytes = body.take(b.pending)?;
                    if q.r <= tile.components[q.c].coding.levels - reduce {
                        limits.charge(b.pending.checked_mul(2).ok_or_else(limit)?)?;
                        b.bytes.try_reserve(b.pending).map_err(|_| limit())?;
                        b.bytes.extend_from_slice(bytes);
                    }
                    b.pending = 0;
                }
            }
        }
    }
    body.done()
}

pub(super) struct Prepared {
    list: Vec<Precinct>,
    work: u64,
    count: usize,
    samples: usize,
    workspace: usize,
}

pub(super) fn prepare(
    tile: &mut Tile<'_>,
    reduce: u8,
    limits: &mut Limits,
) -> NovaResult<Prepared> {
    let layout = Layout::measure(tile, reduce)?;
    limits.charge(layout.bytes(tile.layers)?)?;
    let mut list = precincts(tile, layout.precincts as usize)?;
    let schedule = schedule(tile, &mut list)?;
    let mut packets = schedule.iter();
    for part in &tile.parts {
        read_part(tile, part, reduce, &mut list, &mut packets, limits)?;
    }
    // Keep the original progression, precincts and tag trees through the
    // last packet. Only the synthesis grid and retained block strides
    // change. Subband positions and quantizers at a given r stay fixed.
    if reduce != 0 {
        let factor = 1u64 << reduce;
        let stride = tile.bounds.width();
        tile.bounds = tile.bounds.scale(factor, factor);
        for c in &mut tile.components {
            c.bounds = tile.bounds;
            c.coding.levels -= reduce;
        }
        list.retain(|q| q.r <= tile.components[q.c].coding.levels);
        for b in list
            .iter_mut()
            .flat_map(|q| &mut q.groups)
            .flat_map(|g| &mut g.blocks)
        {
            b.offset = b.offset / stride * tile.bounds.width() + b.offset % stride;
        }
    }
    // Precharge every pass in codestream order. Workers have no access
    // to the shared budget or destination planes. Use the serial path
    // when the additional bounded scratch space would exceed the budget.
    let before = limits.operations;
    let mut count = 0usize;
    let mut samples = 0usize;
    let mut workspace = 0usize;
    for q in &list {
        for b in q
            .groups
            .iter()
            .flat_map(|g| &g.blocks)
            .filter(|b| b.passes != 0)
        {
            limits.work((b.w * b.h) as u64 * u64::from(b.passes))?;
            samples += b.w * b.h;
            workspace = workspace.max(tier1::workspace(b));
            count += 1;
        }
    }
    Ok(Prepared {
        list,
        work: before - limits.operations,
        count,
        samples,
        workspace,
    })
}

/// Synthesize independent components in turn, writing each to its
/// output channels before recycling the plane. Omitted packets are zero.
pub(super) fn reconstruct_separately(
    tile: &Tile<'_>,
    prepared: Prepared,
    mut write: impl FnMut(usize, &[f64]),
) -> NovaResult<()> {
    let mut plane = Vec::new();
    for (i, c) in tile.components.iter().enumerate() {
        plane.clear();
        let size = c.bounds.area() as usize;
        plane.try_reserve_exact(size).map_err(|_| limit())?;
        plane.resize(size, 0.);
        let mut populated = false;
        for q in prepared.list.iter().filter(|q| q.c == i) {
            for g in &q.groups {
                for b in g.blocks.iter().filter(|b| b.passes != 0) {
                    populated = true;
                    tier1::decode(
                        b,
                        g.orientation,
                        g.step,
                        c.coding.style,
                        &mut plane,
                        c.bounds.width(),
                        b.offset,
                    )?;
                }
            }
        }
        if populated {
            super::wavelet::inverse(&mut plane, c)?;
        }
        write(i, &plane);
    }
    Ok(())
}

// A tile in a batch owns its worker and decodes directly into its planes.
// A standalone tile can spend remaining memory on independent block jobs.
pub(super) fn reconstruct(
    tile: &Tile<'_>,
    prepared: Prepared,
    limits: Option<&mut Limits>,
) -> NovaResult<Vec<Vec<f64>>> {
    let Prepared {
        list,
        work,
        count,
        samples,
        workspace,
    } = prepared;
    // B.11 permits omitted trailing packets. Untouched coefficients are zero.
    let mut planes: Vec<_> = tile
        .components
        .iter()
        .map(|c| filled(c.bounds.area() as usize, 0.))
        .collect::<NovaResult<_>>()?;
    struct Job<'a> {
        c: usize,
        group: &'a Group,
        block: &'a Block,
        result: OnceLock<NovaResult<Vec<f64>>>,
    }
    let threads = if limits.is_some() && work >= 100_000 && count >= 4 {
        pool::default_threads().min(8).min(count)
    } else {
        1
    };
    let extra = (samples as u64) * 8
        + (count * size_of::<Job>()) as u64
        + ((threads - 1) * workspace) as u64;
    let parallel = threads > 1 && limits.as_ref().is_some_and(|l| extra <= l.memory as u64);
    let mut jobs = Vec::new();
    if parallel {
        limits.ok_or_else(limit)?.charge(extra as usize)?;
        jobs.try_reserve_exact(count).map_err(|_| limit())?;
    }
    for q in &list {
        let c = &tile.components[q.c];
        for g in &q.groups {
            for b in g.blocks.iter().filter(|b| b.passes != 0) {
                if parallel {
                    jobs.push(Job {
                        c: q.c,
                        group: g,
                        block: b,
                        result: OnceLock::new(),
                    });
                } else {
                    tier1::decode(
                        b,
                        g.orientation,
                        g.step,
                        c.coding.style,
                        &mut planes[q.c],
                        c.bounds.width(),
                        b.offset,
                    )?;
                }
            }
        }
    }
    pool::par_for_range(jobs.len(), threads, |i| {
        let job = &jobs[i];
        let (b, g) = (job.block, job.group);
        job.result.get_or_init(|| {
            let mut out = filled(b.w * b.h, 0.)?;
            tier1::decode(
                b,
                g.orientation,
                g.step,
                tile.components[job.c].coding.style,
                &mut out,
                b.w,
                0,
            )?;
            Ok(out)
        });
    });
    for job in jobs {
        let b = job.block;
        let stride = tile.components[job.c].bounds.width();
        let data = job.result.into_inner().ok_or_else(limit)??;
        for (row, src) in data.chunks_exact(b.w).enumerate() {
            let at = b.offset + row * stride;
            planes[job.c][at..at + b.w].copy_from_slice(src);
        }
    }
    Ok(planes)
}
