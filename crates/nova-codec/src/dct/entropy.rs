//! T.81 Annexes C, F and G. The MCU grid drives decoding, including
//! blocks for which a previous EOB run supplies all entropy information.
use super::{Block, Frame, Reader, Tables};
use crate::{NovaResult, invalid, limit};

const LOOK: usize = 11;
pub(super) struct Huffman {
    // Low nibbles: code length and complete coefficient length. Next
    // byte: symbol. High half: signed amplitude for a complete entry.
    fast: Box<[u32; 1 << LOOK]>,
    zero: Option<(u64, u8)>,
    ranges: [(u32, usize); 16],
    symbols: Vec<u8>,
}

impl Huffman {
    pub(super) fn read(s: &mut Reader<'_>) -> NovaResult<Self> {
        let mut count = [0; 16];
        count.copy_from_slice(s.take(16)?);
        let mut free = 1i32;
        let mut n = 0;
        for c in count {
            free = 2 * free - i32::from(c);
            n += c as usize;
            // All-ones code reserved for fill.
            if free <= 0 || n > 256 {
                return Err(invalid("oversubscribed JPEG Huffman table"));
            }
        }
        let symbols = s.take(n)?.to_vec();
        let mut fast = Box::new([0; 1 << LOOK]);
        let mut base = 0;
        let mut zero = None;
        let mut syms = symbols.iter();
        for (i, &number) in count[..LOOK].iter().enumerate() {
            let len = i + 1;
            let span = 1 << (LOOK - len);
            for &symbol in syms.by_ref().take(number as usize) {
                if symbol == 0 {
                    zero = Some(((base as u64) << (64 - LOOK), len as u8));
                }
                let size = usize::from(symbol & 15);
                for (tail, entry) in fast[base..base + span].iter_mut().enumerate() {
                    *entry = len as u32 | u32::from(symbol) << 8;
                    if size != 0 && len + size <= LOOK {
                        let value = tail >> (LOOK - len - size);
                        let signed = if value < 1 << (size - 1) {
                            value as i32 + 1 - (1 << size)
                        } else {
                            value as i32
                        };
                        *entry |= (signed as u32) << 16 | ((len + size) as u32) << 4;
                    }
                }
                base += span;
            }
        }
        let mut code = 0u32;
        let mut offset = 0usize;
        let ranges = std::array::from_fn(|i| {
            code = 2 * code + u32::from(count[i]);
            offset += count[i] as usize;
            (code << (15 - i), offset)
        });
        Ok(Self {
            zero,
            ranges,
            symbols,
            fast,
        })
    }
}

#[inline]
fn has_ff(word: u64) -> bool {
    (!word).wrapping_sub(0x0101_0101_0101_0101) & word & 0x8080_8080_8080_8080 != 0
}

struct Bits<'a, 'b> {
    reader: &'a mut Reader<'b>,
    buffer: u64,
    left: u8,
}
impl<'b> Bits<'_, 'b> {
    // Bits are left justified. Never speculate past an unstuffed FF.
    #[inline]
    fn refill(&mut self) {
        let bytes = self.reader.0;
        if let Some(word) = bytes.first_chunk::<8>() {
            let word = u64::from_be_bytes(*word);
            if !has_ff(word) {
                // Commit only whole bytes. The unused low bits overlap the
                // next input byte, so they can be ORed again on refill.
                self.buffer |= word >> self.left;
                let n = (64 - self.left) / 8;
                self.left += n * 8;
                self.reader.0 = &bytes[usize::from(n)..];
                return;
            }
        }
        self.refill_stuffed();
    }

    // Keep the byte-at-a-time path out of every inlined Huffman
    // lookup. When a word contains FF, fill the reservoir through any
    // stuffed bytes so that we don't keep rescanning the same word.
    #[inline(never)]
    fn refill_stuffed(&mut self) {
        while self.left <= 56 {
            let Some((&byte, tail)) = self.reader.0.split_first() else {
                break;
            };
            self.reader.0 = if byte == 255 {
                let Some(rest) = tail.strip_prefix(&[0]) else {
                    break;
                };
                rest
            } else {
                tail
            };
            self.buffer |= u64::from(byte) << (56 - self.left);
            self.left += 8;
        }
    }
    // Return prefetched whole bytes (possibly stuffed) at a scan boundary.
    fn finish(&mut self, input: &'b [u8]) {
        let mut pos = input.len() - self.reader.0.len();
        for _ in 0..self.left / 8 {
            pos -= 1;
            if pos > 0 && input[pos] == 0 && input[pos - 1] == 255 {
                pos -= 1;
            }
        }
        self.left = 0;
        self.buffer = 0;
        self.reader.0 = &input[pos..];
    }
    #[inline]
    fn drop_bits(&mut self, n: u8) {
        self.left -= n;
        self.buffer <<= n;
    }
    fn bit(&mut self) -> NovaResult<i32> {
        self.take(1)
    }
    #[inline]
    fn take(&mut self, n: u8) -> NovaResult<i32> {
        if n == 0 {
            return Ok(0);
        }
        if self.left < n {
            self.refill();
            if self.left < n {
                return Err(invalid("early JPEG marker"));
            }
        }
        let value = (self.buffer >> (64 - n)) as i32;
        self.drop_bits(n);
        Ok(value)
    }
    fn signed(&mut self, n: u8) -> NovaResult<i32> {
        if n == 0 {
            return Ok(0);
        }
        let value = self.take(n)?;
        Ok(if value < 1 << (n - 1) {
            value + 1 - (1 << n)
        } else {
            value
        })
    }
    #[inline]
    fn lookup(&mut self, table: &Huffman) -> u32 {
        if self.left < LOOK as u8 {
            self.refill();
        }
        table.fast[(self.buffer >> (64 - LOOK)) as usize]
    }
    #[inline]
    fn symbol(&mut self, table: Option<&Huffman>) -> NovaResult<u8> {
        let table = table.ok_or_else(|| invalid("missing JPEG Huffman table"))?;
        let entry = self.lookup(table);
        let len = entry as u8 & 15;
        if len != 0 && len <= self.left {
            self.drop_bits(len);
            return Ok((entry >> 8) as u8);
        }
        self.long_symbol(table)
    }
    #[cold]
    fn long_symbol(&mut self, table: &Huffman) -> NovaResult<u8> {
        if self.left < 16 {
            self.refill();
        }
        let prefix = (self.buffer >> 48) as u32;
        // A missing LUT entry means no shorter code matched. A partial
        // prefix at a marker can only succeed if it is already complete.
        for i in LOOK..16 {
            let (limit, end) = table.ranges[i];
            if prefix < limit && self.left > i as u8 {
                let distance = (limit >> (15 - i)) - (prefix >> (15 - i));
                self.drop_bits(i as u8 + 1);
                return Ok(table.symbols[end - distance as usize]);
            }
        }
        Err(invalid("invalid JPEG Huffman code"))
    }
}

struct Band {
    start: usize,
    end: usize,
    high: u8,
    low: u8,
    precision: u8,
}
#[derive(Clone)]
struct Channel<'a> {
    index: usize,
    dc: Option<&'a Huffman>,
    ac: Option<&'a Huffman>,
    predictor: i32,
    repeat: (u64, u64, u8),
}

impl Frame {
    // Entropy predictors are serial, but reconstruction can start as soon
    // as a few MCU rows arrive. Buffers circulate between this producer
    // and a bounded set of workers. Row-aligned restart intervals can
    // also distribute the entropy work.
    fn pipeline(
        &self,
        r: &mut Reader<'_>,
        channels: &mut [Channel<'_>],
        band: &Band,
        interval_rows: usize,
        convert: bool,
    ) -> NovaResult<Option<super::DecodedJpeg>> {
        use std::sync::{Mutex, mpsc};
        let workers = nova_core::pool::default_threads()
            .min(8)
            .saturating_sub(1)
            .min(2 + self.width * self.height / 150_000);
        if workers == 0 {
            return Ok(None);
        }
        let rows = (self.mcus_y / 32).clamp(1, 4);
        let count = channels.len();
        let blocks = self.mcus_x * (self.max_h * self.max_v + count - 1);
        let stripe = blocks * rows;
        let factor = 1 << self.shift;
        let width = self.width.div_ceil(factor);
        let height = self.height.div_ceil(factor);
        let bytes = (8 * count / factor) * width * self.max_v;
        // Stripes hold whole blocks even for a reduced IDCT. Fall back
        // to the compact coefficient planes when the queue would not fit.
        let slots = (self.mcus_y / (2 * rows)).min(workers + 2);
        let live_blocks = if interval_rows == 0 {
            stripe * slots
        } else {
            blocks * (workers + 1).min(self.mcus_y.div_ceil(interval_rows))
        };
        if live_blocks > self.coefficient_budget / size_of::<(Block, usize)>() {
            return Ok(None);
        }
        let mut data = Vec::new();
        data.try_reserve_exact(width * height * count)
            .map_err(|_| limit())?;
        data.resize(width * height * count, 0);
        let input = r.0;

        let basis = super::raster::basis();
        let mut tables = [[0; 64]; 4];
        for (q, p) in tables.iter_mut().zip(&self.planes) {
            *q = p
                .quant
                .ok_or_else(|| invalid("missing JPEG quantization table"))?;
        }
        let reconstruct = |batch: &mut [(Block, usize)], out: &mut [u8]| {
            let tables = &tables[..count];
            if self.max_h == 1 {
                self.reconstruct::<1>(batch, out, &basis, tables, convert);
            } else {
                self.reconstruct::<2>(batch, out, &basis, tables, convert);
            }
        };
        // A flat MCU often consists entirely of zero DC differences
        // followed by EOBs. Concatenate its actual Huffman codes once.
        let mut prefix = 0u64;
        let mut width_bits = 0u8;
        for c in channels.iter() {
            let (code, _, len) = c.repeat;
            let plane = &self.planes[c.index];
            for _ in 0..plane.h * plane.v {
                if width_bits + len > 56 {
                    width_bits = 65;
                    break;
                }
                prefix |= code >> width_bits;
                width_bits += len;
            }
        }
        let mask = u64::MAX << 64u8.saturating_sub(width_bits);
        let decode = |channels: &mut [Channel<'_>],
                      bits: &mut Bits<'_, '_>,
                      batch: &mut Vec<(Block, usize)>,
                      n: usize|
         -> NovaResult<()> {
            batch.clear();
            batch.resize(blocks * n, ([0; 64], 0));
            let lumas = self.max_h * self.max_v;
            for mcu in batch.chunks_exact_mut(lumas + count - 1) {
                if bits.left >= width_bits && bits.buffer & mask == prefix {
                    bits.drop_bits(width_bits);
                    for (i, (block, end)) in mcu.iter_mut().enumerate() {
                        block[0] = channels[(i + 1).saturating_sub(lumas)].predictor as i16;
                        *end = 1;
                    }
                    continue;
                }
                let (y, chroma) = mcu.split_at_mut(lumas);
                for (block, end) in y {
                    *end = band.sequential(bits, &mut channels[0], block)?;
                }
                for ((block, end), channel) in chroma.iter_mut().zip(&mut channels[1..]) {
                    *end = band.sequential(bits, channel, block)?;
                }
            }
            Ok(())
        };
        if interval_rows != 0 {
            // Each interval starts a fresh set of predictors. Locate
            // boundaries once, then verify them against actual consumption.
            let intervals = self.mcus_y.div_ceil(interval_rows);
            let mut jobs = Vec::with_capacity(intervals);
            let mut tail = input;
            for (i, out) in data
                .chunks_mut(bytes * interval_rows.min(self.mcus_y))
                .enumerate()
            {
                jobs.push(Mutex::new((tail, out, None)));
                if i + 1 < intervals {
                    let end = restart_end(tail, 0xd0 + (i % 8) as u8)
                        .ok_or_else(|| invalid("bad JPEG restart interval"))?;
                    tail = &tail[end..];
                }
            }
            // Entropy density varies by interval. Schedule dynamically,
            // retaining just one MCU row of coefficients per worker.
            nova_core::pool::par_for_range(intervals, workers + 1, |i| {
                let mut job = jobs[i].lock().unwrap_or_else(|e| e.into_inner());
                let (input, out, result) = &mut *job;
                *result = Some((|| -> NovaResult<usize> {
                    let mut batch = Vec::new();
                    batch.try_reserve_exact(blocks).map_err(|_| limit())?;
                    let mut reader = Reader(input);
                    let mut bits = Bits {
                        reader: &mut reader,
                        buffer: 0,
                        left: 0,
                    };
                    let mut channels = channels.to_vec();
                    for row in out.chunks_mut(bytes) {
                        decode(&mut channels, &mut bits, &mut batch, 1)?;
                        reconstruct(&mut batch, row);
                    }
                    bits.finish(input);
                    let rst = 0xd0 + (i % 8) as u8;
                    if i + 1 < intervals {
                        if reader.marker()? != rst {
                            return Err(invalid("bad JPEG restart interval"));
                        }
                    } else if self.mcus_y.is_multiple_of(interval_rows)
                        && reader.0.starts_with(&[255, rst])
                    {
                        reader.take(2)?;
                    }
                    Ok(reader.0.len())
                })());
            });
            let mut left = input.len();
            for job in jobs {
                left = job
                    .into_inner()
                    .map_err(|_| limit())?
                    .2
                    .ok_or_else(limit)??;
            }
            r.0 = &input[input.len() - left..];
        } else {
            let mut bits = Bits {
                reader: r,
                buffer: 0,
                left: 0,
            };
            let (ready, jobs) = mpsc::channel::<(Vec<(Block, usize)>, &mut [u8])>();
            let jobs = Mutex::new(jobs);
            let (recycle, free) = mpsc::channel();
            std::thread::scope(|scope| -> NovaResult<()> {
                let jobs = &jobs;
                let reconstruct = &reconstruct;
                for _ in 0..workers {
                    let recycle = recycle.clone();
                    std::thread::Builder::new().spawn_scoped(scope, move || {
                        loop {
                            let job = jobs.lock().unwrap_or_else(|e| e.into_inner()).recv();
                            let Ok((mut batch, out)) = job else {
                                break;
                            };
                            reconstruct(&mut batch, out);
                            if recycle.send(batch).is_err() {
                                break;
                            }
                        }
                    })?;
                }
                drop(recycle);
                for (i, out) in data.chunks_mut(rows * bytes).enumerate() {
                    let mut batch = if i < slots {
                        let mut batch = Vec::new();
                        batch.try_reserve_exact(stripe).map_err(|_| limit())?;
                        batch
                    } else {
                        free.recv().map_err(|_| limit())?
                    };
                    decode(channels, &mut bits, &mut batch, out.len().div_ceil(bytes))?;
                    ready.send((batch, out)).map_err(|_| limit())?;
                }
                // Closing the queue also wakes workers on an early error.
                drop(ready);
                Ok(())
            })?;
            bits.finish(input);
        }
        // A later APP14 could still override the colour transform. Replay
        // through the ordinary path if more segments follow the scan.
        if r.0.first() == Some(&0xff) && !r.0.starts_with(&[255, 217]) {
            r.0 = input;
            for c in channels {
                c.predictor = 0;
            }
            return Ok(None);
        }
        Ok(Some(super::DecodedJpeg {
            width: width as u32,
            height: height as u32,
            components: count as u8,
            data,
        }))
    }
    pub(super) fn scan(
        &mut self,
        mut header: Reader<'_>,
        r: &mut Reader<'_>,
        tables: &Tables,
        convert: bool,
    ) -> NovaResult<Option<super::DecodedJpeg>> {
        let count = header.byte()? as usize;
        if count == 0 || count > self.planes.len() {
            return Err(invalid("bad JPEG scan size"));
        }
        let mut channels: Vec<Channel<'_>> = Vec::with_capacity(count);
        for _ in 0..count {
            let id = header.byte()?;
            let selector = header.byte()? as usize;
            let index = self
                .planes
                .iter()
                .position(|p| p.id == id)
                .ok_or_else(|| invalid("unknown JPEG component"))?;
            if channels.iter().any(|c| c.index == index) || selector >> 4 > 3 || selector & 15 > 3 {
                return Err(invalid("bad JPEG scan component"));
            }
            let dc = tables.dc[selector >> 4].as_ref();
            let ac = tables.ac[selector & 15].as_ref();
            let repeat = match (dc.and_then(|t| t.zero), ac.and_then(|t| t.zero)) {
                (Some((a, m)), Some((b, n))) => (a | (b >> m), u64::MAX << (64 - m - n), m + n),
                _ => (0, 0, 65),
            };
            channels.push(Channel {
                index,
                dc,
                ac,
                repeat,
                predictor: 0,
            });
        }
        let start = header.byte()? as usize;
        let end = header.byte()? as usize;
        let approx = header.byte()?;
        header.end()?;
        let (high, low) = (approx >> 4, approx & 15);
        let (start, end, high, low) = if self.progressive {
            if end > 63
                || end < start
                || (start == 0 && end != 0)
                || (start > 0 && count != 1)
                || low > 13
                || high > 13
                || (high != 0 && high != low + 1)
            {
                return Err(invalid("bad progressive JPEG scan band"));
            }
            (start, end, high, low)
        } else {
            // Real-world sequential PDFs occasionally set non-standard Ss/Se/Ah/Al bytes;
            // sequential DCT always decodes full bands 0..=63 with no successive approximation.
            (0, 63, 0, 0)
        };
        let band = Band {
            start,
            end,
            high,
            low,
            precision: self.precision,
        };
        for c in &channels {
            let p = &mut self.planes[c.index];
            if (start == 0 && high == 0 && c.dc.is_none()) || (end > 0 && c.ac.is_none()) {
                return Err(invalid("missing JPEG Huffman table"));
            }
            if p.quant.is_none() {
                p.quant = Some(
                    tables.quant[p.tq].ok_or_else(|| invalid("missing JPEG quantization table"))?,
                );
            }
            if start > 0 && p.low[0].is_none() {
                return Err(invalid("JPEG AC precedes DC"));
            }
            for last in &mut p.low[start..=end] {
                if *last != (high != 0).then_some(high) {
                    return Err(invalid("duplicate or out-of-order JPEG scan"));
                }
                *last = Some(low);
            }
        }
        let interleaved = count > 1;
        let (nx, ny) = if interleaved {
            (self.mcus_x, self.mcus_y)
        } else {
            let p = &self.planes[channels[0].index];
            (
                (self.width * p.h).div_ceil(8 * self.max_h),
                (self.height * p.v).div_ceil(8 * self.max_v),
            )
        };
        let total_mcus = nx.checked_mul(ny).ok_or_else(limit)?;
        if self.progressive {
            let blocks_per_mcu: u64 = if interleaved {
                channels
                    .iter()
                    .map(|c| {
                        (self.planes[c.index].h as u64)
                            .saturating_mul(self.planes[c.index].v as u64)
                    })
                    .sum()
            } else {
                1
            };
            let scan_blocks = (total_mcus as u64).saturating_mul(blocks_per_mcu);
            self.scan_work = self.scan_work.saturating_add(scan_blocks);
            if self.scan_work > self.max_scan_work {
                return Err(limit());
            }
        }
        if !self.progressive
            && tables.restart.is_multiple_of(nx)
            && ((convert && count == 3 && self.common_sampling())
                || (count == 4 && self.max_h == 1 && self.max_v == 1))
            && channels.iter().map(|c| c.index).eq(0..count)
            && ny >= 16
            && total_mcus >= 512
            && (tables.restart != 0 || self.shift <= 1 || total_mcus >= 8192)
            && r.0.len() >= (total_mcus * (self.max_h * self.max_v + count - 1)).div_ceil(4)
            && let Some(image) =
                self.pipeline(r, &mut channels, &band, tables.restart / nx, convert)?
        {
            return Ok(Some(image));
        }
        // A restart exactly at each MCU row resets all DC predictors.
        // Restrict splitting to complete, sequential scans so that each
        // worker owns disjoint rows in every coefficient plane.
        if !self.progressive
            && count == self.planes.len()
            && tables.restart == nx
            && nx == self.mcus_x
            && ny == self.mcus_y
            && (count > 1 || (self.max_h == 1 && self.max_v == 1))
            && ny >= 8
            && total_mcus >= 2048
            && self.restart_rows(r, &channels, &band)?
        {
            return Ok(None);
        }
        let band_mask: u64 = if self.progressive && band.start > 0 {
            let width = band.end - band.start + 1;
            ((1u64 << width) - 1) << band.start
        } else {
            0
        };
        let band_all_zero_before_scan = self.progressive
            && band.start > 0
            && (band.high == 0
                || (self.planes[channels[0].index].ac_nonzero_mask & band_mask) == 0);
        let input = r.0;
        let mut bits = Bits {
            reader: r,
            buffer: 0,
            left: 0,
        };
        // With one block row per component per MCU the entropy order
        // already matches each plane's storage order. Reserve only the
        // charged capacity and append blocks as the scan supplies them.
        if !self.progressive
            && tables.restart == 0
            && (interleaved || self.max_h == 1)
            && self.max_v == 1
        {
            let indices = super::raster::indices(self.shift);
            for c in &channels {
                let p = &mut self.planes[c.index];
                if self.shift == 0 {
                    p.blocks
                        .try_reserve_exact(p.block_count)
                        .map_err(|_| limit())?;
                } else {
                    p.reduced
                        .try_reserve_exact(p.block_count * indices.len())
                        .map_err(|_| limit())?;
                }
            }
            for _ in 0..total_mcus {
                for c in &mut channels {
                    let p = &mut self.planes[c.index];
                    for _ in 0..p.h {
                        let mut block = [0; 64];
                        band.sequential(&mut bits, c, &mut block)?;
                        match self.shift {
                            0 => p.blocks.push(block),
                            1 => p
                                .reduced
                                .extend_from_slice(&std::array::from_fn::<_, 16, _>(|i| {
                                    block[indices[i]]
                                })),
                            2 => p
                                .reduced
                                .extend_from_slice(&[block[0], block[1], block[2], block[4]]),
                            _ => p.reduced.push(block[0]),
                        }
                    }
                }
            }
            bits.finish(input);
            return Ok(None);
        }
        let mut eob = 0;
        let mut rst = 0;
        let mut mcu = 0;
        while mcu < total_mcus {
            if tables.restart != 0 && mcu != 0 && mcu % tables.restart == 0 {
                bits.finish(input);
                if bits.reader.marker()? != 0xd0 + rst || eob != 0 {
                    return Err(invalid("bad JPEG restart interval"));
                }
                rst = (rst + 1) % 8;
                for c in &mut channels {
                    c.predictor = 0;
                }
                eob = 0;
            }
            for c in &mut channels {
                let p = &mut self.planes[c.index];
                let (h, v) = if interleaved { (p.h, p.v) } else { (1, 1) };
                for y in 0..v {
                    let first = (mcu / nx * v + y) * p.stride + mcu % nx * h;
                    for i in first..first + h {
                        if self.shift != 0 {
                            // Validate the entire entropy stream, including AC
                            // runs outside the reduced frequency square.
                            let mut block = [0; 64];
                            band.sequential(&mut bits, c, &mut block)?;
                            let side = 8 >> self.shift;
                            let area = side * side;
                            if p.reduced.capacity() == 0 {
                                // Frame::read already charged the retained coefficients.
                                p.reduced
                                    .try_reserve_exact(p.block_count * area)
                                    .map_err(|_| limit())?;
                            }
                            if p.reduced.len() < (i + 1) * area {
                                p.reduced.resize((i + 1) * area, 0);
                            }
                            let dst = &mut p.reduced[i * area..][..area];
                            store_reduced(dst, &block);
                            continue;
                        }
                        // Only touch blocks as they arrive, even on a truncated scan.
                        if p.blocks.capacity() == 0 {
                            p.blocks
                                .try_reserve_exact(p.block_count)
                                .map_err(|_| limit())?;
                        }
                        if i >= p.blocks.len() {
                            p.blocks.resize(i + 1, [0; 64]);
                        }
                        if self.progressive {
                            band.block(
                                &mut bits,
                                c,
                                &mut eob,
                                &mut p.blocks[i],
                                &mut p.ac_nonzero_mask,
                            )?;
                        } else {
                            band.sequential(&mut bits, c, &mut p.blocks[i])?;
                        }
                    }
                }
            }
            mcu += 1;
            // When no future block has any prior nonzero coefficient in this AC band
            // (always true for first AC scans with Ah == 0, and for all-zero refinement bands),
            // remaining EOB run blocks consume zero bits and leave coefficients untouched.
            if band_all_zero_before_scan && eob > 0 {
                let next_boundary = if tables.restart != 0 {
                    let rem = mcu % tables.restart;
                    if rem == 0 {
                        mcu
                    } else {
                        (mcu + (tables.restart - rem)).min(total_mcus)
                    }
                } else {
                    total_mcus
                };
                let skip = (eob as usize).min(next_boundary - mcu);
                mcu += skip;
                eob -= skip as i32;
            }
        }
        bits.finish(input);
        // Some encoders emit RST after every full interval, even
        // the last. Consume only the expected sequence number.
        if tables.restart != 0
            && (nx * ny).is_multiple_of(tables.restart)
            && bits.reader.0.starts_with(&[0xff, 0xd0 + rst])
        {
            bits.reader.take(2)?;
        }
        if eob != 0 {
            return Err(invalid("JPEG EOB run exceeds scan"));
        }
        Ok(None)
    }
}

// Find the first entropy marker, skipping stuffed FF bytes and any
// fill before the marker code. The actual row length is checked again
// after decoding its exact number of MCUs.
fn restart_end(input: &[u8], expected: u8) -> Option<usize> {
    let mut tail = input;
    loop {
        while let Some((word, rest)) = tail.split_first_chunk::<8>() {
            if has_ff(u64::from_ne_bytes(*word)) {
                break;
            }
            tail = rest;
        }
        let i = tail.iter().position(|&b| b == 255)?;
        tail = &tail[i + 1..];
        if let Some(rest) = tail.strip_prefix(&[0]) {
            tail = rest;
            continue;
        }
        let fill = tail.iter().position(|&b| b != 255)?;
        return (tail[fill] == expected).then_some(input.len() - tail.len() + fill + 1);
    }
}

struct RowPlane<'a> {
    h: usize,
    v: usize,
    blocks: &'a mut [Block],
    reduced: &'a mut [i16],
}

impl Frame {
    fn restart_rows(
        &mut self,
        r: &mut Reader<'_>,
        channels: &[Channel<'_>],
        band: &Band,
    ) -> NovaResult<bool> {
        let nx = self.mcus_x;
        let ny = self.mcus_y;
        let workers = nova_core::pool::default_threads().min(8);
        if workers < 2 {
            return Ok(false);
        }
        let rows = ny.div_ceil(workers);
        let mut jobs = Vec::with_capacity(workers);
        let mut tail = r.0;
        let mut part = tail;
        let blocks_per_row: usize = self.planes.iter().map(|p| p.stride * p.v).sum();
        // Even a zero block needs a DC and an AC code. Avoid committing
        // full coefficient storage on short or misaligned input.
        if tail.len() < (blocks_per_row * ny).div_ceil(4) {
            return Ok(false);
        }
        for y in 0..ny {
            if y + 1 < ny {
                let Some(end) = restart_end(tail, 0xd0 + (y % 8) as u8) else {
                    return Ok(false);
                };
                tail = &tail[end..];
            }
            if (y + 1) % rows == 0 || y + 1 == ny {
                let bytes = if y + 1 == ny {
                    part
                } else {
                    &part[..part.len() - tail.len()]
                };
                jobs.push((bytes, Vec::with_capacity(channels.len()), None));
                part = tail;
            }
        }
        let shift = self.shift;
        let indices = super::raster::indices(shift);
        for p in &mut self.planes {
            let per_worker = p.stride * p.v * rows;
            if shift == 0 {
                p.blocks
                    .try_reserve_exact(p.block_count)
                    .map_err(|_| limit())?;
                p.blocks.resize(p.block_count, [0; 64]);
                for ((_, planes, _), blocks) in jobs.iter_mut().zip(p.blocks.chunks_mut(per_worker))
                {
                    planes.push(RowPlane {
                        h: p.h,
                        v: p.v,
                        blocks,
                        reduced: &mut [],
                    });
                }
            } else {
                let n = p.block_count * indices.len();
                p.reduced.try_reserve_exact(n).map_err(|_| limit())?;
                p.reduced.resize(n, 0);
                for ((_, planes, _), reduced) in jobs
                    .iter_mut()
                    .zip(p.reduced.chunks_mut(per_worker * indices.len()))
                {
                    planes.push(RowPlane {
                        h: p.h,
                        v: p.v,
                        blocks: &mut [],
                        reduced,
                    });
                }
            }
        }
        nova_core::pool::par_chunks_mut(&mut jobs, 1, workers, |i, job| {
            let (input, planes, result) = &mut job[0];
            *result = Some((|| -> NovaResult<usize> {
                let mut channels = channels.to_vec();
                let mut reader = Reader(input);
                let mut bits = Bits {
                    reader: &mut reader,
                    buffer: 0,
                    left: 0,
                };
                for y in 0..rows.min(ny - i * rows) {
                    for c in &mut channels {
                        c.predictor = 0;
                    }
                    for x in 0..nx {
                        for c in &mut channels {
                            let p = &mut planes[c.index];
                            for dy in 0..p.v {
                                let at = ((y * p.v + dy) * nx + x) * p.h;
                                for b in at..at + p.h {
                                    if shift == 0 {
                                        band.sequential(&mut bits, c, &mut p.blocks[b])?;
                                    } else {
                                        let mut block = [0; 64];
                                        band.sequential(&mut bits, c, &mut block)?;
                                        let at = b * indices.len();
                                        store_reduced(
                                            &mut p.reduced[at..at + indices.len()],
                                            &block,
                                        );
                                    }
                                }
                            }
                        }
                    }
                    bits.finish(input);
                    let row = i * rows + y;
                    let rst = 0xd0 + (row % 8) as u8;
                    if row + 1 < ny {
                        if bits.reader.marker()? != rst {
                            return Err(invalid("bad JPEG restart interval"));
                        }
                    } else if bits.reader.0.starts_with(&[255, rst]) {
                        bits.reader.take(2)?;
                    }
                }
                Ok(bits.reader.0.len())
            })());
        });
        let mut left = 0;
        for (_, _, result) in jobs {
            left = result.ok_or_else(limit)??;
        }
        r.0 = &r.0[r.0.len() - left..];
        Ok(true)
    }
}

// These are the only three reduced squares. Fixed offsets let the
// compiler gather them without a per-coefficient bounds check.
fn store_reduced(dst: &mut [i16], block: &Block) {
    match dst.len() {
        16 => dst.copy_from_slice(&std::array::from_fn::<_, 16, _>(|i| {
            block[super::raster::indices(1)[i]]
        })),
        4 => dst.copy_from_slice(&[block[0], block[1], block[2], block[4]]),
        _ => dst[0] = block[0],
    }
}

fn coefficient(value: i32, low: u8) -> NovaResult<i16> {
    i16::try_from(value << low).map_err(|_| invalid("JPEG coefficient overflow"))
}

impl Band {
    #[inline]
    fn sequential(
        &self,
        bits: &mut Bits<'_, '_>,
        c: &mut Channel<'_>,
        block: &mut Block,
    ) -> NovaResult<usize> {
        let dc = c.dc.ok_or_else(|| invalid("missing JPEG Huffman table"))?;
        let entry = bits.lookup(dc);
        // A zero DC difference followed by EOB leaves the predictor
        // unchanged and supplies no AC terms. Both codes must be present.
        let (prefix, mask, width) = c.repeat;
        if bits.left >= width && bits.buffer & mask == prefix {
            bits.drop_bits(width);
            block[0] = c.predictor as i16;
            return Ok(1);
        }
        let len = entry as u8 & 15;
        let category = (entry >> 8) as u8;
        // A DC category has no run nibble. A complete short difference
        // (including zero) can use the same sign extension as short ACs.
        if len != 0 && category <= LOOK as u8 - len && len + category <= bits.left {
            bits.drop_bits(len + category);
            c.predictor += i32::from((entry >> 16) as i16);
        } else {
            let n = if len != 0 && len <= bits.left {
                bits.drop_bits(len);
                category
            } else {
                bits.long_symbol(dc)?
            };
            if n > self.precision + 3 {
                return Err(invalid("bad JPEG DC category"));
            }
            c.predictor += bits.signed(n)?;
        }
        block[0] = coefficient(c.predictor, 0)?;
        let table = c.ac.ok_or_else(|| invalid("missing JPEG Huffman table"))?;
        let mut k = 1;
        while k < 64 {
            let entry = bits.lookup(table);
            let len = entry as u8 & 15;
            // Short AC code plus amplitude in a single buffer shift.
            let used = (entry as u8) >> 4;
            if used != 0 && used <= bits.left {
                bits.drop_bits(used);
                k += ((entry >> 12) & 15) as usize;
                if k >= 64 {
                    return Err(invalid("JPEG AC run exceeds band"));
                }
                block[k] = (entry >> 16) as i16;
                k += 1;
                continue;
            }
            let symbol = if len != 0 && len <= bits.left {
                bits.drop_bits(len);
                (entry >> 8) as u8
            } else {
                bits.long_symbol(table)?
            };
            if symbol == 0 {
                break;
            }
            let size = symbol & 15;
            k += usize::from(symbol >> 4);
            if k >= 64 {
                return Err(invalid("JPEG AC run exceeds band"));
            }
            if size == 0 {
                if symbol != 0xf0 {
                    return Err(invalid("bad sequential JPEG EOB"));
                }
            } else if size > self.precision + 2 {
                return Err(invalid("bad JPEG AC category"));
            } else {
                block[k] = bits.signed(size)? as i16;
            }
            k += 1;
        }
        Ok(k)
    }

    fn block(
        &self,
        bits: &mut Bits<'_, '_>,
        c: &mut Channel<'_>,
        eob: &mut i32,
        block: &mut Block,
        ac_nonzero_mask: &mut u64,
    ) -> NovaResult<()> {
        if self.start == 0 {
            if self.high == 0 {
                let n = bits.symbol(c.dc)?;
                if n > self.precision + 3 {
                    return Err(invalid("bad JPEG DC category"));
                }
                c.predictor += bits.signed(n)?;
                block[0] = coefficient(c.predictor, self.low)?;
            } else {
                // DC uses the two's-complement representation, unlike AC.
                block[0] |= (bits.bit()? as i16) << self.low;
            }
        }
        if self.end == 0 {
            return Ok(());
        }
        let mut k = self.start.max(1);
        while k <= self.end && *eob == 0 {
            let symbol = bits.symbol(c.ac)?;
            let (run, size) = (symbol >> 4, symbol & 15);
            if size == 0 && run != 15 {
                *eob = (1 << run) + bits.take(run)?;
                break;
            }
            if size > self.precision + 2 || (self.high != 0 && size > 1) {
                return Err(invalid("bad JPEG AC category"));
            }
            // Read a new coefficient's sign BEFORE correction bits. A ZRL
            // stops immediately after its sixteenth previously zero position.
            let value = coefficient(bits.signed(size)?, self.low)?;
            let mut zeros = if size == 0 { 16 } else { run };
            loop {
                if k > self.end {
                    return Err(invalid("JPEG AC run exceeds band"));
                }
                let coeff = &mut block[k];
                k += 1;
                if *coeff != 0 {
                    self.correct(bits, coeff)?;
                } else if zeros != 0 {
                    zeros -= 1;
                    if size == 0 && zeros == 0 {
                        break;
                    }
                } else {
                    *coeff = value;
                    if value != 0 {
                        *ac_nonzero_mask |= 1u64 << (k - 1);
                    }
                    break;
                }
            }
        }
        if *eob > 0 {
            if self.high != 0 {
                for coeff in &mut block[k..self.end + 1] {
                    if *coeff != 0 {
                        self.correct(bits, coeff)?;
                    }
                }
            }
            *eob -= 1;
        }
        Ok(())
    }

    fn correct(&self, bits: &mut Bits<'_, '_>, coeff: &mut i16) -> NovaResult<()> {
        if bits.bit()? != 0 {
            let delta = coeff.signum() << self.low;
            *coeff = coeff
                .checked_add(delta)
                .ok_or_else(|| invalid("JPEG refinement overflow"))?;
        }
        Ok(())
    }
}

#[test]
fn word_refill_preserves_stuffing_and_marker_position() {
    for skip in 0..8 {
        for stuffed in 0..16 {
            let mut plain = [0x5a; 16];
            plain[stuffed] = 255;
            let mut input = Vec::new();
            for byte in plain {
                input.push(byte);
                if byte == 255 {
                    input.push(0);
                }
            }
            input.extend([255, 217, 0, 0, 0, 0, 0, 0]);
            let mut reader = Reader(&input);
            let mut bits = Bits {
                reader: &mut reader,
                buffer: 0,
                left: 0,
            };
            bits.take(skip).unwrap();
            for bit in usize::from(skip)..128 {
                assert_eq!(
                    bits.bit().unwrap(),
                    i32::from((plain[bit / 8] >> (7 - bit % 8)) & 1)
                );
            }
            assert!(bits.bit().is_err());
            bits.finish(&input);
            assert_eq!(reader.marker().unwrap(), 217);
        }
    }
}
