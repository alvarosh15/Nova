//! T.81 Annexes C, F and G. The MCU grid drives decoding, including
//! blocks for which a previous EOB run supplies all entropy information.
use super::{Block, Frame, Reader, Tables};
use crate::{NovaResult, invalid, limit};

const LOOK: usize = 10;
pub(super) struct Huffman {
    // Low byte: code length. Next byte: symbol. Upper half: signed
    // amplitude when the whole coefficient fits in the lookahead.
    fast: Box<[u32; 1 << LOOK]>,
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
        let mut syms = symbols.iter();
        for (i, &number) in count[..LOOK].iter().enumerate() {
            let len = i + 1;
            let span = 1 << (LOOK - len);
            for &symbol in syms.by_ref().take(number as usize) {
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
                        *entry |= (signed as u32) << 16;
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
            ranges,
            symbols,
            fast,
        })
    }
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
        if let Some((word, tail)) = bytes.split_first_chunk::<4>() {
            let word = u32::from_be_bytes(*word);
            let inv = !word;
            if inv.wrapping_sub(0x01010101) & !inv & 0x80808080 == 0 {
                self.buffer |= u64::from(word) << (32 - self.left);
                self.left += 32;
                self.reader.0 = tail;
                return;
            }
        }
        while self.left < 16 {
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
        let len = entry as u8;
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
struct Channel<'a> {
    index: usize,
    dc: Option<&'a Huffman>,
    ac: Option<&'a Huffman>,
    predictor: i32,
}

impl Frame {
    pub(super) fn scan(
        &mut self,
        mut header: Reader<'_>,
        r: &mut Reader<'_>,
        tables: &Tables,
    ) -> NovaResult<()> {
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
            channels.push(Channel {
                index,
                dc: tables.dc[selector >> 4].as_ref(),
                ac: tables.ac[selector & 15].as_ref(),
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
        // With one block per component per MCU the entropy order
        // already matches each plane's storage order. Reserve only the
        // charged capacity and append blocks as the scan supplies them.
        if !self.progressive && tables.restart == 0 && self.max_h == 1 && self.max_v == 1 {
            let indices = super::raster::indices(self.shift);
            for c in &channels {
                let p = &mut self.planes[c.index];
                if self.shift == 0 {
                    p.blocks
                        .try_reserve_exact(total_mcus)
                        .map_err(|_| limit())?;
                } else {
                    p.reduced
                        .try_reserve_exact(total_mcus * indices.len())
                        .map_err(|_| limit())?;
                }
            }
            for _ in 0..total_mcus {
                for c in &mut channels {
                    let p = &mut self.planes[c.index];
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
            bits.finish(input);
            return Ok(());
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
                                // Frame::read already charged the full 8x8 blocks.
                                p.reduced
                                    .try_reserve_exact(p.block_count * area)
                                    .map_err(|_| limit())?;
                            }
                            if p.reduced.len() < (i + 1) * area {
                                p.reduced.resize((i + 1) * area, 0);
                            }
                            let dst = &mut p.reduced[i * area..][..area];
                            for (v, &index) in
                                dst.iter_mut().zip(super::raster::indices(self.shift))
                            {
                                *v = block[index];
                            }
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
        Ok(())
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
    ) -> NovaResult<()> {
        let dc = c.dc.ok_or_else(|| invalid("missing JPEG Huffman table"))?;
        let entry = bits.lookup(dc);
        let len = entry as u8;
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
            let len = entry as u8;
            // Short AC code plus amplitude in a single buffer shift.
            let used = len + ((entry >> 8) as u8 & 15);
            if entry >> 16 != 0 && used <= bits.left {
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
        Ok(())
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
