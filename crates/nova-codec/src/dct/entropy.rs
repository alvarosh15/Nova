//! T.81 Annexes C, F and G. The MCU grid drives decoding, including
//! blocks for which a previous EOB run supplies all entropy information.
use super::{Block, Frame, Reader, Tables};
use crate::{NovaResult, invalid, limit};

pub(super) struct Huffman {
    count: [u8; 16],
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
        Ok(Self {
            count,
            symbols: s.take(n)?.to_vec(),
        })
    }
}

struct Bits<'a, 'b> {
    reader: &'a mut Reader<'b>,
    byte: u8,
    left: u8,
}
impl Bits<'_, '_> {
    fn bit(&mut self) -> NovaResult<i32> {
        if self.left == 0 {
            self.byte = self.reader.byte()?;
            if self.byte == 0xff && self.reader.byte()? != 0 {
                return Err(invalid("early JPEG marker"));
            }
            self.left = 8;
        }
        self.left -= 1;
        Ok(i32::from((self.byte >> self.left) & 1))
    }
    fn take(&mut self, n: u8) -> NovaResult<i32> {
        let mut value = 0;
        for _ in 0..n {
            value = (value << 1) | self.bit()?;
        }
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
    fn symbol(&mut self, table: Option<&Huffman>) -> NovaResult<u8> {
        let table = table.ok_or_else(|| invalid("missing JPEG Huffman table"))?;
        let (mut offset, mut code) = (0, 0);
        for n in table.count {
            code = 2 * code + self.bit()? as usize;
            if code < n as usize {
                return Ok(table.symbols[offset + code]);
            }
            code -= n as usize;
            offset += n as usize;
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
    progressive: bool,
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
            progressive: self.progressive,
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
        let mut bits = Bits {
            reader: r,
            byte: 0,
            left: 0,
        };
        let mut eob = 0;
        let mut rst = 0;
        for mcu in 0..nx * ny {
            if tables.restart != 0 && mcu != 0 && mcu % tables.restart == 0 {
                bits.left = 0;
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
                        // Only touch blocks as they arrive, even on a truncated scan.
                        if p.blocks.capacity() == 0 {
                            p.blocks
                                .try_reserve_exact(p.block_count)
                                .map_err(|_| limit())?;
                        }
                        if i >= p.blocks.len() {
                            p.blocks.resize(i + 1, [0; 64]);
                        }
                        band.block(&mut bits, c, &mut eob, &mut p.blocks[i])?;
                    }
                }
            }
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
    fn block(
        &self,
        bits: &mut Bits<'_, '_>,
        c: &mut Channel<'_>,
        eob: &mut i32,
        block: &mut Block,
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
                if !self.progressive && run != 0 {
                    return Err(invalid("bad sequential JPEG EOB"));
                }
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
