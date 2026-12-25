use super::Limits;
use crate::{NovaResult, invalid, limit};

#[derive(Clone, Copy, Debug)]
pub(super) struct Size {
    pub w: usize,
    pub h: usize,
}

impl Size {
    pub(super) fn stride(self) -> usize {
        self.w.div_ceil(8)
    }

    pub(super) fn checked(self, limits: &Limits) -> NovaResult<usize> {
        if self.w == 0 || self.h == 0 {
            return Err(invalid("empty JBIG2 bitmap"));
        }
        self.w
            .checked_mul(self.h)
            .filter(|&n| n <= limits.pixels)
            .ok_or_else(limit)?;
        self.stride()
            .checked_mul(self.h)
            .filter(|&n| n <= limits.output)
            .ok_or_else(limit)
    }

    pub(super) fn allocate(self, limits: &mut Limits) -> NovaResult<usize> {
        let n = self.checked(limits)?;
        limits.charge(n)?;
        limits.work(self.w * self.h)?;
        Ok(n)
    }
}

pub(super) struct Bitmap {
    pub size: Size,
    pub data: Vec<u8>,
}

impl Bitmap {
    pub(super) fn new(size: Size, black: bool, limits: &mut Limits) -> NovaResult<Self> {
        let n = size.allocate(limits)?;
        let mut data = Vec::new();
        data.try_reserve_exact(n).map_err(|_| limit())?;
        data.resize(n, if black { 255 } else { 0 });
        Ok(Self { size, data })
    }

    pub(super) fn mmr(
        size: Size,
        data: &mut &[u8],
        eofb: bool,
        limits: &mut Limits,
    ) -> NovaResult<Self> {
        size.allocate(limits)?;
        let (pixels, consumed) = crate::ccitt::jbig2_mmr(data, size.w, size.h, eofb)?;
        *data = &data[consumed..];
        Ok(Self { size, data: pixels })
    }

    pub(super) fn extend(
        &mut self,
        height: usize,
        black: bool,
        limits: &mut Limits,
    ) -> NovaResult<()> {
        if height <= self.size.h {
            return Ok(());
        }
        let size = Size {
            w: self.size.w,
            h: height,
        };
        let n = size.checked(limits)?;
        limits.work((height - self.size.h) * size.w)?;
        if n > self.data.capacity() {
            let target = n.max(
                self.data
                    .capacity()
                    .saturating_mul(2)
                    .min(limits.output)
                    .min(self.data.capacity().saturating_add(limits.memory)),
            );
            limits.charge(target - self.data.capacity())?;
            self.data
                .try_reserve_exact(target - self.data.len())
                .map_err(|_| limit())?;
        }
        self.data.resize(n, if black { 255 } else { 0 });
        self.size = size;
        Ok(())
    }

    #[inline]
    pub(super) fn get(&self, x: i64, y: i64) -> u8 {
        if x < 0 || y < 0 || x >= self.size.w as i64 || y >= self.size.h as i64 {
            return 0;
        }
        (self.data[y as usize * self.size.stride() + x as usize / 8] >> (7 - (x & 7))) & 1
    }

    #[inline]
    pub(super) fn set(&mut self, x: usize, y: usize, value: u8) {
        let byte = &mut self.data[y * self.size.stride() + x / 8];
        let mask = 128 >> (x & 7);
        *byte = (*byte & !mask) | if value != 0 { mask } else { 0 };
    }

    /// The caller supplies signed positions. Only visit the clipped intersection,
    /// even for a very large glyph placed almost entirely outside its region.
    pub(super) fn draw(
        &mut self,
        src: &Self,
        x: i64,
        y: i64,
        op: u8,
        limits: &mut Limits,
    ) -> NovaResult<()> {
        if op > 4 {
            return Err(invalid("invalid JBIG2 combination operator"));
        }
        let x0 = x.max(0);
        let y0 = y.max(0);
        let x1 = x.saturating_add(src.size.w as i64).min(self.size.w as i64);
        let y1 = y.saturating_add(src.size.h as i64).min(self.size.h as i64);
        if x0 >= x1 || y0 >= y1 {
            return Ok(());
        }
        limits.work((x1 - x0) as usize * (y1 - y0) as usize)?;
        let combine = |a: u8, b: u8| match op {
            0 => a | b,
            1 => a & b,
            2 => a ^ b,
            3 => !(a ^ b),
            _ => b,
        };
        // Full-page scans and byte-aligned stripes can be combined
        // eight pixels at a time. Leave any unaligned tail to the clipper.
        let bytes = if x % 8 == 0 {
            (x1 - x0) as usize / 8
        } else {
            0
        };
        for j in y0..y1 {
            if bytes != 0 {
                let from = (j - y) as usize * src.size.stride() + (x0 - x) as usize / 8;
                let to = j as usize * self.size.stride() + x0 as usize / 8;
                let source = &src.data[from..from + bytes];
                let target = &mut self.data[to..to + bytes];
                if op == 4 {
                    target.copy_from_slice(source);
                } else {
                    for (dst, &b) in target.iter_mut().zip(source) {
                        *dst = combine(*dst, b);
                    }
                }
            }
            for i in x0 + 8 * bytes as i64..x1 {
                let b = src.get(i - x, j - y);
                let a = self.get(i, j);
                self.set(i as usize, j as usize, combine(a, b) & 1);
            }
        }
        Ok(())
    }

    pub(super) fn crop(&self, size: Size, x: i64, y: i64, limits: &mut Limits) -> NovaResult<Self> {
        let mut dst = Self::new(size, false, limits)?;
        dst.draw(self, -x, -y, 4, limits)?;
        Ok(dst)
    }
}
