//! T.88 §§6.2–6.3. Pixel order is reading order, with the output
//! neighbourhood before the reference neighbourhood for refinements.
use super::{Bitmap, Limits, Reader, Size, mq::Mq};
use crate::{NovaResult, invalid};

type Point = (i64, i64);

fn adaptive(r: &mut Reader<'_>, causal: bool) -> NovaResult<Point> {
    let x = i64::from(r.byte()? as i8);
    let y = i64::from(r.byte()? as i8);
    if causal && (y > 0 || (y == 0 && x >= 0)) {
        return Err(invalid("non-causal JBIG2 AT pixel"));
    }
    Ok((x, y))
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Generic {
    template: u8,
    at: [Point; 4],
}

impl Generic {
    pub(super) fn nominal(template: u8) -> Self {
        let dx = if template < 2 { 3 } else { 2 };
        Self {
            template,
            at: [(dx, -1), (-3, -1), (2, -2), (-2, -2)],
        }
    }

    pub(super) fn pattern(template: u8, width: usize) -> Self {
        let mut g = Self::nominal(template);
        g.at[0] = (-(width as i64), 0);
        g
    }

    pub(super) fn read(r: &mut Reader<'_>, template: u8) -> NovaResult<Self> {
        let mut g = Self::nominal(template);
        let count = if template == 0 { 4 } else { 1 };
        for p in &mut g.at[..count] {
            *p = adaptive(r, true)?;
        }
        Ok(g)
    }

    pub(super) fn contexts(self) -> usize {
        1 << [16, 13, 10, 10][self.template as usize]
    }

    pub(super) fn decode(
        self,
        size: Size,
        mq: &mut Mq<'_>,
        states: &mut [u8],
        typical: bool,
        skip: Option<&Bitmap>,
        limits: &mut Limits,
    ) -> NovaResult<Bitmap> {
        let [a, b, c, d] = self.at;
        // Figures 3–6 and 8–11. Moving AT pixels leaves the SLTP context unchanged.
        let (points, sltp): (&[Point], usize) = match self.template {
            0 => (
                &[
                    d,
                    (-1, -2),
                    (0, -2),
                    (1, -2),
                    c,
                    b,
                    (-2, -1),
                    (-1, -1),
                    (0, -1),
                    (1, -1),
                    (2, -1),
                    a,
                    (-4, 0),
                    (-3, 0),
                    (-2, 0),
                    (-1, 0),
                ],
                0b1001_1011_0010_0101,
            ),
            1 => (
                &[
                    (-1, -2),
                    (0, -2),
                    (1, -2),
                    (2, -2),
                    (-2, -1),
                    (-1, -1),
                    (0, -1),
                    (1, -1),
                    (2, -1),
                    a,
                    (-3, 0),
                    (-2, 0),
                    (-1, 0),
                ],
                0b0_0111_1001_0101,
            ),
            2 => (
                &[
                    (-1, -2),
                    (0, -2),
                    (1, -2),
                    (-2, -1),
                    (-1, -1),
                    (0, -1),
                    (1, -1),
                    a,
                    (-2, 0),
                    (-1, 0),
                ],
                0b00_1110_0101,
            ),
            _ => (
                &[
                    (-3, -1),
                    (-2, -1),
                    (-1, -1),
                    (0, -1),
                    (1, -1),
                    a,
                    (-4, 0),
                    (-3, 0),
                    (-2, 0),
                    (-1, 0),
                ],
                0b01_1001_0101,
            ),
        };
        // Any horizontal run in the actual template can be shifted as a
        // unit. Only the rightmost pixel of each run needs to be fetched.
        let mut shift = 0;
        let mut incoming = [(0, 0, 0); 16];
        let mut count = 0;
        for (i, &(dx, dy)) in points.iter().enumerate() {
            let bit = points.len() - 1 - i;
            if points.get(i + 1) == Some(&(dx + 1, dy)) {
                shift |= 1usize << bit;
            } else {
                incoming[count] = (dx, dy, bit);
                count += 1;
            }
        }
        let mut image = Bitmap::new(size, false, limits)?;
        let mut copy = false;
        for row in 0..size.h {
            if typical {
                copy ^= mq.bit(&mut states[sltp]) != 0;
            }
            if copy {
                if row > 0 {
                    let end = row * size.stride();
                    image.data.copy_within(end - size.stride()..end, end);
                }
                continue;
            }
            let y = row as i64;
            let mut cx = points.iter().fold(0usize, |v, &(dx, dy)| {
                (v << 1) | image.get(dx, y + dy) as usize
            });
            for col in 0..size.w {
                let x = col as i64;
                if col != 0 {
                    cx = (cx << 1) & shift;
                    for &(dx, dy, bit) in &incoming[..count] {
                        cx |= (image.get(x + dx, y + dy) as usize) << bit;
                    }
                }
                if skip.is_none_or(|s| s.get(x, y) == 0) {
                    image.set(col, row, mq.bit(&mut states[cx]));
                }
            }
        }
        Ok(image)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Refinement {
    small: bool,
    at: [Point; 2],
}

impl Refinement {
    pub(super) fn read(r: &mut Reader<'_>, small: bool) -> NovaResult<Self> {
        let at = if small {
            [(-1, -1); 2]
        } else {
            [adaptive(r, true)?, adaptive(r, false)?]
        };
        Ok(Self { small, at })
    }

    pub(super) fn contexts(self) -> usize {
        if self.small { 1024 } else { 8192 }
    }

    pub(super) fn decode(
        self,
        size: Size,
        reference: &Bitmap,
        offset: Point,
        typical: bool,
        decoder: (&mut Mq<'_>, &mut [u8]),
        limits: &mut Limits,
    ) -> NovaResult<Bitmap> {
        let (mq, states) = decoder;
        let mut dst = Bitmap::new(size, false, limits)?;
        let output = [self.at[0], (0, -1), (1, -1), (-1, 0)];
        let (around, sltp): (&[Point], usize) = if self.small {
            (&[(0, -1), (-1, 0), (0, 0), (1, 0), (0, 1), (1, 1)], 8)
        } else {
            (
                &[
                    self.at[1],
                    (0, -1),
                    (1, -1),
                    (-1, 0),
                    (0, 0),
                    (1, 0),
                    (-1, 1),
                    (0, 1),
                    (1, 1),
                ],
                16,
            )
        };
        let mut predict = false;
        for row in 0..size.h {
            if typical {
                predict ^= mq.bit(&mut states[sltp]) != 0;
            }
            let y = row as i64;
            let ry = y - offset.1;
            for col in 0..size.w {
                let x = col as i64;
                let rx = x - offset.0;
                if predict {
                    let b = reference.get(rx, ry);
                    if (-1..=1).all(|j| (-1..=1).all(|i| reference.get(rx + i, ry + j) == b)) {
                        dst.set(col, row, b);
                        continue;
                    }
                }
                let left = output.iter().fold(0usize, |v, &(dx, dy)| {
                    (v << 1) | dst.get(x + dx, y + dy) as usize
                });
                let cx = around.iter().fold(left, |v, &(dx, dy)| {
                    (v << 1) | reference.get(rx + dx, ry + dy) as usize
                });
                dst.set(col, row, mq.bit(&mut states[cx]));
            }
        }
        Ok(dst)
    }
}

pub(super) fn generic(
    mut r: Reader<'_>,
    size: Size,
    unknown: bool,
    limits: &mut Limits,
) -> NovaResult<Bitmap> {
    let flags = r.byte()?;
    if flags & 0xf0 != 0 {
        return Err(invalid("invalid JBIG2 generic flags"));
    }
    if flags & 1 != 0 {
        return Bitmap::mmr(size, &mut r.0, unknown, limits);
    }
    let template = Generic::read(&mut r, (flags >> 1) & 3)?;
    let mut mq = Mq::new(r.0)?;
    let mut states = limits.states(template.contexts())?;
    template.decode(size, &mut mq, &mut states, flags & 8 != 0, None, limits)
}

pub(super) fn refinement(
    mut r: Reader<'_>,
    size: Size,
    reference: &Bitmap,
    limits: &mut Limits,
) -> NovaResult<Bitmap> {
    let flags = r.byte()?;
    let template = Refinement::read(&mut r, flags & 1 != 0)?;
    let mut mq = Mq::new(r.0)?;
    let mut states = limits.states(template.contexts())?;
    template.decode(
        size,
        reference,
        (0, 0),
        flags & 2 != 0,
        (&mut mq, &mut states),
        limits,
    )
}
