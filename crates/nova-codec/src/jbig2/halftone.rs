//! T.88 §§6.6–6.7 and Annex C.
use super::{Bitmap, Limits, Reader, Size, mq::Mq, regions::Generic};
use crate::{NovaResult, invalid, limit};

pub(super) struct Patterns {
    size: Size,
    tiles: Vec<Bitmap>,
}

pub(super) fn patterns(mut r: Reader<'_>, limits: &mut Limits) -> NovaResult<Patterns> {
    let flags = r.byte()?;
    let size = Size {
        w: r.byte()? as usize,
        h: r.byte()? as usize,
    };
    let count = (r.word()? as usize)
        .checked_add(1)
        .filter(|&n| n <= 65536)
        .ok_or_else(limit)?;
    let full = Size {
        w: size.w.checked_mul(count).ok_or_else(limit)?,
        h: size.h,
    };
    full.checked(limits)?;
    limits.charge(count * 2 * size_of::<Bitmap>())?;
    let collective = if flags & 1 != 0 {
        Bitmap::mmr(full, &mut r.0, false, limits)?
    } else {
        let template = Generic::pattern((flags >> 1) & 3, size.w);
        let mut states = limits.states(template.contexts())?;
        template.decode(full, &mut Mq::new(r.0)?, &mut states, false, None, limits)?
    };
    let mut tiles = Vec::new();
    for i in 0..count {
        tiles.push(collective.crop(size, (i * size.w) as i64, 0, limits)?);
    }
    Ok(Patterns { size, tiles })
}

pub(super) fn region(
    mut r: Reader<'_>,
    size: Size,
    patterns: &Patterns,
    limits: &mut Limits,
) -> NovaResult<Bitmap> {
    let flags = r.byte()?;
    let op = (flags >> 4) & 7;
    let mmr = flags & 1 != 0;
    if op > 4 || (mmr && flags & 8 != 0) {
        return Err(invalid("invalid JBIG2 halftone flags"));
    }
    let grid = r.size(limits)?;
    let (gx, gy) = (r.signed()?, r.signed()?);
    let (rx, ry) = (i64::from(r.short()?), i64::from(r.short()?));
    // Grid dimensions are bounded, the vector is unsigned 8.8 fixed point.
    let position = |n: usize, m: usize| {
        let (n, m) = (n as i64, m as i64);
        ((gx + m * ry + n * rx) >> 8, (gy + m * rx - n * ry) >> 8)
    };
    let mut out = Bitmap::new(size, flags & 128 != 0, limits)?;
    limits.work(grid.w * grid.h)?;
    let skip = if flags & 8 != 0 {
        let mut mask = Bitmap::new(grid, false, limits)?;
        for m in 0..grid.h {
            for n in 0..grid.w {
                let (x, y) = position(n, m);
                let outside = x >= size.w as i64
                    || y >= size.h as i64
                    || x + patterns.size.w as i64 <= 0
                    || y + patterns.size.h as i64 <= 0;
                mask.set(n, m, u8::from(outside));
            }
        }
        Some(mask)
    } else {
        None
    };

    let depth = (patterns.tiles.len() - 1)
        .checked_ilog2()
        .map_or(0, |v| v + 1);
    let template = Generic::nominal((flags >> 1) & 3);
    let mut arithmetic = if mmr || depth == 0 {
        None
    } else {
        Some((Mq::new(r.0)?, limits.states(template.contexts())?))
    };
    // Retain packed Gray planes. One arithmetic stream and context bank
    // span all planes, whereas each MMR plane has its own EOFB.
    let mut planes = Vec::new();
    for _ in 0..depth {
        planes.push(match &mut arithmetic {
            Some((mq, states)) => {
                template.decode(grid, mq, states, false, skip.as_ref(), limits)?
            }
            None => Bitmap::mmr(grid, &mut r.0, true, limits)?,
        });
    }
    for m in 0..grid.h {
        for n in 0..grid.w {
            let mut index = 0usize;
            for plane in &planes {
                let gray = plane.get(n as i64, m as i64) as usize;
                index = (index << 1) | ((index & 1) ^ gray);
            }
            let tile = patterns
                .tiles
                .get(index)
                .ok_or_else(|| invalid("invalid JBIG2 pattern index"))?;
            let (x, y) = position(n, m);
            out.draw(tile, x, y, op, limits)?;
        }
    }
    Ok(out)
}
