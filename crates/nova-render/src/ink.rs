//! Colours given pixel by pixel, for what is not painted with a plain one.
//!
//! An object painted with an [`Ink`] waits in a [`Batch`](crate::batch::Batch) like the rest, so
//! the pixels below it are not needed until the whole page is painted, by bands.

use crate::batch::Group;
use crate::gradient::Gradient;
use crate::raster::{Canvas, IRect};

pub(crate) enum Ink {
    /// Pixels that have been computed beforehand.
    Canvas(Canvas),
    Gradient(Gradient),
    /// Transparency group whose objects are still waiting.
    Group(Group),
}

impl Ink {
    /// Pixels that have a colour. The rest are transparent.
    pub(crate) fn rect(&self) -> IRect {
        match self {
            Self::Canvas(canvas) => canvas.rect,
            Self::Gradient(gradient) => gradient.rect,
            Self::Group(group) => group.rect,
        }
    }

    /// Estimation of the time that computing all of it takes, in pixels painted.
    pub(crate) fn cost(&self) -> usize {
        match self {
            Self::Canvas(canvas) => canvas.rect.area() / 4,
            Self::Gradient(gradient) => gradient.rect.area(),
            Self::Group(group) => group.cost(),
        }
    }

    pub(crate) fn byte_size(&self) -> usize {
        match self {
            Self::Canvas(canvas) => canvas.byte_size(),
            Self::Gradient(_) => 0,
            Self::Group(group) => group.byte_size(),
        }
    }
}
