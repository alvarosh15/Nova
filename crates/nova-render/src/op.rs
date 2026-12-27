//! Operators that content can run ahead of its turn, told apart once and for all.
//!
//! Crowded contents have tens of millions of operators, and several passes look at each one. Their
//! names are only compared when they are read.

use nova_core::path::FillRule;

/// What the name of an operator stands for (ISO 32000-1, Table 51).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum Op {
    Save,
    Restore,
    Concat,
    /// Colours of a device space. With `true`, the one of strokes, as in the next ones.
    Gray(bool),
    Rgb(bool),
    Cmyk(bool),
    Space(bool),
    /// `sc` and `scn`.
    Color(bool),
    LineWidth,
    LineCap,
    LineJoin,
    MiterLimit,
    Dash,
    /// `i` and `ri`, which change nothing here.
    Hint,
    BeginText,
    EndText,
    CharSpace,
    WordSpace,
    HorizontalScale,
    Leading,
    Rise,
    Font,
    Move,
    MoveAndLead,
    TextMatrix,
    NextLine,
    Show,
    NextLineShow,
    NextLineSpaceShow,
    ShowArray,
    /// Construction of paths, and clips.
    Path,
    /// Painting that leaves the path as it is: how to fill it, and whether to stroke it.
    Fill,
    FillEvenOdd,
    Stroke,
    FillStroke,
    FillEvenOddStroke,
    Other,
}

impl Op {
    #[inline]
    pub(crate) fn of(name: &[u8]) -> Self {
        match name {
            b"rg" => Self::Rgb(false),
            b"f" | b"F" => Self::Fill,
            b"BT" => Self::BeginText,
            b"ET" => Self::EndText,
            b"Tf" => Self::Font,
            b"Td" => Self::Move,
            b"Tm" => Self::TextMatrix,
            b"Tj" => Self::Show,
            b"TJ" => Self::ShowArray,
            b"q" => Self::Save,
            b"Q" => Self::Restore,
            b"cm" => Self::Concat,
            b"S" => Self::Stroke,
            b"f*" => Self::FillEvenOdd,
            b"B" => Self::FillStroke,
            b"B*" => Self::FillEvenOddStroke,
            b"m" | b"l" | b"c" | b"v" | b"y" | b"h" | b"re" | b"W" | b"W*" => Self::Path,
            b"sc" | b"scn" => Self::Color(false),
            b"SC" | b"SCN" => Self::Color(true),
            b"cs" => Self::Space(false),
            b"CS" => Self::Space(true),
            b"g" => Self::Gray(false),
            b"G" => Self::Gray(true),
            b"RG" => Self::Rgb(true),
            b"k" => Self::Cmyk(false),
            b"K" => Self::Cmyk(true),
            b"w" => Self::LineWidth,
            b"J" => Self::LineCap,
            b"j" => Self::LineJoin,
            b"M" => Self::MiterLimit,
            b"d" => Self::Dash,
            b"i" | b"ri" => Self::Hint,
            b"Tc" => Self::CharSpace,
            b"Tw" => Self::WordSpace,
            b"Tz" => Self::HorizontalScale,
            b"TL" => Self::Leading,
            b"Ts" => Self::Rise,
            b"TD" => Self::MoveAndLead,
            b"T*" => Self::NextLine,
            b"'" => Self::NextLineShow,
            b"\"" => Self::NextLineSpaceShow,
            _ => Self::Other,
        }
    }

    /// Rule to fill and whether to stroke, for the painting operators that do not change the path.
    #[inline]
    pub(crate) fn painting(self) -> Option<(Option<FillRule>, bool)> {
        match self {
            Self::Fill => Some((Some(FillRule::NonZero), false)),
            Self::FillEvenOdd => Some((Some(FillRule::EvenOdd), false)),
            Self::Stroke => Some((None, true)),
            Self::FillStroke => Some((Some(FillRule::NonZero), true)),
            Self::FillEvenOddStroke => Some((Some(FillRule::EvenOdd), true)),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_whole_names_are_known() {
        assert_eq!(Op::of(b"T*"), Op::NextLine);
        assert_eq!(Op::of(b"SCN"), Op::Color(true));
        assert_eq!(Op::of(b"'"), Op::NextLineShow);
        let others: [&[u8]; 9] = [
            b"", b"T", b"Tx", b"BTx", b"scnn", b"rgrg", b"b*", b"BDC", b"q\0",
        ];
        for name in others {
            assert_eq!(Op::of(name), Op::Other, "{name:?}");
        }
        assert_eq!(Op::of(b"n").painting(), None);
        assert_eq!(
            Op::of(b"F").painting(),
            Some((Some(FillRule::NonZero), false))
        );
    }
}
