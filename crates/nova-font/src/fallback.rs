//! Clean procedural vector outline fallback for ASCII printable characters (0x20..=0x7E)
//! and `.notdef` when a Standard 14 font is not embedded.
//!
//! All outlines are returned as closed, filled paths on a 1000-unit em square
//! (cap height = 700, x-height = 480, descender = -200) using `nova_core::path::expand_stroke`,
//! ready for direct non-zero winding rasterization.

use crate::GlyphOutline;
use nova_core::path::{LineCap, LineJoin, Path, StrokeStyle, expand_stroke};
use nova_core::{Budget, Matrix};

const FALLBACK_UPEM: f64 = 1000.0;
const STROKE_WIDTH: f64 = 68.0;

/// Returns a filled fallback `GlyphOutline` for any Unicode scalar value.
/// Printable ASCII characters (`0x20..=0x7E`) render clean geometric glyphs;
/// unknown/non-ASCII glyphs render a standard `.notdef` hollow box.
pub fn fallback_glyph_outline(ch: char, budget: &Budget) -> GlyphOutline {
    if ch == ' ' || ch == '\u{00A0}' {
        return GlyphOutline {
            path: Path::new(),
            advance_width: 278.0,
            units_per_em: FALLBACK_UPEM,
            font_matrix: None,
        };
    }

    let (skeleton, advance) = build_ascii_skeleton(ch);
    let style = StrokeStyle {
        line_width: STROKE_WIDTH,
        line_cap: LineCap::Round,
        line_join: LineJoin::Round,
        miter_limit: 4.0,
        dash_array: Vec::new(),
        dash_phase: 0.0,
    };
    let filled = expand_stroke(&skeleton, &style, Matrix::IDENTITY, budget).unwrap_or(skeleton);

    GlyphOutline {
        path: filled,
        advance_width: advance,
        units_per_em: FALLBACK_UPEM,
        font_matrix: None,
    }
}

/// Returns the fallback advance width (in 1000-unit em space) for `ch`.
pub fn fallback_advance_width(ch: char) -> f64 {
    if ch == ' ' || ch == '\u{00A0}' {
        return 278.0;
    }
    build_ascii_skeleton(ch).1
}

/// Helper to draw a circular/elliptical arc approximated cleanly by cubic Bézier segments.
fn push_oval(p: &mut Path, cx: f64, cy: f64, rx: f64, ry: f64) {
    let kx = rx * 0.552_284_749_8;
    let ky = ry * 0.552_284_749_8;
    p.move_to(cx + rx, cy);
    p.cubic_to(cx + rx, cy + ky, cx + kx, cy + ry, cx, cy + ry);
    p.cubic_to(cx - kx, cy + ry, cx - rx, cy + ky, cx - rx, cy);
    p.cubic_to(cx - rx, cy - ky, cx - kx, cy - ry, cx, cy - ry);
    p.cubic_to(cx + kx, cy - ry, cx + rx, cy - ky, cx + rx, cy);
    p.close();
}

fn push_dot(p: &mut Path, x: f64, y: f64) {
    p.move_to(x, y);
    p.line_to(x, y);
}

fn build_ascii_skeleton(ch: char) -> (Path, f64) {
    let mut p = Path::new();
    let adv = match ch {
        '!' => {
            p.move_to(140.0, 700.0);
            p.line_to(140.0, 210.0);
            push_dot(&mut p, 140.0, 40.0);
            278.0
        }
        '"' => {
            p.move_to(120.0, 700.0);
            p.line_to(120.0, 520.0);
            p.move_to(240.0, 700.0);
            p.line_to(240.0, 520.0);
            355.0
        }
        '#' => {
            p.move_to(170.0, 40.0);
            p.line_to(230.0, 680.0);
            p.move_to(370.0, 40.0);
            p.line_to(430.0, 680.0);
            p.move_to(80.0, 240.0);
            p.line_to(500.0, 240.0);
            p.move_to(100.0, 470.0);
            p.line_to(520.0, 470.0);
            556.0
        }
        '$' => {
            p.move_to(280.0, 750.0);
            p.line_to(280.0, -70.0);
            p.move_to(440.0, 580.0);
            p.cubic_to(420.0, 680.0, 120.0, 680.0, 120.0, 520.0);
            p.cubic_to(120.0, 360.0, 450.0, 380.0, 450.0, 200.0);
            p.cubic_to(450.0, 40.0, 130.0, 40.0, 110.0, 160.0);
            556.0
        }
        '%' => {
            push_oval(&mut p, 180.0, 560.0, 90.0, 110.0);
            push_oval(&mut p, 640.0, 150.0, 90.0, 110.0);
            p.move_to(160.0, 40.0);
            p.line_to(660.0, 680.0);
            889.0
        }
        '&' => {
            p.move_to(560.0, 60.0);
            p.line_to(180.0, 480.0);
            p.cubic_to(120.0, 560.0, 160.0, 690.0, 280.0, 690.0);
            p.cubic_to(390.0, 690.0, 430.0, 570.0, 340.0, 480.0);
            p.line_to(140.0, 280.0);
            p.cubic_to(70.0, 190.0, 120.0, 40.0, 260.0, 40.0);
            p.cubic_to(380.0, 40.0, 460.0, 140.0, 540.0, 300.0);
            667.0
        }
        '\'' => {
            p.move_to(100.0, 700.0);
            p.line_to(100.0, 520.0);
            191.0
        }
        '(' => {
            p.move_to(250.0, 720.0);
            p.cubic_to(90.0, 520.0, 90.0, 140.0, 250.0, -80.0);
            333.0
        }
        ')' => {
            p.move_to(90.0, 720.0);
            p.cubic_to(250.0, 520.0, 250.0, 140.0, 90.0, -80.0);
            333.0
        }
        '*' => {
            p.move_to(195.0, 700.0);
            p.line_to(195.0, 440.0);
            p.move_to(80.0, 635.0);
            p.line_to(310.0, 505.0);
            p.move_to(310.0, 635.0);
            p.line_to(80.0, 505.0);
            389.0
        }
        '+' => {
            p.move_to(290.0, 470.0);
            p.line_to(290.0, 110.0);
            p.move_to(110.0, 290.0);
            p.line_to(470.0, 290.0);
            584.0
        }
        ',' => {
            p.move_to(140.0, 70.0);
            p.line_to(110.0, -100.0);
            278.0
        }
        '-' => {
            p.move_to(60.0, 290.0);
            p.line_to(270.0, 290.0);
            333.0
        }
        '.' => {
            push_dot(&mut p, 140.0, 40.0);
            278.0
        }
        '/' => {
            p.move_to(50.0, 0.0);
            p.line_to(230.0, 710.0);
            278.0
        }
        '0' => {
            push_oval(&mut p, 278.0, 355.0, 185.0, 335.0);
            556.0
        }
        '1' => {
            p.move_to(170.0, 560.0);
            p.line_to(300.0, 690.0);
            p.line_to(300.0, 20.0);
            p.move_to(150.0, 20.0);
            p.line_to(430.0, 20.0);
            556.0
        }
        '2' => {
            p.move_to(110.0, 530.0);
            p.cubic_to(110.0, 700.0, 450.0, 700.0, 450.0, 510.0);
            p.cubic_to(450.0, 360.0, 240.0, 240.0, 100.0, 20.0);
            p.line_to(460.0, 20.0);
            556.0
        }
        '3' => {
            p.move_to(120.0, 570.0);
            p.cubic_to(140.0, 700.0, 440.0, 700.0, 440.0, 530.0);
            p.cubic_to(440.0, 420.0, 350.0, 370.0, 240.0, 370.0);
            p.cubic_to(380.0, 370.0, 460.0, 300.0, 460.0, 180.0);
            p.cubic_to(460.0, 10.0, 140.0, 10.0, 110.0, 140.0);
            556.0
        }
        '4' => {
            p.move_to(380.0, 20.0);
            p.line_to(380.0, 690.0);
            p.line_to(90.0, 230.0);
            p.line_to(480.0, 230.0);
            556.0
        }
        '5' => {
            p.move_to(440.0, 690.0);
            p.line_to(150.0, 690.0);
            p.line_to(120.0, 410.0);
            p.cubic_to(210.0, 480.0, 460.0, 460.0, 460.0, 230.0);
            p.cubic_to(460.0, 10.0, 160.0, 10.0, 110.0, 130.0);
            556.0
        }
        '6' => {
            p.move_to(430.0, 590.0);
            p.cubic_to(380.0, 710.0, 120.0, 700.0, 110.0, 360.0);
            p.cubic_to(100.0, 20.0, 450.0, 10.0, 450.0, 230.0);
            p.cubic_to(450.0, 440.0, 140.0, 440.0, 115.0, 280.0);
            556.0
        }
        '7' => {
            p.move_to(100.0, 690.0);
            p.line_to(460.0, 690.0);
            p.line_to(210.0, 20.0);
            556.0
        }
        '8' => {
            push_oval(&mut p, 278.0, 525.0, 155.0, 165.0);
            push_oval(&mut p, 278.0, 190.0, 175.0, 170.0);
            556.0
        }
        '9' => {
            p.move_to(125.0, 120.0);
            p.cubic_to(180.0, 0.0, 440.0, 10.0, 445.0, 350.0);
            p.cubic_to(450.0, 690.0, 110.0, 700.0, 110.0, 480.0);
            p.cubic_to(110.0, 270.0, 420.0, 270.0, 440.0, 430.0);
            556.0
        }
        ':' => {
            push_dot(&mut p, 140.0, 440.0);
            push_dot(&mut p, 140.0, 40.0);
            278.0
        }
        ';' => {
            push_dot(&mut p, 140.0, 440.0);
            p.move_to(140.0, 70.0);
            p.line_to(110.0, -100.0);
            278.0
        }
        '<' => {
            p.move_to(460.0, 500.0);
            p.line_to(110.0, 290.0);
            p.line_to(460.0, 80.0);
            584.0
        }
        '=' => {
            p.move_to(100.0, 390.0);
            p.line_to(480.0, 390.0);
            p.move_to(100.0, 200.0);
            p.line_to(480.0, 200.0);
            584.0
        }
        '>' => {
            p.move_to(110.0, 500.0);
            p.line_to(460.0, 290.0);
            p.line_to(110.0, 80.0);
            584.0
        }
        '?' => {
            p.move_to(120.0, 540.0);
            p.cubic_to(120.0, 700.0, 440.0, 700.0, 440.0, 530.0);
            p.cubic_to(440.0, 380.0, 275.0, 370.0, 275.0, 220.0);
            push_dot(&mut p, 275.0, 40.0);
            556.0
        }
        '@' => {
            push_oval(&mut p, 480.0, 340.0, 140.0, 150.0);
            p.move_to(620.0, 490.0);
            p.line_to(620.0, 220.0);
            p.cubic_to(620.0, 140.0, 760.0, 160.0, 780.0, 350.0);
            p.cubic_to(800.0, 620.0, 540.0, 710.0, 340.0, 650.0);
            p.cubic_to(100.0, 580.0, 90.0, 130.0, 340.0, 40.0);
            p.cubic_to(480.0, -10.0, 640.0, 20.0, 730.0, 100.0);
            920.0
        }
        'A' => {
            p.move_to(70.0, 20.0);
            p.line_to(333.0, 700.0);
            p.line_to(596.0, 20.0);
            p.move_to(170.0, 240.0);
            p.line_to(496.0, 240.0);
            667.0
        }
        'B' => {
            p.move_to(120.0, 20.0);
            p.line_to(120.0, 700.0);
            p.line_to(360.0, 700.0);
            p.cubic_to(530.0, 700.0, 530.0, 380.0, 350.0, 380.0);
            p.line_to(120.0, 380.0);
            p.move_to(350.0, 380.0);
            p.cubic_to(570.0, 380.0, 570.0, 20.0, 360.0, 20.0);
            p.line_to(120.0, 20.0);
            667.0
        }
        'C' => {
            p.move_to(610.0, 560.0);
            p.cubic_to(550.0, 720.0, 110.0, 720.0, 110.0, 360.0);
            p.cubic_to(110.0, 0.0, 550.0, 0.0, 610.0, 160.0);
            722.0
        }
        'D' => {
            p.move_to(120.0, 20.0);
            p.line_to(120.0, 700.0);
            p.line_to(330.0, 700.0);
            p.cubic_to(620.0, 700.0, 620.0, 20.0, 330.0, 20.0);
            p.close();
            722.0
        }
        'E' => {
            p.move_to(550.0, 700.0);
            p.line_to(120.0, 700.0);
            p.line_to(120.0, 20.0);
            p.line_to(560.0, 20.0);
            p.move_to(120.0, 370.0);
            p.line_to(490.0, 370.0);
            667.0
        }
        'F' => {
            p.move_to(530.0, 700.0);
            p.line_to(120.0, 700.0);
            p.line_to(120.0, 20.0);
            p.move_to(120.0, 370.0);
            p.line_to(470.0, 370.0);
            611.0
        }
        'G' => {
            p.move_to(640.0, 560.0);
            p.cubic_to(580.0, 720.0, 110.0, 720.0, 110.0, 360.0);
            p.cubic_to(110.0, 0.0, 560.0, 0.0, 640.0, 150.0);
            p.line_to(640.0, 340.0);
            p.line_to(400.0, 340.0);
            778.0
        }
        'H' => {
            p.move_to(120.0, 20.0);
            p.line_to(120.0, 700.0);
            p.move_to(600.0, 20.0);
            p.line_to(600.0, 700.0);
            p.move_to(120.0, 370.0);
            p.line_to(600.0, 370.0);
            722.0
        }
        'I' => {
            p.move_to(140.0, 20.0);
            p.line_to(140.0, 700.0);
            278.0
        }
        'J' => {
            p.move_to(400.0, 700.0);
            p.line_to(400.0, 220.0);
            p.cubic_to(400.0, 0.0, 100.0, 0.0, 90.0, 180.0);
            500.0
        }
        'K' => {
            p.move_to(120.0, 20.0);
            p.line_to(120.0, 700.0);
            p.move_to(560.0, 700.0);
            p.line_to(140.0, 330.0);
            p.move_to(260.0, 430.0);
            p.line_to(580.0, 20.0);
            667.0
        }
        'L' => {
            p.move_to(120.0, 700.0);
            p.line_to(120.0, 20.0);
            p.line_to(500.0, 20.0);
            556.0
        }
        'M' => {
            p.move_to(100.0, 20.0);
            p.line_to(100.0, 700.0);
            p.line_to(416.0, 120.0);
            p.line_to(733.0, 700.0);
            p.line_to(733.0, 20.0);
            833.0
        }
        'N' => {
            p.move_to(120.0, 20.0);
            p.line_to(120.0, 700.0);
            p.line_to(600.0, 20.0);
            p.line_to(600.0, 700.0);
            722.0
        }
        'O' => {
            push_oval(&mut p, 389.0, 360.0, 280.0, 340.0);
            778.0
        }
        'P' => {
            p.move_to(120.0, 20.0);
            p.line_to(120.0, 700.0);
            p.line_to(370.0, 700.0);
            p.cubic_to(580.0, 700.0, 580.0, 350.0, 370.0, 350.0);
            p.line_to(120.0, 350.0);
            667.0
        }
        'Q' => {
            push_oval(&mut p, 389.0, 360.0, 280.0, 340.0);
            p.move_to(440.0, 180.0);
            p.line_to(680.0, -30.0);
            778.0
        }
        'R' => {
            p.move_to(120.0, 20.0);
            p.line_to(120.0, 700.0);
            p.line_to(380.0, 700.0);
            p.cubic_to(590.0, 700.0, 590.0, 360.0, 380.0, 360.0);
            p.line_to(120.0, 360.0);
            p.move_to(370.0, 360.0);
            p.line_to(590.0, 20.0);
            722.0
        }
        'S' => {
            p.move_to(540.0, 580.0);
            p.cubic_to(520.0, 720.0, 110.0, 720.0, 110.0, 530.0);
            p.cubic_to(110.0, 350.0, 560.0, 390.0, 560.0, 190.0);
            p.cubic_to(560.0, 0.0, 120.0, 0.0, 100.0, 150.0);
            667.0
        }
        'T' => {
            p.move_to(60.0, 700.0);
            p.line_to(550.0, 700.0);
            p.move_to(305.0, 700.0);
            p.line_to(305.0, 20.0);
            611.0
        }
        'U' => {
            p.move_to(120.0, 700.0);
            p.line_to(120.0, 250.0);
            p.cubic_to(120.0, 0.0, 600.0, 0.0, 600.0, 250.0);
            p.line_to(600.0, 700.0);
            722.0
        }
        'V' => {
            p.move_to(70.0, 700.0);
            p.line_to(333.0, 20.0);
            p.line_to(596.0, 700.0);
            667.0
        }
        'W' => {
            p.move_to(70.0, 700.0);
            p.line_to(240.0, 20.0);
            p.line_to(472.0, 580.0);
            p.line_to(704.0, 20.0);
            p.line_to(874.0, 700.0);
            944.0
        }
        'X' => {
            p.move_to(90.0, 700.0);
            p.line_to(577.0, 20.0);
            p.move_to(577.0, 700.0);
            p.line_to(90.0, 20.0);
            667.0
        }
        'Y' => {
            p.move_to(80.0, 700.0);
            p.line_to(333.0, 350.0);
            p.line_to(587.0, 700.0);
            p.move_to(333.0, 350.0);
            p.line_to(333.0, 20.0);
            667.0
        }
        'Z' => {
            p.move_to(90.0, 700.0);
            p.line_to(520.0, 700.0);
            p.line_to(90.0, 20.0);
            p.line_to(530.0, 20.0);
            611.0
        }
        '[' => {
            p.move_to(220.0, 720.0);
            p.line_to(100.0, 720.0);
            p.line_to(100.0, -80.0);
            p.line_to(220.0, -80.0);
            278.0
        }
        '\\' => {
            p.move_to(50.0, 710.0);
            p.line_to(230.0, 0.0);
            278.0
        }
        ']' => {
            p.move_to(60.0, 720.0);
            p.line_to(180.0, 720.0);
            p.line_to(180.0, -80.0);
            p.line_to(60.0, -80.0);
            278.0
        }
        '^' => {
            p.move_to(80.0, 500.0);
            p.line_to(235.0, 710.0);
            p.line_to(390.0, 500.0);
            469.0
        }
        '_' => {
            p.move_to(20.0, -80.0);
            p.line_to(536.0, -80.0);
            556.0
        }
        '`' => {
            p.move_to(120.0, 720.0);
            p.line_to(220.0, 580.0);
            333.0
        }
        'a' => {
            p.move_to(120.0, 410.0);
            p.cubic_to(150.0, 510.0, 430.0, 510.0, 430.0, 350.0);
            p.line_to(430.0, 20.0);
            p.move_to(430.0, 260.0);
            p.cubic_to(140.0, 280.0, 90.0, 200.0, 90.0, 120.0);
            p.cubic_to(90.0, 10.0, 290.0, -10.0, 430.0, 120.0);
            556.0
        }
        'b' => {
            p.move_to(110.0, 720.0);
            p.line_to(110.0, 20.0);
            push_oval(&mut p, 285.0, 250.0, 175.0, 230.0);
            556.0
        }
        'c' => {
            p.move_to(430.0, 390.0);
            p.cubic_to(380.0, 510.0, 100.0, 510.0, 100.0, 250.0);
            p.cubic_to(100.0, -10.0, 380.0, -10.0, 430.0, 110.0);
            500.0
        }
        'd' => {
            p.move_to(445.0, 720.0);
            p.line_to(445.0, 20.0);
            push_oval(&mut p, 270.0, 250.0, 175.0, 230.0);
            556.0
        }
        'e' => {
            p.move_to(100.0, 260.0);
            p.line_to(460.0, 260.0);
            p.cubic_to(460.0, 510.0, 100.0, 520.0, 100.0, 250.0);
            p.cubic_to(100.0, -10.0, 390.0, -10.0, 450.0, 110.0);
            556.0
        }
        'f' => {
            p.move_to(250.0, 700.0);
            p.cubic_to(160.0, 720.0, 130.0, 680.0, 130.0, 570.0);
            p.line_to(130.0, 20.0);
            p.move_to(50.0, 470.0);
            p.line_to(240.0, 470.0);
            278.0
        }
        'g' => {
            push_oval(&mut p, 270.0, 260.0, 170.0, 220.0);
            p.move_to(440.0, 480.0);
            p.line_to(440.0, -40.0);
            p.cubic_to(440.0, -210.0, 150.0, -210.0, 120.0, -90.0);
            556.0
        }
        'h' => {
            p.move_to(110.0, 720.0);
            p.line_to(110.0, 20.0);
            p.move_to(110.0, 320.0);
            p.cubic_to(140.0, 500.0, 440.0, 520.0, 440.0, 320.0);
            p.line_to(440.0, 20.0);
            556.0
        }
        'i' => {
            p.move_to(110.0, 470.0);
            p.line_to(110.0, 20.0);
            push_dot(&mut p, 110.0, 640.0);
            222.0
        }
        'j' => {
            p.move_to(130.0, 470.0);
            p.line_to(130.0, -80.0);
            p.cubic_to(130.0, -180.0, 60.0, -190.0, 20.0, -160.0);
            push_dot(&mut p, 130.0, 640.0);
            222.0
        }
        'k' => {
            p.move_to(110.0, 720.0);
            p.line_to(110.0, 20.0);
            p.move_to(420.0, 480.0);
            p.line_to(120.0, 210.0);
            p.move_to(220.0, 300.0);
            p.line_to(440.0, 20.0);
            500.0
        }
        'l' => {
            p.move_to(110.0, 720.0);
            p.line_to(110.0, 20.0);
            222.0
        }
        'm' => {
            p.move_to(100.0, 480.0);
            p.line_to(100.0, 20.0);
            p.move_to(100.0, 340.0);
            p.cubic_to(130.0, 500.0, 410.0, 510.0, 410.0, 340.0);
            p.line_to(410.0, 20.0);
            p.move_to(410.0, 340.0);
            p.cubic_to(440.0, 500.0, 730.0, 510.0, 730.0, 340.0);
            p.line_to(730.0, 20.0);
            833.0
        }
        'n' => {
            p.move_to(110.0, 480.0);
            p.line_to(110.0, 20.0);
            p.move_to(110.0, 340.0);
            p.cubic_to(140.0, 500.0, 440.0, 510.0, 440.0, 340.0);
            p.line_to(440.0, 20.0);
            556.0
        }
        'o' => {
            push_oval(&mut p, 278.0, 250.0, 180.0, 230.0);
            556.0
        }
        'p' => {
            p.move_to(110.0, 480.0);
            p.line_to(110.0, -190.0);
            push_oval(&mut p, 285.0, 250.0, 175.0, 230.0);
            556.0
        }
        'q' => {
            p.move_to(445.0, 480.0);
            p.line_to(445.0, -190.0);
            push_oval(&mut p, 270.0, 250.0, 175.0, 230.0);
            556.0
        }
        'r' => {
            p.move_to(110.0, 480.0);
            p.line_to(110.0, 20.0);
            p.move_to(110.0, 340.0);
            p.cubic_to(150.0, 480.0, 240.0, 490.0, 300.0, 470.0);
            333.0
        }
        's' => {
            p.move_to(410.0, 410.0);
            p.cubic_to(390.0, 510.0, 100.0, 510.0, 100.0, 380.0);
            p.cubic_to(100.0, 240.0, 420.0, 270.0, 420.0, 130.0);
            p.cubic_to(420.0, 0.0, 110.0, 0.0, 90.0, 110.0);
            500.0
        }
        't' => {
            p.move_to(130.0, 620.0);
            p.line_to(130.0, 100.0);
            p.cubic_to(130.0, 10.0, 190.0, 10.0, 240.0, 20.0);
            p.move_to(50.0, 470.0);
            p.line_to(240.0, 470.0);
            278.0
        }
        'u' => {
            p.move_to(110.0, 480.0);
            p.line_to(110.0, 170.0);
            p.cubic_to(110.0, 0.0, 440.0, 0.0, 440.0, 170.0);
            p.line_to(440.0, 480.0);
            p.move_to(440.0, 170.0);
            p.line_to(440.0, 20.0);
            556.0
        }
        'v' => {
            p.move_to(70.0, 480.0);
            p.line_to(250.0, 20.0);
            p.line_to(430.0, 480.0);
            500.0
        }
        'w' => {
            p.move_to(60.0, 480.0);
            p.line_to(190.0, 20.0);
            p.line_to(361.0, 420.0);
            p.line_to(532.0, 20.0);
            p.line_to(662.0, 480.0);
            722.0
        }
        'x' => {
            p.move_to(80.0, 480.0);
            p.line_to(420.0, 20.0);
            p.move_to(420.0, 480.0);
            p.line_to(80.0, 20.0);
            500.0
        }
        'y' => {
            p.move_to(70.0, 480.0);
            p.line_to(250.0, 30.0);
            p.move_to(430.0, 480.0);
            p.line_to(190.0, -130.0);
            p.cubic_to(160.0, -190.0, 110.0, -190.0, 70.0, -170.0);
            500.0
        }
        'z' => {
            p.move_to(80.0, 480.0);
            p.line_to(420.0, 480.0);
            p.line_to(80.0, 20.0);
            p.line_to(420.0, 20.0);
            500.0
        }
        '{' => {
            p.move_to(270.0, 720.0);
            p.cubic_to(150.0, 720.0, 180.0, 420.0, 90.0, 320.0);
            p.cubic_to(180.0, 220.0, 150.0, -80.0, 270.0, -80.0);
            334.0
        }
        '|' => {
            p.move_to(130.0, 720.0);
            p.line_to(130.0, -120.0);
            260.0
        }
        '}' => {
            p.move_to(60.0, 720.0);
            p.cubic_to(180.0, 720.0, 150.0, 420.0, 240.0, 320.0);
            p.cubic_to(150.0, 220.0, 180.0, -80.0, 60.0, -80.0);
            334.0
        }
        '~' => {
            p.move_to(70.0, 280.0);
            p.cubic_to(170.0, 430.0, 390.0, 160.0, 510.0, 310.0);
            584.0
        }
        _ => {
            // Standard `.notdef` rectangular box
            p.move_to(90.0, 20.0);
            p.line_to(466.0, 20.0);
            p.line_to(466.0, 680.0);
            p.line_to(90.0, 680.0);
            p.close();
            556.0
        }
    };
    (p, adv)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fallback_generates_filled_outlines_for_printable_ascii() {
        let budget = Budget::default();
        for b in 0x21u8..=0x7Eu8 {
            let ch = b as char;
            let outline = fallback_glyph_outline(ch, &budget);
            assert!(
                !outline.path.is_empty(),
                "expected non-empty fallback path for {:?}",
                ch
            );
            assert!(outline.advance_width > 0.0);
            assert!((outline.units_per_em - 1000.0).abs() < 1e-6);
        }
        let sp = fallback_glyph_outline(' ', &budget);
        assert!(sp.path.is_empty());
        assert!(sp.advance_width > 0.0);
    }
}
