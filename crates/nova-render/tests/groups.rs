//! Random scenes of nested transparency groups, compared with the formulas of ISO 32000-1 §11.4.8.
//!
//! Everything is made of rectangles that cover whole pixels, so the formulas can be applied to each
//! pixel on its own.

mod support;

use std::fmt::Write;
use support::{Doc, SIDE};

/// Colour and alpha.
type Color = [f64; 3];

/// Pixels `x0..x1` by `y0..y1` from the lower left corner.
#[derive(Clone, Copy)]
struct Area([u32; 4]);

impl Area {
    fn has(self, x: u32, y: u32) -> bool {
        let Self([x0, y0, x1, y1]) = self;
        (x0..x1).contains(&x) && (y0..y1).contains(&y)
    }

    fn operands(self) -> String {
        let Self([x0, y0, x1, y1]) = self;
        format!("{x0} {y0} {} {}", x1 - x0, y1 - y0)
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Mode {
    Normal,
    Multiply,
    Screen,
    Overlay,
    Darken,
    Lighten,
    HardLight,
    Difference,
    Exclusion,
}

impl Mode {
    const ALL: [Self; 9] = [
        Self::Normal,
        Self::Multiply,
        Self::Screen,
        Self::Overlay,
        Self::Darken,
        Self::Lighten,
        Self::HardLight,
        Self::Difference,
        Self::Exclusion,
    ];

    /// Table 136.
    fn blend(self, b: f64, s: f64) -> f64 {
        let hard_light = |b: f64, s: f64| {
            if s <= 0.5 {
                b * 2.0 * s
            } else {
                b + (2.0 * s - 1.0) - b * (2.0 * s - 1.0)
            }
        };
        match self {
            Self::Normal => s,
            Self::Multiply => b * s,
            Self::Screen => b + s - b * s,
            Self::Overlay => hard_light(s, b),
            Self::Darken => b.min(s),
            Self::Lighten => b.max(s),
            Self::HardLight => hard_light(b, s),
            Self::Difference => (b - s).abs(),
            Self::Exclusion => b + s - 2.0 * b * s,
        }
    }
}

/// How a rectangle gets its colour.
#[derive(Clone, Copy)]
enum Paint {
    Path,
    Image,
    /// From the first colour to the second one across the page, with `sh` or as a pattern.
    Shading(Color, bool),
}

enum Kind {
    Flat(Paint, Color),
    Group {
        isolated: bool,
        knockout: bool,
        elements: Vec<Element>,
    },
}

#[derive(Clone, Copy)]
struct SoftMask {
    is_luminosity: bool,
    area: Area,
    value: f64,
}

struct Element {
    kind: Kind,
    area: Area,
    alpha: f64,
    mode: Mode,
    mask: Option<SoftMask>,
}

// ---- Formulas ---------------------------------------------------------------------------------

/// Colour, shape and opacity of an element, or of the result of a group.
type Source = (Color, f64, f64);

impl Element {
    /// `backdrop` has the colour and alpha of what is behind the element.
    fn at(&self, x: u32, y: u32, backdrop: (Color, f64)) -> Source {
        if !self.area.has(x, y) {
            return ([0.0; 3], 0.0, 0.0);
        }
        let (color, shape, alpha) = match &self.kind {
            Kind::Flat(Paint::Shading(other, _), color) => {
                let t = (f64::from(x) + 0.5) / f64::from(SIDE);
                let mixed = |i: usize| color[i] + (other[i] - color[i]) * t;
                (std::array::from_fn(mixed), 1.0, 1.0)
            }
            Kind::Flat(_, color) => (*color, 1.0, 1.0),
            Kind::Group {
                isolated,
                knockout,
                elements,
            } => {
                let backdrop = if *isolated { ([0.0; 3], 0.0) } else { backdrop };
                group(elements, *knockout, backdrop, x, y)
            }
        };
        let mask = self
            .mask
            .map_or(1.0, |m| if m.area.has(x, y) { m.value } else { 0.0 });
        (color, shape, alpha * self.alpha * mask)
    }
}

fn group(elements: &[Element], knockout: bool, initial: (Color, f64), x: u32, y: u32) -> Source {
    let (initial_color, initial_alpha) = initial;
    let (mut color, mut alpha) = initial;
    let (mut group_shape, mut group_alpha) = (0.0, 0.0);
    for element in elements {
        let (behind, behind_alpha) = if knockout { initial } else { (color, alpha) };
        let (source, shape, source_alpha) = element.at(x, y, (behind, behind_alpha));
        let kept = if knockout { 0.0 } else { group_alpha };
        group_shape += shape - group_shape * shape;
        group_alpha = (1.0 - shape) * group_alpha + (shape - source_alpha) * kept + source_alpha;
        let after = initial_alpha + group_alpha - initial_alpha * group_alpha;
        if after > 0.0 {
            color = std::array::from_fn(|i| {
                let blended = (1.0 - behind_alpha) * source[i]
                    + behind_alpha * element.mode.blend(behind[i], source[i]);
                ((1.0 - shape) * alpha * color[i]
                    + (shape - source_alpha) * behind_alpha * behind[i]
                    + source_alpha * blended)
                    / after
            });
        }
        alpha = after;
    }
    if group_alpha > 0.0 {
        let own = initial_alpha / group_alpha - initial_alpha;
        color = std::array::from_fn(|i| color[i] + (color[i] - initial_color[i]) * own);
    }
    (color, group_shape, group_alpha)
}

// ---- Files ------------------------------------------------------------------------------------

/// Objects of a file being written.
struct Writer {
    doc: Doc,
    next: u32,
    states: String,
    forms: String,
    shadings: String,
    patterns: String,
}

impl Writer {
    fn new() -> Self {
        Self {
            doc: Doc::new(),
            next: 10,
            states: String::new(),
            forms: String::new(),
            shadings: String::new(),
            patterns: String::new(),
        }
    }

    fn stream(&mut self, entries: &str, data: &[u8]) -> u32 {
        let number = self.next;
        self.next += 1;
        self.doc = std::mem::take(&mut self.doc).stream(number, entries, data);
        number
    }

    fn color([r, g, b]: Color) -> String {
        format!("{r} {g} {b}")
    }

    fn mask(&mut self, mask: SoftMask) -> String {
        let (area, value) = (mask.area.operands(), mask.value);
        let (kind, content, resources) = if mask.is_luminosity {
            (
                "Luminosity",
                format!("{value} g {area} re f"),
                String::new(),
            )
        } else {
            let resources = format!("/ExtGState << /A << /ca {value} >> >>");
            ("Alpha", format!("/A gs {area} re f"), resources)
        };
        let entries = format!(
            "/Subtype /Form /BBox [0 0 {SIDE} {SIDE}] /Resources << {resources} >> \
             /Group << /S /Transparency /CS /DeviceGray >>"
        );
        let group = self.stream(&entries, content.as_bytes());
        format!("/SMask << /S /{kind} /G {group} 0 R >>")
    }

    /// Operators that paint an element.
    fn element(&mut self, element: &Element) -> String {
        let id = self.next;
        self.next += 1;
        let mask = element.mask.map(|m| self.mask(m)).unwrap_or_default();
        let (alpha, mode) = (element.alpha, element.mode);
        write!(
            self.states,
            "/S{id} << /ca {alpha} /BM /{mode:?} {mask} >> "
        )
        .unwrap();
        let area = element.area.operands();
        let paint = match &element.kind {
            Kind::Flat(Paint::Path, color) => format!("{} rg {area} re f", Self::color(*color)),
            Kind::Flat(Paint::Image, color) => {
                let entries = "/Subtype /Image /Width 1 /Height 1 /ColorSpace /DeviceRGB \
                               /BitsPerComponent 8";
                let image = self.stream(entries, &color.map(|c| (c * 255.0).round() as u8));
                write!(self.forms, "/X{id} {image} 0 R ").unwrap();
                let Area([x0, y0, x1, y1]) = element.area;
                format!("{} 0 0 {} {x0} {y0} cm /X{id} Do", x1 - x0, y1 - y0)
            }
            Kind::Flat(Paint::Shading(other, is_pattern), color) => {
                let shading = format!(
                    "<< /ShadingType 2 /ColorSpace /DeviceRGB /Coords [0 0 {SIDE} 0] /Function \
                     << /FunctionType 2 /Domain [0 1] /N 1 /C0 [{}] /C1 [{}] >> >>",
                    Self::color(*color),
                    Self::color(*other)
                );
                if *is_pattern {
                    let pattern = format!("/P{id} << /PatternType 2 /Shading {shading} >> ");
                    self.patterns.push_str(&pattern);
                    format!("/Pattern cs /P{id} scn {area} re f")
                } else {
                    write!(self.shadings, "/H{id} {shading} ").unwrap();
                    format!("{area} re W n /H{id} sh")
                }
            }
            Kind::Group {
                isolated,
                knockout,
                elements,
            } => {
                let content = self.elements(elements);
                let Area([x0, y0, x1, y1]) = element.area;
                let entries = format!(
                    "/Subtype /Form /BBox [{x0} {y0} {x1} {y1}] /Group << /S /Transparency \
                     /CS /DeviceRGB /I {isolated} /K {knockout} >> /Resources 9 0 R"
                );
                let form = self.stream(&entries, content.as_bytes());
                write!(self.forms, "/X{id} {form} 0 R ").unwrap();
                format!("/X{id} Do")
            }
        };
        format!("q /S{id} gs {paint} Q\n")
    }

    fn elements(&mut self, elements: &[Element]) -> String {
        elements.iter().map(|e| self.element(e)).collect()
    }

    fn finish(self) -> Doc {
        let resources = format!(
            "/ExtGState << {} >> /XObject << {} >> /Shading << {} >> /Pattern << {} >>",
            self.states, self.forms, self.shadings, self.patterns
        );
        self.doc
            .object(9, &format!("<< {resources} >>"))
            .resources(&resources)
    }
}

// ---- Scenes -----------------------------------------------------------------------------------

struct Random(u64);

impl Random {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15))
    }

    fn below(&mut self, n: u32) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 32) % u64::from(n)) as u32
    }

    fn one_in(&mut self, n: u32) -> bool {
        self.below(n) == 0
    }

    fn area(&mut self) -> Area {
        let mut side = || {
            let (a, b) = (self.below(SIDE + 1), self.below(SIDE + 1));
            if a == b {
                (0, SIDE)
            } else {
                (a.min(b), a.max(b))
            }
        };
        let ((x0, x1), (y0, y1)) = (side(), side());
        Area([x0, y0, x1, y1])
    }

    /// Exact with 8 bits.
    fn unit(&mut self) -> f64 {
        f64::from(self.below(6)) * 0.2
    }

    fn color(&mut self) -> Color {
        std::array::from_fn(|_| self.unit())
    }

    fn element(&mut self, depth: u32) -> Element {
        let kind = if depth > 0 && self.one_in(2) {
            Kind::Group {
                isolated: self.one_in(2),
                knockout: self.one_in(3),
                elements: (0..1 + self.below(4))
                    .map(|_| self.element(depth - 1))
                    .collect(),
            }
        } else {
            let paint = match self.below(6) {
                0 => Paint::Image,
                1 => Paint::Shading(self.color(), false),
                2 => Paint::Shading(self.color(), true),
                _ => Paint::Path,
            };
            Kind::Flat(paint, self.color())
        };
        Element {
            kind,
            area: self.area(),
            alpha: if self.one_in(2) { 1.0 } else { self.unit() },
            mode: if self.one_in(2) {
                Mode::Normal
            } else {
                Mode::ALL[self.below(9) as usize]
            },
            mask: self.one_in(6).then(|| SoftMask {
                is_luminosity: self.one_in(2),
                area: self.area(),
                value: self.unit(),
            }),
        }
    }
}

fn check(name: &str, elements: &[Element]) {
    let mut writer = Writer::new();
    let content = writer.elements(elements);
    let page = writer.finish().render(&content);
    for (y, x) in (0..SIDE).flat_map(|y| (0..SIDE).map(move |x| (y, x))) {
        let (color, _, alpha) = group(elements, false, ([0.0; 3], 0.0), x, y);
        let expected = color.map(|c| 255.0 * (alpha * c + 1.0 - alpha));
        let actual = page.at(x, y);
        let is_near = |(a, e): (&u8, &f64)| (f64::from(*a) - e).abs() <= 1.5;
        assert!(
            actual.iter().zip(&expected).all(is_near),
            "{name}, pixel ({x}, {y}): {actual:?} instead of {expected:?}\n{content}"
        );
    }
}

#[test]
fn random_scenes_follow_the_formulas() {
    for seed in 1..=300 {
        let mut random = Random::new(seed);
        let count = 1 + random.below(8);
        let elements: Vec<_> = (0..count).map(|_| random.element(3)).collect();
        check(&format!("scene {seed}"), &elements);
    }
}

#[test]
fn deep_groups_follow_the_formulas() {
    // More of them inside one another than are kept for later.
    for seed in 1..=30 {
        let mut random = Random::new(seed);
        let mut inner = random.element(0);
        for _ in 0..14 {
            let (before, after) = (random.element(0), random.element(0));
            inner = Element {
                kind: Kind::Group {
                    isolated: random.one_in(3),
                    knockout: random.one_in(4),
                    elements: vec![before, inner, after],
                },
                area: Area([seed as u32 % 7, 3, 90, 95]),
                alpha: if random.one_in(2) { 1.0 } else { 0.8 },
                mode: Mode::ALL[random.below(9) as usize],
                mask: None,
            };
        }
        check(&format!("scene {seed}"), &[random.element(0), inner]);
    }
}

#[test]
fn a_mask_may_draw_the_form_that_it_masks() {
    // The group of a mask is evaluated on its own (§11.5), so the form that is being painted when
    // the mask is needed is not inside of itself.
    let form = "/Type /XObject /Subtype /Form /BBox [0 0 100 100]";
    let doc = |form_entries: &str, kind: &str| {
        Doc::new()
            .resources("/XObject << /F 10 0 R >> /ExtGState << /M 12 0 R >>")
            .stream(
                10,
                &format!("{form} {form_entries}"),
                "1 g 10 10 80 80 re f",
            )
            .stream(
                11,
                &format!(
                    "{form} /Group << /S /Transparency /CS /DeviceGray >> /Resources << \
                     /XObject << /F 10 0 R >> /ExtGState << /H << /ca 0.5 >> >> >>"
                ),
                "/H gs /F Do",
            )
            .object(12, &format!("<< /SMask << /S /{kind} /G 11 0 R >> >>"))
    };
    for form_entries in ["", "/Group << /S /Transparency >>"] {
        for kind in ["Alpha", "Luminosity"] {
            let doc = doc(form_entries, kind);
            // More than once: the mask is remembered.
            for content in ["/M gs /F Do", "q /M gs 0 0 1 1 re f /F Do Q"] {
                let picture = doc.render(format!("1 0 0 rg 0 0 100 100 re f {content}"));
                picture.check((50, 50), [255, 128, 128], 1);
                picture.check((5, 50), [255, 0, 0], 0);
            }
        }
    }
}
