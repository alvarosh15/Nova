# Nova

A PDF 1.7 rendering engine written from scratch in **pure safe Rust (`std` only, zero external crates, `#![forbid(unsafe_code)]`)**, paired with a native macOS AppKit viewer (`Nova.app`).

Built from the ISO 32000-1 specification and open codec/font standards, targeting strict correctness, hostile-PDF resilience, low memory footprint, and fast interactive rendering.

## Highlights

- **Zero external dependencies**: `Cargo.lock` contains only the 8 internal `nova-*` workspace crates — pure Rust `std`, no `build.rs`, no proc-macros, no FFI, and no wrappers around MuPDF, PDFium, Poppler, FreeType, or any C/C++ library.
- **100% safe Rust**: `#![forbid(unsafe_code)]` enforced workspace-wide across every crate.
- **Bounded resource usage**: explicit memory, recursion-depth, work, and TrueType VM instruction budgets protect against malformed and adversarial PDFs.
- **Native macOS viewer**: Swift + AppKit reader (`apps/macos/`) powered 100% by `nova --serve` (zero PDFKit) with Retina 2× rendering, text selection & copy, full-document search (`⌘F`) with highlights, thumbnails/outline/search sidebar, clickable links with Back/Forward history, two-page spread, pinch-to-zoom, Sepia/Smart Dark reading modes, native tabs, printing, PNG export, and live frame telemetry.
- **Open standards & transparent attribution**: implemented from ISO 32000-1/2, RFC 1950/1951/2083, ITU-T T.4/T.6/T.81/T.88/T.800, OpenType/TrueType/CFF/Type 1, ICC.1, and FIPS 197. Bundled third-party mapping tables (Adobe Glyph List, Adobe CJK CMap/CID-to-Unicode resources) are documented with full license notices in [NOTICE](NOTICE).

## Requirements & Quick Start

Requires **Rust 1.88+** (2024 edition).

```sh
# Build the release binary
cargo build --release --locked

# Render page 1 with longest side 1000 px (emits JSON events on stdout, writes /tmp/out_p1.ppm)
./target/release/nova document.pdf 1000 /tmp/out 1

# Persistent interactive session mode (reuses parsed document & caches across stdin requests)
./target/release/nova --serve document.pdf

# Run the workspace test suite and lints
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
```

### Native macOS Viewer (`Nova.app`)

```sh
./apps/macos/build.sh
open apps/macos/Nova.app
```

## Workspace Architecture (8 Crates)

| Crate | Responsibility |
|---|---|
| `nova-core` | `f64` geometry, paths, `Pixmap`/PPM I/O, `Budget`, reusable `std::thread::scope` pool |
| `nova-codec` | Flate (sequential, parallel, and streaming), PNG/TIFF predictors, LZW, RLE, ASCIIHex/ASCII85 (in-memory & streaming), CCITT G3/G4, JPEG (baseline, progressive, CMYK/YCCK, 1/2–1/8 IDCT scaling), JBIG2 (T.88), JPEG 2000 (T.800 with DWT resolution-level scaling), RC4 & AES-128/256 (PDF R2–R6) |
| `nova-ps` | PDF Functions Type 0/2/3/4, SSA register compiler with algebraic canonicalization, exact cycle detection (Brent's algorithm), and batched evaluators |
| `nova-color` | ISO §8.6 color spaces (`Device*`, `Cal*`, `Lab`, `Indexed`, `Separation`, `DeviceN`, `ICCBased`, `Pattern`), ICC v2/v4 profiles, ISO 12647-2 Neugebauer CMYK, and all 16 §11.3 blend modes |
| `nova-font` | TrueType/OpenType/TTC + bounded bytecode VM, CFF/Type 1C/CID, Type 1, `O(log n)` CMap engine, Adobe-Japan1/GB1/CNS1/Korea1, AGL, and OS system-font substitution |
| `nova-parse` | Lazy random-access PDF 1.7 parser (`pread`), classic & stream XRefs, linear repair scanner, `ObjStm`, iterative `/Count`-skipping page tree, and decryption |
| `nova-render` | Content-stream interpreter, analytic coverage rasterizer, Type 1–7 shadings, tiling patterns, deferred clip chains, banded transparency/soft masks, and `RenderSession` |
| `nova-cli` | `nova` binary supporting the [PDF Arena](https://pdf-arena.com/) CLI protocol and `--serve` persistent session mode |

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for architectural invariants and CLI protocol details.

## Approximations & Fast Paths

Nova aims for exact ISO 32000-1 rendering on normal documents, while using a small number of explicit, bounded fast paths and standard approximations for extreme workloads or unprofiled inputs:

- **Ultra-dense vector coverage (`nova-render`)**: on standard scenes, paths are rasterized with exact analytic area coverage. When an individual path or subpixel dash exceeds deterministic work limits (for example, millions of subpixel dashes or overlapping hairlines), Nova uses bounded phase-preserving dash-duty coverage or deterministic supersampling so rendering stays bounded in time and memory without consulting wall-clock timers.
- **Scaled JPEG & JPEG 2000 decoding (`nova-codec`)**: when an unmasked JPEG or JPEG 2000 XObject is placed at a fraction of its native pixel size on the output page, `nova-codec` may decode directly at 1/2, 1/4, or 1/8 scale in the IDCT domain (JPEG) or skip the finest DWT decomposition levels per ISO/IEC 15444-1 (JPEG 2000).
- **Unprofiled `DeviceCMYK` (`nova-color`)**: when a PDF uses `DeviceCMYK` without an embedded ICC OutputIntent or ICCBased profile, Nova maps CMYK to sRGB via 16-corner Neugebauer interpolation from ISO 12647-2 (FOGRA39) colorimetric targets rather than the naive subtractive formula.
- **Type 4 PostScript fast evaluators (`nova-ps`)**: the SSA compiler fuses common arithmetic expressions and detects exact bit-identical fixed-point/cycle iterations via Brent's algorithm. Any unsupported operator, error-producing branch, or precondition mismatch falls back to the general interpreter.
- **Unembedded fonts (`nova-font`)**: non-embedded fonts (including the Standard 14 and unembedded CJK fonts) are resolved against installed OS system fonts at runtime, falling back to a built-in geometric outline if no matching font is available.

## License

[MIT](LICENSE) — see [NOTICE](NOTICE) for third-party mapping table attributions.
