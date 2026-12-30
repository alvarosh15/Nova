# Nova Architecture

## 1. Crate Dependency DAG

Designed for strict separation of concerns, zero external dependencies, `#![forbid(unsafe_code)]`, and fast incremental builds:

```text
                    ┌─────────────┐
                    │  nova-core  │  Errors, Budget, f64 Geometry, Pixmap/PPM, ThreadPool
                    └──────┬──────┘
        ┌──────────────────┼──────────────────┬──────────────────┐
        ▼                  ▼                  ▼                  ▼
 ┌─────────────┐    ┌─────────────┐    ┌─────────────┐    ┌─────────────┐
 │ nova-codec  │    │   nova-ps   │    │  nova-font  │    │             │
 │ Flate, LZW, │    │ Type 0/2/3/4│    │ TT/CFF/T1/  │    │             │
 │ CCITT, DCT, │    │ Register IR │    │ T3/CID/CMap │    │             │
 │ JBIG2, JPX, │    │ Batch/Brent │    │ System Fall.│    │             │
 │ RC4, AES    │    └──────┬──────┘    └──────┬──────┘    │             │
 └──────┬──────┘           │                  │           │             │
        │                  ▼                  │           │             │
        │           ┌─────────────┐           │           │             │
        │           │ nova-color  │◄──────────┼───────────┘             │
        │           │ ColorSpaces │           │                         │
        │           │ Blend/ICC   │           │                         │
        ▼           └──────┬──────┘           │                         │
 ┌─────────────┐           │                  │                         │
 │ nova-parse  │           │                  │                         │
 │ Lexer, XRef,│           │                  │                         │
 │ ObjStm,     │           │                  │                         │
 │ Lazy Pages  │           │                  │                         │
 └──────┬──────┘           │                  │                         │
        └──────────────────┼──────────────────┘                         │
                           ▼                                            │
                    ┌─────────────┐                                     │
                    │ nova-render │◄────────────────────────────────────┘
                    │ Interpreter │
                    │ Rasterizer  │
                    │ Clips/Trans │
                    │ Shadings    │
                    └──────┬──────┘
                           ▼
                    ┌─────────────┐
                    │  nova-cli   │  Binary `nova` (PDF Arena protocol & --serve)
                    └─────────────┘
```

## 2. Architectural Invariants

1. **Double-precision geometry (`f64`) everywhere**: Large `/UserUnit` scaling and deeply nested coordinate transforms lose precision in `f32`. All CTMs, paths, bounding boxes, shading domains, and pattern transforms use `f64`.
2. **Lazy, iterative document traversal (`nova-parse`)**:
   - File access uses random-access `pread` / ranged reads without eagerly loading multi-GB streams into RAM.
   - Page tree traversal is strictly iterative with `/Count` skipping, supporting deeply nested degenerate trees in $O(\text{depth})$ steps and $O(1)$ call-stack space.
   - Resource, `/MediaBox`, `/CropBox`, and `/Rotate` inheritance is resolved dynamically along the ancestor chain.
3. **Streaming codecs & large streams (`nova-codec`)**:
   - Flate supports sequential decoding, chunked/row streaming (with streaming PNG/TIFF predictor reconstruction and streaming ASCII85/ASCIIHex front-ends), and bounded-memory parallel decompression for very large streams.
   - Downscaled images can be area-averaged on the fly while streaming decoded rows without materializing multi-GB intermediate buffers.
   - JPEG supports 1/2, 1/4, and 1/8 IDCT-domain scaled decoding when an image is drawn downscaled on the page.
4. **Analytic coverage rasterizer & banded parallelism (`nova-render`)**:
   - The default rasterizer computes exact analytic area coverage over horizontal bands executed across a reusable `std::thread::scope` pool (pure safe Rust, no platform intrinsics).
   - Zero-length stroked subpaths with round caps (`1 J`) render exact disks per ISO 32000-1 §8.4.3.3.
   - Extreme edge-overlap or subpixel-dash scenes transition deterministically (based on geometric/work thresholds, never wall-clock timers) to bounded supersampling or phase-aware duty-cycle coverage to prevent unbounded work or OOM.
   - Transparency groups and soft masks render in horizontal bands with cycle detection on recursive Form XObjects.
   - Text knockout (`/TK`, ISO 32000-1 §9.3.8): opaque text is painted at once; translucent text of a `BT`…`ET` object waits until the object ends, and then only the glyphs that overlap others need a knockout group.
5. **Deferred/merged clipping chains (`nova-render`)**:
   - Consecutive clips at the same `q`/`Q` nesting level collapse cleanly instead of allocating a full-page mask per clip operator.
6. **General Type 4 PostScript compiler (`nova-ps`)**:
   - Canonicalizes equivalent operator sequences, compiles to a flat register IR, proves integer/modular ranges where sound, detects exact bit-identical cycles via Brent's algorithm (excluding monotonic loop counters), and evaluates batches of pixels in pure safe Rust.
   - Any unsupported construct or error-producing expression falls back to the general stack interpreter.
7. **Fonts & runtime system substitution (`nova-font`)**:
   - Parses embedded TrueType/OpenType/TTC (with a bounded bytecode hinting VM), CFF/Type 1C/CID, Type 1, Type 3, and CMap streams.
   - Non-embedded fonts (including the Standard 14 and unembedded CJK fonts) are matched at runtime against installed OS system fonts, with a built-in geometric outline fallback when no system font is present.
8. **Inter-page Form XObject & resource caching (`nova-render`)**:
   - `RenderSession` retains parsed fonts, decoded images, and rasterized Form XObjects across pages of a document.
   - Form cache entries are keyed by object ID, generation, graphics-state signature, quantized CTM/translation alignment, and page scale so shared page headers/borders are reused only when visually identical.

## 3. CLI Protocol (`crates/nova-cli`)

### Batch invocation (PDF Arena protocol)

```sh
nova <file.pdf> <side_px> <prefix> <page> [page...]
```

Stdout emits one flushed JSON line per event (PPM file I/O is excluded from `s`):
- `{"paso":"motor","nombre":"Nova","version":"0.2.1"}`
- `{"paso":"abrir","s":0.002,"paginas":100}`
- `{"paso":"pagina","n":1,"s":0.015,"pt":[612.000,792.000],"px":[773,1000]}`
- On error: `{"paso":"abrir"|"pagina","n":<optional>,"error":"..."}`

Output image: `<prefix>_p<n>.ppm` (binary `P6` 8-bit RGB).

### Persistent session mode (`--serve`)

```sh
nova --serve <file.pdf>
```

Emits the `motor` and `abrir` JSON lines on startup, then reads tab-separated `<page>\t<side_px>\t<out_path>` requests (or `quit`) from stdin, reusing `RenderSession` across renders.
