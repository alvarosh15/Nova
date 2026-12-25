# NovaPDF Architecture

## 1. Crate Dependency DAG

Designed for strict separation of concerns, fast incremental compilation, and conflict-free multi-agent parallelism:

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
 │ JBIG2, JPX, │    │ SIMD / Brent│    │ Standard 14 │    │             │
 │ RC4, AES    │    └──────┬──────┘    └──────┬──────┘    │             │
 └──────┬──────┘           │                  │           │             │
        │                  ▼                  │           │             │
        │           ┌─────────────┐           │           │             │
        │           │ nova-color  │◄──────────┼───────────┘             │
        │           │ ColorSpaces │           │                         │
        │           │ Blend/Comp  │           │                         │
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
                    │  nova-cli   │  Binary `novapdf` (PDF Arena protocol)
                    └─────────────┘
```

## 2. Architectural Invariants

1. **Double-precision geometry (`f64`) everywhere**: PDFs like `/UserUnit 75000` (381 km pages zoomed to 0.1 mm) and 42-level nested patterns ($\times 10^{20}$ zoom) break `f32`. All CTMs, paths, bounding boxes, and pattern transforms use `f64`.
2. **Lazy, iterative document traversal**:
   - File access uses random-access reads / slicing without eagerly loading multi-GB streams into RAM.
   - Page tree traversal is strictly iterative with `/Count` skipping, supporting 1,000,000-level degenerate trees in $O(\text{depth})$ steps and $O(1)$ stack space.
   - Resource, `/MediaBox`, `/CropBox`, and `/Rotate` inheritance is resolved dynamically along the ancestor chain.
3. **Streaming codecs & large content streams**:
   - Flate decoder supports both in-memory decoding (with hard `Budget` caps) and row/chunk streaming (essential for multi-GB RGB images with per-row PNG predictors and 100 MB+ content streams).
   - Large downscaled images can be area-averaged on the fly while decoding rows, without materializing 6 GB buffers.
4. **Exact analytic coverage rasterizer + parallel banding**:
   - Default path uses exact analytic area coverage over horizontal bands executed across a reusable `std::thread` pool (all workers join before returning a page).
   - High-density edge scenes use exact winding-number evaluation on sub-scanlines (and deterministic supersampling when edge-overlap complexity crosses a deterministic work threshold—never wall-clock based).
   - Zero-length stroked subpaths with round caps (`1 J`) render exact disks per ISO 32000-1 §8.4.3.3.
   - Subpixel dashes integrate exact duty-cycle/coverage while preserving phase and cap semantics.
5. **Deferred/merged clipping chains**:
   - Consecutive clips at the same `q`/`Q` nesting level collapse into a single clipped coverage/interval structure per band instead of allocating $N$ full-page masks or running $O(N^2)$ tests.
6. **General Type 4 PostScript compiler**:
   - Canonicalizes equivalent operator sequences (algebraic identities), compiles to a register IR, proves exact integer/modular ranges where applicable, detects exact bit-identical cycles via Brent's algorithm (excluding linear loop counters), and evaluates pixels in SIMD batches.
7. **Inter-page Form XObject caching**:
   - Keyed strictly by exact `(object_id, generation, resources_sig, relevant_graphics_state, ctm_bucket)` so shared complex borders across pages render in < 2 ms without ever serving stale results.

## 3. PDF Arena CLI Protocol (`crates/nova-cli`)

Invocation:
```sh
novapdf <file.pdf> <side_px> <prefix> <page> [page...]
```

Stdout (one flushed JSON line per event; PPM file I/O excluded from `s`):
- `{"paso":"motor","nombre":"NovaPDF","version":"0.1.0"}`
- `{"paso":"abrir","s":0.002,"paginas":100}`
- `{"paso":"pagina","n":1,"s":0.015,"pt":[612.000,792.000],"px":[773,1000]}`
- On error: `{"paso":"abrir"|"pagina","n":<optional>,"error":"..."}`

Output file: `<prefix>_p<n>.ppm` (binary `P6` RGB 8-bit).
