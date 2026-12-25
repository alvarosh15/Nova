# NovaPDF Taskboard

Status legend: `[ ]` Pending · `[~]` In Progress · `[R]` In Review · `[x]` Done

---

## Phase 0 — Bootstrap & Local Arena Harness
- [x] **T0.1** Create `NovaPDF` MIT repo, Rust workspace skeleton (8 crates), and orchestration contracts (`AGENTS.md`, `CLAUDE.md`, `docs/*`). *(Owner: Orchestrator)*
- [x] **T0.2** Set up local `pdf-arena` benchmark harness (`~/Developer/.pdf-arena-bench.noindex`) + `scripts/bench.py` wrapper to run `conforme`, `corrientes`, `hostil`, `reales`, `interactividad`, and `monstruos` against `target/release/novapdf` and compute live rank vs all 41 rivals. *(Owner: Orchestrator)*

## Phase 1 — Vertical Slice (Open & Render Basic PDFs End-to-End)
*(Can dispatch T1.1, T1.2, T1.3, T1.4 in parallel!)*
- [ ] **T1.1** `nova-core`: Complete `Path` / curve flattening / stroke expansion geometry primitives + reusable scoped `ThreadPool` (zero `unsafe`). *(Owner: Neon)*
- [ ] **T1.2** `nova-codec`: Implement pure-Rust RFC 1951 Flate/zlib decoder (in-memory + streaming), PNG/TIFF predictors, `ASCIIHex`, `ASCII85`, `RunLength`, `LZW`. *(Owner: Astra 6.3)*
- [ ] **T1.3** `nova-parse`: Implement PDF 1.7 tokenizer, object model, classic XRef + XRefStm + ObjStm + repair fallback, lazy iterative `PageTree` with inheritance (`/MediaBox`, `/CropBox`, `/Rotate`, `/Resources`), and content stream assembly. *(Owner: Opus 5.6)*
- [ ] **T1.4** `nova-ps` + `nova-color`: Implement PDF Functions Type 0/2/3/4 (exact interpreter) and base color spaces (`DeviceGray`, `DeviceRGB`, `DeviceCMYK`, `Indexed`, `Separation`, `DeviceN`, `Lab`) + ISO 32000-1 §11.3 blend modes & compositing. *(Owner: Opus 5.6 / Astra 6.3)*
- [ ] **T1.5** `nova-render` + `nova-cli`: Content stream interpreter, graphics state stack, analytic coverage rasterizer (non-zero & even-odd fills, strokes with caps/joins/miter/dashes/zero-length dots, clipping), wire `novapdf` CLI end-to-end. *(Owner: Orchestrator + Neon)*

## Phase 2 — Conformidad 98/98 & Páginas Corrientes 320/320
- [ ] **T2.1** `nova-codec`: Implement `CCITTFaxDecode` (G3 1D/2D & G4) and `DCTDecode` (JPEG baseline, progressive with refinement scans, grayscale, YCbCr, CMYK/YCCK). *(Owner: Astra 6.3)*
- [ ] **T2.2** `nova-codec`: Implement PDF encryption (`RC4-40/128`, `AES-128`, `AES-256` with empty password). *(Owner: Astra 6.3)*
- [ ] **T2.3** `nova-codec`: Implement `JBIG2Decode` (generic, symbol dict, refinement, halftone, Huffman, page composition) and `JPXDecode` (JPEG 2000). *(Owner: Astra 6.3)*
- [ ] **T2.4** `nova-font`: Implement TrueType/OpenType, CFF/Type 1C, Type 1 (`seac`), Type 3 (`d0`/`d1`), Type 0/CID + CMap + `Identity-H`/`Identity-V` + vertical writing + Standard 14 open-licensed substitution fonts & Adobe Glyph List (credited in `NOTICE`). *(Owner: Opus 5.6)*
- [ ] **T2.5** `nova-render`: Full transparency (isolated, non-isolated, knockout groups, SMask Alpha & Luminosity with `/BC` and `/TR`, `/BM` arrays), Form XObjects, Tiling Patterns (with strict `/BBox` & `f64` nesting), OCG/OCMD, Annotations `/AP`, Inline images. *(Owner: Opus 5.6)*
- [ ] **T2.6** `nova-render`: Shadings Types 1, 2 (Axial), 3 (Radial), 4 & 5 (Gouraud meshes), 6 & 7 (Coons & Tensor-product patch meshes), shading patterns + `/Background`. *(Owner: Neon)*
- [ ] **T2.7** Cross-model audit & iteration until **98/98 Conformidad** and **320/320 Páginas Corrientes**. *(Owner: All)*

## Phase 3 — PDFs Reales (>99 %) & Estabilidad (120/120 + Fuzz)
- [ ] **T3.1** Run `medir/reales.py` (813 `pdf.js` test PDFs), categorize failure clusters (fonts/encodings, broken xrefs, color, transparency, images), and fix systematically. *(Owner: Opus 5.6 + Astra 6.3 + Neon)*
- [ ] **T3.2** Run `hostil.py` (120 cases + 150 fuzz mutations) and harden every parser/decoder/interpreter budget & cycle guard to achieve **120/120 + 150/150**. *(Owner: Opus 5.6 audit + Astra 6.3 fixes)*

## Phase 4 — Monstruos 16/16, Interactividad ~100 % & Fidelidad >98 %
- [ ] **T4.1** Parallel streaming Inflate + streaming row-wise PNG unfilter & area downsampling (`gigapixel`, large content streams). *(Owner: Astra 6.3)*
- [ ] **T4.2** `nova-ps` Type 4 optimizing compiler: algebraic canonicalization, register IR, exact integer/modular range analysis, exact bit-identical Brent cycle detection (excluding counters), batched NEON/SIMD evaluation (`oraculo`, `firmamento`, `enigma`). *(Owner: Astra 6.3 + Opus 5.6 review)*
- [ ] **T4.3** Parallel banded rasterizer + high-density exact sub-scanline winding + deterministic 4×4 adaptive supersampling + exact subpixel dash & zero-length dot integration (`ovillo`, `abismo`, `helipuerto`, `guiones`). *(Owner: Astra 6.3 + Neon)*
- [ ] **T4.4** Deferred/merged clipping chain evaluator (`cebolla`) + streaming Gouraud mesh rasterizer (`malla`). *(Owner: Opus 5.6)*
- [ ] **T4.5** Hierarchical Form XObject / nested tiling pattern exact evaluation & inter-page XObject cache (`fractal`, `babel` 42-level `f64`, `pergamino` scroll < 2 ms / zoom < 15 ms, `infinito` 1M-level tree). *(Owner: Opus 5.6 + Neon)*

## Phase 5 — Final Adversarial Audit & PDF Arena PR
- [ ] **T5.1** Full multi-seed verification (992 px & 1008 px, unseen seeds), adversarial counterexample probes against every fast path, license & `NOTICE` audit, `cargo build --release --locked` verification. *(Owner: Opus 5.6 + Astra 6.3 + Orchestrator)*
- [ ] **T5.2** Publish GitHub repo + tag + open clean PR to `devruso-php-caca/pdf-arena`. *(Owner: Orchestrator + User)*
