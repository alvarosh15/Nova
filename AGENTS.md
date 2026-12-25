# NovaPDF — Agent Contract (Source of Truth)

This file governs **every** agent working on NovaPDF (Orchestrator, Astra 6.3, Claude Opus 5.6, Gemini 4 Neon). Read this before writing a single line of code.

## Non-Negotiable Engineering Rules

1. **100 % Pure Rust `std` Only — ZERO External Crates**
   - Never add external crates to any `Cargo.toml` (not even in `[dev-dependencies]`).
   - Never add `build.rs` or proc-macro crates.
   - Never link MuPDF, PDFium, Poppler, FreeType, libjpeg, zlib, OpenJPEG, jbig2dec, or any C library.

2. **100 % Original Implementation — ZERO Copying From Competitors**
   - **NEVER inspect, clone, read, or port code from any other PDF engine or `pdf-arena` competitor** (no H1st0ry, KriptaPDF, BoquitaPDF, Solstice, Parrocha, Sangría, goPDF, PDFinitivo, kret, Quijote, Churro, Hayro, pdf.js, MuPDF, PDFium, Poppler, etc.).
   - **NEVER copy heuristics, statistical models, or formulas from `pdf-arena/medir/referencia.py`** (e.g., no `1 - exp(-area)` needle approximations, no Mariani-Silver shortcuts without mathematical proof).
   - Implement strictly from official specifications:
     - ISO 32000-1 (PDF 1.7)
     - RFC 1951 (DEFLATE) / RFC 1950 (zlib) / RFC 2083 (PNG predictors)
     - ITU-T T.4 & T.6 (CCITT Group 3 & Group 4)
     - ITU-T T.81 (JPEG baseline & progressive)
     - ITU-T T.88 (JBIG2)
     - ITU-T T.800 (JPEG 2000)
     - OpenType / TrueType / Adobe CFF (Tech Note #5176) / Type 1 / CMap
     - FIPS 197 (AES-128/256) & RC4
   - If static standard data tables or open-licensed fallback fonts are ever bundled, they MUST come strictly from official upstream sources and be credited in full in `NOTICE`.

3. **Zero Monster-Specific Shortcuts**
   - Every optimization MUST be mathematically or structurally general for arbitrary valid PDFs.
   - Every fast path MUST explicitly check all preconditions and fall back cleanly to the general path when any precondition fails.
   - Never branch on filenames, PDF comments, `%ronda`, seeds, or magic constants tied to `generar.py`.
   - Never silently drop geometry/triangles/paths when hitting a count threshold without either handling it accurately or returning a clean error.

4. **Safety, Determinism & Bounded Resources**
   - Workspace lint enforces `#![forbid(unsafe_code)]`. Do NOT introduce `unsafe` unless explicitly authorized by the Orchestrator in a dedicated, audited SIMD module.
   - Malformed or hostile PDFs MUST NEVER panic, segfault, hang, or allocate unbounded memory. Always return `NovaResult<T>` (`Err(NovaError::...)`).
   - Enforce explicit `Budget` limits (recursion depth, cycle detection via visited sets, checked arithmetic for buffer sizes, bounded stream expansion).
   - All worker threads spawned during a page render MUST join before returning the page result.
   - Output MUST be deterministic (never make rendering quality depend on wall-clock timing).

5. **Scope & Verification Discipline for Delegated Workers**
   - Edit **only** the crate(s)/files assigned in your task brief. Do not touch unrelated crates or shared docs (`docs/TASKBOARD.md`, `docs/METRICS.md`) unless explicitly asked.
   - Write comprehensive unit tests (including hostile/malformed edge cases and spec edge cases) inside your crate.
   - Before finishing, run:
     - `cargo test -p <your-crate>`
     - `cargo clippy -p <your-crate> --all-targets -- -D warnings`
   - Commit cleanly on your worktree branch (if running in `isolation: "worktree"`) and report:
     1. Files changed & commit SHA
     2. Key design decisions & spec sections followed
     3. Exact test/clippy results
     4. Any known limitations, TODOs, or edge cases for the next phase

## Workspace Architecture Quick Reference

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the crate dependency DAG and [docs/ORCHESTRATION.md](docs/ORCHESTRATION.md) for the multi-agent workflow.
