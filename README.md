# NovaPDF

Motor de renderizado PDF 1.7 escrito desde cero en **Rust puro (`std` únicamente, cero crates externos)** y **`#![forbid(unsafe_code)]`** en los 8 crates del workspace, diseñado a partir de la especificación ISO 32000-1 para competir en [PDF Arena](https://pdf-arena.com/) con rigor, fidelidad, estabilidad y velocidad real.

## Principios

- **100 % desde cero y cero dependencias externas**: `Cargo.lock` contiene exclusivamente los 8 crates internos `nova-*` — solo `std`, sin `build.rs`, sin proc-macros, sin FFI y sin envolver MuPDF, PDFium, Poppler ni ningún otro motor.
- **100 % Rust seguro (`#![forbid(unsafe_code)]`)**: prohibición explícita de código `unsafe` en todos los crates.
- **Cero trampas ni atajos por monstruo**: todas las optimizaciones (compilador SSA Type 4, descompresión Flate paralela en streaming, decodificación JPEG escalada en dominio IDCT, caché de formas/sesión, renderizado en bandas) son generales, verifican estrictamente sus precondiciones y caen al camino general exacto si alguna no se cumple.
- **Seguridad y recursos acotados**: presupuestos explícitos de memoria, profundidad de recursión, trabajo por página e instrucciones de VM ante PDFs hostiles o malformados.
- **Especificaciones oficiales y atribución transparente**: implementado a partir de ISO 32000-1, RFC 1950/1951, ITU-T T.4/T.6/T.81/T.88/T.800, OpenType/TrueType/CFF/Type 1 y FIPS 197. Todas las tablas estándar de terceros (AGL, Adobe-Japan1, etc.) están documentadas con sus licencias íntegras en [NOTICE](NOTICE).

## Requisitos y compilación

Requiere **Rust 1.88+** (edición 2024).

```sh
# Compilar binario release (protocolo PDF Arena)
cargo build --release --locked

# Renderizar página 1 a 1000 px de lado mayor (emite JSON por stdout y escribe /tmp/out_p1.ppm)
./target/release/novapdf documento.pdf 1000 /tmp/out 1

# Modo sesión persistente (reutiliza RenderSession entre peticiones por stdin)
./target/release/novapdf --serve documento.pdf

# Ejecutar suite completa de tests y lints
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
```

## Visor nativo para macOS

En [apps/macos/](apps/macos/) se incluye un visor ligero nativo de macOS en Swift + AppKit (sin dependencias externas, drag & drop, Retina 2×, zoom y telemetría de render en tiempo real) que utiliza el modo `--serve` de `novapdf`:

```sh
./apps/macos/build.sh
open apps/macos/NovaPDF.app
```

## Arquitectura (8 crates)

| Crate | Responsabilidad |
|---|---|
| `nova-core` | Geometría `f64`, paths, `Pixmap`/PPM, `Budget`, pool con `std::thread::scope` |
| `nova-codec` | Flate (secuencial, paralelo y streaming), PNG/TIFF predictors, LZW, RLE, ASCIIHex/85, CCITT G3/G4, JPEG baseline/progresivo/escalado, JBIG2 (T.88), JPEG 2000 (T.800), RC4/AES-128/AES-256 (R2–R6) |
| `nova-ps` | Funciones PDF Tipo 0/2/3/4, compilador SSA con canonicalización, detección exacta de ciclos de Brent y kernels por lotes |
| `nova-color` | Espacios de color ISO §8.6 (`Device*`, `Cal*`, `Lab`, `Indexed`, `Separation`, `DeviceN`, `ICCBased`, `Pattern`), SWOP v2 y los 16 modos de fusión §11.3 |
| `nova-font` | TrueType/OpenType/TTC + VM de bytecode acotada, CFF/Type 1C/CID, Type 1, CMap `O(log n)`, Adobe-Japan1, AGL y sustitución de fuentes del sistema |
| `nova-parse` | Parser PDF 1.7 perezoso (`pread`), XRef clásico/stream, reparación lineal, `ObjStm`, árbol de páginas iterativo y descifrado |
| `nova-render` | Intérprete de content streams, gráficos vectoriales, sombras 1–7, patrones, perfiles ICC, transparencia en bandas, `RenderSession` |
| `nova-cli` | Binario `novapdf` compatible con el protocolo de PDF Arena y modo `--serve` |

## Mediciones locales de referencia

Medición local en Apple M1 Pro (arm64, 8 núcleos 6P+2E, 16 GB RAM) contra `pdf-arena` `b00107d9` (ver histórico detallado en [docs/METRICS.md](docs/METRICS.md)):

- **Conformidad:** 124 / 124 (100.0 %)
- **Estabilidad:** 211 / 211 hostiles + 150 / 150 fuzz (100.0 %)
- **Páginas corrientes:** 400 / 400 (100.0 %)
- **Rendimiento:** 16 / 16 monstruos OK (100.0 %; `gigapixel` mixto 2,78 GB en ~3.6–4.4 s y 92 MB RSS)
- **PDFs reales:** 100.0 % en los 1.000 PDFs de internet (2.424 / 2.424) y 100.0 % en `pdf.js` (785 / 785) — **3.209 / 3.209**
- **Interactividad local (máquina libre):** 99.7 % (`pasar` 1.00, `abrir` 1.00, `ampliar` 1.00, `scroll` 1 ms, `salto` 2 ms, `zoom` 5 ms, `gigante` ~336 ms en 6P+2E)
- **Fidelidad:** 98.5 % (`oraculo` 0.11, `firmamento` 0.05, `enigma` 0.03, `guiones` 0.03, `helipuerto` 0.07, `cebolla` 0.08) — **99.6 %** global (Top 3 / 52 en el ranking estricto de 7 ejes; 5 de 7 ejes al 100.0 %)

Más detalles en [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/METRICS.md](docs/METRICS.md) y [docs/TASKBOARD.md](docs/TASKBOARD.md).

## Licencia

[MIT](LICENSE).
