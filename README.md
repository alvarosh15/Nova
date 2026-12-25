# NovaPDF

Motor de renderizado PDF escrito desde cero en **Rust puro (`std` únicamente, cero crates externos)**, diseñado a partir de la especificación ISO 32000-1 para competir en [PDF Arena](https://pdf-arena.com/) con rigor, fidelidad, estabilidad y velocidad real.

## Principios

- **100 % desde cero y sin dependencias externas**: solo la biblioteca estándar de Rust (`std`), sin `build.rs`, sin proc-macros y sin envolver MuPDF, PDFium, Poppler ni ningún otro motor.
- **Cero trampas ni atajos por monstruo**: todas las optimizaciones son generales, validan sus precondiciones matemáticas/estructurales y caen al camino general cuando no se cumplen.
- **Seguridad y recursos acotados**: sin pánicos ni desbordamientos ante PDFs hostiles o malformados; presupuestos explícitos de memoria, profundidad de recursión e iteraciones.
- **100 % original**: implementado exclusivamente a partir de especificaciones oficiales (ISO 32000-1, RFC 1951, ITU-T T.4/T.6/T.81/T.88/T.800, OpenType/CFF/Type 1, FIPS 197). Cualquier dato estático de terceros (tablas estándar, fuentes libres de sustitución) se documenta íntegramente en [NOTICE](NOTICE).

## Compilación y uso (protocolo PDF Arena)

```sh
cargo build --release --locked
./target/release/novapdf fichero.pdf 1000 /tmp/salida 1
```

## Estructura del workspace

Consulta [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/ORCHESTRATION.md](docs/ORCHESTRATION.md) y [docs/TASKBOARD.md](docs/TASKBOARD.md).

## Licencia

[MIT](LICENSE).
