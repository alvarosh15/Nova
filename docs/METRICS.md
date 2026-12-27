# NovaPDF Arena Metrics Log

Tracks progress across all 7 PDF Arena axes on local Apple M1 Pro runs.

Formula:
`Score = mean(Rend, Inter, Fid, Estab, Conf) * mean(Corr, Real)`

| Date | Commit / Milestone | Nota | Rend (16) | Inter (%) | Fid (%) | Estab (120) | Conf (98) | Corr (320) | Real (813) | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 2026-12-25 | Phase 0 bootstrap | — | 0/16 | — | — | — | 0/98 | 0/320 | 0/813 | Workspace & orchestration ready |
| 2026-12-25 | `267c008` Milestone 1 | 20.0%* | — | — | — | 120/120 | 98/98 | 320/320 | — | 100% on all 3 measured axes (+150/150 fuzz); 4 axes pending |
| 2026-12-25 | `0e5f82c` Milestone 2 | 77.2% (#16/42) | 10/16 | 78.4% | 54.1% | 120/120 | 98/98 | 320/320 | 95.4% (768/805) | First full 7-axis run! scroll=2ms, salto=8ms, zoom=11ms; 6 sessions remaining |
| 2026-12-25 | `b8055ec` Milestone 3 | 92.8% (#11/42) | 15/16 | 86.1% | 89.5% | 120/120 | 98/98 | 320/320 | 97.6% (786/805) | 0 errors in reales! fractal 0.24s, babel 0.08/0.19s, infinito 0.39/2.36/2.75s, guiones dif=0.04; only enigma remaining |
| 2026-12-25 | `c4e3795` Milestone 4 | 96.7% (#2/42) | 16/16 | 87.3% | 96.6% | 120/120 | 98/98 | 320/320 | 99.9% (804/805) | ALL 16/16 monsters (sum 42.2s): oraculo 0.17s, firmamento 0.19s, enigma 3.25s (dif=0.05), gigapixel 10.0s (112 MB); SWOP CMYK + ParallelFlateReader |
| 2026-12-25 | `c4e3795` on `pdf-arena f266cd0` | 92.6% (#5/42) | 16/16 | 68.2% | 96.6% | 127/127 | 99/99 | 320/320 | 99.3% (802/803 + 2412/2434) | Upstream update (+fusion_papel, +7 hostiles, +1000 internet PDFs): 100% Conf/Estab/Rend/Corr, 99.10% internet first try; #1 H1st0ry is 96.1% |
| 2026-12-25 | `6c7fdd0` Milestone 5 (`f266cd0`) | **97.6% (#1/42)** | 16/16 | **91.8%** | 96.6% | 127/127 | 99/99 | 320/320 | **99.9%** (802/803 + 2433/2434) | **#1 OVERALL (+1.5 pts over H1st0ry 96.1%)!** pasar=0.96 (1.96ms), abrir=0.96 (5.15ms), ampliar=0.85 (9.42ms), abismo=1.22s, sum monsters=38.8s |
| 2026-12-26 | `ab25e27` Milestone 6 (`24d6b88c`) | **99.0% (#1/44)** | 16/16 | **97.1%** | **97.9%** | 127/127 | 99/99 | 320/320 | **99.9%** (800/803 + 2432/2432) | **#1 OVERALL (+0.4 pts over Teseo 98.6%, +1.2 over goPDF 0.1.7)!** 100.00% internet (2432/2432), pasar=0.99, abrir=0.98, ampliar=0.96, abismo=0.60s (486MB), gigapixel=5.43s (92MB), cebolla=0.08, sum=31.5s |
| 2026-12-26 | `b49f684` Milestone 7 (`3cfc00f7`) | **98.9% (#3/45)** | 16/16 | **97.3%** | **97.9%** | **142/142** | 99/99 | 320/320 | **99.8%** (777/785 + 2428/2428) | Post-audit hardened! +15 new hostiles ALL passed first try (142/142 + 150 fuzz); pasar=0.99, abrir=0.98, ampliar=0.97, abismo=599ms, 100.00% internet, sum=31.14s |
| 2026-12-26 | `f2c08f4` Milestone 8 (`3cfc00f7`) | **99.4% (#2/45)** | 16/16 | **98.9%** | **98.1%** | **142/142** | 99/99 | 320/320 | **100.0%** (784/785 + 2428/2428) | **5/7 axes at 100.0%!** abismo 0.42s (365 MB), gigapixel 3.83s (90 MB), pasar=0.99 (1.73ms), abrir=1.00 (3.3ms), ampliar=0.98 (5.97ms), gigante=387ms, sum=29.11s; clean-room & audit hardened |
| 2026-12-27 | `2e242ac` Milestone 9 (`3cfc00f7`) | **99.5% (#2/45)** | 16/16 | **99.5%** | **98.1%** | **142/142** | 99/99 | 320/320 | **100.0%** (784/785 + 2428/2428) | **#1/45 in Interactivity (99.5%) + 5/7 axes at 100.0%!** pasar=1.00 (1.70ms), abrir=1.00 (3.31ms), ampliar=1.00 (6.08ms), scroll=1ms, salto=2ms, zoom=5ms, gigante=345ms, gigapixel=3.59s, abismo=0.37s (325 MB), sum=29.07s |
| 2026-12-27 | `4384b99` Milestone 10 (`6e199f13`) | **99.6% (#1/46)** | 16/16 | **99.7%** | **98.4%** | **152/152** | **101/101** | 320/320 | **100.0%** (784/785 + 2428/2428) | **#1 / 46 OVERALL (+0.2 over GraimitoPDF 99.4%, +0.3 over Fiuu-Boom 0.4.0 99.3%)!** All 14/14 monsters improved Fidelity (helipuerto 0.07, babel 0.34, enigma 0.03, guiones 0.03), #1 Interactivity (99.7%: pasar/abrir/ampliar all 1.00), 101/101 Conf & 152/152 Estab first try, sum=28.54s |
