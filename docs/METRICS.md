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
