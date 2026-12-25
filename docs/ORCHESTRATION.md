# NovaPDF Autonomous Multi-Agent Orchestration System

This document defines how the **Orchestrator** coordinates parallel autonomous development across three model families using T3 Code's cross-provider orchestration (`delegate_task` + worktree isolation + native subagents).

## 1. Roster & Model Specialization

- **Registered T3 Code Project ID**: `mcp:b908bdee-cbf0-4034-8059-cd7845b34e2b` (`/Users/alvaro/Developer/NovaPDF`)

| Role | Provider (`providerInstanceId`) | Model (`model`) | Default Options | Best Suited For |
|---|---|---|---|---|
| **Orchestrator / Integrator** | `antigravity` (main thread) | `gemini-4-neon` | `thought_level: "high"` | Architecture, trait/API contracts, batch dispatch, git merges, running `pdf-arena` harnesses, metrics & roadmap decisions |
| **Systems & Algorithms Specialist** | `codex` | `gpt-6.3-astra` | `reasoningEffort: "high"` (`"xhigh"` for complex codecs/JIT/SIMD) | Binary codecs (`nova-codec`: Flate/parallel Inflate, LZW, CCITT, JPEG baseline+prog, JBIG2, JPX, RC4/AES), `nova-ps` compiler + NEON SIMD, hot-path rasterizer optimization, adversarial fuzz debugging |
| **PDF Spec & Adversarial Reviewer** | `claudeAgent` | `claude-opus-5-6` | `effort: "high"` (`"xhigh"` for deep audits/fonts) | ISO 32000-1 document model (`nova-parse`: xref/objstm/lazy page tree/repair), `nova-font` (TrueType/CFF/Type1/Type3/CID/CMap), `nova-color` (color spaces & §11.3 transparency/blend/knockout/SMask), content stream interpreter, **independent adversarial PR & security review** |
| **Parallel Builder / Bench Worker** | `antigravity` | `gemini-4-neon` | `thought_level: "high"` | Parallel crate modules (`nova-render` shadings 1–7, tiling patterns, OCG/OCMD, `nova-cli`), golden test suites, arena harness automation & visual diff triage |

## 2. Parallelism & Isolation Rules

1. **Disjoint Crate Ownership**: Never assign two concurrent write-workers to the same crate. The crate DAG in [ARCHITECTURE.md](ARCHITECTURE.md) is intentionally structured so `nova-codec`, `nova-ps`, `nova-font`, and `nova-color` can progress simultaneously without merge conflicts.
2. **Worktree Isolation (`isolation: "worktree"`)**:
   - Every implementation worker launched via `delegate_task` uses `isolation: "worktree"` and targets NovaPDF's registered `projectId`.
   - Workers commit cleanly on their worktree branch before finishing.
   - The Orchestrator inspects the diff, merges cleanly into `main` (fast-forward or clean merge commit), and runs `cargo test --workspace` on `main`.
3. **Cross-Model Adversarial Review (Two-Eyes Rule)**:
   - Significant modules implemented by **Astra 6.3** are reviewed by **Claude Opus 5.6** (`role: "review"`, `isolation: "shared"`).
   - Significant modules implemented by **Claude Opus 5.6** are reviewed by **Astra 6.3** (`role: "review"`, `isolation: "shared"`).
   - Small review findings are fixed directly by the Orchestrator (no wasted delegate round-trip); structural issues get a targeted follow-up task.
4. **No Polling**: Always launch independent workers in parallel (`mode: "async"`), end the turn if waiting, and let T3 Code wake the Orchestrator reactively when each worker finishes.

## 3. Autonomous Development Loop

Every development cycle follows the same deterministic loop:

```text
[1. Select Batch]      Pick 2-4 disjoint tasks from docs/TASKBOARD.md whose dependencies are met
        │
        ▼
[2. Dispatch Parallel] Launch Astra 6.3 + Opus 5.6 (+ Neon when useful) in isolated worktrees
        │              with crisp trait contracts, spec requirements, and acceptance tests
        ▼
[3. Collect & Audit]   Receive completion summaries -> run cross-model review on high-risk modules
        │
        ▼
[4. Integrate]         Merge branches into `main` -> run `cargo test --workspace && cargo clippy`
        │
        ▼
[5. Benchmark Gate]    Run local `pdf-arena` harnesses (conforme / corrientes / hostil / reales /
        │              interactividad / monstruos) -> log delta in docs/METRICS.md
        ▼
[6. Update & Repeat]   Update docs/TASKBOARD.md -> diagnose top failing tests -> next batch
```

## 4. Delegation Brief Template

Every `delegate_task` prompt MUST include:
1. **Task ID & Goal** (e.g. `T1.2 — Implement RFC 1951 Flate + PNG/TIFF predictors in nova-codec`).
2. **Owned Scope**: exact crate/files this worker may edit (and explicit "do NOT edit other crates").
3. **Exact Public API / Trait Contract** expected by downstream crates.
4. **Spec & Hard Rules Reminder**: read `AGENTS.md`, pure `std` only, `#![forbid(unsafe_code)]`, zero copying from any PDF engine, strict `Budget` bounds, no panics on malformed inputs.
5. **Acceptance Criteria**: concrete unit tests + edge/hostile tests + `cargo test -p <crate>` + `cargo clippy -p <crate> --all-targets -- -D warnings` + clean git commit on the worktree branch.

## 5. Local `pdf-arena` Evaluation Protocol

- Keep the local benchmark checkout in a `.noindex` folder outside this repo (e.g. `~/Developer/.pdf-arena-bench.noindex`) so macOS Spotlight never indexes gigabytes of generated PDFs.
- Always test against **multiple random seeds** (both 992 px and 1008 px) to guarantee zero overfitting.
- Never let any worker inspect competitor code inside `pdf-arena/lectores/` or `pdf-arena/medir/adaptadores/`. Only use `pdf-arena` generators (`generar.py`, `conforme.py`, `corrientes.py`, `hostil.py`) and measurement runners (`medir/*.py`).
