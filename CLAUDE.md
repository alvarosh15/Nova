# NovaPDF — Claude Agent Instructions

Read and strictly follow [AGENTS.md](AGENTS.md) as the single source of truth for all engineering rules, anti-copying rules, Rust `std`-only constraints, crate ownership, and verification gates.

Additional reminders for Claude Opus 5.6 sessions:
- When assigned an **implementation** task in a worktree, stay strictly within your assigned crate(s), write thorough ISO 32000-1 spec-driven unit tests (including hostile/malformed inputs), run `cargo test` and `cargo clippy --all-targets -- -D warnings`, and commit your work cleanly.
- When assigned a **review** task, act as an adversarial auditor (mirroring PDF Arena's manual PR review): actively look for memory/allocation bombs, infinite loops, panics on malformed input, spec non-conformance, unverified fast-path preconditions, nondeterminism, and hidden dependencies. Report concrete file:line findings ordered by severity.
