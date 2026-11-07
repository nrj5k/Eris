---
name: Rust RL Codebase Review
description: Thorough, holistic review methodology for Rust RL/ML codebases (DQN, bandits, Burn framework, replay buffers, environments). Use when asked to review, audit, or assess the correctness and quality of this eris codebase or similar Rust reinforcement-learning projects.
---

# Rust RL Codebase Review

A repeatable methodology for reviewing Rust reinforcement-learning / deep-learning
codebases (like eris: DQN + contextual bandits on the Burn framework, with tiered-storage
simulation driven by I/O traces).

## Goals

Produce a review that is **thorough** (every module touched), **holistic** (architecture,
docs, tests, methodology — not just lines), and **evidence-backed** (every finding cites
`file:line` and why it matters).

## Phase 1 — Orient (build the mental model first)

1. **Inventory**: `find src benches tests -name '*.rs' | xargs wc -l | sort -rn` — know
   where the mass is. Read `README.md`, `Cargo.toml`, workspace members, `docs/` (especially
   any ARCHITECTURE, ENV_SEMANTICS, EVALUATION_PROTOCOL docs). Docs state *intent*; code
   states *reality*; the gap between them is where findings live.
2. **Git state**: `git log --oneline`, `git status`, `git diff` — recent work and uncommitted
   changes deserve extra scrutiny (may be work in progress; don't suggest deleting).
3. **Objective signals first** (run in background while reading):
   - `cargo check --all-targets` → compile health
   - `cargo clippy --all-targets` → lint findings (filter noise, keep signal)
   - `cargo test` → do the tests actually pass?
   - `cargo fmt --check` (optional) → consistency

## Phase 2 — Correctness deep dives (the RL math is the highest-risk code)

Review in this priority order; for each, read the code *and* its tests:

1. **TD-learning core**: TD loss, target network updates (hard vs soft, tau semantics,
   dead vs live target chaining), Bellman backup `r + γ·max_a' Q_target(s',a')·(1-done)`,
   gradient clipping, optimizer step wiring. Check done-masking, argmax-from-online vs
   target (Double DQN or not), and that no gradient flows into targets.
2. **Environment semantics**: reward function vs. docs, episode boundaries, state
   construction (dims, normalization), action decode/encode round-trip, determinism and
   seeding (reproducibility: seed threading through env/rng/exploration/shuffling).
3. **Replay buffers**: capacity/overwrite semantics, sampling correctness
   (uniform vs weighted, bias correction), off-by-one in ring indices, f32 determinism,
   padding/masking on partial batches.
4. **Exploration**: epsilon decay timing (per-step vs per-episode), Thompson/UCB formulas,
   RNG reuse across concerns, action masking.
5. **Checkpoints**: what is saved vs restored (weights, optimizer state, epsilon, step
   counts). Resume-from-checkpoint that drops optimizer/epsilon state is a correctness bug
   for comparability of experiments.
6. **Feature pipeline**: normalization bounds, NaN/inf guards (log2 of 0!), integer
   overflow risks (usize casts, u32/f32 precision on sizes/latencies), trace parsing
   robustness (malformed CSV, gz, mmap).
7. **Numeric hygiene**: f32 vs f64 mixing, casts `as f32` on lossy paths, comparisons of
   floats, `.unwrap()`/`panic!`/`expect` density on data-dependent paths.

## Phase 3 — Holistic concerns

- **Docs vs code drift**: README/docs claims (versions, test counts, file structure,
  architecture) vs actual code. Outdated docs mislead future contributors.
- **Workspace hygiene**: committed build artifacts/logs/results/checkpoints that bloat
  the repo; `.gitignore` coverage; duplicated module trees (e.g., src/training vs
  src/trainers, src/config vs src/config_old) — is the dead one marked deprecated and
  actually unused?
- **Test quality**: do tests assert meaningful behavior or just "doesn't crash"? Are
  numeric invariants tested (dims, shapes, round-trips)? Property tests? Coverage of the
  5 biggest files vs their test files.
- **Concurrency/perf**: rayon usage (work stealing with per-rng state?), lock contention,
  GPU/CPU sync stalls, allocations in hot loops, prefetch logic correctness.
- **API/UX of binaries**: CLI flag validation, `--help` coherence, error messages.
- **Experiment methodology** (for research code): seeds varied across runs, frozen
  evaluation actually freezing updates (no buffer pushes, no target updates), results
  JSON provenance fields.

## Phase 4 — Report

Severity classes: **Critical** (wrong results / crashes / RL math wrong), **Major**
(likely wrong behavior or maintainability hazard), **Minor** (style, docs drift,
hygiene), **Praise** (what is done well — always include; reviews that only list faults
misrepresent a codebase).

For each finding: `path:line` + short excerpt + why it matters + concrete suggested fix.
Group by module. End with a prioritized Top-N action list. Verify every claim against the
actual code before writing it — no speculative findings.

## Rules

- Never review from memory of an LLM alone: run the tools, read the files.
- Read the *whole* of correctness-critical files, not just greps.
- Distinguish "bug" (violates intent) from "design smell" (works but fragile).
- Note when something is user work-in-progress (uncommitted) and review it as such.
