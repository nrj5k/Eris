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

## Phase 2.5 — KISS/DRY focus mode (when the user asks for a simplicity/duplication review)

A smell review, not a bug hunt: the math may be fine; the question is change
amplification and divergence risk. Hunt zones below, in yield order (validated on the
eris Burn 0.22 workspace at commit 401b99d):

1. **Duplicated module trees**: `config_old.rs` vs `config/`, `training/` vs `trainers/`,
   `model.rs` vs `models/`. For each, grep construction/import sites and classify the
   stale copy: dead-but-kept, zero-user re-export shim, half-migrated, or intentionally
   live-by-ruling.
2. **Cross-crate parallel types** (highest-yield zone in a workspace): same-named
   structs/functions in both crates — RingBuffer, Space, StepResult, Model, checkpoint
   functions, trait systems. Check whether the copies *have already diverged*: diverged
   math/formulas between copies is instant Critical (same computation implemented twice,
   now disagreeing).
3. **Policy family copy-paste**: identical helper fragments across sibling policy files
   (`is_write()`, feature-conversion `.map(|&x| x as f64)`, seeded-RNG/RefCell
   save-restore skeletons); also magic-index observation layouts re-hardcoded per
   consumer instead of one const module.
4. **Binary boilerplate**: N bins × (CLI parsing, logging init, validation blocks,
   results-JSON construction). Look for an already-consolidated in-file template (e.g.,
   a `run_light_loop(args, make_policy)` pattern) — it proves the fix shape for the rest.
5. **Config sprawl**: hyperparameter defaults restated across ~8 structs. Hunt for *live
   divergence instances* (e.g., `target_update_freq` = 1000 in some structs, 100 in
   others, 10 hardcoded in a bin). Restated-but-agreeing defaults are Minor;
   disagreeing ones are findings.
6. **KISS / over-abstraction**: traits with a single implementor, dual trait systems
   with ~15 overlapping accessor methods, five entry points for one operation,
   trait-method overrides that re-implement the trait's own default.
7. **Dead/speculative code**: unused deps (grep the crate name across all .rs), 3-line
   module husks, macros with zero callers (one couldn't even compile), test-only
   subsystems kept alive by their own test, diagnostic bins that are debugging-era
   artifacts.

Verification rules that keep smell findings defensible:

- Every duplication finding quotes **both** sites (`file:line` each) — no "might be
  duplicated". Read both copies in full before reporting, and quantify duplication
  (line counts, number of copies).
- **Check the ruling registers first**: this repo cites its review rulings inline
  ("R1–R6", "WP-x.y", M-numbers) and keeps a plan-of-record
  (docs/REVIEW_REMEDIATION_PLAN.md). Documented/intentional duplication is downgraded
  to Minor with a note; never re-flag already-remediated items.
- **Git history is divergence evidence**: a past synchronized-patch incident (e.g.,
  "WP-2.1 had to patch both copies") upgrades a maintainability concern to demonstrated
  risk.
- **Severity for smell reviews**: Critical only when duplication already caused a bug
  or copies have diverged (same math implemented twice with divergence);
  maintainability-only issues cap at Major.
- If cargo/clippy cannot run (e.g., nested-subagent limits), fall back to documented
  lint state and say so explicitly in the report.

Report additions for this mode: label each finding **KISS**, **DRY**, or **both**; each
carries excerpt, why-it-matters (change-amplification / divergence risk), a concrete
one-line fix, and whether the fix is mechanical or needs a design ruling. Order the
action list by (severity × change amplification avoided) ÷ effort. The praise section
remains mandatory — smell reviews are even more prone to all-negative distortion.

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

## Remediation verification (post-review fixes)

Batch disjoint-file fixes into parallel waves; verify each wave with ONE gate.

After a dedup refactor: (1) classify clippy warnings vs a throwaway `git worktree` at the
pre-change HEAD — only warnings citing changed files count as new; (2) smoke each
consolidated path end-to-end (tiny config, exit 0, banner/stage lines, results-JSON field
families per model unchanged); (3) when the fixer's shell is blocked, iterate fixer<->verifier
with verbatim compiler output; a second mechanical miss demands a systematic call-site
signature table, not point-fixes; (4) wide consolidated signatures are acceptable with a
scheduled follow-up if net lint debt fell.

Validated on the eris KISS/DRY remediation round (E1, A6, A1+A2, B5; verified 2026-11-10):
714/714 tests, 5/5 smoke runs, fmt clean; consolidated-runner lint debt 8→7.

## Rules

- Never review from memory of an LLM alone: run the tools, read the files.
- Read the *whole* of correctness-critical files, not just greps.
- Distinguish "bug" (violates intent) from "design smell" (works but fragile).
- Note when something is user work-in-progress (uncommitted) and review it as such.
