---
name: Rust Workspace Unification
description: Cross-crate type-unification playbook for Rust workspaces — canonical type in the lower crate plus a re-export shim, additive-prep-then-switch commit ordering, adversarially reviewed wave plans, invariant-test migration maps, and zero-regression gating. Use when consolidating duplicated/parallel types between two workspace crates, folding trait entry points, or running a multi-commit behavior-preservation refactor wave.
---

# Rust Workspace Unification

Zero-behavior-regression playbook for unifying parallel types across two
workspace crates. Validated on the eris ↔ burnme-rly unification wave
(9 commits, 7c783ad..491bb28, 2026-11-11): full-suite gate 661/0/54 green,
clippy set-diff-isolated against the 37-warning baseline, CPU + CUDA
deep-async smokes green, zero behavior regressions.

## Context

Two workspace crates carry same-named types that have diverged or must be
single-sourced — the highest-yield KISS/DRY zone in a workspace (see
`rust-rl-code-review` Phase 2.5). Consumer import paths must survive; the
wave must bisect cleanly: every commit independently gateable.

## Pattern

### 1. Canonical-in-lower-crate + re-export shim (the core move)

The single source of truth lives in the DEPENDENCY crate; the dependent
crate's module becomes a shim:

```rust
// eris src/training/hybrid_buffer.rs — 1,397 lines → 66
pub use burnme_rly::buffer::{sampling_rng, sampling_seed,
    set_sampling_seed, HybridRingBuffer};

/// Preserved crate-specific policy fn, byte-identical.
pub fn set_sampling_seed_for_run(seed: u64) { /* golden-ratio derivation */ }
```

Every consumer's existing `crate::training::…` import path survives
UNCHANGED — the migration touches ONE file instead of N call sites. Keep
orphan-legal local trait impls on the canonical type (eris kept its `Space`
impl + invariant tests over burnme's `DiscreteSpace`: a local trait over a
foreign type is legal).

### 2. Additive-prep-then-switch ordering

- **Phase N (prep)**: port missing methods + tests into the canonical
  crate. Purely additive; no dependent-crate change; gateable alone.
- **Phase N+1 (switch)**: flip the dependent module to the shim and delete
  the duplicate. The switch commit is one file.

Worked example: P04 (10e8142) ported `sample_batch_with_seed` —
`Some(s)` = fresh StdRng, no counter advance; `None` = existing path —
plus 9 invariant tests into burnme; P05 (fd83181) flipped eris's 1,397-line
module to the 66-line shim. Each commit bisects; each gate attributes to
one phase.

### 3. Planner → adversarial-reviewer → wave protocol

1. Planner drafts the wave with a decisions register (D-numbers) and
   per-file work items.
2. An adversarial reviewer WITH A SHELL verifies the plan's load-bearing
   claims BEFORE dispatch:
   - zero-caller greps (incl. tests/benches/examples/docs),
   - never-read-field greps (constructed-default-only fields),
   - serde-field identity across candidate types.
3. Fold amendments into the wave specs as named A-numbers.

This campaign: 10 amendments, 3 suite-breaking — a migrated
`#[should_panic]` with a mismatched message, an unassigned pinned test, a
method-shadowing merge (the shadowing inherent `sample()` deleted per A3).
Never dispatch from an unverified plan.

### 4. Invariant-suite migration map

Before deleting any tested module, enumerate EVERY test →
stays / migrates / replaced-by-successor:
- Migrated tests colliding with canonical-crate tests get renamed (A6:
  `seed-reset-reproduces-fill-sequence`).
- A lockstep test whose subject unification RETIRES gets a designated
  single-machinery successor — never silent deletion (eris: 26 retired
  tests homed in burnme via P04 migrations + pre-existing equivalents).
- Pin crate-specific quirks as surviving shim tests (A1: the seed-zero
  guard, rewritten against the single machinery).

### 5. Verify-first API folds

Before removing any trait entry point, build the consumer map: grep incl.
tests/benches/examples/docs. Zero-caller proof or it stays. (P06b:
`train_step_gpu_native_with_prefetch` folded after repo-wide zero-caller
grep; newly-dead neighbors registered in the sweep backlog.)

### 6. Behavior preservation beats lint suggestions

When clippy's suggested "fix" changes reachable behavior, keep the
behavior:

```rust
// % 0 panics loudly on misconfig; is_multiple_of(0) is silently false
#[allow(clippy::manual_is_multiple_of)] // %0 = loud panic vs silent false
x % freq == 0
```

`#[allow]` + one-line rationale at each site; register the contract
question (freq=0) in the backlog. A lint never drives a semantics change
inside a behavior-preservation wave.

### 7. Gate protocol learnings

- Gate per phase: full suite + clippy set-diff + smokes (CPU and the GPU
  deep-async path when applicable). Attribute every delta to its commit.
- **Foreground everything** — sessions die idling on background builds.
- **Test-count expectations** must include doc-tests AND deleted-file unit
  tests, or pass/fail attribution looks wrong.
- **rustfmt can revert HEAD-stable regions** — diff-stat drift check
  before accepting its output.
- **Clippy analysis context changes when traits de-generify** —
  pre-existing lints newly fire on the bare type; A/B against HEAD before
  blaming the diff. Isolate verdicts by set-diff vs the pre-change
  baseline (eris: 37-warning baseline unchanged end-to-end).

### 8. Era/behavior disclosure (named amendments)

Behavior-adjacent changes get a named amendment (A4) recorded in THREE
places: the commit message, the surviving module's docs, and the closing
docs-truth-pass commit. Worked disclosure: two-global RNG lockstep →
single counter changes stream interleaving; per-seed determinism is
preserved (pinned by test) but same-seed action streams are NOT
bit-comparable across the commit boundary.

## Worked example — the 9-commit wave (chronological)

| Commit  | Phase  | Move |
|---------|-------|------|
| 7c783ad | P01   | docs/README link pre-pass (reviewer-approved) |
| 4079684 | P02   | dead-code deletion, zero-caller-verified (D4) |
| 41aaae6 | P03   | config consolidation; TierConfig re-export, serde-identity-verified (C1/C3/D5) |
| 10e8142 | P04   | ADDITIVE: canonical types + seed machinery + 9 tests in burnme (D2) |
| fd83181 | P05   | SWITCH: eris → 66-line shim; 26 tests retired-homed (D3/B4, A4 disclosed) |
| 9f28d56 | —     | serialize global-seed tests (gate-caught ~40% suite flake) |
| dfea768 | P06a  | de-generify GpuTrainable → concrete HybridRingBuffer (A3 follow-up) |
| 63a9494 | P06b  | fold zero-consumer trait entry point (verify-first) |
| 491bb28 | P06c/d | README truth pass; campaign disclosure |

## Files involved

- Dependent crate: one module per type family → shim (the only switch file).
- Canonical crate: the types/buffer module (additive ports + migrated tests).
- `Cargo.toml`: dependent → canonical path dep. Docs/README: closing truth pass.

## Conventions

- D-numbers = plan decisions, A-numbers = review amendments, P-numbers =
  phases; cite them in commit messages and module docs.
- Rulings register first: documented divergence is contract, not bug —
  never re-flag ruled items. Record deletion precedents (hard-delete vs
  comment-out) so revival paths are known (D4: metis_trainer/CombinedModel
  revival via git history).

## Source

- eris ↔ burnme-rly cross-crate unification wave, 2026-11-11, commits
  7c783ad..491bb28 (git log verified in-repo); the 66-line shim at
  `src/training/hybrid_buffer.rs` (read it); burnme-rly invariant suites;
  `docs/EVALUATION_PROTOCOL.md`.
- Companion: `rust-rl-code-review` skill (Phase 2.5 finds the duplication
  zones this playbook unifies).
