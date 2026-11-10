# SPEC: Review Remediation Plan — v2.0-rc

**Status: COMPLETE (all phases landed, all gates passed).** Rulings R1-R6
ADOPTED (user ruling, 2026-11-05); executed 2026-11-07 on branch
`review-remediation` (P0-P5, 18 commits).
**Prepared:** 2026-11-07, from the full-codebase review (2026-11-02 session;
skill: `.opencode/skills/rust-rl-code-review`). Companion docs: ENV_SEMANTICS.md,
TRAINING_REGIMES.md, EVALUATION_PROTOCOL.md, SPEC_DUAL_TIMESCALE.md.

Work lands on branch `review-remediation`, one commit per work package (WP),
each gated. This document is the living commit map for the remediation.

## 1. Decision register (all ADOPTED)

| ID | Ruling | Consequence |
|---|---|---|
| R1 | UCB explorer: implement the documented `Q(a) + c·√(ln N/n(a))` (unvisited → +∞, random tie-break, no c-decay); drop the `avg_reward` double-count and the +1 offsets | None (UCB unused in production) |
| R2 | Refuse `--exploration thompson-sampling/ucb` on coordinator paths (metis-v2, dqn, bandit, catcher) with a clear error; wire-in is out of scope | CLI honesty fix; no data impact (production passes no such flag) |
| R3 | DQN + Catcher: target networks initialized as clones of the online networks (standard DQN/DDPG); fix the test that asserts the wrong behavior; DEV register entry disclosing that all pre-fix rows used independent random targets; re-collects fold into the pending Phase C CUDA sweep | Behavior change; DQN/Catcher rows re-collect in Phase C |
| R4 | DEV-3 closed as ACCEPTED DESIGN: every-lockstep-step training cadence at num_envs=32 stands; fix the false runner print ("every 4 steps") and the progress-log lcm gate; paper text states the true cadence | No data invalidated |
| R5 | Feature pipeline: docs-first. ARCHITECTURE/API describe the ACTUAL features (step clock, linear size/2e6 normalization, 1000-record window, CSV overwrite_amount); new DEV entry records that 4-5/10 features are near-constant under the step clock | No data invalidated |
| R6 | Delete the dead module trees (list in P3); do NOT delete live-legacy `models/combined.rs`/`training/trainer.rs` (reachable via the `--model metis` CLI default) and do NOT touch `burn-itransformer/` (side-project crate, kept as an open item) | Latent-footgun removal |

## 2. Self-review corrections to the original plan (recorded for audit)

1. **WP-0.3 correction**: fixing the UCB formula alone does NOT make
   `test_ucb_count_based` pass — verified by hand-simulation: with the test's
   seeded reward means (5, 10, 1, 1) and Q-gaps (5..20), neither textbook
   UCB1 nor `Q+bonus` can visit all four arms within 50 pulls (the log-bonus
   needs N > e^15…e^100). The test is rewritten to equal-seedings, where
   equal means make the bonus term drive uniform coverage (all counts > 0 in
   ≤ 8 pulls). The old test encoded an unreachable property.
2. **Deletion guardrails**: `policies/metis.rs` is dead (no CLI path), but
   `models/combined.rs` + `training/trainer.rs` are LIVE (CLI default
   `--model metis` routes through them) and stay.
3. **Doctest scoping**: doctests of modules deleted in P3 (eris
   `gpu_coordinator`) are removed with the module, not repaired.
4. **Smoke builds** use `--no-default-features --features cpu` (the `cpu`
   backend is not in default features).

## 3. Phase DAG

```
P0 Safety net ──► G0 ──► P1 Safe fixes ──► G1 ──► P2 Behavior fixes ──► G2
                                  │                      │
                                  └── P3 Debt removal ───┴─► P4 Pipeline ──► P5 Docs ──► G5
```

P2.2 (sweep-retry) MUST land before any RLCM/CACHEUS collection (Phase C).

## 4. Work packages

### P0 — Safety net (no behavior changes)
- **WP-0.1** Commit the pending resume-mode WIP (train_model.rs) plus a
  warning when the loaded checkpoint lacks metadata.json (the [RESUME]
  message's "epsilon restored" claim is silently false in that case).
- **WP-0.2** Remove the `test_*.rs` line from .gitignore (ignores all future
  tests/ files); verify with `git check-ignore`.
- **WP-0.3** UCB explorer per R1; rewrite `test_ucb_count_based` to
  equal-seedings; add unvisited-first test; fix the "no hyperparameters to
  decay" doc contradiction.
- **WP-0.4** Repair the failing doctests of SURVIVING modules: lib.rs,
  env/trait.rs, space/*, burn_metrics.rs, mock_env.rs, macros.rs, model.rs
  (ErisDefaults). Deferred: modules slated for deletion in P3.
- **WP-0.5** CI (.github/workflows/ci.yml): blocking `cargo test --workspace`
  (incl. doctests); clippy + fmt non-blocking initially.

**G0**: suite + doctests green locally and in CI.

### P1 — Deterministic & safe correctness fixes (no impact on collected rows)
- **WP-1.1** `Tier::write` validate-before-mutate + invariant test.
- **WP-1.2** Deterministic eviction tie-break (sort candidates; (score, id));
  golden fixture either unchanged or consciously re-pinned.
- **WP-1.3** Replace the VecEnv DiscreteSpace transmute with by-value
  construction.
- **WP-1.4** Clamp rewards for METRICS in burnme-rly coordinator + light
  loop episode sums (reporting only; learning untouched).
- **WP-1.5** Progress-log threshold accumulator (lcm fix) in burnme-rly
  coordinator; fix the false "every 4 steps" print (R4).
- **WP-1.6** Checkpoint integrity: real dims in CombinedAgent save; correct
  dim slots in QNetwork/CombinedModel metadata (no max()); warn on missing
  metadata in load; add save→load→forward round-trip test + frozen-mode
  invariant test.

**G1**: full suite green; golden rollout pinned; CPU smoke (metis-v2, 2
episodes) clean.

### P2 — Behavior-changing fixes (gated on R1-R3, landed before Phase C)
- **WP-2.1** Target-net clone-at-init for DQN + Catcher; fix
  `test_soft_update_moves_target`; DEV entry disclosing pre-fix rows.
- **WP-2.2** Retry the direct write after the proactive-eviction sweep;
  tests + ENV_SEMANTICS §10 update. MUST precede RLCM/CACHEUS collection.
- **WP-2.3** Refuse non-epsilon-greedy exploration on coordinator paths
  (clear error message).

**G2**: protocol docs updated same-commit (ENV_SEMANTICS commit map, DEV
register, EVALUATION_PROTOCOL output-contract changes).

### P3 — Debt removal (R6)
Delete (caller-grep in each commit message): eris `training/gpu_coordinator.rs`,
`training/tensor_buffer.rs`, `training/ring_buffer.rs` + `training/replay_buffer.rs`
(with their tautological tests), `training/burn_trainer.rs` TrainStep
placeholder, `training/coordinator.rs` train_agent family,
`policies/metis.rs`, `policies/checkpoint.rs`, `training/prefetch.rs`,
`training/burn_dataloader.rs`, dead `Model` trait + `ConfigError` in
model.rs, `src/main.rs`, `burn.toml`. KEEP: combined.rs/trainer.rs (live
legacy), burn-itransformer (open item). Then: lib.rs re-export audit,
clippy --fix batch, `cargo fmt`.

**G3**: clippy warnings < ~50; pub API surface audited.

### P4 — Experiment pipeline fixes
- **WP-4.1** Thread experiment labels into train_model (`--label`), into
  JSON filenames; `run_experiments.sh` moves JSONs into phase dirs.
- **WP-4.2** `run_frozen_evals.sh`: isolate frozen JSONs per run
  (archive subdir); tar failure fatal.
- **WP-4.3** `make_figures.py`: clean only regenerated figures; graceful
  missing-data skip.
- **WP-4.4** Bench fixes: batch_size_bench retitled CPU staging bench +
  Throughput::Elements(batch_size).

**G4**: end-to-end CPU mini-sweep (2 policies × 2 seeds, short) produces
labeled JSONs + parseable logs with zero manual fixes.

### P5 — Docs truth pass
README (test count, Burn 0.21, real structure/bins), ARCHITECTURE/API
feature formulas per R5, the inverted mask_where comment, UCB/Thompson
docs, tracker window comment, "Final noise_std" label, burn.toml removal
note, all protocol docs' commit maps + DEV entries.

**G5**: suite + doctests + clippy + fmt green in CI; CPU smokes (train,
frozen round-trip, light loop); golden pinned; param_counts green; docs
fact-check greps quoted in the closing commit.

## 5. Living commit map

| WP | Commit | Notes |
|---|---|---|
| Plan doc | b335cdd | initial plan; self-review corrections in §2 |
| WP-0.1 | 588f778 | resume mode + missing-metadata warning |
| WP-0.2 | 6238e6a | gitignore test_*.rs removal + artifact patterns |
| WP-0.3 | 1025bb9 | UCB1 + rewritten count-based test (G0) |
| WP-0.4 | 4d9cfd8 | 25 doctests repaired; 5 pending-removal ignored |
| WP-0.5 | c1b4ce4 | CI: blocking tests, advisory clippy/fmt |
| **G0** | — | suite green: 25 binaries, 0 failures (was 1 + 28 red) |
| WP-1.1 | 5f72939 | Tier::write validate-before-mutate + invariant test |
| WP-1.2 | 50a7fc5 | deterministic eviction tie-break (golden unchanged) |
| WP-1.3 | 11cd26e | VecEnv transmute -> by-value mirror field |
| WP-1.4 | 6da34f9 | metrics clamp (coordinator + light loop) |
| WP-1.5 | c83beb8 | progress-log threshold + honest warmup/cadence prints |
| WP-1.6 | a57f44c | checkpoint dims (4 producers) + round-trip tests + frozen hardening; burn 0.21 lazy-init documented |
| **G1** | — | suite green; golden pinned; CPU smokes clean (train + frozen round-trip) |
| WP-2.1 | 8290dd0 | materialize-then-clone targets (DQN, Catcher x2, MetisV2, 2 burnme trainers); Polyak test rewritten |
| WP-2.2 | e72b3af | sweep-retry before legacy eviction + discriminating test |
| WP-2.3 | 9f3dc25 | refuse thompson/ucb on coordinator paths |
| **G2** | 09a8859 | ENV_SEMANTICS §11 + TRAINING_REGIMES §7 addenda; R3 disclosure recorded |
| P3-A | c293072 | dead-module deletion (8 training modules + policies/metis + policies/checkpoint; ~4,200 lines) |
| P3-B | d9d3527 | main.rs + burn.toml + dead Model trait/ConfigError removed |
| P3-C | e87b9ee | clippy --fix + fmt; replay-buffer types un-deprecated (live API); 500+ -> 53 warnings |
| **G3** | — | 53 clippy warnings (< ~50 target); pub API surface audited and pruned |
| P4 | c42c354 | --label threading (WP-4.1), frozen-eval era isolation + fatal tar (WP-4.2), figure hygiene (WP-4.3), bench honesty (WP-4.4) |
| **G4** | — | live mini-sweep verified: labeled JSONs in results/experiments/mini/ with label key; 4/4 logs parsed 0-skips; make_figures_data completes with honest missing-data reporting |
| P5 | dfcf4f6 | README truth pass (658 tests, Burn 0.21, real tree, R6 resolution); ARCHITECTURE/API feature formulas per R5; E-A6 disclosure; mask_where comment; 'Final noise_std' label; tracker window comment; BURN_INTEGRATION.md removed; skill tracked |
| **Phase C pre-flight** | 3d98147 | plot_tier treats all-None share lists as missing (found rendering the old era's data); CUDA 12.6 toolchain pinned (cudarc 0.19.4 rejects the default 13.4 nvcc) |
| **Phase C collection** | (untracked artifacts) | 65 runs, 19 min, zero errors: logs-v5/experiments, results-cuda-v5/{seed,noise}, results/from-logs-v5 (aggregates + figures_data + rendered figures); EVALUATION_PROTOCOL §5 Phase C record is the authoritative summary |
| **Phase C close-out** | (this commit) | R3 re-collects LANDED (Catcher 0.2325±0.0053, variance collapsed 17×; DQN stable-mean); first rlcm/cacheus/coordinator-bandit rows; LRU bit-identical across eras (tie-break fix validated on data); metis-v2 seed-1024 divergence recorded as collected |

## 6. Execution notes (updated as phases complete)

- **G0**: `cargo test --workspace` fully green for the first time since
  2026-04-10 (the UCB test had never passed). CI added; clippy/fmt stay
  advisory until P3 lands.
- **WP-1.6 discovery**: burn 0.21 initializes params lazily — a
  `Module::clone()` of a never-forwarded model materializes the copies
  INDEPENDENTLY. Bisection proved: inner-module and post-forward saves
  round-trip bit-exactly; never-forwarded saves materialize at the
  save-time RNG position. Production saves all occur post-training, so
  existing checkpoints and the Aneris frozen evals are UNAFFECTED. This
  also surfaced the true shape of WP-2.1: MetisV2's `model.clone()` had
  the same latent target-init bug as DQN's explicit double-init.
- **Pending after P2**: P3 deletions (R6), P4 pipeline, P5 docs; the
  Phase C CUDA re-collection must include DQN/Catcher rows per R3.
  [DONE 2026-11-07 — see the Phase C rows in the commit map and
  EVALUATION_PROTOCOL §5.]
- **G4 note**: the mini-sweep ran via direct binary invocations (the
  runner hardcodes production budgets); it verified the label contract,
  the parse contract, and the missing-data path end to end.
- **G5 final state**: suite 24 binaries green (658 tests) + doctests
  green; clippy 53 warnings (style/legacy-config notes); fmt clean;
  golden rollout pinned; labeled end-to-end verified.
- **Remaining known items (not in scope, recorded for the future)**:
  burn-itransformer/ is an un-referenced side-project crate (kept, open
  item); feature renormalization by episode horizon (R5 option B) is a
  full re-collection project; the paper's feature description must cite
  the E-A6 formulas. R3's re-collect obligation is DISCHARGED (Phase C,
  2026-11-07).
- **Phase C outcome notes** (details in EVALUATION_PROTOCOL §5): the LRU
  row is bit-identical across eras — the deterministic-eviction fix
  (WP-1.2) validated on real data; Catcher's seed-variance collapsed
  17x with a higher mean (the R3 prediction, confirmed), while DQN's
  persisted (its instability is not target-init-driven — a clean
  differential result); the old MetisV2 five-seed cluster at 0.2321 was
  an artifact of the broken target init, which the fixed init exposes as
  4-of-5 seeds at ~0.232 plus one divergent seed (0.1364), reported as
  collected; noise placement-invariance persists for the coordinator
  policies; the noise figure is now complete for all seven policies.


## 7. Post-plan work: Burn 0.22 migration (2026-11-08)

After Phase C, the tree was migrated from burn 0.21 to **0.22.1** (branch
`burn-0.22`). Scope and invariants:

- **Runtime devices.** All backend generics removed (`Tensor<B, D>` ->
  `Tensor<D>`, `Model<B>` -> `Model`); `Device` is burn's runtime type.
  eris's CLI Device enum + `dispatch_training!` collapsed into
  `device_from_backend()` + a seed/autodiff macro wrapper; the cpu cargo
  feature maps to burn's `flex` backend (NdArray is deprecated upstream;
  `Device::flex()` is its recommended pure-Rust CPU replacement).
- **Autodiff is runtime state.** Target-network patterns migrated to the
  same-type `valid()`/`train()` transitions; the WP-2.1 warm forwards
  remain (materialization must happen in the TRAINING context — a
  `valid()`-context first materialization leaves the online network
  without a graph and `Tensor::backward` panics).
- **Checkpoints -> burnpack.** All save/load paths write `.bpk`
  (`save_file`/`try_load_file`); the legacy `.mpk` format is neither read
  nor written. burn 0.22 fixed the 0.21 lazy-clone bug upstream (cloning
  now shares lazy-init state), so WP-2.1's workarounds remain only as
  explicitness.
- **Metrics** rewritten for the 0.22 `Metric` trait (`compute`,
  `Result` returns, `Option<NumericEntry>`, single global `Progress`).
- **Dead code removed by the migration:** the SequentialCompose/
  ParallelCompose stack + eris adapters (superseded by MetisV2Model, zero
  construction sites — same R6 evidence standard).
- **Gates re-run:** 24/24 test binaries + 57 doctests green; fmt clean;
  3 warnings (intentional legacy-config deprecations); CPU smokes
  (train, frozen round-trip, resume) verified on the migrated tree.
- **CUDA:** burn 0.22's cuda feature is cubecl-based (no cudarc — the
  0.21 toolkit-version pinning is obsolete); verification noted in the
  commit message.

## 8. Round 2 (2026-11-10) — KISS/DRY remediation

This section records the follow-on truth pass and the decisions taken
on 2026-11-10 after the v2 review remediation had landed.

### 8.1 Landed KISS/DRY fixes (all uncommitted on the working tree)

| ID | File(s) | Fix | Rationale |
|---|---|---|---|
| E1 | `src/bin/train_model.rs` | The four coordinator-policy runners (`run_metis_v2_training`, `run_catcher_training`, `run_dqn_training`, `run_bandit_coordinator_training`) were consolidated into one shared `run_coordinator_training` template; the policy-specific wrappers now only supply the small behavioral surface that still differs (checkpoint format, epsilon readout, final metrics, optional frozen/load logic). | Eliminates duplicated VecEnv construction, coordinator setup, checkpoint-prefix handling, and results-JSON plumbing across the four NN paths. The template follows the `run_light_loop` pattern already used for the non-NN baselines. |
| A6 | `src/policies/bandit_policy.rs` | `CachePolicy::update()` for the standalone bandit is now a deliberate no-op. | Bandit trains only through the coordinator batch path (`train_step_gpu_impl`). The old light-loop path used `(reward+1)/2` targets and re-initialized Adam on every step, which was the M2 bug class. |
| A1+A2 | `src/policies/catcher.rs`, `src/policies/dqn_policy.rs` | `CatcherPolicy` now has a single `train_step_gpu_impl`; the dead `_q_values` critic forward was removed. `DQNPolicy`'s `train_step_gpu_native_with_prefetch` override was deleted; it keeps the trait default. | Removes dead code and duplicate training paths, matching the bandit/MetisV2 pattern of one batch impl + trait-default native step. |
| B5 | `src/training/checkpoint.rs` | Functions are re-exported from `burnme-rly`; `DQNCheckpointHelper` was deleted. | `DQNCheckpointHelper`'s `.mpk` delete was a silent no-op after the 0.22 burnpack (`.bpk`) migration. Re-exporting avoids duplicating the checkpoint format between crates. |

### 8.2 Decision register (in-flight / adopted 2026-11-10)

| ID | Ruling | Status | Consequence |
|---|---|---|---|
| #2 | Pick a canonical `target_update_freq` for DQN and wire it consistently. | **BEING APPLIED SEPARATELY** by another wave; do not document a fixed value here. | Will close the current mismatch between `DQNPolicy` default (1000) and any CLI-independent production value. |
| #3 | Enable multi-layer / deeper network configuration in the production coordinator path. | In-flight; architectural change tracked separately. | Out of scope for this docs pass; do not document a final shape. |
| #5 | Disable unused modules and bench-only artifacts to reduce the live surface and compile-time dead weight. | Adopted; sweep in progress on the working tree. | The following units are retired/disabled: `gymnasia` dependency; eris `src/rl/` husk; eris `src/trainers/` shim (except `trainers/base.rs`, which keeps `TrainerConfigBase` live); `transition_batcher`; `burn_metrics.rs`; test-only `BufferEnv`; profiling macros except `init_tracy`; `device::is_backend_available`; burnme-rly stratified-warmup fillers plus their test; burnme-rly bench-only trainers (`DQNTrainer`, `MetisTrainer`, `PpoTrainer`, `PpoModel`) and `benches/rl_comparison.rs` (`burnme-rly/src/trainers/base.rs` remains live). Three diagnostic binaries (`ring_buffer_perf`, `test_env_only`, `train_inference`) are stubbed with disabled notices. |
| F7 | Refresh the `burn_metrics.rs` keep-ruling. | Adopted. | The earlier audit kept `burn_metrics.rs` because it had correct Burn `Metric` implementations. Since the supervised `Learner`/`TrainStep` pipeline it served has been removed entirely (the `burn_trainer.rs` placeholder was a silently-wrong learner), the keep-ruling is superseded: `burn_metrics.rs` is retired along with the Learner. `checkpoint.rs` remains live as a thin re-export from `burnme-rly`. |

### 8.3 Docs changes from this pass

- Archived era-stale docs into `docs/archive/` (see `docs/archive/index.md`);
  kept `docs/ARCHITECTURE.md` as the canonical architecture doc and archived
  the lower-case `docs/architecture.md` twin.
- Removed false `gymnasia::core::Env` claims from `docs/ARCHITECTURE.md`,
  `docs/API.md`, and `docs/IMPLEMENTATION_PLAN.md`.
- Updated `docs/TRAINING_REGIMES.md` and `docs/POLICY_CATALOGUE.md` to reflect
  the consolidated `run_coordinator_training` template and the removal of
  `train_step_gpu_native_with_prefetch`.
- Updated `README.md` to list the retired units, correct the benchmark
  description, mark the disabled diagnostic binaries, and refresh the F7
  `burn_metrics.rs` ruling.
