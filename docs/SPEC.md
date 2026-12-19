# Eris System Specification

Eris is a Rust reinforcement-learning system for multi-tier storage cache
placement. It trains DQN, contextual-bandit, and DDPG baselines from I/O traces
(recorded CSV or dftracer `.pfw.gz`) and runs on Burn 0.22.1 with the runtime
`Device` backend selection (`cpu`/`wgpu`/`cuda`/`rocm`). The current era is **v7**;
its verified collection record is `docs/benchmark-v7-summary.md`.

This document is the **normative contract layer**: it states what the system
guarantees, where the canonical implementation lives, and links to the detail
docs for rationale. Deep design lives in `docs/ARCHITECTURE.md`; era rules and
parsing contracts live in `docs/EVALUATION_PROTOCOL.md`.

## Workspace layout and dependency direction

The workspace has two members:

| Crate | Path | Role |
|-------|------|------|
| `burnme-rly` | `burnme-rly/` | Lower crate: buffers, spaces, step types, loss, coordinator, traits |
| `eris` | `.` (root) | Upper crate: environments, policies, features, training shims, `train_model` CLI |

`eris` depends on `burnme-rly` via `Cargo.toml:79` (`burnme-rly = { path = "burnme-rly", default-features = false }`), with each backend feature explicitly forwarded to `burnme-rly` so the workspace compiles exactly one backend's runtime support.
The lower crate owns the canonical types; `eris` re-exports them. The sibling
`burn-itransformer/` directory is present in the tree but is **not** a workspace
member and is out of scope for production training.

## Canonical-type register

Norm: **one implementation per type**. `eris` re-exports the lower-crate
definitions; any new duplicate is a review finding, not an accepted pattern —
**mechanically enforced by `scripts/check_canonical.sh` (blocking CI step)**:
a duplicate definition is now a build failure, not just a review finding.
Intentionally distinct same-named types are exempt (e.g., the light-loop
`policies::Transition` in `src/policies/policy.rs:56` is a different abstraction
than the buffer `Transition`).

| Type | Canonical definition | Eris re-export / access path |
|------|----------------------|------------------------------|
| `HybridRingBuffer` | `burnme-rly/src/buffer.rs:952-985` | `eris::training::HybridRingBuffer` via `src/training/hybrid_buffer.rs:16` |
| Sampling-seed helpers (`sampling_rng`, `set_sampling_seed`) | `burnme-rly/src/buffer.rs:58-96` | `eris::training::{sampling_rng, set_sampling_seed}` via `src/training/hybrid_buffer.rs:16` |
| Run-seed derivation (`set_sampling_seed_for_run`) | `src/training/hybrid_buffer.rs:18-27` | `eris::training::set_sampling_seed_for_run` |
| `DiscreteSpace` | `burnme-rly/src/space.rs:48-52` | `eris::space::DiscreteSpace` via `src/space/discrete_space.rs:3` and `src/space/mod.rs:5` |
| `StepResult` / `Info` | `burnme-rly/src/env.rs:36-102` | `eris::env::{StepResult, Info}` via `src/env/trait.rs:2` and `src/env/mod.rs:6` |
| `Transition` | `burnme-rly/src/buffer.rs:211-223` | `eris::training::Transition` is an alias to the same type (`src/training/replay_buffer.rs:11`) |
| `TensorTransitionBatch` | `burnme-rly/src/buffer.rs:249-260` | No eris re-export; use `burnme_rly::buffer::TensorTransitionBatch` |
| `TierConfig` | `src/config_old.rs:8-20` | `eris::config_old::TierConfig` via `src/lib.rs:124` |
| `GpuTrainable` | `burnme-rly/src/traits.rs:62-249` | No eris re-export; use `burnme_rly::traits::GpuTrainable` |
| `compute_td_loss` | `burnme-rly/src/loss/mod.rs:128-154` (the wrapper the register itself declares in `src/policies/td_loss.rs:113-122` is intentional) | `eris::policies::td_loss::compute_td_loss` is a thin wrapper (`src/policies/td_loss.rs:113-122`) |
| `DEFAULT_TARGET_UPDATE_FREQ` | `burnme-rly/src/trainers/base.rs:5` | Imported by `src/bin/train_model.rs:25` |

## Training regimes

`src/bin/train_model.rs:363-542` dispatches to exactly three regimes. A policy
belongs to exactly one regime; do not mix regime internals.

1. **Coordinator path (production).** `burnme-rly::coordinator::GpuTrainingCoordinator::run_training`
   (`burnme-rly/src/coordinator.rs`) drives the loop. The four policies implement
   `burnme_rly::traits::GpuTrainable`:
   - `DQNPolicy` — `src/policies/dqn_policy.rs`, configured by `src/config/dqn_config.rs`.
   - `BanditPolicy` — `src/policies/bandit_policy.rs`, configured by `src/config/bandit_config.rs`.
   - `CatcherPolicy` — `src/policies/catcher.rs` (DDPG actor-critic).
   - `MetisV2Policy` — `burnme-rly/src/models/metis_v2_policy.rs`.

   Dispatch and shared runner plumbing: `src/bin/train_model.rs:988-1343`.

2. **Light-loop path (host-side baselines).** `run_light_loop` in
   `src/bin/train_model.rs:1949-2181` runs the non-neural `CachePolicy` trio:
   - `TieredLruPolicy` — `src/policies/lru_baseline.rs`.
   - `RlcmPolicy` — `src/policies/rlcm.rs`.
   - `CacheusPolicy` — `src/policies/cacheus.rs`.

3. **Legacy metis path (R6 live-legacy).** `--model metis` dispatches to the
   legacy loops `src/bin/train_model.rs:553` (VecEnv, default `num_envs`) and
   `:1680-1812` (single-env). `src/training/trainer.rs` (`CombinedAgent`) holds a
   `HybridRingBuffer` (`src/training/trainer.rs:98`); `src/training/replay_buffer.rs`
   contributes the `Transition` alias and `TransitionBatch` (`src/training/trainer.rs:28`).
   It is kept for paper continuity; do not extend it.

## CLI surface (`train_model`)

Flag definitions: `src/bin/train_model.rs:122-272`. Recognized `--model` values:
`metis`, `metis-v2`, `dqn`, `bandit`, `catcher`, `cacheus`, `lru`, `rlcm`.

- `--backend cpu|wgpu|cuda|rocm` selects the runtime `Device`. The corresponding
  feature lists are in `Cargo.toml:19-64`. CUDA builds on the reference box set
  `CUDARC_CUDA_VERSION=13040` (`cudarc` remains a transitive dependency in
  `Cargo.lock`, and its build script rejects the default CUDA toolkit; the override
  was used for the v7 collection build — see
  `.opencode/skills/rust-burn-gpu-debug/SKILL.md:34-36,109`). The
  `cuda`/`rocm`/`wgpu` features do **not** include `burn/fusion` (disabled; see
  `docs/upstream-bugs.md`).
- `--warmup-steps` (`src/bin/train_model.rs:154-155`) and `--num-workers`
  (`src/bin/train_model.rs:245-246`) are deprecated, hidden, and accepted as
  no-ops. They exist only to keep old example commands from failing.
- `--label NAME` scopes results to `results/experiments/{NAME}/`
  (`src/bin/train_model.rs:302-309`). Labels must be plain directory names
  (`validate_label`, `src/bin/train_model.rs:102-111`).
- `--exploration epsilon-greedy|thompson-sampling|ucb` is accepted but refused
  for coordinator paths other than epsilon-greedy
  (`src/bin/train_model.rs:285-300`).
- `--frozen` requires `--load-checkpoint` and is supported only for `metis-v2`
  (`src/bin/train_model.rs:321-335`).

Results JSON naming grammar:

- **Coordinator runs:** `{policy}_{trace_name}_seed{seed}_noise{noise}{_frozen}{_frac{frac}}.json`
  (`src/bin/train_model.rs:1272-1280`).
- **Light-loop runs:** `{policy}_{trace_name}_seed{seed}_noise{noise}{_frac{frac}}.json`
  (`src/bin/train_model.rs:2169-2172`); no `_frozen` suffix because frozen mode
  is not implemented for baselines.

## Data flow

1. **Trace input.** CSV or `.pfw.gz` is read by `TraceReader`
   (`src/trace/mod.rs`) and shared across workers.
2. **VecEnv.** `src/env/vec_env.rs:38-91` creates `num_envs` `IOBufferEnv`
   instances, all sharing the trace. Each environment is seeded with
   `base_seed + i` (`src/env/vec_env.rs:74`). Per-env `Pcg64` noise is added to
   latency rewards in `src/env/io_buffer_env.rs:608-612`.
3. **Observation layout.** `src/features/obs_layout.rs:18-51` is the single source
   of truth: `STATE_DIM = 32` (warp size), 5 tier-utilization slots, 10 blob
   features in `BlobFeatures::to_vec` order, then zero padding. The consistency
   test `layout_matches_extractor_encoding` (`src/features/obs_layout.rs:101-167`)
   pins every slot.
4. **Action selection.** Coordinator policies use batched epsilon-greedy
   (`burnme-rly/src/traits.rs:305-326` and per-policy `BatchedActionSelector`
   impls). Light-loop policies use `CachePolicy::select_action`.
5. **Buffer.** Production policies use `HybridRingBuffer` in `burnme-rly`. The
   production warmup strategy is `PureRandom`, whose `num_transitions()` is `0`,
   so the buffer starts empty and warmup proceeds from real experience
   (`burnme-rly/src/coordinator.rs:263-296`). Legacy `--model metis` uses
   `ReplayBuffer` (`src/training/replay_buffer.rs`).
6. **Training cores.** DQN-family losses go through the single canonical
   `compute_td_loss` (`burnme-rly/src/loss/mod.rs:128-154`). Catcher uses its own
   `train_step_gpu_impl` (`src/policies/catcher.rs:527-623`). The light loop
   calls `CachePolicy::update` per step.
7. **Artifacts.** Checkpoints are BurnPack `.bpk` files plus JSON metadata
   (`burnme-rly/src/checkpoint.rs:180-214`). Results JSON is written by the
   naming grammar above.

## Normative contracts and pinned divergences

- **Sampling semantics.** `HybridRingBuffer::sample` (returns `Vec<Transition>`)
  samples **with replacement** (`burnme-rly/src/buffer.rs:1114-1143`).
  `HybridRingBuffer::sample_batch` (returns `TensorTransitionBatch`) samples
  **without replacement** via `IteratorRandom::sample`
  (`burnme-rly/src/buffer.rs:1186`). The legacy `ReplayBuffer::sample` clamps the
  requested size to `len` and returns references
  (`src/training/replay_buffer.rs:36-46`), while `ReplayBuffer::sample_batch`
  returns `None` if the buffer is too small
  (`src/training/replay_buffer.rs:49-50`).

- **Bandit trains only via the coordinator.** `BanditPolicy::update` is a no-op
  that always returns `0.0` (`src/policies/bandit_policy.rs:707-715`). The canary
  test `test_update_is_no_op_canary`
  (`src/policies/bandit_policy.rs:972-1001`) pins that a single transition must
  not change network weights.

- **Catcher soft-updates every train step.** `train_step_gpu_impl` calls
  `soft_update_targets` at the end of every successful batch
  (`src/policies/catcher.rs:515-523, 615-616`). The `target_update_freq` field is
  retained and the coordinator's periodic gate is a deliberate no-op
  (`src/policies/catcher.rs:769-773`); see `docs/EVALUATION_PROTOCOL.md` §5.

- **`target_update_freq == 0` is a loud panic.** `GpuTrainable::maybe_update_target`
  uses the `%` operator (`burnme-rly/src/traits.rs:222-228`) so a zero frequency
  panics at runtime rather than silently disabling target updates. This contract
  is pinned by `test_maybe_update_target_freq_zero_panics`.

- **Empty `hidden_layers` fail-fast.** `DQNConfig::build`
  (`src/config/dqn_config.rs:198-202`) and `BanditConfig::build`
  (`src/config/bandit_config.rs:211-215`) both return a `ConfigError` when
  `hidden_layers` is empty; tests `test_dqn_builder_empty_hidden_layers` and
  `test_bandit_builder_empty_hidden_layers` pin this.

- **`BanditConfig.activation` is reserved/ignored.** The field exists for API
  compatibility but `ContextualBandit` hard-codes a ReLU trunk and a Sigmoid
  score head (`src/config/bandit_config.rs:57-64`; `src/models/bandit.rs:84-86`).
  Wiring it would change model semantics and require an era note.

- **Legacy `usize`→`Vec` expansions in `CombinedModelConfig`.** The deprecated
  `CombinedModelConfig::init` expands a single bandit width into
  `vec![state_dim, state_dim * 2]` and a single DQN width into
  `vec![hidden_dim, hidden_dim]` (`src/models/combined.rs:89-104`). New code must
  use `eris::config::CombinedBanditDQNConfig`.

- **Checkpoints do not serialize optimizer state.** Resuming from a checkpoint
  re-initializes the persistent Adam optimizers; first/second moment estimates
  rebuild from scratch. This is warned at every load site: DQN
  (`src/policies/dqn_policy.rs:570`), Bandit
  (`src/policies/bandit_policy.rs:642`), Catcher
  (`src/policies/catcher.rs:336`), and MetisV2
  (`burnme-rly/src/models/metis_v2_policy.rs:455`; frozen-eval load path).

- **Seed machinery semantics.** The buffer-sampling RNG is a global seed
  (`burnme-rly/src/buffer.rs:48`) plus a thread-local draw counter
  (`burnme-rly/src/buffer.rs:50-55`). `eris::training::set_sampling_seed_for_run`
  derives the global seed as `seed * 0x9E37_79B9` and maps the run-seed `0` to
  the nonzero sentinel `0x9E37_79B9` (`src/training/hybrid_buffer.rs:23-27`). The
  derivation has a documented collision: run-seed `1` naturally derives to the
  same sentinel, so seed-0 and seed-1 share the same sampling stream. The canary
  test `test_seed_zero_guard` verifies distinctness against run-seed `2`
  (`src/training/hybrid_buffer.rs:34-69`).

## Determinism and era identity

The v7 headline is behavior-neutrality across the unification wave
(`7c783ad`..`d1bd7b1`):

- All four coordinator policies at seed 42 are bit-identical to their v6
  counterparts in every training field (`avg_reward`, `cache_hit_rate`,
  per-tier shares, `final_loss`); only wall-time fields differ
  (`docs/benchmark-v7-summary.md:41-53`).
- The light-loop trio (`tiered-lru`, `cacheus`, `rlcm`) are bit-exact across v5,
  v6, and v7 at seed 42 (`docs/benchmark-v7-summary.md:31-40`).
- `total_reads` is `27500` for the light-loop trio and `35200` for the
  coordinator policies (`docs/benchmark-v7-summary.md:37`).

Era rules: rows from different eras must never be aggregated; see
`docs/EVALUATION_PROTOCOL.md` §5 and the v7 era note at §8
(`docs/EVALUATION_PROTOCOL.md:569-613`).

**Closed σ-sensitivity finding.** Two policies show small noise sensitivity in
v7 that v5 did not. Code review traced it to the honest multi-layer model change,
not sampling plumbing; the finding is closed as genuine, tiny-amplified reward
sensitivity. See `docs/benchmark-v7-summary.md:105-129` for the mechanism and the
verified numbers.

## Known issues and parked register

- **burn-cubecl-fusion autotune OOB.** `burn/fusion` is removed from all backend
  feature lists (`Cargo.toml:39-45`). Re-enable only after an upstream release
  fixes the fused-matmul autotune out-of-bounds read; see
  `docs/upstream-bugs.md`.

- **`PrefetchBuffer` / `burnme-rly/src/prefetch.rs` is dead.** It is re-exported
  but has no production consumers (`src/bin/train_model.rs` comment aside).

- **`GpuTrainableExt::effective_batch_size*` is largely test-only.**
  `effective_batch_size_with_config` has no production callers; only the trait's
  own unit tests and the disabled trainer husks exercise it.

- **`update_epsilon` alias is unconsumed.** It is defined as an alias for
  `decay_exploration` (`burnme-rly/src/traits.rs:211-213`) but no production
  code calls it.

- **`docs/BURN_BACKENDS.md` is archived.** It describes Burn 0.20-era behavior
  and predates the 0.22.1 runtime-Device migration. Current backend reality is in
  `docs/ARCHITECTURE.md` and `docs/benchmark-v7-summary.md`.

## Development conventions

- **Ruling markers.** Every disabled, deprecated, or swept unit carries a comment
  with a finding ID, date, and disposition, e.g.
  `// SWEEP (2026-11-10, decision #5): disabled — review finding F2 ...`.
  Do not remove or reword these markers without a new ruling.

- **Gate discipline.** Training-path changes must leave the full suite green
  (CI-enforced) and `cargo fmt` clean (CI-enforced). The canonical-type
  register is guarded by `scripts/check_canonical.sh` (blocking CI). The clippy
  no-new-warnings norm is enforced by `scripts/check_clippy_baseline.sh`
  (blocking CI; delta vs `scripts/clippy-baseline.txt` initialized at 32; the
  absolute clippy count remains advisory per the standing triage ruling). A CUDA
  deep-async smoke for coordinator changes remains a spec-level norm. See gate G1
  in `docs/REVIEW_REMEDIATION_PLAN.md` for the suite/golden/CPU-smoke baseline.

- **Commit messages.** Cite the finding or ruling that motivates the change
  (`R4`, `M-7`, `WP-2.3`, etc.) and include the disposition (`disabled`,
  `closed`, `accepted design`).

- **Agent session skills.** Future RL/Burn sessions should load the three
  relevant skills: `rust-rl-code-review`, `rust-burn-gpu-debug`, and
  `rust-workspace-unification`.

## Detail-doc pointers

| Document | What it covers |
|----------|----------------|
| `docs/ARCHITECTURE.md` | Deep design: crates, modules, trait boundaries, backend abstraction |
| `docs/TRAINING_REGIMES.md` | Coordinator vs. light-loop contracts, warmup, cadence, target-network rules |
| `docs/EVALUATION_PROTOCOL.md` | Era rules, valid/void rows, v7 note, parsing contracts |
| `docs/benchmark-v7-summary.md` | Verified v7 numbers, determinism proof, σ-sensitivity finding |
| `docs/upstream-bugs.md` | burn-cubecl-fusion OOB, fusion-disabled rationale, re-add conditions |
| `docs/POLICY_CATALOGUE.md` | Per-paper-row policy reference and hyperparameter map |
| `docs/API.md` | Programmatic API surface and examples |
| `docs/ENV_SEMANTICS.md` | Environment, reward, feature, and cache-hit semantics |
| `docs/TESTING.md` | Test organization and running instructions |
| `docs/DEVELOPMENT.md` | Environment setup and general contribution workflow |
| `docs/REVIEW_REMEDIATION_PLAN.md` | Remediation rulings R1-R6, work packages, gates |
| `scripts/collect_v7.sh` | 65-identity v7 collection matrix and resume logic |
| `scripts/run_experiments.sh` | General training sweep runner |
| `scripts/run_frozen_evals.sh` | Frozen-evaluation runner |
| `scripts/parse_logs.py` | Log/JSON parser and era-mixing guard (**error by default**; `--allow-era-mixing` downgrades to warning) |
| `scripts/check_canonical.sh` | One-impl-per-type tripwire (blocking CI) |
| `scripts/check_clippy_baseline.sh` | Clippy no-new-warnings delta enforcement (blocking CI; `--update` re-baselines) |
| `scripts/make_figures.py` / `make_figures_data.py` | Figure pipeline |
