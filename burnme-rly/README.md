# burnme-rly

Optimized GPU training pipeline for Burn-based reinforcement learning.

## Overview

`burnme-rly` is a library providing efficient training infrastructure for reinforcement learning agents built with the [Burn](https://burn.rs/) deep learning framework. It is the single source for the GPU-native training traits, replay buffers, and the production `MetisV2Policy` implementation used by the parent `eris` crate.

## Features

- **`GpuTrainingCoordinator`**: generic VecEnv training loop that drives any `GpuTrainable + BatchedActionSelector` policy
- **`MetisV2Policy`**: production Double-DQN + contextual-bandit policy around the fused `MetisV2Model`
- **Hybrid CPU/GPU replay buffer**: `HybridRingBuffer` stores transitions on CPU and converts to GPU tensors at training time
- **Deterministic sampling**: global seed machinery shared across the workspace
- **Warmup support**: progressive batch sizing for stable training
- **Checkpointing**: save/load model weights and training state

## Installation

Add to your `Cargo.toml`:

```toml
[dependencies]
burnme-rly = { path = "burnme-rly" }
```

## Feature Flags

- `cpu`: CPU-only backend (burn's flex; NdArray is deprecated in 0.22)
- `wgpu`: WebGPU backend
- `cuda`: CUDA backend
- `rocm`: ROCm/HIP backend
- `spirv`: SPIR-V intermediate representation (adds `burn/ir` on top of `wgpu`)

The default feature set is `["wgpu", "cpu"]`.

> **Note:** `burn/fusion` is intentionally disabled for burn 0.22.1. See [Known issues](#known-issues).

## Quick Start

### Training with `MetisV2Policy` directly

```rust
use burnme_rly::{MetisV2Config, MetisV2Policy, GpuTrainable};
use burnme_rly::models::metis_v2_model::MetisV2Model;

let device = burn::tensor::Device::flex().autodiff();
let model = MetisV2Model::new(state_dim, feature_dim, action_dim, &device);
let config = MetisV2Config::default()
    .with_batch_size(2048)
    .with_warmup_batch_size(256);

let mut policy = MetisV2Policy::new(model, config, device.clone()).unwrap();

// Run one pre-built GPU training step
let loss = policy.train_step_gpu(&batch);
```

### Training with `GpuTrainingCoordinator`

```rust
use burnme_rly::{
    GpuTrainingCoordinator, TrainingConfig,
    GpuTrainable, BatchedActionSelector, VecEnvironment,
};
use burn::tensor::Device;

let device = Device::flex().autodiff();
let config = TrainingConfig::new(episodes, max_steps_per_episode, batch_size)
    .with_warmup_batch_size(256)
    .with_train_frequency(4)
    .with_checkpoint_interval(50_000);

let coordinator = GpuTrainingCoordinator::new(config);
let metrics = coordinator.run_training(
    &mut policy,   // impl GpuTrainable + BatchedActionSelector
    &mut env,      // impl VecEnvironment
    &device,
    "checkpoints",
)?;

println!("Training complete! Avg reward: {}", metrics.avg_reward);
```

`run_training` no longer carries a `<Buf>` generic parameter; every production policy binds `HybridRingBuffer` directly after the P06a trait unification.

## Architecture

### `GpuTrainable`

The core policy trait is implemented with a concrete `HybridRingBuffer` (no buffer type parameter). A minimal implementation provides buffer access, the two training seams (`train_step_gpu` for a pre-built batch and `train_step_gpu_native` for full sampling), exploration state, step counting, and checkpointing. `GpuTrainableExt` adds warmup-aware `effective_batch_size*` helpers; only the test suite currently consumes the `effective_batch_size_with_config` variant.

### `BatchedActionSelector`

Enables a single forward pass over all vectorized environments for GPU-efficient action selection.

### `VecEnvironment`

Abstracts the VecEnv pattern: reset all environments, step them (sequential or parallel), and report observations. `eris::VecEnv` is the production implementation that exposes live cache metrics during training.

### Buffers

- `HybridRingBuffer`: CPU storage, O(1) push, random sampling, and GPU tensor batch conversion. This is the canonical production buffer.
- `CpuRingBuffer`: lightweight CPU buffer used for tests and warmup helpers.
- `GpuRingBuffer`: exported but has no in-repo consumer.
- `PrefetchBuffer`: exported but unused; candidate for removal.

### Training loop

`GpuTrainingCoordinator` orchestrates batched action selection, environment stepping, CPU buffer pushes, warmup, periodic training calls via `warmup::train_step_with_warmup`, exploration decay, target-network updates, step-keyed checkpoints, and progress logging. The coordinator clamps per-step rewards to `[-1, 1]` before both training and metrics.

## Removed or disabled inventory

The following items are not live in the current tree:

- `CombinedModel` — deleted on 2026-11-11 (decision D4). It previously provided the dual-head bandit + DQN architecture.
- `DQNTrainer`, `MetisTrainer`, `PpoTrainer` — disabled on 2026-11-10 (decision #5, review finding D6). They were bench-only and had no production consumers. To revive them, uncomment the entries in `burnme-rly/src/trainers/mod.rs` and restore their `pub use` lines in `lib.rs`.
  - `MetisTrainer` additionally depends on `CombinedModel`; restore it from git history (recorded in commit `4079684`).
- `PpoModel` — disabled with the trainer family; uncomment in `burnme-rly/src/models/mod.rs` to restore.
- The `benches/rl_comparison.rs` benchmark is disabled.
- The eris-side binaries `ring_buffer_perf`, `test_env_only`, and `train_inference` are stubbed with disabled notices.

## Canonical cross-crate types

`eris` re-exports the following types from `burnme-rly` so the two crates share one definition:

- `StepResult` / `Info` — environment step and metadata shapes
- `DiscreteSpace` — discrete action-space descriptor
- `Transition` — experience-replay transition
- `HybridRingBuffer` / `set_sampling_seed` / `sampling_rng` — buffer and sampling machinery

`TierConfig` is an `eris` configuration type (currently `config_old::TierConfig`) and is not part of `burnme-rly`.

## Seed machinery

`burnme-rly::buffer::set_sampling_seed(seed: u64)` is the single source of truth for deterministic buffer sampling and random fill. `eris::training::set_sampling_seed_for_run(seed: u64)` derives a run seed from the CLI argument and forwards it to `set_sampling_seed`.

**A4 disclosure (corrected 2026-12-18):** the unified machinery serves buffer sampling, fills, and the legacy metis path's CPU-side exploration draws (`train_model.rs` `select_actions_batched_gpu` / `select_action`). Coordinator-path exploration is Device-seeded via `dispatch_training!` → `Device::seed` (`macros.rs:45-50`), so the retired two-global lockstep never interleaved distinct consumers on the coordinator regime. Per-seed determinism is preserved; the v6↔v7 seed-42 bit-identity confirmed no behavioral change for the four coordinator policies (`docs/benchmark-v7-summary.md`). The legacy path's draws predate the unification and are documented at the call sites.

## Adding a policy

A facade or derive helper for new `GpuTrainable` policies was considered and rejected. The trait exposes 21 required methods (buffer access, `train_step_gpu`, `train_step_gpu_native`, `device`, `state_dim`, `buffer_len`, warmup state, `epsilon`, `step_count`, batch sizes, target update, learning rate, gamma, exploration decay, target update, save/load checkpoint) and only 3 defaulted helpers (`full_batch_size`, `update_epsilon`, `maybe_update_target`). In the only current production implementation, `MetisV2Policy`, the pure config/state forwarding methods (`buffer`, `buffer_mut`, `batch_size`, `warmup_batch_size`, `device`, `state_dim`, `buffer_len`, `learning_rate`, `gamma`, `epsilon`, `step_count`, `increment_step_count`, warmup getters/setters, `target_update_freq`) total roughly 50 lines of boilerplate. The rest is irreducible per-policy data: the model-specific training graph (`train_step_gpu_impl`), the batched action-selection kernel, the checkpoint format, and the native sampling entry point. A facade could save at most ~50 lines but would need either field-name conventions or a new trait indirection, which violates the P06c constraint. Therefore new policies should implement the trait directly.

Use `MetisV2Policy` in `src/models/metis_v2_policy.rs` as the reference implementation. The required `GpuTrainable` methods are documented with one-line purposes in `src/traits.rs`. Note that `GpuTrainableExt::effective_batch_size*` helpers are currently consumed only by tests; their exact role is under review.

## Known issues

See [`docs/upstream-bugs.md`](../docs/upstream-bugs.md) in the parent project. The active entry for this stack is **burn-cubecl-fusion 0.22.1**: the fused-matmul autotune benchmark can perform an out-of-bounds global read on CUDA, poisoning the context with `cuModuleLoadData failed with status 700`. The workaround is to keep `burn/fusion` disabled on all backends until a fixed burn/cubecl release is available.

## License

GPL-3.0. See the [LICENSE](../LICENSE) file in the parent project for details.
