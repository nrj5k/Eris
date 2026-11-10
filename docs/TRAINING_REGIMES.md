<!-- CHECKPOINT FORMAT (burn 0.22 migration, 2026-11-08): all
     .mpk references below are historical (burn 0.21 MessagePack
     recorder). The migrated code writes and reads burnpack .bpk
     files (model.bpk, target_model.bpk, q_network.bpk, ...).
     Legacy .mpk checkpoints cannot be read by burn 0.22 directly;
     export via burn-store in a 0.21 project to migrate weights. -->

# Training regimes

This document records the two training regimes exactly as implemented in the
code — the coordinator regime for the NN policies and the light-loop regime
for the non-NN baselines — together with the era markers that keep rows from
the two regimes from being silently mixed. It is the training-side companion
to ENV_SEMANTICS.md (environment and reward semantics); every claim below is
verified against the cited file:line. Nothing here is aspirational.

## 1. The two regimes and their era markers

| Regime | Policies | Runner | Environment |
|---|---|---|---|
| coordinator | metis-v2, dqn, catcher, bandit | burnme-rly GpuTrainingCoordinator | VecEnv, 32 envs in production |
| light-loop | tiered-lru, rlcm, cacheus | shared `run_light_loop` | one IOBufferEnv |

**Coordinator regime.** The four NN policies dispatch to four thin
policy-specific wrappers (`run_metis_v2_training`, `run_catcher_training`,
`run_dqn_training`, `run_bandit_coordinator_training`) that all share the
consolidated `run_coordinator_training` template introduced in the 2026-11-10
KISS/DRY pass (src/bin/train_model.rs). The template builds a `VecEnv` from
`args.num_envs` (CLI default 16, src/bin/train_model.rs:163-164; production
passes NUM_ENVS=32, scripts/run_experiments.sh:40 and :128) and hands it to the
generic `burnme_rly::coordinator::GpuTrainingCoordinator`. Every run prints
exactly one `[TRAIN-METHOD] coordinator` line and writes
`"training_method": "coordinator"` into its results JSON.

**Light-loop regime.** The three non-NN baselines route through one shared
runner, `run_light_loop` (src/bin/train_model.rs:2170), which creates a
single `IOBufferEnv` (:2192) — no VecEnv, no Burn backend, no replay buffer —
and steps it `episodes x max_steps` (:2224-2265). Production collection is
100 x 500 = 50k steps: run_experiments.sh (lines 36-37) passes the same
`--episodes` and `--max-steps` to every policy via `run_train`
(:124-125). The runner prints `[TRAIN-METHOD] light-loop` (:2187) and writes
`"training_method": "light-loop"` (:2349).

**Era-mixing guard.** `parse_logs.py` captures the printed marker per run
(scripts/parse_logs.py:162, :303-315) and warns on stderr whenever the same
identity — (policy, trace, seed, noise_std, cache_fraction), the
`_identity_key` at parse_logs.py:342-350 — appears with more than one
training method, recording the cases as `training_method_mismatches` in the
aggregates provenance (parse_logs.py:499-524, :541-543).

**Legacy metis note.** `--model metis` (the legacy CombinedAgent) dispatches
to `run_training_vecenv` (train_model.rs:459), a hand-rolled VecEnv loop
outside the coordinator. It prints no `[TRAIN-METHOD]` line and writes no
`training_method` field (the five sites above are the only ones in
train_model.rs), so its rows parse with `training_method: null`.

The regime is a controlled axis of the experiment design: rows for the same
identity collected under different regimes are not comparable and must not be
aggregated into one number (see the bandit family note, ENV_SEMANTICS §10).

## 2. The GpuTrainable trait surface (burnme-rly/src/traits.rs:58-273)

`GpuTrainable<B, Buf>` is the coordinator's agent contract. Required methods
(no default impl):

| Method | Line | Role |
|---|---|---|
| `buffer_mut` / `buffer` | traits.rs:60, :63 | replay-buffer access |
| `train_step_gpu_native` | traits.rs:134-138 | sample + train one batch; `Some(loss)` iff trained |
| `train_step_gpu` | traits.rs:151 | train on a pre-built batch |
| `device` / `state_dim` / `buffer_len` | traits.rs:188-194 | tensor plumbing / warmup checks |
| `warmup_batch_size` | traits.rs:197 | warmup-phase batch size |
| `is_warmup_complete` / `set_warmup_complete` | traits.rs:200-203 | warmup flag |
| `epsilon` | traits.rs:206 | current exploration rate |
| `step_count` / `increment_step_count` | traits.rs:209-212 | gradient-step counter |
| `batch_size` | traits.rs:215 | full batch size |
| `target_update_freq` | traits.rs:224 | target-network update period |
| `learning_rate` / `gamma` | traits.rs:227-230 | optimizer constants |
| `decay_exploration` | traits.rs:234 | ε (or noise) decay, called per train step |
| `update_target_network` | traits.rs:244 | target refresh |
| `save_checkpoint` / `load_checkpoint` | traits.rs:262, :272 | model persistence |

Default methods: `full_batch_size` (defaults to `batch_size()`, traits.rs:
219-221), `update_epsilon` (defaults to `decay_exploration()`, :238-240),
and `maybe_update_target` (fires when `step_count % target_update_freq == 0`,
:248-252). The `train_step_gpu_native_with_prefetch` override was removed
in the 2026-11-10 KISS/DRY pass; policies keep the trait default
`train_step_gpu_native` and supply only `train_step_gpu` / their own
`train_step_gpu_impl`. The blanket `GpuTrainableExt` (traits.rs:276-327)
adds `effective_batch_size` (:281-295) and `effective_batch_size_with_config`
(:305-323) — warmup-aware batch sizing that also flips `warmup_complete` once
the buffer reaches the full batch.
The coordinator additionally bounds the agent by `BatchedActionSelector`
(coordinator.rs:212; trait at traits.rs:332-350) and the env by
`VecEnvironment` (coordinator.rs:213; trait at traits.rs:355-419). The eris-side
policy impls import `burnme_rly::traits::BatchedActionSelector` directly
(src/policies/bandit_policy.rs:227, src/policies/dqn_policy.rs:912,
src/policies/catcher.rs:1022); the old eris `src/training/gpu_coordinator.rs`
re-export was removed in review remediation P3.

**Invariant: `step_count` increments ONCE per batched gradient step.** A
native step that cannot sample (insufficient buffer) must return `None`
BEFORE any increment — no phantom steps. Ownership of the increment is
per-policy and pinned by the "phantom-catcher" tests: the bandit increments
inside `train_step_gpu_impl` (src/policies/bandit_policy.rs:498-499) and its
native path does not (:530-541); MetisV2, DQN, and Catcher increment inside
their burnme-rly `train_step_gpu_native` (burnme-rly/src/models/
metis_v2_policy.rs:326; src/policies/dqn_policy.rs:874; src/policies/
catcher.rs:960) and their impls do not. The tests: MetisV2 asserts 7 native
steps → step_count 7 and that a no-op manual target update stays a no-op
(metis_v2_policy.rs:821-930); the bandit edition additionally pins that an
empty-buffer no-op does not increment (bandit_policy.rs:1222-1273); DQN
mirrors them (dqn_policy.rs:1275, assertion at :1417).

## 3. The coordinator loop contract (burnme-rly/src/coordinator.rs:277-366)

Per lockstep step, in order:

1. `select_actions_batched(observations, device, action_dim, agent.epsilon())`
   (coordinator.rs:281-282) — one forward pass for all 32 envs on the inner
   (non-autodiff) backend with a GPU-native ε-greedy mask (MetisV2 impl:
   metis_v2_policy.rs:513-540; bandit impl: bandit_policy.rs:826-892).
2. `env.step_all[_parallel]` (coordinator.rs:285-289). `use_parallel`
   defaults to false (coordinator.rs:47) and no runner enables it, so
   production steps sequentially.
3. `reset_done_environments` (:292), then build the transition batch with
   rewards clamped to [-1.0, 1.0] (:297) and `push_batch` (:315).
4. Train decision (§ below), ε decay, target update.
5. Per-env episode counting on `done` (:353-364); `total_steps += num_envs`
   (:365); `steps_since_last_train += num_envs` (:366).

The reward clamp is defensive: under env-semantics v2 the per-step rewards
are [0, 1] hits, -0.5 misses, 0.0 writes (ENV_SEMANTICS §2), so the clamp
binds only on total write failure (-10000 → -1 upstream, ENV_SEMANTICS §2;
SPEC_DUAL_TIMESCALE.md DEV-9, :186).

**Training cadence — the TRUE behavior.** During warmup, training is
attempted every step: `warmup::should_train` returns true whenever
`warmup_complete == false` (warmup.rs:221-231). Post-warmup it checks
`steps_since_last_train >= train_frequency` — but the counter advances by
`num_envs` per lockstep (coordinator.rs:366), so 32 >= 4 is always true:
**with num_envs=32, training fires on EVERY lockstep step, and
`train_frequency=4` is a no-op in practice.** This is a known deviation
(SPEC_DUAL_TIMESCALE.md DEV-3, :180): the runner's "Train frequency: every
4 steps after warmup" print is false in practice, and all coordinator rows
were collected with the every-step cadence.

**Warmup semantics** (burnme-rly/src/warmup.rs:233-272). The pre-loop
buffer fill (coordinator.rs:246-274) is a no-op in production: the pinned
strategy is PureRandom (TrainingConfig::new default, coordinator.rs:48), and
`PureRandom.num_transitions()` is 0 (warmup.rs:293-295), so nothing is pushed
and the buffer starts empty (the "[STAGE:WARMUP] Pre-filled buffer" log is
cosmetic). Each attempted train then:

- uses effective batch = min(warmup_batch_size, full_batch_size) = 256 in
  production (warmup.rs:256-265);
- is gated by `buffer.can_sample(batch)` (:267-269) — at 32 transitions per
  lockstep, the first 256-sample train lands on lockstep step 8;
- completes warmup once `buffer_len >= full_batch_size` (2048) (:261-263;
  MetisV2 double-checks in its impl, metis_v2_policy.rs:278-281) — lockstep
  step 64 — after which every train uses a full 2048-sample replay batch.

**ε schedule.** Each policy's config governs its own: MetisV2 defaults
ε 1.0 → 0.01, x0.995 per gradient step (MetisV2Config::default,
metis_v2_policy.rs:59-75); the bandit hardcodes the same schedule
(bandit_policy.rs:389, :504-508); DQN takes it from the CLI exploration
args (defaults 1.0 / 0.01 / 0.995, train_model.rs:203-210); Catcher decays
its Gaussian exploration noise the same way (catcher.rs:1113-1117). Decay
is called once per train step that actually fired (coordinator.rs:343), so
with the every-step cadence the ε floor is reached after ~919 gradient steps
(SPEC_DUAL_TIMESCALE.md DEV-8, :185).

**Target networks, per policy.** MetisV2: hard clone every 100 gradient
steps (`target_update_freq` 100, metis_v2_policy.rs:72), round-tripped
through the inner backend so the clone is bit-exact (`maybe_update_target`,
metis_v2_policy.rs:199-214). DQN: the runner never overrides the
`DQNExplorerConfig` default of 1000 (dqn_policy.rs:221; the builder chain at
train_model.rs:1688-1692 has no `with_target_update_freq`). Catcher: Polyak
soft update (τ 0.005) on EVERY train step inside `train_step_gpu`
(catcher.rs:1052-1053, :620-634); the coordinator's periodic gate is a
deliberate no-op (catcher.rs:1119-1123). Bandit: no target network
(`target_update_freq` = usize::MAX, no-op update, bandit_policy.rs:567-575).

**Episodes and lockstep overshoot.** The loop runs while
`episode_count < episodes && total_steps < max_steps` (coordinator.rs:277);
episodes are counted per-env on done (:353-364). The step cap is
`args.max_steps * args.num_envs * args.episodes` (train_model.rs:785, 1423,
1711, 2000) — 1.6M env steps in production, never reached. With 32 envs
completing 500-step episodes in waves, requesting 100 episodes completes 128
env-episodes at 64,000 env steps (4 waves x 500 x 32) — the lockstep
overshoot documented in ENV_SEMANTICS §7 and observed as "Total episodes:
128, Total steps: 64000" in the v2.2 catcher logs (logs-v2.2/
seed_catcher_NWChem-64_combined_seed42_noise0.0_frac0.25.log:970-971).

**Checkpoints.** Mid-run saves are step-keyed: a threshold accumulator fires
when `total_steps` crosses `checkpoint_interval` = 50_000 (TrainingConfig
default, coordinator.rs:44; set explicitly at train_model.rs:789, 1428,
1716, 2005) because `total_steps` advances in num_envs jumps
(coordinator.rs:236-239, :368-380); names are
`{prefix}_step_{total_steps}` (:374). The final save is unconditional —
`checkpoints/<policy>_final` (train_model.rs:805, 1458, 1746, 2035) —
holding `model.mpk` (+ `target_model.mpk` for MetisV2) and `metadata.json`
(metis_v2_policy.rs:390-414; bandit_policy.rs:606-625; catcher.rs:274-317).
NO optimizer state is serialized: on load, all four policies log that the
persistent Adam is re-initialized and its first/second moments rebuild from
scratch (metis_v2_policy.rs:447-449; dqn_policy.rs:569-570;
bandit_policy.rs:653-654; catcher.rs:350-351).

## 4. Optimizer contracts, per policy as implemented

**MetisV2** (burnme-rly/src/models/metis_v2_policy.rs). ONE persistent Adam
(β1 0.9, β2 0.999, ε 1e-8) over the whole fused model, with gradient-norm
clipping 1.0 (metis_v2_policy.rs:171-176; the single shared Adam is flagged
as an open ruling, SPEC_DUAL_TIMESCALE.md DEV-5, :182). Joint loss =
Double-DQN TD MSE + 0.5 x bandit MSE(importance, rewards), where rewards are
normalized per batch by min–max: `(r - min) / (max - min + 1e-8)`
(:256-269, weight default at :62). The per-batch min–max has the disclosed
constant-batch artifact: all-equal rewards normalize to target 0 with finite
loss (bandit mirror test: bandit_policy.rs:1208-1220). γ 0.99 (:65); lr is
fixed at the MetisV2Config default 0.0001 — `run_metis_v2_training` has no
learning-rate builder (train_model.rs:769-774).

**Bandit** (coordinator era; src/policies/bandit_policy.rs). Persistent Adam
— the fix of M2, in which the old light loop re-initialized Adam per step
(bandit_policy.rs:336-338, :458-459, :491-496; commit d941f08; the
persistence canary is :1186-1206). Loss = MSE(importance, per-batch
min–max normalized rewards), the same formula as MetisV2's bandit head
(:472-481). Action selection is
ε-greedy over tiers: greedy action = `importance_to_tier(imp) * 2` (the
canonical even action; the op-bit is redundant under forced-op,
ENV_SEMANTICS §1) with ε 1.0 → 0.01, x0.995 (:389, :504-508, :861-886). lr
is wired from `--learning-rate` (train_model.rs:1976); γ is 0.0 — a one-step
learner that does not bootstrap (bandit_policy.rs:601-604).

**DQN (RLCache)** (src/policies/dqn_policy.rs). Dueling Q-network, hidden
[128, 128] (train_model.rs:1678-1684); γ 0.99 and lr/batch/buffer/warmup
from args (:1688-1692); target updates every 1000 gradient steps
(dqn_policy.rs:221); ε-greedy from the CLI exploration defaults (1.0 → 0.01
x0.995 per gradient step).

**Catcher (DDPG)** (src/policies/catcher.rs). Actor-critic: critic MSE
loss with target `r + (1 - done) * γ * Q'(s', a')` (:1008-1009, :991-1003);
actor update every other gradient step (`step_count % 2 == 0`, :1026-1050);
Polyak soft updates (τ 0.005) every train step (:1052-1053). The reported
loss is critic MSE only — the actor loss (-mean Q) is debug-logged
(:1055-1059; ENV_SEMANTICS §6/D7). Batched selection quantizes the actor's
continuous importance to discrete tier actions (:1202). actor_lr 1e-4 and
critic_lr 1e-3 are hardcoded in `with_config` (:441-443) — NOT wired to
`--learning-rate`; exploration is Gaussian noise_std decayed x0.995 → 0.01,
and `epsilon()` returns it (:1086-1090, :1113-1117).

**CUDA same-seed non-determinism.** Disclosed (ENV_SEMANTICS §7): CUDA
same-seed runs are not bit-identical (kernel scheduling; observed seed-42
Metis hit rate 0.3611 vs 0.3594), CPU same-seed runs are, and the paper
relies on multi-seed error bars. The noise experiment additionally records
that its noise levels are latency noise and the measured placement
invariance is by construction — MetisV2/Bandit placements bit-identical
across all levels (scripts/make_figures_data.py:80).

## 5. The light-loop contract

The runner contract, the four side channels, the byte-identical Tiered-LRU
wrapper, and the per-policy light-loop details are specified in
ENV_SEMANTICS §10 and are not duplicated here. Summary of the contract as
code: `run_light_loop` (train_model.rs:2170) creates one `IOBufferEnv`
(:2192), threads the side channels each step — `note_current_blob`
(:2235), `set_evict_below_score(policy.eviction_threshold())` (:2236),
`on_episode_start` per episode (:2230), `training_diagnostics` on the
every-10-episodes progress line (:2272) — and writes a results JSON with
the same identity/tier/metric schema as the coordinator rows minus the
NN-only fields (`final_loss`, `best_reward`, and `total_steps` are absent;
compare train_model.rs:2347-2374 with :865). Policy state persists as a
lightweight `checkpoints/<stem>_policy.json` (:2290-2297), not .mpk.

## 6. Cross-regime rules

**Never mix regimes for one row.** A row's regime is part of its identity:
aggregating coordinator-era and light-loop-era numbers for the same
(policy, trace, seed, noise, cache_fraction) is void. The parse_logs
era-mixing guard warns and records the mismatch
(scripts/parse_logs.py:499-524), and `--frac` keeps un-suffixed (frac-null)
logs out of fraction-scoped aggregates (:382-389);
`make_figures_data.py` fails loudly if void-era frac-null or wrong-frac
runs leak into the figures input (make_figures_data.py:139-155).

**Void-era sediment.** Do not aggregate into current collections:

- Pre-hierarchy runs (v2.1/v2.2 and earlier) — collected with the broken
  zigzag ladder and the T0-T3 scaled set; VOID per ENV_SEMANTICS §9.
- Un-suffixed logs, which parse as `cache_fraction: null`
  (parse_logs.py:72-75) and predate fraction-tagged collection.
- Old bandit light-loop rows: the bandit moved to the coordinator (commit
  dadd253, ENV_SEMANTICS §10), so bandit rows carrying the light-loop
  marker are a superseded era; mixing them with coordinator-era bandit
  rows for the same identity trips the guard.

**Step-count semantics.** Coordinator rows report `total_steps` — total
env steps across the VecEnv (64,000 in production, with the 128-episode
lockstep overshoot documented in §3) — plus the observed `episodes` count
(train_model.rs:864-865). Light rows report `episodes` (the requested count)
and carry no `total_steps` key (:2358, schema at :2347-2374). "50,016"-style
numbers seen in old logs are step-keyed CHECKPOINT names from void sediment
(e.g. `checkpoints/catcher_step_50016`, logs-v2.2/
seed_catcher_NWChem-64_combined_seed42_noise0.0_frac0.25.log:939) — the
first 32-multiple past the 50_000 checkpoint interval
(coordinator.rs:373-380) — not run step counts.

## 7. Remediation addendum (2026-11-07, review branch `review-remediation`)

Training-side changes from the code review. The line pins in §§1-6
refer to the pre-remediation HEAD; this section is dated instead.

| Item | Change | Regime impact |
|---|---|---|
| T-A1 | DEV-3 CLOSED AS ACCEPTED DESIGN (ruling R4): the every-lockstep-step cadence at num_envs >= train_frequency stands. The runner's false "Train frequency: every 4 steps after warmup" print now states the true cadence; the progress log uses a threshold accumulator (the lcm fix the checkpoint gate already had); progress_interval=0 joins config validation. | None on collected rows — all were collected with the every-step cadence, which the paper must state. |
| T-A2 | Target networks start as materialized clones of online for ALL policies (WP-2.1): DQN and Catcher previously ran independent random inits (DQN bootstrapped from a random target for ~the first half of training at freq=1000); MetisV2's `model.clone()` propagated burn 0.21 lazy-init, materializing the two copies independently. | §4's per-policy descriptions gain the standard init semantics; pre-remediation rows carry the R3 disclosure and re-collect in Phase C. |
| T-A3 | Warmup pre-fill log reports the ACTUAL delta (PureRandom contributes 0 — "buffer starts empty" is now what the log says). Frozen runs skip the pre-fill branch entirely and force greedy selection structurally in the coordinator (no buffer pushes, no training, no exploration — the runner convention is now a coordinator invariant). | §3's "cosmetic log" note is resolved; the frozen-eval contract no longer depends on runner discipline. |
| T-A4 | Checkpoint dimension metadata fixed in all producers (CombinedAgent stored (0,0,0); ContextualBandit read both Linear axes inverted; CombinedModel max()-merged; QNetwork stuffed hidden_dim into feature_dim). save->load->forward round-trip tests now pin MetisV2 and CombinedAgent; missing metadata warns instead of silently resetting epsilon/step_count. | §3's checkpoint description holds; resume runs (WP-0.1) validate dimensionally. burn 0.21 lazy param init is documented on the save path: production saves all occur post-training, so existing checkpoints and the Aneris frozen evals are unaffected. |
| T-A5 | Exploration: UCB implements the documented Q(a) + c*sqrt(ln N / n(a)) (unvisited-first, no c-decay, no avg-reward double-count); thompson/ucb are refused on coordinator paths (ruling R2). | §4's DQN exploration remains epsilon-greedy in production; the CLI can no longer silently request an unsupported strategy. |
