<!-- CHECKPOINT FORMAT (burn 0.22 migration, 2026-11-08): all
     .mpk references below are historical (burn 0.21 MessagePack
     recorder). The migrated code writes and reads burnpack .bpk
     files (model.bpk, target_model.bpk, q_network.bpk, ...).
     Legacy .mpk checkpoints cannot be read by burn 0.22 directly;
     export via burn-store in a 0.21 project to migrate weights. -->

# Policy catalogue (paper rows, as implemented)

This document catalogues every policy that produces a paper row, exactly
as implemented at HEAD 83c9dbe. Every value below was read from the cited
source before writing; nothing is aspirational, and nothing unverified is
stated. It is the per-policy companion to docs/TRAINING_REGIMES.md (the
two regimes, the coordinator contract, optimizer contracts) and
docs/ENV_SEMANTICS.md (environment and reward semantics); the light-loop
rows here summarize ENV_SEMANTICS §10 with source citations rather than
duplicating its full detail.

Production collection axis (scripts/make_figures_data.py:56-59): trace
NWChem-64_combined, cache_fraction 0.25, seeds [42, 123, 456, 789, 1024],
noise levels [0.0, 0.05, 0.1, 0.2, 0.5]. Coordinator rows run 64k env steps
(128 episodes, 32-env lockstep); light rows run 50k steps (100 episodes,
single env) — scripts/make_figures_data.py:83.

## 1. Summary table

| id | paper name | regime | era marker | action rule | learning |
|---|---|---|---|---|---|
| metis-v2 | Metis (figure: "MetisV2") | coordinator | `[TRAIN-METHOD] coordinator` | e-greedy Q-argmax over 10 actions; importance computed then discarded | Double-DQN TD MSE + 0.5 x bandit MSE(importance, min-max rewards); one shared Adam |
| dqn | RLCache (figure: "DQN") | coordinator | `[TRAIN-METHOD] coordinator` | e-greedy Q-argmax over 10 actions | standard-DQN TD MSE; plain Adam; target clone every 1000 steps |
| catcher | DDPG (figure: "Catcher (DDPG)") | coordinator | `[TRAIN-METHOD] coordinator` | actor importance -> Gaussian noise -> quantize to 10 actions | critic MSE + every-other-step actor; Polyak tau 0.005 per train step |
| bandit | Contextual Bandit (figure: "Bandit") | coordinator | `[TRAIN-METHOD] coordinator` | e-greedy; greedy = importance -> tier -> tier x 2 | MSE(importance, min-max rewards); one-step learner, no target net |
| lru | Tiered-LRU | light-loop | `[TRAIN-METHOD] light-loop` | deterministic hotness -> tier rule | none (zero parameters) |
| rlcm | RLCM | light-loop | `[TRAIN-METHOD] light-loop` | e-greedy over 5 write tiers | tabular Q, alpha 0.1, gamma 0.7, read attribution |
| cacheus | CACHEUS-insp | light-loop | `[TRAIN-METHOD] light-loop` | SR-LRU / CR-LFU expert draw u < w | expert reward EMA + w hill-climb |

The marker string is printed by the runner and written as
`"training_method"` into the results JSON; the parse_logs era-mixing guard
matches them (docs/TRAINING_REGIMES.md §1).

## 2. Relabel map: display names, disclosures, colors, markers

The internal ids map to display names in scripts/make_figures_data.py
POLICY_DISPLAY (:36-44); the figure pipeline consumes those strings.
Colors and markers are the Okabe-Ito palette in scripts/figure_style.py
CONFIG (:46-63). Both verified:

| id | figure display name | proven paper-row name (prose docs) | color | marker |
|---|---|---|---|---|
| metis-v2 | MetisV2 | "Metis" (SPEC_DUAL_TIMESCALE.md:10) | #0072B2 | o |
| dqn | DQN | "DQN (RLCache)" (TRAINING_REGIMES.md:226) | #E69F00 | s |
| catcher | Catcher (DDPG) | "Catcher (DDPG)" (SPEC_DUAL_TIMESCALE.md:70) | #009E73 | ^ |
| bandit | Bandit | "Contextual Bandit" (ENV_SEMANTICS.md §10) | #CC79A7 | D |
| lru | Tiered-LRU | Tiered-LRU | #999999 | v |
| rlcm | RLCM | RLCM | #D55E00 | P |
| cacheus | CACHEUS-insp | CACHEUS-inspired | #56B4E9 | X |

Naming discrepancy, recorded not resolved: the figure scripts display
"MetisV2", "DQN", "Catcher (DDPG)", and "Bandit"; the paper-row names
"Metis", "RLCache", "DDPG", and "Contextual Bandit" appear only in doc
prose (citations above). No relabel exists in any script as of HEAD
83c9dbe (grep for "RLCache" / "Contextual Bandit" / bare "Metis" in
scripts/ returns nothing). If the paper uses the prose names, the figure
scripts must be relabeled first; this catalogue states both layers with
provenance.

Display-name disclosures, verbatim from the make_figures_data.py comment
block (:19-25): "CACHEUS-insp": adaptation of Rodriguez et al. (FAST '21)
expert competition to tier placement — NOT the original CACHEUS
(single-tier replacement); "RLCM": tabular Q-learning representative of
the RLCM family (cut-dicl), not the original SMACC system. The same
disclosures appear in ENV_SEMANTICS §10 (:235-239).

All three light rows are non-NN; lru is deterministic (seeds axis n=1,
make_figures_data.py DETERMINISTIC :46-54; ENV_SEMANTICS §10).

## 3. Metis-v2 (fused bandit + dueling DQN)

**Files.** burnme-rly/src/models/metis_v2_model.rs (fused model),
burnme-rly/src/models/metis_v2_policy.rs (config, policy, GpuTrainable,
batched selector), src/bin/train_model.rs (`run_metis_v2_training`, a thin
wrapper around the shared `run_coordinator_training` template),
burnme-rly/src/coordinator.rs (shared coordinator loop).

**Model (metis_v2_model.rs:35-72).** `MetisV2Model::new(state_dim,
feature_dim, action_dim, device)`. Bandit trunk: bandit_fc1
Linear(state_dim -> 64), bandit_fc2 (64 -> 128), bandit_feature_head
(128 -> feature_dim), bandit_score_head (128 -> 1), importance =
sigmoid(score) (:44-47, :80-84). Dueling DQN heads consume
`features.detach()` — the gradient boundary is inside the model, so DQN
gradients never reach the bandit trunk (:86-88): dqn_fc1
Linear(feature_dim -> 128), dqn_fc2 (128 -> 128), dqn_value_fc1 (128 ->
128), dqn_value_fc2 (128 -> 1), dqn_advantage_fc1 (128 -> 128),
dqn_advantage_fc2 (128 -> action_dim); combine Q = V + A - mean(A)
(:50-55, :91-101). Production dims: state_dim 32 from the env
(src/env/io_buffer_env.rs:319), feature_dim 20 (`METIS_FEATURE_DIM`,
train_model.rs:766-767), action_dim 10 from the env (train_model.rs:733-
734) — 66,784 parameters per the runner comment (train_model.rs:764-765).

**Action rule.** `select_actions_batched` runs the inner-backend forward
and takes e-greedy Q-argmax over the full 10-action space
(metis_v2_policy.rs:492-546). The importance output is computed and
DISCARDED (`_importance`, :516); the bandit influences actions only by
shaping the trunk that produces the DQN's input features. Flagged DEV-1
(SPEC_DUAL_TIMESCALE.md §2.3, §4).

**Learning rule (train_step_gpu_impl, metis_v2_policy.rs:230-294).** One
fused forward; Double-DQN on the inner backend — policy-net argmax
selects, target-net evaluates (:243-247); TD target r + gamma x maxQ x
(1 - done) (:251-254); DQN loss = MSE (:257). Bandit loss = MSE(importance,
per-batch min-max normalized rewards, (r - min)/(max - min + 1e-8))
(:260-266). Joint loss = dqn + 0.5 x bandit (:269); one backward; ONE
persistent Adam step over the whole model (:272-276). Warmup completes
when buffer >= 2048 (:279-281). step_count increments inside
train_step_gpu_native (:314-328); target network hard-clones every 100
gradient steps (:206-214); e decays once per gradient step that fired
(docs/TRAINING_REGIMES.md §3).

**Verified hyperparameters.**

| Parameter | Value | Source |
|---|---|---|
| bandit_loss_weight | 0.5 | metis_v2_policy.rs:62; runner pins 0.5 (train_model.rs:770) |
| max_gradient_norm | 1.0 (grad-norm clipping) | metis_v2_policy.rs:63, :175 |
| learning_rate | 0.0001, FIXED — no CLI wiring | metis_v2_policy.rs:64; no lr builder at train_model.rs:769-774 |
| optimizer | one persistent Adam, beta1 0.9, beta2 0.999, eps 1e-8 | metis_v2_policy.rs:171-176 |
| gamma | 0.99 | metis_v2_policy.rs:65 |
| epsilon | 1.0 -> 0.01, x0.995 per gradient step | metis_v2_policy.rs:66-68; decay :195-197 |
| batch_size | 2048 (CLI default) | metis_v2_policy.rs:69; train_model.rs:126 |
| warmup_batch_size | 256 (CLI default) | metis_v2_policy.rs:70; train_model.rs:133 |
| buffer_capacity | 100,000 (CLI default) | metis_v2_policy.rs:71; train_model.rs:171 |
| target_update_freq | 100 (hard clone) | metis_v2_policy.rs:72 |
| feature_dim (bandit) | 20 | train_model.rs:766 |

Checkpoint: model.mpk + target_model.mpk + metadata.json; load restores
step_count and epsilon, never optimizer state (warns) —
metis_v2_policy.rs:390-414, :447-449.

**Regime and era marker.** Coordinator: VecEnv from args.num_envs
(production 32, scripts/run_experiments.sh:40), GpuTrainingCoordinator
with train_frequency 4 (a no-op at num_envs 32 — DEV-3,
SPEC_DUAL_TIMESCALE.md §6), checkpoint interval 50,000
(train_model.rs:783-792); 64k env steps with the 128-episode lockstep
overshoot (docs/TRAINING_REGIMES.md §3). Prints `[TRAIN-METHOD]
coordinator` (train_model.rs:709); writes `"training_method":
"coordinator"` (:855). Checkpoint prefix `checkpoints/metis_v2` (:799),
final save `checkpoints/metis_v2_final` (:805).

**Display.** Figure name "MetisV2" (make_figures_data.py:37); paper prose
name "Metis" (SPEC_DUAL_TIMESCALE.md:10); color #0072B2, marker o
(figure_style.py:47, :56).

## 4. DQN (the paper's RLCache row: our DQN agent)

**Files.** src/policies/dqn_policy.rs (policy, config, GpuTrainable,
selector), src/models/dqn.rs (dueling QNetwork), src/policies/td_loss.rs,
src/policies/exploration.rs, src/bin/train_model.rs (`run_dqn_training`, a thin
wrapper around the shared `run_coordinator_training` template).

**Model.** QNetwork is a dueling architecture — shared trunk fc1
(input -> hidden), fc2 (hidden -> hidden), then value stream value_fc1 /
value_fc2 (hidden -> 1) and advantage stream advantage_fc1 /
advantage_fc2 (hidden -> action_dim); Q = V + A - mean(A)
(src/models/dqn.rs:92-112, :144-147). The runner builds DQNConfig with
input_dim = state_dim (32), hidden_layers [128, 128], action_dim 10,
dueling(true) (train_model.rs:1678-1684); DQNConfig::init uses
hidden_layers[0] = 128 as the QNetwork hidden dim
(src/config/dqn_config.rs:110-116).

**Action rule.** e-greedy over Q-argmax: the batched selector forwards
the QNetwork and applies the shared GPU-native e-greedy mask
(dqn_policy.rs:968-988). e comes from the CLI exploration defaults —
1.0 -> 0.01, x0.995 (train_model.rs:204-213, :261-265) — and decays once
per gradient step via explorer.decay() (dqn_policy.rs:493-495;
exploration.rs:309-310).

**Learning rule (train_dqn_step, dqn_policy.rs:420-475).** STANDARD DQN
TD loss — the target network both selects and evaluates the next action
(compute_td_loss, td_loss.rs:73-149, delegating to
burnme_rly::compute_td_loss at :148; call at dqn_policy.rs:441-448). This
is NOT Double-DQN (unlike MetisV2's TD term). MSE; backward; plain Adam
step at config lr (:453-463). Target network is an unconditional hard
clone, gated by the coordinator at every target_update_freq gradient steps
(:477-480, :784-788).

**Verified hyperparameters.**

| Parameter | Value | Source |
|---|---|---|
| hidden layers | [128, 128] (first is the QNetwork hidden dim) | train_model.rs:1680; dqn_config.rs:110-116 |
| dueling | true (QNetwork always builds V/A streams) | train_model.rs:1682; models/dqn.rs:92-112 |
| gamma | 0.99 (runner pins CLI-independent 0.99) | train_model.rs:1689; dqn_policy.rs:220 |
| learning_rate | from CLI --learning-rate, default 0.0001 | train_model.rs:1688, :143-144 |
| target_update_freq | 1000 — runner never overrides | dqn_policy.rs:221; no builder at train_model.rs:1687-1692 |
| batch_size | 2048 (CLI) | dqn_policy.rs:222; train_model.rs:1689-1690 |
| buffer_capacity | CLI 100,000 (default in DQNExplorerConfig is 10,000) | dqn_policy.rs:223; train_model.rs:1691, :171-172 |
| warmup_batch_size | 256 (CLI) | dqn_policy.rs:224; train_model.rs:1692 |
| optimizer | plain `AdamConfig::new().init()` — no explicit betas/eps, NO gradient clipping | dqn_policy.rs:367 |
| epsilon | 1.0 -> 0.01, x0.995 (CLI defaults) | train_model.rs:204-213 |

Checkpoint: q_network.mpk + target_network.mpk + metadata.json; load
restores step_count and epsilon, never optimizer state (warns) —
dqn_policy.rs:521-542, :545-574 (warning :569-571). The phantom-catcher
test pins 7 native steps -> step_count 7 (dqn_policy.rs:1275, assertion
:1414-1418).

**Regime and era marker.** Coordinator; 32-env VecEnv; buffer validation
capacity >= batch x 4 (train_model.rs:1617-1623). Prints `[TRAIN-METHOD]
coordinator` (:1609); writes `"training_method": "coordinator"` (:1811).
Checkpoints `checkpoints/dqn` (:1739) plus `dqn_final`.

**Display.** Figure name "DQN" (make_figures_data.py:38); paper prose
name "DQN (RLCache)" (TRAINING_REGIMES.md:226, SPEC_DUAL_TIMESCALE.md:70);
color #E69F00, marker s (figure_style.py:48, :57).

## 5. Catcher (DDPG actor-critic)

**Files.** src/policies/catcher.rs (actor, critic, policy, GpuTrainable,
batched selector), src/bin/train_model.rs (`run_catcher_training`, a thin wrapper
around the shared `run_coordinator_training` template).

**Model.** Actor: state_dim -> 256 -> 128 -> 1, ReLU hidden, tanh output
bounded to [-1, 1] (ActorConfig defaults, catcher.rs:42-58; init :60-76).
Critic: state_layer (state_dim -> 128), action_layer (action_dim -> 128),
hidden (256 -> 128), output (128 -> 1) (CriticConfig, catcher.rs:125-160).
Production dims from the env: state_dim 32, action_dim 10
(train_model.rs:1386-1387, asserted :1404-1410).

**Action rule (batched selector, catcher.rs:1167-1229).** Actor forward
produces a continuous importance in [-1, 1]; Gaussian exploration noise
N(0, epsilon) is added in continuous space and clamped to [-1, 1]
(:1190-1200) — epsilon is `agent.epsilon()`, which returns noise_std
(:1086-1090; coordinator.rs:281-283). The noisy action is quantized to
[0, action_dim): idx = (a + 1)/2 x (action_dim - 1), round-half-up,
clamped (:1205-1219) — the exact inverse of the training remap. There is
NO Ornstein-Uhlenbeck process anywhere in the file; exploration is
Gaussian only (single-env path likewise, :481-493).

**Learning rule (train_step_gpu, catcher.rs:964-1060).** Stored discrete
actions are remapped to continuous (idx / 9.0) x 2.0 - 1.0 (:971-981).
Critic TD target y = r + (1 - done) x gamma x Q'(s', pi'(s'))
(:1001-1003); critic loss MSE (:1009); critic Adam step at critic_lr
(:1020-1024). Actor updates when step_count is a multiple of 2
(:1027), loss = -mean(Q(s, actor(s))) (:1031), actor Adam step at
actor_lr (:1041-1045). Polyak soft update of both target networks,
tau 0.005, on EVERY train step (:1052-1053; soft_update_targets :624-634;
pinned by test_soft_update_moves_target :1551-1615). The coordinator's
periodic target gate is a deliberate no-op (:1119-1123). Reported loss =
critic MSE only; the actor loss is debug-logged (:1055-1059;
ENV_SEMANTICS §6/D7).

**Verified hyperparameters.**

| Parameter | Value | Source |
|---|---|---|
| actor dims | state 32 -> 256 -> 128 -> 1 (tanh) | catcher.rs:48-52, :63-71 |
| critic dims | 32 -> 128 (state), 10 -> 128 (action), 256 -> 128 -> 1 | catcher.rs:128-135, :145-156 |
| actor_lr | 1e-4, HARDCODED — not wired to --learning-rate | catcher.rs:443 |
| critic_lr | 1e-3, hardcoded | catcher.rs:444 |
| gamma | 0.99 | catcher.rs:440 |
| tau (Polyak) | 0.005, every train step | catcher.rs:441, :1052-1053 |
| noise_std | 0.1 initial, x0.995 decay, floor 0.01 | catcher.rs:445, :1113-1117 |
| target_update_freq | 100 passed by runner; periodic gate is a no-op | train_model.rs:1398; catcher.rs:1119-1123 |
| batch_size / warmup | CLI (2048 / 256 in production) | train_model.rs:1399-1400 |
| buffer_capacity | CLI 100,000 | train_model.rs:1395; catcher.rs:446 |
| optimizers | two persistent Adam, beta1 0.9, beta2 0.999 (no eps override, no clipping) | catcher.rs:429-431 |

CatcherPolicy::new's own defaults (batch 64, warmup = batch,
catcher.rs:379-381) are NOT the production path — the runner always
calls with_config (train_model.rs:1393-1401).

Checkpoint: actor.mpk, critic.mpk, target_actor.mpk, target_critic.mpk,
metadata.json (tau recorded in model_config; step_count and noise_std
restored; optimizer state never serialized, warns) — catcher.rs:274-314,
:317-367 (warning :350-352). step_count increments inside
train_step_gpu_native (:960).

**Regime and era marker.** Coordinator; prints `[TRAIN-METHOD]
coordinator` (train_model.rs:1351); writes `"training_method":
"coordinator"` (:1526). Checkpoints `checkpoints/catcher` (:1451) plus
`catcher_final` (:1458).

**Display.** Figure name "Catcher (DDPG)" (make_figures_data.py:39);
paper prose name "Catcher (DDPG)" / the paper's DDPG row
(SPEC_DUAL_TIMESCALE.md:70); color #009E73, marker ^ (figure_style.py:49,
:58).

## 6. Bandit (standalone contextual bandit)

**Files.** src/policies/bandit_policy.rs (config, policy, GpuTrainable,
batched selector), src/models/bandit.rs (ContextualBandit network),
src/bin/train_model.rs (`run_bandit_coordinator_training`, a thin wrapper around
the shared `run_coordinator_training` template).
Coordinator era since commit dadd253 (ENV_SEMANTICS §10 bandit family
note).

**Model.** ContextualBandit: fc1 (state_dim -> 64), fc2 (64 -> 128),
feature_head (128 -> feature_dim), score_head (128 -> 1), ReLU hidden,
sigmoid importance (src/models/bandit.rs:19-31, :114-121). The runner
builds eris::config::BanditConfig with input_dim = state_dim (32),
hidden_layers [64, 128], feature_dim 20 (train_model.rs:1965-1970).

**Action rule (coordinator path, bandit_policy.rs:826-892).** Inner-
backend forward gives one importance per observation; greedy tier =
`importance_to_tier(imp)` — floor(clamp(imp, 0, 1) x num_tiers), capped at
num_tiers - 1 (:417-427, applied at :861-865) — and the greedy ACTION is
tier x 2, the canonical even action (the op-bit is redundant under
forced-op semantics, ENV_SEMANTICS §1). e-greedy mask over the full
10-action space (:871-886). num_tiers = action_dim / 2 = 5
(train_model.rs:1931). Note: the mapping is the bandit's own
`importance_to_tier`, not the capacity-weighted TierSelector in
src/tier/selector.rs (unused by the coordinator path).

**Learning rule (train_step_gpu_impl, bandit_policy.rs:468-502).** Loss
= MSE(importance, per-batch min-max normalized rewards,
(r - min)/(max - min + 1e-8)) (:472-481) — the same formula as MetisV2's
bandit head. Backward; ONE persistent Adam step at learning_rate
(:491-496). step_count increments inside the impl (:498-499); the native
path does not (:530-541). `CachePolicy::update()` is intentionally a no-op
(KISS/DRY finding A6): bandit trains only through the coordinator batch path,
not from single transitions; the old `(reward+1)/2` + per-step Adam re-init
path was the M2 bug class. One-step learner: gamma() = 0.0 — no
bootstrapping (:601-604). No target network: target_update_freq =
usize::MAX, update no-op (:567-575). Constant-batch artifact disclosed:
all-equal rewards normalize to target 0 with finite loss
(:466-467; ENV_SEMANTICS §10).

**Verified hyperparameters.**

| Parameter | Value | Source |
|---|---|---|
| hidden layers | [64, 128] | train_model.rs:1967 |
| feature_dim | 20 | train_model.rs:1968 |
| buffer_capacity | 100,000 (BanditPolicyConfig default; CLI overrides) | bandit_policy.rs:267 |
| batch_size | 2048 (default; CLI overrides) | bandit_policy.rs:268 |
| warmup_batch_size | 256 (default; CLI overrides) | bandit_policy.rs:269 |
| learning_rate | from CLI --learning-rate | train_model.rs:1976 |
| optimizer | persistent Adam, beta1 0.9, beta2 0.999, eps 1e-8 (the B3/M2 fix) | bandit_policy.rs:370-374 |
| epsilon | 1.0 -> 0.01, x0.995 per train step — HARDCODED on the coordinator path | bandit_policy.rs:389, :504-508 |
| gamma | 0.0 (one-step learner) | bandit_policy.rs:601-604 |
| target net | none | bandit_policy.rs:567-575 |

The CLI ExplorationConfig is stored but drives only the single-env
explorer (:364); the coordinator path uses the hardcoded self.epsilon.

Checkpoint: model.mpk + metadata.json (policy, step_count, epsilon);
load warns that optimizer state is not serialized (:606-625, :653-654).
step_count increments once per batched gradient step, pinned by the
phantom-catcher test — an empty-buffer no-op does not increment
(bandit_policy.rs:1222-1273); the persistence canary is :1186-1206.

**Regime and era marker.** Coordinator: prints `[TRAIN-METHOD]
coordinator` (train_model.rs:1894); writes `"training_method":
"coordinator"` (:2103). The parse_logs era guard rejects mixing old
light-loop bandit rows with coordinator-era rows for the same identity
(ENV_SEMANTICS §10; docs/TRAINING_REGIMES.md §6).

**Display.** Figure name "Bandit" (make_figures_data.py:40); paper
prose name "Contextual Bandit" (ENV_SEMANTICS.md:241-242,
SPEC_DUAL_TIMESCALE.md §3.4); color #CC79A7, marker D
(figure_style.py:50, :59).

## 7. Tiered-LRU (light-loop, from ENV_SEMANTICS §10)

**Files.** src/policies/lru_baseline.rs; runner `run_light_loop` via
`run_lru_training` (train_model.rs:410-412, :2170). Thin wrapper over
the shared runner since commit 73ff232 (ENV_SEMANTICS §10).

**Action rule.** Reads request tier 0. Writes compute hotness =
((1 - age) + frequency) / 2 from obs[5]/obs[6] and map by the linear
rule tier = floor((1 - hotness) x (num_tiers - 1)), clamped to
num_tiers - 2 — tape excluded (lru_baseline.rs:65-82). Zero parameters,
no RNG: deterministic, seeds axis n = 1 (make_figures_data.py:51;
ENV_SEMANTICS §10).

**Learning rule.** None — `update` is a no-op (lru_baseline.rs:135-138);
the LRU character comes entirely from the env's recency-based eviction.

**Regime and era marker.** Light-loop: single IOBufferEnv, episodes x
max_steps = 100 x 500 = 50k steps (run_experiments.sh:36-37); prints
`[TRAIN-METHOD] light-loop` (train_model.rs:2187); writes
`"training_method": "light-loop"` (:2349). Policy state persists as a
lightweight `checkpoints/<stem>_policy.json`, not .mpk (:2290-2297).

**Display.** "Tiered-LRU" (make_figures_data.py:41); color #999999,
marker v (figure_style.py:51, :60).

## 8. RLCM (light-loop, from ENV_SEMANTICS §10)

**Files.** src/policies/rlcm.rs; runner `run_light_loop` via
`run_rlcm_training` (train_model.rs:415-417).

**Action rule.** Reads request tier 0. Writes: e-greedy over the 5 write
tiers — explore draws uniform over ALL tiers including the backend
(admission control), greedy is first-max argmax (on all-equal unseen rows
picks tier 0) (rlcm.rs:110-145); action = tier x 2 + 1 (:144). e decays
x0.995 per write step, floor 0.01, from 1.0 (:49, :167-168).

**Learning rule.** Tabular Q-learning: each write records (context, tier)
in a pending map keyed by blob id; each read of that blob applies
Q(s,a) += alpha x (r + gamma x max Q(s') - Q(s,a)), bootstrapped from the
read-time context s' (rlcm.rs:147-195; the update itself :189-192;
ENV_SEMANTICS §10). State =
(T0, T1, T2 utilization buckets x hotness bucket), 3 buckets each — 81
context keys (:58-82). Initial Q encodes the §2 reward structure as a
prior: [0.0, 0.0, 0.0, -0.5, -0.5] (:87). Pending map cleared per
episode; Q-table and e persist. RLCM's "eviction agent" is the D0b hook:
eviction_threshold = Some(1.0) (:203-206).

**Verified hyperparameters.**

| Parameter | Value | Source |
|---|---|---|
| alpha | 0.1 (RLCM_ALPHA) | rlcm.rs:24 |
| gamma | 0.7 (RLCM_GAMMA) | rlcm.rs:25 |
| context keys | 81 (3^4) | rlcm.rs:58-82 |
| initial Q | [0, 0, 0, -0.5, -0.5] | rlcm.rs:87 |
| epsilon | 1.0 -> 0.01, x0.995 per write step | rlcm.rs:49, :167-168 |
| eviction_threshold | Some(1.0) | rlcm.rs:203-206 |

**Regime and era marker.** Light-loop (same runner contract as §7).
Deterministic flag False (make_figures_data.py:52).

**Display.** "RLCM" (make_figures_data.py:42); disclosure — an honest
representative of the RLCM family (cut-dicl RL Cache Manager, SMACC)
trained under eris semantics, NOT the original system
(make_figures_data.py:24-25; ENV_SEMANTICS §10); color #D55E00, marker P
(figure_style.py:52, :61).

## 9. CACHEUS-inspired (light-loop, from ENV_SEMANTICS §10)

**Files.** src/policies/cacheus.rs; runner `run_light_loop` via
`run_cacheus_training` (train_model.rs:405-407). Supersedes an internal
softmax-bandit stub that was not CACHEUS (commit c74dbdd,
ENV_SEMANTICS §10).

**Action rule.** Reads request tier 0. Writes: draw u; u < w -> SR-LRU
expert (hotness = 1 - age), else CR-LFU (hotness = frequency); the
chosen expert's hotness maps to a tier by the Tiered-LRU linear rule;
action = tier x 2 + 1 (cacheus.rs:104-134).

**Learning rule.** Each write records which expert placed the blob; each
read of that blob updates the placing expert's reward EMA (alpha 0.01)
(:173-184). Every 100 write steps the partition hill-climbs toward the
higher-EMA expert (+/-0.05), with a 1% random restart to uniform
[0.05, 0.95], clamped to [0.05, 0.95] (:138-166). w and the EMAs persist
across episodes; the attribution map is per-episode (ENV_SEMANTICS §10).

**Verified hyperparameters.**

| Parameter | Value | Source |
|---|---|---|
| partition w init | 0.5 | cacheus.rs:54 |
| EMA alpha | 0.01 | cacheus.rs:24 |
| hill step / cadence | 0.05 every 100 write steps | cacheus.rs:21-22 |
| restart probability | 1% | cacheus.rs:23 |
| w clamp | [0.05, 0.95] | cacheus.rs:25-26 |

**Regime and era marker.** Light-loop (same runner contract as §7).

**Display.** "CACHEUS-insp" (make_figures_data.py:43); disclosure —
adaptation of Rodriguez et al. (FAST '21) expert competition to eris's
tier-placement action space, NOT the original CACHEUS (single-tier
replacement) (make_figures_data.py:21-23; ENV_SEMANTICS §10); color
#56B4E9, marker X (figure_style.py:53, :62).

## 10. Appendix: legacy Metis (NOT a paper row)

**Files.** src/policies/metis.rs (MetisPolicy wrapping the CombinedModel
era, src/models/combined.rs); dispatch: `train_model_generic` falls
through to `run_training_vecenv` (train_model.rs:455-461, :477) for
num_envs > 1, else `run_training` (:464) — ModelType::Metis is the
un-handled case after the explicit branches (:405-453).

**Status.** Not a paper row: POLICY_ORDER in make_figures_data.py (:26-
34) contains metis-v2, dqn, catcher, bandit, lru, rlcm, cacheus — no
legacy metis. It carries NO era marker: it prints no `[TRAIN-METHOD]`
line and writes no `training_method` field — the five marker sites in
train_model.rs (:709, :1351, :1609, :1894, :2187) are the only ones — so
its rows parse with training_method null (docs/TRAINING_REGIMES.md §1;
SPEC_DUAL_TIMESCALE.md DEV-10: hygiene flag, Phase X retirement
candidate). It remains registered in the experiment script's
VALID_POLICIES (run_experiments.sh:77).

**MetisConfig::default, for the record (metis.rs:85-109).** state_dim
32, feature_dim 20, action_dim 10, learning_rate 0.0001, gamma 0.99,
epsilon 1.0 -> 0.01 x0.995, target_update_freq 1000, batch_size 2048,
buffer_capacity 100,000, bandit_loss_weight 0.5, max_gradient_norm 1.0,
warmup_batch_size 256. These numbers are NOT used by the paper; they are
recorded here only so the legacy path cannot be confused with the
metis-v2 row of §3.