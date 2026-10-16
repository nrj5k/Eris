# SPEC: Dual-Timescale MetisV2 — Live Bandit Head (Option B)

**Status: APPROVED DESIGN (user ruling: Option B), pending rulings on open items marked ⚠️ OPEN.**
**Prepared:** 2026-10-15. **Preconditions:** lands BEFORE Phase C CUDA collection (MetisV2 row re-collects).

## 1. Problem

The original published Metis trains its bandit component LIVE (per-request online
adaptation) alongside batched deep-net learning — a dual-timescale design. eris's
MetisV2 (the paper's "Metis" row) trains the bandit head ONLY through the batched
joint replay loss. Two consequences:

1. Fidelity: the paper's "Metis" row diverges from the published system's
   learning architecture.
2. Adaptivity: the importance model cannot react within an episode; it only
   changes when the replay batch trains (every lockstep step, but on buffered
   history, not the current request mix).

## 2. Current state (verified against code, 2026-10-14/15)

### 2.1 The fused model (burnme-rly/src/models/metis_v2_model.rs)

- Bandit trunk: `bandit_fc1 → bandit_fc2 → bandit_feature_head` (features) and
  `bandit_score_head` (importance = `sigmoid(scores)`).
- DQN (dueling) heads consume `features.detach()` — **the gradient boundary is
  already inside the model**: DQN gradients never flow into the bandit trunk;
  bandit losses never flow into DQN heads.
- `MetisV2Model::forward(states) -> (features, importance, q_values)`.

### 2.2 Batched training (metis_v2_policy.rs:230-294)

- ONE persistent Adam (β1 0.9, β2 0.999, ε 1e-8, gradient-norm clipping 1.0)
  over the whole fused model.
- Per batch: Double-DQN TD loss (policy-net argmax, target-net eval, hard target
  every 100 gradient steps) + `bandit_loss_weight (0.5) × MSE(importance,
  per-batch min–max normalized rewards)`; joint backward; one optimizer step.
- Warmup: small batches (256) sampled once buffer ≥ 256, warmup completes at
  buffer ≥ 2048 (full batch).
- Reward range under env-semantics v2: [−0.5, ~1.0]; the coordinator's
  defensive clamp to [−1, 1] is inactive for normal rewards but
  binds on total write failure (−10000 → −1).

### 2.3 Selection (metis_v2_policy.rs:492-547)

- `select_actions_batched`: inner-backend forward, then **ε-greedy over
  Q-argmax on the full 10-action space**. The importance output is computed
  and **DISCARDED** (`_importance` is unused). The bandit influences actions
  ONLY indirectly by shaping the trunk that produces the DQN's input features.

### 2.4 Coordinator cadence (burnme-rly/src/coordinator.rs:277-366)

- 32-env lockstep VecEnv; per step: batched select → env step → transition
  build (rewards clamped) → `push_batch` → train decision.
- **Training fires on EVERY lockstep step after warmup completes**
  (`steps_since_last_train += num_envs` (line 366) makes `train_frequency=4`
  always true for num_envs=32 — the config knob is a no-op; see DEV-3 in
  §6). Each gradient step is a 2048-sample replay batch.
- ε decays ×0.995 (floor 0.01) per gradient step; target net hard-clones every
  100 gradient steps.

## 3. Target design (Option B — LOCKED)

Add per-step LIVE learning of the bandit head on top of the unchanged batched
path ("batched training stays; live is additive").

### 3.1 The hook

- `GpuTrainable` (burnme-rly/src/traits.rs) gains a default no-op method:
  `fn online_update(&mut self, _transitions: &[Transition]) {}`
  (Transition = burnme_rly::buffer::Transition, Vec<f32> state form).
  All existing implementors inherit the no-op — DQN (RLCache) and Catcher
  (DDPG) are UNAFFECTED by construction.
- Coordinator (coordinator.rs, episode loop): call
  `agent.online_update(&transitions);` immediately BEFORE
  `agent.buffer_mut().push_batch(transitions);` (the vec is moved by push;
  the hook takes the slice first). This places the live update AFTER the env
  step and BEFORE the next `select_actions_batched` — **the bandit adapts
  within one lockstep round**, which is the live-adaptation property.
- Granularity: ONE live update per lockstep step over that step's 32
  transitions (a 32-sample update), NOT 32 sequential single-sample steps.
  Rationale: GPU efficiency; the adaptation property is preserved (the next
  decision sees the update). Paper discloses the lockstep-batch granularity.
- Cadence: fires from STEP 1, including during replay warmup. Live bandit
  learning has no warmup dependency — it is not replay-based.

### 3.2 The MetisV2 live step (override)

Per lockstep step, on the step's transitions:

1. Build a 32-sample batch (states, rewards) — same tensorization as
   `TensorTransitionBatch`.
2. Forward ONLY what the bandit path needs: the fused `forward` computes
   importance (the DQN heads are outside the importance gradient graph by the
   model's internal detach — a backward from the importance loss touches ONLY
   bandit trunk + score head; verify with the DQN-params-untouched test §5).
3. Importance-MSE toward per-update min–max normalized rewards — the SAME
   formula as the batched path (:259-266), including the disclosed
   constant-update artifact (all-equal rewards → range 0 → targets 0; loss
   finite). The read-only trace prefix produces exactly this artifact early
   in runs; disclosed, not hidden.
4. Backward; optimizer step with a **SEPARATE persistent live-Adam**
   (β1 0.9, β2 0.999, ε 1e-8, gradient-norm clipping 1.0 — mirroring the
   batched optimizer's configuration). Rationale: online and batched gradient
   statistics have different scales/cadences; mixing moments in one Adam
   couples the two learners. ⚠️ OPEN (alternative): share the batched Adam.
   Default ruling: SEPARATE optimizers.
5. NO ε decay, NO step_count increment, NO target-net update, NO warmup flag
   changes — those belong to the batched learner's invariants (the B5
   phantom-catcher pins one step_count increment per batched gradient step;
   live updates must not perturb it).
6. Maintain `online_update_count: usize` (increment once per live step);
   surface it in the final summary print, the JSON results (ADDITIVE key
   `"online_updates"` — schema-additive only; the era guard parses existing
   keys unchanged), and metadata.json.

### 3.3 What does NOT change

- The batched joint loss KEEPS the `0.5 × bandit_loss` term (Option B ruling:
  live is additive). ⚠️ OPEN: if the original Metis trained its bandit
  live-ONLY, the batched bandit term is dropped via
  `bandit_loss_weight = 0.0` (one config value) — RULING NEEDED from the
  original-system authority.
- ε-greedy selection mechanics, ε schedule, Double-DQN target cadence,
  replay buffer, warmup semantics, checkpoints, and all other policies.

### 3.4 The standalone Contextual Bandit row

⚠️ OPEN RULING: whether the standalone bandit (the paper's "Contextual
Bandit" row) ALSO overrides `online_update` with the same live mechanism.
Its selection path (B2) maps importance→tier directly, so live learning would
change its decisions directly (unlike MetisV2 — see DEV-1). It is uncollected,
so adding it now costs no re-collection. Proposal: YES, same mechanism, same
disclosure. Decision pending.

## 4. Why live learning matters for MetisV2 — the DEV-1 dependency

⚠️ **FLAGGED FOR DISCUSSION — arguably the larger fidelity issue.**
In MetisV2 as implemented, the importance score NEVER influences the selected
action (§2.3): decisions are Q-argmax. A live-updated bandit head therefore
affects MetisV2's actions only indirectly (through the trunk features the
DQN consumes). If the original Metis's bandit MADE or GATED the placement
decision (its role in the published system), then eris's "Metis" row deviates
in decision structure, not just learning cadence. Options once ruled:

- (a) Keep Q-argmax-only decisions (current; bandit = learned auxiliary
  representation shaper). Zero selection changes; live learning improves the
  trunk but not the decision rule.
- (b) Importance-driven tier decision: tier = the same importance→tier mapping
  the standalone bandit uses (BanditPolicy::importance_to_tier, bandit_policy.rs:417-427), with ε-greedy over
  tiers; Q retained for value learning/auxiliary loss. Restores the bandit's
  decision role; CHANGES the row's decision semantics (re-collection).
- (c) Importance-biased Q-argmax (Q-argmax among tiers, importance as a
  prior/weight). Hybrid; needs a precise formula ruling.

The spec does NOT choose: (a) is the current code; (b)/(c) need the original
system's actual rule. If (b)/(c) is ruled, the live-learning design above is
unaffected (it trains importance regardless).

## 5. Tests (hand-computable, mirroring B3/B5/D2c patterns)

1. `test_live_update_canary`: two live updates on the SAME 32-sample batch →
   second loss differs (persistent live-Adam proves state).
2. `test_live_update_leaves_dqn_params_untouched`: snapshot DQN-head weights;
   one live step; assert bit-identical (proves the detach boundary in the live
   graph).
3. `test_live_update_constant_rewards_finite`: all-equal rewards → finite
   loss (disclosed artifact).
4. `test_live_update_count_tracks_steps`: N live calls → count == N;
   step_count UNCHANGED (phantom invariant preserved).
5. `test_online_update_default_noop`: a dummy GpuTrainable impl (like D1's
   test) — the default method compiles and does nothing.
6. Coordinator wiring test: a counting agent (overrides online_update with a
   counter) driven through run_training for k steps → counter == k.

## 6. Deviations & open-rulings register (the flagged list)

| ID | Deviation (code vs "what it's to be") | Status |
|---|---|---|
| DEV-1 | MetisV2 discards importance at selection; Q-argmax only. Bandit never gates decisions. | ⚠️ OPEN — §4; needs original-system ruling (a)/(b)/(c) |
| DEV-2 | Bandit head learns batched-only (no live adaptation). | FIXED by this spec (Option B) |
| DEV-3 | `train_frequency=4` is a NO-OP: `steps_since_last_train += num_envs` (coordinator.rs:366) ⇒ trains EVERY lockstep step (verified: B7 smoke 85 trains ≈ 84 lockstep steps + boundary). Runner prints "every 4 steps" — false in practice. | ⚠️ OPEN — either fix increment (+=1, real 4-step cadence, CHANGES training regime → re-collect ALL coordinator rows) or accept every-step cadence as design and fix the print. Current numbers were collected WITH every-step cadence. |
| DEV-4 | Warmup synthetic generators (stratified/zipfian) are dead machinery — every runner pins PureRandom (buffer prefill paths exist, never activated). | Flag for Phase X retirement; not a paper issue. |
| DEV-5 | ONE shared Adam over the fused model (bandit + DQN moments mixed). Original Metis per-component optimizers? | ⚠️ OPEN (paper text must match implementation; live path uses a separate Adam per §3.2) |
| DEV-6 | `bandit_loss_weight = 0.5` (eris default). Original Metis's value? | ⚠️ OPEN (authority ruling) |
| DEV-7 | Standalone Contextual Bandit row: joins live learning? | ⚠️ OPEN — §3.4, proposal YES |
| DEV-8 | ε decays per GRADIENT step (post-warmup: per lockstep step, given DEV-3) → floor reached after ≈919 gradient steps ≈ 29k env steps of the 64k budget. | Document in TRAINING_REGIMES (not a bug; original cadence unknown) |
| DEV-9 | Coordinator reward clamp [−1,1] is defensive and INACTIVE for normal v2 rewards ([−0.5, ~1]) but DOES bind on total write failure (reward −10000 → clamped to −1; ENV_SEMANTICS §2). | Documented in TRAINING_REGIMES; no action |
| DEV-10 | Legacy "metis" (v1, run_training_vecenv/run_training fallthrough) carries NO era marker — no [TRAIN-METHOD] line, unmarked training_method. Not a paper row; Phase X retirement candidate. | Hygiene flag; no paper action |

## 7. Implementation DAG (Mr. Meeseeks-shaped; per planner convention)

- **L1**: `GpuTrainable::online_update` default no-op (traits.rs) + coordinator
  call site before push_batch (coordinator.rs) — tightly-coupled pair, one
  task. Tests: #5, #6.
- **L2**: MetisV2 override: live bandit step (separate live-Adam, min–max
  targets, online_update_count, summary/JSON/metadata surfaces). Tests #1-#4.
- **L3** (conditional on DEV-7 ruling): standalone Bandit override + tests.
- **L4**: docs — ENV_SEMANTICS §7 amendment (dual-timescale), TRAINING_REGIMES
  live-update section, paper methods text (disclosure sentences).
- **L5**: gate — suite 382+N/0, CPU smoke MetisV2 + bandit (live counters in
  output, ε decay intact, no panics, artifacts cleaned), grep gates.
- **L6**: Phase C re-collection scope: metis-v2 (seeds + noise axes) +
  bandit row; other rows untouched (no-op inherited hook).

## 8. Paper text implications

- Methods: "Our Metis implementation reproduces the published dual-timescale
  design: the bandit head adapts online at every lockstep step (32-sample
  update, per-update min–max reward normalization, separate live Adam), while
  the dueling DQN trains from 2048-sample replay batches with Double-DQN
  targets" + DEV-1 disclosure per the ruling.
- Training-cost accounting must state the TRUE cadence (DEV-3): post-warmup,
  2 gradient passes per 32 env-transitions (one 2048-sample joint, one
  32-sample bandit-only; the live step is ~1-2% of the joint step's FLOPs).
- The constant-update artifact disclosure extends to the live path.

## Fact-check appendix

Verification greps run 2026-10-16 after writing this spec; outputs verbatim.

```
$ grep -n "steps_since_last_train += num_envs" burnme-rly/src/coordinator.rs
366:            steps_since_last_train += num_envs;

$ grep -n "_importance" burnme-rly/src/models/metis_v2_policy.rs
516:        let (_features, _importance, q_values) = inner_model.forward(inner_states);

$ grep -n "features_detached" burnme-rly/src/models/metis_v2_model.rs
87:        let features_detached = features.clone().detach();
88:        let x = relu(self.dqn_fc1.forward(features_detached));

$ grep -n "bandit_loss_weight" burnme-rly/src/models/metis_v2_policy.rs | head -3
25:    /// The joint loss = dqn_loss + bandit_loss_weight * bandit_loss
26:    pub bandit_loss_weight: f32,
62:            bandit_loss_weight: 0.5,

$ grep -n "fn online_update" burnme-rly/src/traits.rs
(NO MATCHES — exit code 1; expected: the online_update hook is not yet
 implemented; it is introduced by this spec's L1 task)

$ ls docs/ | grep -c "SPEC_DUAL"
1
```

All greps confirm the spec's claims: the coordinator's `+= num_envs` train
trigger exists at coordinator.rs:366; `_importance` is computed and discarded
at metis_v2_policy.rs:516; the detach boundary lives in the model
(metis_v2_model.rs:87-88); `bandit_loss_weight` defaults to 0.5
(metis_v2_policy.rs:62); `online_update` does not yet exist in traits.rs; and
this file is the sole `SPEC_DUAL` doc.