# Environment Semantics (v2)

This document records the environment semantics introduced after the first data-collection round
was invalidated by reward hacking: under the old semantics, policies could choose the operation
and learned to write-farm (~94% writes, average reward 463-477 per 500 steps), so the collected
data could not support the paper's claims. The semantics below are the v2 baseline for all new
data collection. Item identifiers (D1-D7) match the internal semantics-audit numbering.
Section 7 lists the items the paper must state; section 8 maps every item to its commit.

## 1. Forced operations (D1, commit 127205cb)

The environment derives the read/write operation from the CURRENT TRACE RECORD, not from the
policy action: in `process_action`, `blob.is_read()` on the current record selects the operation.
The policy action encodes the TIER index only; the op-bit is redundant, and both actions for a
given tier are behaviorally equivalent.

Consequence: every policy executes the trace's true read/write mix, so `total_reads` — the
hit-rate denominator — is identical across policies for the same trace and window.
Motivation: the previous semantics let policies choose the op; they learned to write-farm
(~94% writes, average reward 463-477 per 500 steps), inflating reward while ignoring the cache.

## 2. Reward semantics (D2, commit e9d17d41)

Successful writes return 0.0 on ALL THREE write paths: direct placement, evict-retry, and tape
fallback. Placement value therefore arrives only via future read hits through the discount
factor γ — a write is rewarded only if the blob it placed is later read from that tier.

| Event | Reward |
|---|---|
| Read hit, cache tier (T0-T2) | latency-proportional, in [0, 1] |
| Read from backend tier (T3 HDD / T4 PFS) | -0.5 |
| Read not found | -0.5 |
| Successful write (any of the three paths) | 0.0 |
| Total write failure | -10000 (clamped to -1 upstream by the coordinator) |

## 3. Single-copy placement (D3, commit e348a7f8)

After a successful write to tier T, `remove_from_other_tiers` removes the blob from all other
tiers, so a blob lives in exactly one tier at any time.

KNOWN ACCEPTED EDGE: `cascade_demote` may still duplicate the EVICTED blob across lower tiers —
the dedup applies to the written blob only. The edge is accepted and documented rather than fixed;
it does not affect the forced-op or reward semantics above.

## 4. Cumulative tier counters (D4, commits 04678fc9, 8ffc7f43, 9edf1d52)

Per-tier write counts are cumulative across episodes (a mirror of the existing cumulative hits
pattern). They survive episode resets and are aggregated across VecEnv workers.

- Final reports print `[TIER-USAGE] Tier N: writes=M (cumulative)`.
- JSON key `tier_write_counts` is cumulative.
- Keys `tier_utilizations` / `tier_item_counts` were REMOVED: they were post-reset zeros in
  VecEnv paths and would have reported meaningless end-state values.
- Live in-progress utilization logging is unchanged and remains meaningful during an episode.

## 5. GTC excluded (D5, commit a521b1f8)

The GTC trace (dataset 27,213 bytes) is excluded from experiment sweeps: at cache_fraction 0.25
the scaled cache (~6.8 KB) is smaller than every blob — a sub-capacity configuration artifact
that makes all policies score 0%, so the dataset cannot discriminate policies.

## 6. Loss comparability (D7, commit e0acccc7)

Catcher reports critic MSE only (>= 0), matching the loss reported by DQN and Metis. Its actor
loss (-mean Q) is debug-logged, not summed into the reported loss. Reported loss values are
therefore comparable across all three policy families; none mixes a Q-magnitude term into the
training-loss metric.

## 7. Disclosure items for the paper

- **Hit-reward magnitude.** Cache-tier hit rewards span only ~1e-5 of the reward range
  ((1e6 - 0.01)/1e6 vs (1e6 - 10)/1e6): per-tier placement learning is driven by capacity/eviction
  dynamics accumulated over multiple steps, not by instant reward differences between tiers.
- **CUDA nondeterminism.** CUDA same-seed runs are NOT bit-identical (kernel scheduling;
  observed: seed-42 Metis hit rate 0.3611 vs 0.3594 across identical runs). CPU same-seed runs
  ARE bit-identical. State the SB3-style caveat and rely on multi-seed error bars.
- **Fixed episode window.** Episodes replay the first `max_steps` trace records from position 0
  (the trace rewinds on reset): all 100 episodes see the same first-500-record window of an
  18k-record trace. Fair across policies; limits workload coverage. Trace-position continuity
  is a pending design decision.
- **Lockstep VecEnv.** 32 envs step in waves; episodes complete in multiples of `num_envs`
  (128 observed for episodes=100 with num_envs=32).
- **Redundant op-bit.** The action space remains 10 (5 tiers × 2 ops), but the op-bit is
  redundant under forced-op semantics; policies may split Q-value mass across the two equivalent
  actions early in training.
- **Working-set definition.** `working_set_fraction` = (T0+T1+T2 capacity) / dataset size — cache tiers only. HDD reads are misses per §2; with the fixed ladder the reported working set is now truthful. Prior collections used a config where backend HDD was inside the scaled set.

## 8. Commit map

| Semantics item | Commit |
|---|---|
| D1: force op from trace; action encodes tier only | 127205cb |
| D1 test: op-from-trace regression (write record + read-bit action performs write) | 5d40b64b |
| D2: write reward 0.0 on all successful write paths | e9d17d41 |
| D3: single-copy placement — dedup blob from other tiers on write | e348a7f8 |
| D4: cumulative per-tier write counters surviving resets (env half) | 04678fc9 |
| D4: aggregate cumulative tier writes across envs (vec half) | 8ffc7f43 |
| D4: TIER-USAGE prints cumulative writes; drop post-reset utilization/items | 9edf1d52 |
| D6: fix misleading read-default comment — action encodes tier only | 35d167eb |
| D7: catcher train loss = critic MSE only; actor loss to debug log | e0acccc7 |
| D5: exclude GTC from sweeps — sub-capacity at frac 0.25 | a521b1f8 |
| Audit: sweep stale op/reward-semantics assertions and comments | 5f1b3673 |
| D8: physical 10x tier capacity ladder (tiers.toml) | 1ddcb26f |
| D8: cache_fraction scales/sums cache tiers T0-T2 only; HDD+tape fixed | 14ec0621 |
| D8: cache-fraction test recompute (T0-T2 semantics) | b6b936f1 |

## 9. Storage hierarchy and cache-fraction semantics (D8)

The tier configuration is a physical 10x capacity ladder (latencies unchanged
from the original config):

| Tier | Capacity | Latency | Role |
|---|---|---|---|
| T0 Memory (RAM) | 4 MB | 0.01 ms | cache (HIT) |
| T1 NVMe | 40 MB | 1 ms | cache (HIT) |
| T2 SSD | 400 MB | 10 ms | cache (HIT) |
| T3 HDD | 4 GB | 10,000 ms | backend, FIXED capacity (read = MISS) |
| T4 Tape | ~1 TB | 1,000,000 ms | backend, fixed, effectively infinite |

`--cache-fraction f` scales the CACHE tiers T0-T2 only (the same
`NUM_CACHE_TIERS = 3` constant that defines HIT), so their sum equals
`f x dataset_size` exactly. T3 (HDD) and T4 (tape) are fixed physical
backend and are never scaled.

Worked example (NWChem-64, dataset = 1,925,554,813 bytes, f = 0.25):
target = 481,388,703.25 bytes; ladder base = 444,000,000; scale =
1.0842088; scaled capacities T0 ~ 4,336,835 / T1 ~ 43,368,352 /
T2 ~ 433,683,516 (proportions 0.9% / 9% / 90% of the cache budget);
HDD remains 4 GB; tape remains ~1 TB.

VOID NOTICE: all numbers collected before this section landed (the
v2.1/v2.2 runs) were produced with the broken zigzag ladder and the
T0-T3 scaled set, and are VOID. Re-collection is required.

GTC exclusion (§5) remains valid under the new semantics: at f = 0.25
the scaled T0 capacity for the 27 KB GTC dataset is ~61 bytes — still
sub-capacity.

## 10. Light-loop baselines

The light-loop family is the non-NN comparison set: Tiered-LRU
(deterministic heuristic), RLCM (tabular Q-learning), and CACHEUS-inspired
(expert competition). All three run under the same forced-op and reward
semantics as every other policy (§1, §2), on a single env through one
shared runner, and all three carry the light-loop era marker so their
rows cannot be confused with coordinator-era collections.

**Runner contract** (`run_light_loop`, src/bin/train_model.rs): a single
IOBufferEnv — no VecEnv, no Burn backend, no replay buffer — stepped for
episodes x max_steps; production collection is 100 x 500 = 50k steps
(scripts/run_experiments.sh passes the same episodes and max-steps to this
family as to the coordinator policies). The runner prints
`[TRAIN-METHOD] light-loop` and writes `"training_method": "light-loop"`
into the results JSON; the parse_logs era-mixing guard matches the
printed line, and the same marker rides on the JSON row, so the era is
recoverable from both the log and the row. The results JSON uses the same
row schema as the coordinator results (identity, tier-capacity,
cache-metric, and `tier_write_counts` fields identical); the NN-only
training fields (`final_loss`, `best_reward`) are absent because these
policies have no training loss. The runner threads four per-step side
channels through the loop, with no-op defaults on `CachePolicy`
(src/policies/policy.rs):

| Channel | Purpose | Default |
|---|---|---|
| `note_current_blob` | identity of the trace blob about to be processed; enables per-blob read-reward attribution | no-op |
| `on_episode_start` | per-episode clearing, called at every `env.reset()` | no-op |
| `eviction_threshold` | opt-in proactive-eviction threshold handed to the env each step | None (legacy eviction only) |
| `training_diagnostics` | per-policy suffix on the every-10-episodes progress print | empty |

**Env hooks (light-loop feature-audit D0b, commit 021e75c).**
`IOBufferEnv::current_blob_id()` returns the id of the trace blob about
to be processed — the runner hands it to `note_current_blob` each step.
`IOBufferEnv::set_evict_below_score(Option<f32>)` is the opt-in
proactive-eviction hook. None — the default, and the Tiered-LRU setting —
is the exact legacy behavior: the pinned golden rollout test
(`test_env_golden_rollout`, commit 9cef7b2) replays a 200-step seeded
rollout with a deterministic action script and asserts the reward vector
and cache metrics bit-identical, proving the hooks are additive. When
Some(t), the hook is consulted only on the write slow path (after a
direct placement fails): it sweeps every blob in the target tier whose
hotness score is strictly below t, using the same score formula and
cascade-demote (with restore-on-failure) semantics as legacy eviction.
The threshold persists across `reset()`, like `noise_std`.

**Tiered-LRU** (src/policies/lru_baseline.rs): zero parameters, no RNG —
deterministic, so its seeds axis is n=1 by construction. Reads request
tier 0 (the env's all-tier search finds the blob wherever it lives);
writes map blob hotness — ((1 - age) + frequency) / 2 — onto the ladder
by the linear rule tier = floor((1 - hotness) x (num_tiers - 1)),
clamped to num_tiers - 2. The rule excludes only the tape tier (the
env's overflow fallback): with the 5-tier ladder the usable set is T0-T3,
so the coldest writes land in the HDD backend, whose reads are misses
per §2. `update` is a no-op — the LRU character comes entirely from the
env's recency-based eviction. Since the runner extraction (commit
73ff232) the policy is a thin wrapper over `run_light_loop` with
byte-identical observable behavior.

**RLCM** (src/policies/rlcm.rs): tabular Q-learning tier placement — an
honest representative of the RLCM family (cut-dicl RL Cache Manager,
SMACC) trained under eris's semantics, NOT the original system. The
hyperparameters are the family's cited values, α = 0.1 and γ = 0.7.
State = (T0, T1, T2 utilization buckets x hotness bucket), 3 buckets
each, 81 context keys in total. Per-tier initial Q encodes the §2 reward
structure as a prior: cache tiers 0.0, backend tiers -0.5. Actions are
the 5 write tiers; reads request tier 0. Exploration is ε-greedy over the
5 write tiers (ε: 1.0 -> 0.01, x0.995 per write step); explore draws are
uniform over all tiers including the backend (admission control), and
greedy selection breaks ties first-max — on all-equal unseen rows this
picks tier 0, the fastest tier. Read rewards are attributed to the blob's
most recent write placement: each write records (context, tier) in a
pending map keyed by blob id, and each read of that blob applies the Q
update Q(s,a) += α * (r + γ * max Q(s') - Q(s,a)), bootstrapped from the
read-time context s'. This is the honest adaptation of
write-reward-neutrality (§2): the placement decision's value arrives
through future read rewards, bootstrapped from the read-time context. The
pending map is cleared per episode (`on_episode_start`); the Q-table and
ε persist across episodes. RLCM's "eviction agent" is the D0b hook:
eviction_threshold = Some(1.0) sweeps untracked/demoted blobs (score 0.0)
under write pressure before legacy eviction.

**CACHEUS-inspired** (src/policies/cacheus.rs): two experts compete for
each write — SR-LRU (recency: hotness = 1 - age) and CR-LFU (frequency:
hotness = frequency) — via a stochastic partition: a draw u per write,
u < w -> SR-LRU, else CR-LFU; w starts at 0.5. Each write records which
expert placed the blob; each read of that blob updates the placing
expert's reward EMA (α = 0.01). Every 100 write steps the partition
hill-climbs toward the higher-EMA expert (+/-0.05, clamped to
[0.05, 0.95], with a 1% random restart). The chosen expert's hotness maps
to a tier by the Tiered-LRU linear rule (tape excluded). w and the
expert EMAs persist across episodes; the attribution map is per-episode.
This policy supersedes an internal softmax-bandit stub that was not
CACHEUS (commit c74dbdd).

**Disclosure:** CACHEUS-inspired is an adaptation of Rodriguez et al.
(FAST '21) expert competition to eris's tier-placement action space —
NOT the original CACHEUS, which performs single-tier replacement with
SR-LRU/CR-LFU cache structures. The experts here are tier-mapping
heuristics competing via per-blob reward attribution.

**Bandit family note.** The Contextual Bandit is no longer part of this
family: its training moved to the GpuTrainingCoordinator (commit
dadd253) — the 32-env lockstep VecEnv of §7, with batched persistent-Adam
updates — and its runs print `[TRAIN-METHOD] coordinator` and carry
`"training_method": "coordinator"`. The parse_logs era-mixing guard
rejects mixed-identity collections: runs that share an identity key
(policy, trace, seed, noise, cache_fraction) but carry different
training-method markers (e.g. old-bandit light-loop rows vs new-bandit
coordinator rows) draw a stderr WARNING and a training_method_mismatches
entry in the aggregates provenance, so mixed-era rows cannot be
aggregated silently.

Light-loop commit map (the tags below are the light-loop feature-audit
series from the commit subjects — a separate numbering from the
semantics-audit D1-D8 of §1-§9):

| Item | Commit |
|---|---|
| Golden default-path rollout fixture (D0a) | 9cef7b2 |
| Env hooks: opt-in proactive eviction + blob-id query (D0b) | 021e75c |
| CachePolicy light-loop side channels (D1) | 0629d21 |
| RLCM tabular Q core / read attribution / tests (D2a-D2c) | e705a0e, 328a0fe, c77f670 |
| CACHEUS experts / hill-climb / tests (D3a-D3c) | c74dbdd, 266f7d5, 4d511fe |
| Generic run_light_loop; Tiered-LRU thin wrapper (D4) | 73ff232 |
| RLCM CLI and dispatch wiring (D5) | c525b64 |
| CACHEUS routed through the light loop (D6) | 09775ba |
| VALID_POLICIES registration + family comment (D7) | ab5df08 |
| parse_logs accepts rlcm and cacheus policies (D8) | 8ade801 |
| Figure rows for RLCM and CACHEUS-insp (D9) | cf7c0e1 |
| training_method era markers in log + JSON / parse guard | e68d4d9, b1a0e9b |
| Bandit migrated to GpuTrainingCoordinator | dadd253 |


## 11. Remediation addendum (2026-11-07, review branch `review-remediation`)

Semantics-affecting fixes from the code review
(docs/REVIEW_REMEDIATION_PLAN.md). The line pins in §§1-10 refer to the
pre-remediation HEAD; this section is dated instead.

| Item | Change | Semantics impact |
|---|---|---|
| E-A1 | Eviction tie-break is now deterministic: both eviction sites sort candidates by blob_id before scanning (WP-1.2) | §7's "CPU same-seed runs ARE bit-identical" claim is now backed structurally; previously exact hotness-score ties resolved in HashMap iteration order (per-process random). The golden rollout fixture passes unchanged (no ties on the recorded path). |
| E-A2 | The proactive-eviction sweep (§10, D0b hook) is followed by a direct-write RETRY before any legacy eviction (WP-2.2) | RLCM and CACHEUS-inspired runs now match the documented intent: the sweep alone sufficing no longer also costs one legacy eviction. MUST be in place before the first RLCM/CACHEUS collection (EVALUATION_PROTOCOL §5 pending). |
| E-A3 | All coordinator policies' target networks now start as MATERIALIZED CLONES of the online networks (WP-2.1) | Standard DQN/DDPG init semantics. Every DQN/Catcher row collected before this commit — and MetisV2 rows, whose `model.clone()` was propagated over burn 0.21 lazy-init — bootstrapped from an independently-initialized random target until the first target update. Fold re-collects into Phase C per plan ruling R3. |
| E-A4 | Reported episode metrics (avg/best reward) accumulate the [-1,1]-clamped reward, matching the training signal (WP-1.4) | A -10000 total-write-failure can no longer poison a reported episode sum. Learning inputs unchanged. |
| E-A5 | `Tier::write` validates before mutating (WP-1.1) | Failed rewrites no longer corrupt `current_size == sum(storage)` (phantom capacity). Unreachable with constant-size recorder-CSV blobs; required for dftracer traces (per-op sizes). |
| E-A6 | R5 DISCLOSURE (docs-first; no code change): the feature pipeline is now documented as implemented — the env clock is a per-record STEP counter while the extractor normalizes by millisecond constants (3.6e6), so recency is effectively a seen-this-episode bit and mean/std intervals are near-zero; size is linear `/2e6` (not log2/40); next_access_pred is `1 - recency`; overwrite_amount is the trace field (0.0 for dftracer); the window is 1000 records (no mmap). 4-5 of 10 features carry little signal under the step clock. Features are IDENTICAL across all policies (comparative fairness holds); the paper must describe the actual formulas and may note the representation limitation. Renormalizing by the episode horizon would invalidate ALL NN rows and is a separate, ruled project if ever attempted. | None on collected rows; paper-text item. |
