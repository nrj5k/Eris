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
