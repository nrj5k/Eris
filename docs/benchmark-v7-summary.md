# CUDA v7 benchmark summary

**Status.** 65/65 runs completed successfully, zero failures, on the unified
post-unification tree (`d1bd7b1`), 2026-12-03. This document is the durable,
git-tracked record; the raw JSONs live in `results-cuda-v7/{seed,noise}/` and
`logs-v7/experiments/` (both gitignored).

## Method

- **Collection shape.** 65 identity runs: 35 seed-group
  (7 policies × seeds 42/123/456/789/1024) and 30 noise-group
  (6 policies × σ ∈ {0.0, 0.05, 0.10, 0.20, 0.50} at seed 42).
- **Configuration.** Phase C throughout: CUDA backend, `--batch-size 2048`,
  `--buffer-capacity 100000`, `--episodes 100`, `--learning-rate 0.0001`,
  `--max-steps 500`, `--num-envs 32`, `--warmup-batch-size 256`,
  `--trace-file NWChem-64_combined`, `--cache-fraction 0.25`.
- **Provenance.** Unified tree at `d1bd7b1`, nine commits after the unification
  base (`7c783ad..d1bd7b1`). CUDA fusion-free per commit `84ba694` and
  `docs/upstream-bugs.md`. The v6-shared cubecl autotune database was restored
  from `target/environment.bak-fusionoff` and shared by the whole collection.
  Stale foreign-era JSONs were archived to
  `results/stale-archive-2026-12-02/` before parsing.
- **Runner.** `scripts/collect_v7.sh` (65-identity matrix with name-key resume).
- **Runtime.** Approximately 13 minutes wall-clock for the full matrix.
- **Ledger.** The parsed collection ledger is `results-cuda-v7/RESULTS.md`.

## Determinism across three eras

The unification wave's verdict is behavior-neutrality for every policy.

- **Light-loop trio (seed 42)** are bit-exact across v5 (burn 0.21 / cudarc),
  v6 (burn 0.22 fusion-free), and v7 (unified):
  - `tiered-lru`: `0.07272727272727272`
  - `cacheus`: `0.06636363636363636`
  - `rlcm`: `0.23683636363636362`

  `total_reads` holds at 27500 for the trio and 35200 for the coordinators.
  `tiered-lru` is additionally bit-exact across all five seeds
  (deterministic eviction, seed-independent as expected).

- **All four coordinators at seed 42** are bit-identical to v6 in every
  training field (`avg_reward`, `cache_hit_rate`, per-tier hit shares, tier
  hit/write counts, and `final_loss`); only wall-time fields differ. The
  `avg_reward` and `final_loss` columns below are the verified v7 seed-42
  JSON values:

  | policy | cache_hit_rate | avg_reward | final_loss |
  |---|---|---|---|
  | dqn | 0.18707386363636364 | −60.33223559968748 | 0.1174134910106659 |
  | metis-v2 | 0.22551136363636365 | −44.47663325546852 | 0.22825783491134644 |
  | bandit | 0.23375 | −41.07819696710909 | 0.09084617346525192 |
  | catcher | 0.22059659090909092 | −46.50451289062533 | 0.17265674471855164 |

- **Conclusion.** The nine-commit unification wave
  (`7c783ad`..`d1bd7b1`) was behavior-neutral for every policy. The A4
  single-counter disclosure (one shared sampling-seed machinery in the
  unified tree) was empirically a non-issue for single-policy runs: each run
  is the sole consumer of the seed machinery, so the random streams are
  identical to the retired two-global lockstep that never actually interleaved
  in this configuration.

- **Physical-duplicate check.** The noise σ = 0.00 rows bit-match their
  seed-group counterparts (verified for dqn), confirming the physical-duplicate
  contract holds.

## Throughput (seed 42, steps/s)

| policy | v5 (0.21) | v6 (0.22 pre-unif) | v7 (unified) | v7 vs v6 | v7 vs v5 |
|---|---|---|---|---|---|
| dqn | 3031 | 3705.7843770329864 | 3602.913218484919 | −2.8% | +18.8% |
| bandit | 3968 | 5157.829110193912 | 5023.4652419273625 | −2.6% | +26.6% |
| catcher | 2092 | 3538.675389019651 | 3502.7946164854893 | −1.0% | +67.4% |
| metis-v2 | 1641 | 2272.819690854398 | 2230.7868990170623 | −1.8% | +36.0% |

All v7 coordinator throughputs are exact from their JSON `steps_per_second`.
The light-loop trio has no `steps_per_second` field because those policies are
host-side loops, consistent with prior eras. The unification cost is ≈1–3%,
well inside the ±20% soft-sanity window; the drop is likely run-to-run
variance plus the VecEnv delegation change.

## 5-seed quality (v7, cache_hit_rate)

| policy | seed-42 | mean | range | note |
|---|---|---|---|---|
| tiered-lru | 0.07272727272727272 | 0.07272727272727272 | bit-exact ×5 | deterministic |
| cacheus | 0.06636363636363636 | ≈0.06585 | 0.0643–0.0664 | tight |
| rlcm | 0.23683636363636362 | ≈0.23731 | 0.2368–0.2376 | tight (matches v5's ±0.0003 profile) |
| bandit | 0.23375 | ≈0.23354 | 0.2308–0.2346 | tight |
| metis-v2 | 0.22551136363636365 | ≈0.18723 | 0.0739–0.2338 | moderate spread |
| dqn | 0.18707386363636364 | ≈0.15433 | 0.0601–0.2248 | seed-sensitive |
| catcher | 0.22059659090909092 | ≈0.15630 | 0.0151–0.2400 | most seed-sensitive (DDPG) |

## Noise sweep (v7 vs v5, seed 42)

Policies whose placement is purely trace-driven remain bit-flat across σ and
bit-identical to v5:

- `bandit`: `0.23375` × 5 ✓
- `rlcm`: `0.23683636363636362` × 5 ✓
- `cacheus`: `0.06636363636363636` × 5 ✓

`dqn` varies with σ (`0.18707`, `0.16031`, `0.18486`, `0.16866`, `0.11074`)
as it did in v5, so the gate is not violated.

**Era note finding (mechanism closed).** Two policies show small σ-sensitivity
in v7 that v5 did not:

- `metis-v2` is `0.22551` at σ = 0.0 / 0.10 / 0.20, `0.21733` at σ = 0.05,
  and `0.23278` at σ = 0.50. In v5 it was flat at `0.23196022727272728`.
- `catcher` is `0.22060` at σ = 0.0 / 0.05 / 0.10 / 0.20 and `0.19912` at
  σ = 0.50. In v5 it was flat at `0.2280681818181818`.

Code-traced review shows the sensitivity is not a sampling-plumbing change.
`--noise-std` is drawn from the env-local `Pcg64` at
`src/env/io_buffer_env.rs:610`, seeded per-env at `:915`, with a single
consumer and σ-invariant draw counts; it never touches the shared seed
machinery that is consumed only by buffer sampling
(`burnme-rly/src/buffer.rs:48-91`). The three seed-derived streams (env noise,
buffer sampling, and burn exploration via `device.seed()`) are independent.
σ>0 therefore perturbs latency rewards by ULP-scale amounts (σ=0.5 →
≤5×10⁻⁷ of the normalized reward ≈ ~4 ULPs at f32), which per-batch min-max
normalization amplifies to O(1) target differences for near-constant batches,
and argmax-over-near-tied-Q (DQN) / DDPG's chaotic dynamics amplify further;
`bandit`, `rlcm`, and `cacheus` stay bit-flat because their quantized/argmax
tier selection absorbs ULP shifts. The v5-flat vs v7-sensitive contrast is due
to the **model change** — v7's honest multi-layer nets versus v5's truncated
single-layer era — not the sampling plumbing. The σ-sensitivity is therefore
**genuine (tiny-amplified) reward sensitivity of the v7 models — explained,
not a bug**; the follow-up ruling is closed.

## GPU utilization

Device-wide `nvidia-smi` sampled at 1 Hz during coordinator runs:

- `dqn`: 21–32% utilization during training, roughly 20% averaged over the
  active window; 0% during the CPU-bound warmup prefill.
- `metis-v2`: 20–35% utilization.

**VRAM caveat.** The GPU had a persistent ~10.2 GiB foreign occupant throughout
collection (both runs start with 10,197 MiB already allocated). The per-run
memory delta above that baseline is about 130 MiB, consistent with v6. The
occupant did not affect the runs: zero failures, throughput within 3% of v6,
and the same kernel-launch-bound tiny-MLP character as before. Steps/s is the
meaningful throughput metric.

## Era caveats

The following regime markers are part of the v7 identity and must not be
mixed with rows from other eras:

- **Fusion disabled.** See `docs/upstream-bugs.md` (burn-cubecl-fusion 0.22.1
  autotune OOB on SM86).
- **Honest multi-layer nets.** Coordinator policies use real multi-layer
  configs (`[128, 128]` / `[64, 128]`), not the legacy single-layer shape.
- **Unified `target_update_freq=1000`.** Unified at 1000 across DQN-family
  sites; catcher's field is retained but operationally unused — soft-updates
  run every train step (see `docs/EVALUATION_PROTOCOL.md` §5).
- **Single seed machinery.** The unified tree uses one shared sampling-seed
  stream per run; the A4 disclosure is documented but did not change
  single-policy results.

## Pointers

- Why fusion is off: `docs/upstream-bugs.md` (`84ba694`).
- Collection runner and resume logic: `scripts/collect_v7.sh`.
- Parsed ledger (raw tables and per-run provenance):
  `results-cuda-v7/RESULTS.md`.
- Protocol-era note linking v7 to v6/v5: `docs/EVALUATION_PROTOCOL.md`
  (v7 era note appended at the end).

## v6 context

This document supersedes the untracked `results-cuda-v6/README.md` as the
record of v6 numbers. v6 (commit `84ba694`-era) was burn 0.22.1 fusion-free
pre-unification, collected with seed 42 only; its throughput and hit-rate
columns are embedded in the tables above, and its raw artifacts live only on
disk (`results-cuda-v6/`, `logs-v6/experiments/`).
