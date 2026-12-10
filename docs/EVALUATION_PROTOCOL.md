# Evaluation and Collection Protocol (v1)

This document records the evaluation protocol exactly as implemented: how
data is collected (scripts/run_experiments.sh), what each run prints and
writes (src/bin/train_model.rs), how logs become tables and figures
(scripts/parse_logs.py, scripts/make_figures_data.py,
scripts/make_figures.py, scripts/figure_style.py), and which collections are
valid vs void. Every number below is verified against the cited file:line
at the current HEAD; where a claim is paper-side rather than repo-side it
is flagged. Companion documents: ENV_SEMANTICS.md (environment/reward
semantics) and docs/TRAINING_REGIMES.md (the two training regimes) — their
content is not repeated except where the protocol depends on it.

## 1. Collection protocol

### 1.1 The runner

`scripts/run_experiments.sh` is the production entry point. It takes one
experiment name — `all|seeds|hitrates|noise|multitrace|baseline`
(:16-22, :286) — and loops `POLICIES` over that group's axes, invoking
`cargo run --release --bin train_model --features cuda` once per run via
`run_train` (:107-138).

**POLICIES** is env-overridable with fail-fast validation (:66-88): the
value is whitespace-normalized (`read -ra`, :76) and every name is checked
against `VALID_POLICIES="metis metis-v2 cacheus catcher dqn bandit lru
rlcm"` (:77); an unknown name prints an error and exits 1 before any
build starts (:78-84). The comment records why the check exists: a bad
value previously reached `--model` only after a 15-minute build and killed
the collection (:73-75).

- Default set (the four coordinator policies): `metis-v2 dqn catcher
  bandit` (:71).
- Light-loop family invocation: `POLICIES="rlcm cacheus lru"
  ./scripts/run_experiments.sh seeds` (:70) — the three non-NN baselines
  run through the same runner with the same episode/step budget
  (ENV_SEMANTICS §10).

### 1.2 Experiment groups

| Group | Axes varied | Fixed fields |
|---|---|---|
| seeds (:143-160) | policy × `SEEDS=(42 123 456 789 1024)` (:44, :151-157) | NWChem-64 trace, noise 0.0 (:148-149) |
| hitrates (:165-181) | policy only (:174-178) | NWChem-64, seed 42, noise 0.0 (:170-172) |
| noise (:186-203) | policy × `NOISE_LEVELS=(0.0 0.05 0.10 0.20 0.50)` (:47, :194-199) | NWChem-64, seed 42 (:191-192) |
| multitrace (:208-225) | policy × `TRACES` (:216-222) | seed 42, noise 0.0 (:213-214) |
| baseline (:230-246) | `TRACES`, policy fixed to `lru` (:239-243) | seed 42, noise 0.0 (:235-236) |

- The `TRACES` list holds **8 traces** (:54-64). The ninth recorded dataset,
  GTC, is excluded with the rationale in the list comment: "GTC excluded:
  dataset 27KB — sub-capacity at frac 0.25 (nothing fits any tier)" (:57;
  full analysis in ENV_SEMANTICS §5 and §9).
- The `hitrates` group varies only the policy: it exists to produce the
  per-tier hit shares (`[TIER-STATS] Tier N hit share` lines) of one run
  per policy. parse_logs excludes `hitrates`-labeled files by default
  (§4.1), and the per-tier figure reads the seed-labeled seed-42/noise-0.0
  rows instead — the seeds sweep already contains them.
- Per run, the log is tee'd to
  `logs/experiments/{label}_{policy}_{trace}_seed{seed}_noise{noise}_frac{CACHE_FRACTION}.log`
  (:92, :116) and the results JSON lands under `results/experiments/`
  (§2.2). The runner also appends bookkeeping to
  `logs/experiments/experiments.log` (:103-105), which parse_logs skips
  as an unparseable filename (observed in results/from-logs/summary.md).
- The label strings `seed`, `noise`, `hitrates`, `multitrace`,
  `baseline_lru` ride in the filename and are the parse-side experiment
  markers (parse_logs.py:25).

### 1.3 Per-run training budget

Fixed for every run regardless of group or policy (run_experiments.sh:36-41,
passed verbatim at :122-135; backend cuda :32-33; config `config/tiers.toml`
:123):

| Parameter | Value |
|---|---|
| EPISODES | 100 (:36) |
| MAX_STEPS | 500 (:37) |
| BATCH_SIZE | 2048 (:38) |
| WARMUP_BATCH_SIZE | 256 (:39) |
| NUM_ENVS | 32 (:40) |
| BUFFER_CAPACITY | 100000 (:41) |

CLI defaults the runner does not override: learning rate 1e-4, warmup
steps 1000, progress interval 1000, seed 42, noise_std 0.0,
cache_fraction 1.0 (src/bin/train_model.rs Args block, :100-198). The
runner-side TrainingConfig builder additionally pins train_frequency 4
and checkpoint_interval 50_000 (train_model.rs:789-790; same at :1428,
:1716, :2005).

### 1.4 Cache fraction

`CACHE_FRACTION="${CACHE_FRACTION:-1.0}"` (:51) — the runner's default is
1.0 ("no scaling", backward-compatible with the train_model CLI default,
train_model.rs:186-190). The comment pins the semantics: cache tiers
T0..T2 are scaled so their total equals fraction × dataset size; HDD and
tape are fixed backend (:49-50; ENV_SEMANTICS §9). The canonical paper
collection is **frac 0.25**, pinned pipeline-side by `CACHE_FRACTION =
0.25` (make_figures_data.py:57) and enforced by
`_enforce_cache_fraction` (make_figures_data.py:139-155), so the
collection invocation is `CACHE_FRACTION=0.25 ./scripts/run_experiments.sh
<group>`. The value threads three places: `--cache-fraction` to the binary
(:134), the `_frac` suffix in the log filename (:116), and the
`_frac{:.2}` suffix in the results-JSON filename, omitted only at 1.0
(train_model.rs:898-906, :2379-2387).

### 1.5 Step-count semantics

- **Coordinator rows (metis-v2, dqn, catcher, bandit).** The coordinator
  loop runs while `episode_count < episodes && total_steps < max_steps`
  (burnme-rly/src/coordinator.rs:277), counting one episode per env on
  done (:348-356) and adding `num_envs` to `total_steps` per lockstep wave
  (:361). The step cap is `max_steps × num_envs × episodes` = 500 × 32 ×
  100 = **1.6M env steps** (train_model.rs:785; same expression at :1423,
  :1711, :2000) — never reached. With 32 envs completing 500-step
  episodes in lockstep waves, requesting 100 episodes completes **128
  env-episodes** (4 waves × 32) at **64,000 env-transitions** — the
  documented lockstep overshoot (ENV_SEMANTICS §7; TRAINING_REGIMES §3),
  observed in the logs-v4 seed runs as `Total steps: 64000 (2000 per
  env)` and summarized in the disclosure at make_figures_data.py:83.
- **Light rows (tiered-lru, rlcm, cacheus).** One `IOBufferEnv` stepped
  `episodes × max_steps` = 100 × 500 = **50,000 steps**
  (train_model.rs:2224-2265; ENV_SEMANTICS §10).

## 2. Output contracts

### 2.1 Log lines

Every run prints one `[TRAIN-METHOD]` line and one final-block; the
pipeline's regexes (parse_logs.py:131-162) define what is parseable:

| Line | Printed at | Parsed by |
|---|---|---|
| `[TRAIN-METHOD] coordinator` | train_model.rs:709, :1351, :1609, :1894 | TRAIN_METHOD_RE (:162) |
| `[TRAIN-METHOD] light-loop` | train_model.rs:2187 | TRAIN_METHOD_RE (:162) |
| `[TIER-STATS] total_reads: N` | :821, :1474, :2051, :2308 | TOTAL_READS_RE (:133) |
| `[TIER-STATS] cache_hit_rate (T0-T2): x` | :823, :1476, :2053, :2310 | CACHE_HIT_RATE_RE (:134-136) |
| `[TIER-STATS] Tier N hit share: x` | :827, :1480, :2057, :2314 | TIER_HIT_RE (:131) |
| `[TIER-STATS] backend_fraction (T3-T4 + not_found): x` | :830, :1483, :2060, :2317 | BACKEND_FRAC_RE (:137-139) |
| `[TIER-STATS] not_found_reads: N` | :834, :1487, :2064, :2321 | NOT_FOUND_RE (:140) |
| `[CACHE-CONFIG] dataset_size=… bytes, cache_capacity=… bytes (…% working set), cache_fraction=…` | :814-820, :1468, :2045, :2326-2332 | CACHE_CONFIG_RE (:141-144), no-frac fallback (:145-148) |
| `[TIER-USAGE] Tier N: writes=M (cumulative)` | :838-845, :1495, :2072, :2334-2340 | TIER_WRITE_RE (:132) |
| `Total episodes: N` | :1504, :1792, :2081, :2303 | TOTAL_EPISODES_RE (:151) |
| `Total steps: N (X per env)` | :1506, :1794, :2083 | TOTAL_STEPS_RE (:152) |
| `Average reward: x` | :1510, :1798, :2304 | AVG_REWARD_RE (:149) |
| `Final loss: x` | :1511, :1799 | FINAL_LOSS_RE (:150) |
| `Elapsed time: x s` / `Throughput: x steps/sec` | :1516, :1801 / :1518, :1803 | ELAPSED_RE (:160), THROUGHPUT_RE (:161) |
| `Episodes: N \| Steps: N \| Avg Reward: x \| Final Loss: x` | coordinator.rs:404-407 | COORDINATOR_STEPS/REWARD/LOSS_RE (:153-159) |
| `Training complete! Episodes: N, Avg reward: x` | :847-850 (metis-v2 variant) | — (completeness check only) |
| `[RESULTS] Saved to: "results/experiments/…"` | :912, :1583, :1868, :2160, :2393 | — (not parsed; parse_logs writes its own JSONs, §2.3) |

Notes:
- The env prints a creation-time `[CACHE-CONFIG] … (cache tiers T0-T2, …%
  working set), tape=infinite` variant (src/env/io_buffer_env.rs:169) that
  deliberately does not match CACHE_CONFIG_RE; only the runner-side final
  line is parsed.
- Validation gates before anything else (parse_logs.py:193-199): a log is
  rejected if it contains "panicked", lacks "Training complete" (either
  capitalization), or has no `total_reads` line.
- Scalar rules: final-block fields take the LAST occurrence; the
  coordinator summary line is the fallback for `total_steps`, `avg_reward`
  and `final_loss` (:213-241, :229-230, :299-300); `[CACHE-CONFIG]` takes
  the last frac-bearing line, else the last line (:280-295); per-tier
  lists take the last match per tier index (:201-211).
- Absence of the `[TRAIN-METHOD]` line parses as `training_method: null`
  (:302-305) — true of every log collected before commit e68d4d9,
  including all of logs-v3 and logs-v4 (verified: zero TRAIN-METHOD
  matches in those directories).

### 2.2 Results JSON (train_model side)

Every run writes `results/experiments/{policy}_{trace}_seed{seed}_noise
{noise:.2}{_frac{frac:.2} unless frac==1.0}.json` (train_model.rs:898-912,
:2379-2393).

**Coordinator rows** (identical schema at train_model.rs:853-889,
:1524-1560, :1809-1845, :2101-2137): `policy`, `training_method`
("coordinator"), `trace_file`, `seed`, `noise_std`,
`dataset_size_bytes`, `cache_capacity_bytes`, `working_set_fraction`,
`cache_fraction`, `tier_capacities`, `episodes`, `total_steps`,
`avg_reward`, `final_loss`, `best_reward`, `elapsed_secs`,
`steps_per_second`, `total_reads`, `cache_hit_rate`,
`per_tier_hit_shares`, `backend_fraction`, `not_found_reads`,
`tier_hit_counts`, `num_cache_tiers`, `tier_write_counts`, and a `config`
block (`episodes`, `max_steps`, `batch_size`, `warmup_batch_size`,
`num_envs`, `buffer_capacity`, `learning_rate`, `backend`).

**Light rows** (train_model.rs:2347-2374): the same identity,
tier-capacity, cache-metric and `tier_write_counts` fields, but the
NN-only fields `final_loss` and `best_reward` — and `total_steps` — are
absent (ENV_SEMANTICS §10; TRAINING_REGIMES §5); the `config` block is
`{episodes, max_steps, learning_rate, backend}`.

### 2.3 parse_logs row schema

parse_logs writes one JSON per unique run
(`{policy}_{trace}_seed{seed}_noise{noise:.2}{_frac{frac}}.json`,
:335-339) with the row keys (:307-331): `policy`, `trace` (the stem from
the filename — the runner JSON's `trace_file` is the full path), `seed`,
`noise_std`, `cache_fraction`, `label`, `source_log`, `training_method`,
`total_reads`, `cache_hit_rate`, `per_tier_hit_shares`,
`backend_fraction`, `not_found_reads`, `tier_write_counts`,
`avg_reward`, `final_loss`, `episodes`, `total_steps`, `elapsed_secs`,
`steps_per_second`, `dataset_size_bytes`, `cache_capacity_bytes`,
`working_set_fraction`. No `config`/`tier_capacities` block — those stay
in the runner-side JSONs.

Filenames are parsed right-to-left: `_frac` → `_noise` → `_seed` →
`{label}_{policy}_{trace}`, matching known labels/policies longest-first
with a fallback split (parse_logs.py:53-128).

### 2.4 Identity key and dedup

The logical run identity is `(policy, trace, seed, noise_std,
cache_fraction)` (`_identity_key`, parse_logs.py:342-350). Duplicate
identities resolve by (label priority, later `--logs` directory):
`LABEL_PRIORITY` is seed=4 > noise=3 > hitrates=2 > multitrace=1 >
baseline_lru=0 (:17-23, :482-497). Consequences: the seeds-sweep seed-42
noise-0.0 row beats the noise-sweep's duplicate of the same identity
(make_figures_data.py:277-281 documents this 0.0 case), and `hitrates`
files lose to `seed` files for the same identity.

### 2.5 Era-mixing guard

parse_logs groups the printed `[TRAIN-METHOD]` markers per identity and,
whenever one identity carries more than one non-None training method,
prints a stderr "WARNING: era mixing detected for …" and records the case
in the aggregates provenance (parse_logs.py:499-524, :541-543), so
mixed-era rows cannot be aggregated silently. Caveat verified against the
current collections: every log in logs-v3/logs-v4 predates the marker
commit (e68d4d9), so all of their rows parse with `training_method: null`
and are invisible to the guard — for those collections, protection comes
from the era rules of §5 and the `--frac` filter, not the guard.

## 3. Statistical protocol

**t-CI.** The 95% CI half-width is `t(0.975, df=n-1) · s / √n`, using the
small-sample t-table for df 1..9 and z=1.96 for df ≥ 10; n=1 gives 0 by
definition. Two identical implementations: parse_logs.py:28-50 (`_T_975`
:30-40, `_t_ci_multiplier` :43-50; applied in `_mean_std` :353-359 →
`table_seeds` ci95 :567-575) and make_figures_data.py:63-75 (`_T_975`
:65; applied in `_mean_std_ci` :94-107 → `main_results` ci95 :227-242).
For n=5 (df=4): t=2.776 versus z=1.96 — ratio 1.4163 — so the correct
small-sample CI is ~42% wider than a normal-approximation CI. Commit:
15b1f4f ("t-based 95% CI (df=n-1) replaces z=1.96 in parse and figure
pipelines"). The formula also rides in the figure caption
(make_figures_data.py:246) and summary.md's Table 1 header
(parse_logs.py:685-689).

**n.** Error bars come from the 5-seed sweep (`SEEDS`,
run_experiments.sh:44; `n_seeds` in the figures meta,
make_figures_data.py:58, :426). Tiered-LRU is deterministic (zero
parameters, no RNG — ENV_SEMANTICS §10), so its row is **n=1 by
construction**: parse writes std=ci95=0 with the note "deterministic,
n=1" (parse_logs.py:578-604) and the figure block pins
`deterministic: true` with std/ci95 = 0.0 (make_figures_data.py:46-54,
:164-202).

**Same-seed CUDA non-determinism.** Same-seed CUDA runs are NOT
bit-identical (kernel scheduling; observed seed-42 Metis hit rate 0.3611
vs 0.3594 across identical runs; CPU same-seed runs are bit-identical —
ENV_SEMANTICS §7). The disclosure rides in every figures_data.json
(make_figures_data.py:81); multi-seed error bars absorb the variance.

**Noise experiment status.** The noise axis draws `N(0, σ)` on the served
tier's latency before reward normalization (io_buffer_env.rs:89-99);
rewards are `(WORST_LATENCY − latency) / WORST_LATENCY` with
`WORST_LATENCY = 1_000_000` ms (:12), clamped to [0, 1]. At the sweep's
maximum σ = 0.5 ms the reward perturbation is ≤ 5×10⁻⁷ of the normalized
range — below the ~1×10⁻⁵ span of cache-hit rewards (ENV_SEMANTICS §7)
— and σ stays below the smallest inter-tier latency gap in the ladder
(T0→T1: 0.99 ms; config/tiers.toml), so the noise cannot reorder tier
latencies or flip a placement decision. Measured: MetisV2 and the
old-bandit rows are identical across all five levels
(results/from-logs/aggregates.json `table_noise`: 0.2321 and 0.1334 flat
at every level), matching the standing disclosure "measured placement
invariance is by construction (MetisV2/Bandit placements bit-identical
across all levels)" (make_figures_data.py:80). The residual across-level
variation in Catcher/DQN is same-seed CUDA scheduling variance, not
noise response. Paper-side consequence: the sweep cannot demonstrate
robustness and is treated as a sanity check; the pipeline retains the
`noise_robustness` block for that purpose (the downgrade itself is a
paper decision, not stated in the scripts).

## 4. Pipeline

`parse_logs.py` → `aggregates.json` → `make_figures_data.py` →
`figures_data.json` → `make_figures.py` (+ `figure_style.py`) →
`results/figures`.

### 4.1 parse_logs.py

- `--logs` (repeatable; defaults to `logs-v2.1`/`logs-v2.2` if present —
  :370-375, :400-411). Production parses the era directories, e.g.
  `--logs logs-v3/experiments --logs logs-v4/experiments`.
- `--frac f`: keep only runs whose parsed `cache_fraction` equals f;
  files without a `_frac` suffix parse as `cache_fraction=None` and are
  kept only when `--frac` is not given (:382-389, :445-453). Production:
  `--frac 0.25` (the downstream error message prescribes exactly this,
  make_figures_data.py:153-154). This is what keeps frac-null and
  frac-0.50 runs out of the tables.
- `--include-hitrates`: `hitrates`-labeled files are excluded by default
  (:390-394, :454-462).
- `-v`: per-file skip reasons on stderr (:395-397, :430-479).
- Outputs (default `--out results/from-logs`): per-run JSONs (:527-529;
  stale JSONs from earlier runs are deleted first, :415-418),
  `aggregates.json` (:532-544, :659-661), `summary.csv` (:663-671),
  `summary.md` (:673-751).
- `aggregates.json` fields: `files_scanned`, `parsed_unique_runs`,
  `skipped{panicked, incomplete, unparseable}`, `runs` (the full parse
  rows), `provenance` — whose only field is
  `training_method_mismatches` (:541-543) — `table_seeds` (:546-606),
  `table_noise` (seed-42 NWChem-only by construction, :608-627),
  `table_traces{policies, traces, matrix}` (pools the `multitrace` +
  `baseline_lru` labels, :629-654), and `skipped_logs`.

### 4.2 make_figures_data.py

- `POLICY_ORDER` — the 7-row suite: metis-v2, dqn, catcher, bandit, lru,
  rlcm, cacheus (:26-34); `POLICY_DISPLAY` — the relabel map to the paper
  labels: MetisV2, DQN, Catcher (DDPG), Bandit, Tiered-LRU, RLCM,
  CACHEUS-insp (:36-44); `DETERMINISTIC` — lru only (:46-54). The comment
  block above the maps carries the display-name disclosures: CACHEUS-insp
  is an adaptation of Rodriguez et al. (FAST '21), NOT the original
  single-tier-replacement CACHEUS; RLCM is a tabular-Q representative of
  the RLCM family (cut-dicl), not the original SMACC (:19-25).
- Constants: `TRACE_NAME = "NWChem-64_combined"` (:56),
  `CACHE_FRACTION = 0.25` (:57), `SEEDS` (:58), `NOISE_LEVELS` (:59),
  `TIER_LABELS = ["T0 (RAM)", "T1 (NVMe)", "T2 (SSD)", "T3 (HDD)",
  "T4 (PFS)"]` (:60), `NUM_CACHE_TIERS = 3` (:61).
- `_enforce_cache_fraction` (:139-155): called by all four figure blocks
  (:160, :255, :317, :364); exits 1 with a per-run offender list if any
  selected run's `cache_fraction` != 0.25 — the loud failure that catches
  void-era (frac-null) or wrong-frac runs leaking in when parse_logs was
  run without `--frac`.
- Figure blocks: `main_results` (:158-250, `bar_with_error_bars`; 5-seed
  means with t-CI, lru special-cased to n=1), `noise_robustness`
  (:253-312, `multi_line`; seed 42, with the noise-0.0 point sourced from
  the `seed` label :277-281), `per_tier_hits` (:315-359,
  `stacked_bar_per_policy`; the seed-42 noise-0.0 run's shares + writes,
  padded/truncated to exactly 5 tiers), `traces` (:362-404,
  `grouped_bar_matrix` with `deferred_scope: true` and the window-limited
  caveat :400 — "Do not use in the paper unless re-collected under
  trace-continuity").
- `meta` block (:417-433): environment string, trace, cache_fraction,
  seeds/n_seeds, noise_levels, tier_labels, the five `disclosures`
  (:78-84), `generated_at_utc`, and accumulated `warnings`.
- CLI: `--aggregates` (default `results/from-logs/aggregates.json`,
  :449-454), `--out` (default `results/from-logs/figures_data.json`,
  :455-460).

### 4.3 make_figures.py + figure_style.py

- make_figures.py renders four artifacts into `results/figures`
  (formats pdf+png, png at dpi 600 — figure_style.py:40-44):
  `fig_main_results` (:342), `fig_noise_robustness` (:350),
  `fig_per_tier_hits` (:358), and `fig_combined` — a 1×3 panel (a)(b)(c)
  of main/noise/tier (:260-283, :363-378). The traces block is never
  rendered: the script prints the `deferred_scope` skip message
  (:380-386). `--only {all,main,noise,tier,combined}` (:313-319); stale
  `fig_*` files are cleaned each run (:24-31).
- Main panel: bars with CI error bars — error bars are skipped for
  deterministic rows or when ci95 is null/0 (:64-71) — plus a jittered
  raw-value scatter of the 5 seed points (:97-111).
- figure_style.py: IEEE style — serif fonts tried in order Times New
  Roman → STIXGeneral → Nimbus Roman → DejaVu Serif (:13-22), base 8 pt /
  axis 8 pt / ticks 7 pt / legend 6.5 pt (:24-30), single column 3.5 in,
  double column 7.16 in (:32-39), fonttype 42 for camera-ready text
  (:134-135). Colors are the Okabe-Ito colorblind-safe palette keyed by
  internal policy (:46-54): metis-v2 `#0072B2`, dqn `#E69F00`, catcher
  `#009E73`, bandit `#CC79A7`, lru `#999999`, rlcm `#D55E00`, cacheus
  `#56B4E9`; one marker per policy (:55-63): o, s, ^, D, v, P, X. The
  tier stack uses a diverging RdBu-like ramp hot→cold plus a grey miss
  remainder (:65-66).

## 5. Data eras (valid vs void)

**Valid.**
- **logs-v4**: the seeds + noise groups for the coordinator policies
  metis-v2, dqn, catcher at frac 0.25 under the 10× hierarchy. Verified
  in the logs: `[CACHE-CONFIG] dataset_size=1925554813 bytes,
  cache_capacity=481388703 bytes (25.0% working set), cache_fraction=0.25`
  — exactly the ENV_SEMANTICS §9 worked example — and coordinator totals
  `Episodes: 128 | Steps: 64000`.
- **logs-v3**: the `baseline_lru` LRU rows at frac 0.25 (same verified
  config line; deterministic n=1).
- Both predate the `[TRAIN-METHOD]` marker, so their rows carry
  `training_method: null`; their era is recoverable only from the
  collection directory plus this section, not from the guard.

**Void sediment.** Never aggregate into current collections:
- Pre-hierarchy runs: everything collected before the D8 ladder landed —
  logs, logs-v2, logs-v2.0, and explicitly logs-v2.1/logs-v2.2
  (ENV_SEMANTICS §9 VOID NOTICE: broken zigzag ladder + T0-T3 scaled set;
  re-collection required).
- frac-null and frac 0.50 runs (the logs-v3/logs-v4 leftovers): excluded
  by `--frac 0.25` (observed skip reason "frac filter (None != 0.25)")
  and by `_enforce_cache_fraction` downstream.
- Old bandit light-loop-era rows: the bandit trained through a legacy
  single-env loop retired by commit dadd253 — "the triply-confounded old
  light loop (frozen ε=1.0, per-step Adam re-init, (reward+1)/2 targets)
  … The old row is invalidated as a feature, not a cost." The logs-v4
  bandit seed/noise rows and the logs-v3 `baseline_lru_bandit` rows are
  this era. They predate the marker (`training_method: null`), so the era
  guard cannot flag them — exclude them by directory.
- GTC runs: sub-capacity at frac 0.25 (scaled T0 ≈ 61 bytes for the 27 KB
  dataset — ENV_SEMANTICS §5, §9; run_experiments.sh:57).
- Legacy `metis` (v1) rows: no marker, no `training_method` field
  (TRAINING_REGIMES §1 legacy note) — not a paper row.

**Pending.** No collected rows exist yet for the coordinator-era bandit
(post-dadd253), rlcm, or cacheus (no rlcm/cacheus logs anywhere in the
logs* tree; the bandit logs on disk are all old-era). The pending CUDA
re-collection that SPEC_DUAL_TIMESCALE.md calls "Phase C" covers the
metis-v2 re-collects (seeds + noise axes) and the bandit row
(SPEC_DUAL_TIMESCALE.md:4, :202-204); the first rlcm/cacheus collections
ride the same sweep via the runner's light-loop invocation (§1.1).

**Current state (observed 2026-10-16).** `results/from-logs/aggregates.json`
was parsed from `logs-v3/experiments` + `logs-v4/experiments` with
`--frac 0.25`: 221 files scanned, 44 unique runs — 5 seeds × {metis-v2,
dqn, catcher, bandit}, noise levels 0.05-0.50 × 4 policies, and 8 LRU
traces — with `provenance.training_method_mismatches = []` (all source
logs predate the marker). The bandit rows therein are old-era (void) and
must not be used as the paper's Bandit row; the current
figures_data.json correspondingly shows MetisV2/DQN/Catcher (DDPG)/Bandit
at n=5, Tiered-LRU at n=1, and RLCM/CACHEUS-insp at n=0 with
missing-seeds warnings.

**Era identity now includes the Burn version (2026-11-08 migration note).**
The codebase migrated burn 0.21 -> 0.22.1 (runtime `Device` backends,
burnpack `.bpk` checkpoints). The Phase C rows above were collected on
burn 0.21 (cudarc/CUDA 12.6) and REMAIN the paper's data — unchanged and
era-documented. Any collection on the migrated tree is a NEW ERA: burn
0.22's kernel stack differs (cubecl, no cudarc), so same-seed runs are
not expected to reproduce 0.21 numbers bit-for-bit even on CPU, and the
standard era-mixing rules apply (never aggregate across the boundary).
Legacy `.mpk` checkpoints (incl. the Aneris frozen-eval era's
`checkpoints/metis_v2_seed*`) cannot be loaded by burn 0.22; migrate
weights via `burn-store` in a 0.21 project if a legacy checkpoint must
be re-used. The already-collected frozen-eval artifacts (tarballs, CSV)
are unaffected — they are results, not checkpoints.

**Era identity now includes target-update unification and multi-layer
support (2026-11-10 migration note).** Post-2026-11-10 collections are a
new era because of two approved configuration rulings: (a) decision #2
unifies `target_update_freq` to the canonical 1000 steps — prior sites
used 1000 (DQN / legacy `TrainingConfig`), 100 (MetisV2 / legacy), and 10
(`config::TrainingParams` / combined-agent `TrainingConfig`) — so runs
collected after this change use a different target-network cadence for
MetisV2 and the combined-agent config; (b) decision #3 lands real
multi-layer support in model configs, while single-layer legacy configs
remain behavior-identical. Runs collected with the divergent defaults
are void for direct comparison against post-2026-11-10 rows.

| `target_update_freq` default by site | pre-2026-11-10 | post-2026-11-10 |
|---|---|---|
| `TrainerConfigBase` (burnme-rly) | 1000 | 1000 |
| `TrainingConfig` / `CombinedAgent` (eris `training::trainer.rs`) | 1000 | 1000 |
| `DQNExplorerConfig` (eris `policies::dqn_policy.rs`) | 1000 | 1000 |
| `MetisV2Config` (burnme-rly `models::metis_v2_policy.rs`) | **100** | **1000** |
| `TrainingParams` (eris `config::training_config.rs`) | **10** | **1000** |
| `CatcherPolicy` (eris `policies::catcher.rs`) | 100 | 100 (field retained but unused; soft updates run every train step) |

**Phase C collection record (2026-11-07; SUPERSEDES the 2026-10-16 state as
the paper's data source).** The pending CUDA re-collection referenced above
has landed, on the remediated tree (branch `review-remediation`, through the
figure-fix commit 3d98147; rulings R3/E-A3 closed by it). Artifacts:
`logs-v5/experiments` (66 files), raw JSONs `results-cuda-v5/{seed,noise}/`,
parsed era `results/from-logs-v5/` (aggregates + figures_data + rendered
figures). Build: CUDA **12.6** toolkit (`CUDA_HOME=/opt/cuda-12.6` —
cudarc 0.19.4 rejects the system-default 13.4 nvcc), RTX 3060, driver
595.84. 65 runs, 19 minutes wall, zero errors/panics;
`provenance.training_method_mismatches = []` and every row now CARRIES the
marker (coordinator / light-loop — the first fully marker-covered era).

Scope (all NWChem-64_combined, `cache_fraction=0.25`, production budgets
§1.3): seeds group {metis-v2, dqn, catcher, bandit, rlcm, cacheus, lru} ×
seeds 42/123/456/789/1024; noise group {metis-v2, dqn, catcher, bandit,
rlcm, cacheus} × σ ∈ {0.0, 0.05, 0.10, 0.20, 0.50} at seed 42. The noise
group's σ=0.0 rows dedupe against the seeds-group seed-42 rows (66 files →
59 unique runs; the one unparseable file is the runner's bookkeeping
`experiments.log`).

Observed (main figure, mean ± sample std over 5 seeds):

| Policy | old era (logs-v4) | Phase C (logs-v5) | note |
|---|---|---|---|
| MetisV2 | 0.2317 ± 0.0008 | 0.2132 ± 0.0429 | 4 seeds ≈ 0.232 (matching the old cluster); seed 1024 = 0.1364 |
| DQN | 0.1429 ± 0.0604 | 0.1389 ± 0.0586 | mean stable; variance persists |
| Catcher (DDPG) | 0.1751 ± 0.0928 | **0.2325 ± 0.0053** | R3 confirmed: the random-target bootstrap was destroying runs; variance collapsed 17× |
| Bandit | 0.1388 ± 0.0034 (VOID era) | **0.2335 ± 0.0016** | first coordinator-era Bandit row |
| Tiered-LRU | 0.0727 (n=1) | 0.0727 (n=5, all identical) | **bit-identical across eras** — the on-data confirmation of the deterministic-eviction fix |
| RLCM | none | **0.2373 ± 0.0003** | first collection |
| CACHEUS-insp | none | **0.0659 ± 0.0009** | first collection |

Interpretation notes for the paper:

- **R3 differential result.** Catcher's seed-variance collapsed while
  DQN's did not: DQN's residual instability is not target-init-driven.
  Catcher's mean rose to what the old era could only reach on its luckiest
  seeds (old range 0.0149–0.2397; new range 0.2277–0.2400).
- **MetisV2 seed sensitivity.** The old era's five seeds all landed at
  0.2321±0.0008 under the broken (independently-materialized) target; the
  fixed init exposes genuine seed sensitivity (one divergent seed of
  five). Reported as collected — no seed exclusion.
- **Noise invariance persists** (placement bit-identical across σ for
  MetisV2/Bandit/RLCM/CACHEUS); Catcher is flat post-fix (the old era
  varied); DQN still varies with σ.
- The logs-v4 metis-v2/dqn/catcher rows now join the void sediment
  (pre-remediation era per E-A3/R3 — superseded by logs-v5), alongside
  the already-void bandit rows. Paper rows come from logs-v5 only; the
  retained logs-v3 Tiered-LRU row is validated by the identical logs-v5
  re-collection.
- Figure pipeline: `plot_tier`'s missing-data guard now treats all-None
  share lists as absent (commit 3d98147) — the old data shape crashed it
  the moment main_results' guard let rendering proceed.

**Era-mixing rules.** Never aggregate mixed-regime rows for the same
identity — a row's regime is part of its identity (TRAINING_REGIMES §6).
The guard catches marker-carrying violations (§2.5); `--frac 0.25`
prevents frac-mixing at parse time; `_enforce_cache_fraction` fails loud
at figure time. Because the valid collections predate the marker, the
operative protection for them is to parse only the era's directories and
rebuild aggregates rather than reuse older ones.

## 6. Figure conventions

- **7-row suite.** Every policy-facing figure renders the POLICY_ORDER
  rows with the POLICY_DISPLAY paper labels (the display names ARE the
  paper labels; the disclosure comment block :19-25 rides in
  `meta.disclosures` for the paper's adaptation notes).
- **Colors/markers.** Okabe-Ito per-policy colors and markers from
  figure_style.py (:46-63); the per-tier stacked bar uses the tier ramp
  plus a grey "Miss (not found)" remainder computed as
  `1 − Σ shares` (make_figures.py:213-224).
- **Panels.** main = bars + t-CI error bars + jittered per-seed scatter;
  noise = multi-line over σ (seed 42); per-tier = stacked shares by
  policy (seed 42, noise 0.0); combined = the 1×3 (a)(b)(c) composite.
- **Captions carry the protocol.** main_results: "Cache hit rate by
  policy on NWChem-64 (cache_fraction=0.25), 5 seeds: mean with 95% CI
  (t(df=n-1)·std/√n; t for df<10, else z=1.96)" (make_figures_data.py:246).
- **Traces figure.** Deferred — the block is emitted with
  `deferred_scope: true` and the window-limited caveat (first-500-record
  windows make most traces read-only or write-only, so per-trace
  differentiation is only meaningful for NWChem-64/Chombo/ParaDiS;
  :400), and make_figures.py never renders it (:380-386).
- **Training-cost/ROI figure.** The paper's training-cost accounting
  uses a 64-env (E=64, 3.2M-step-budget) collection protocol for cost
  figures only, while the main evaluation stays the 32-env protocol of
  §1.3. This is documented in paper protocol notes, not in repo — no
  64-env or 3.2M-step configuration exists in scripts/ or src/ (grep
  verified 2026-10-16).

## 7. Commit map (pipeline)

| Protocol item | Commit |
|---|---|
| POLICIES normalization + fail-fast validation | 71a8e74 |
| parse_logs --frac filter — mixed-era dirs cannot poison tables | 9f6b287 |
| t-based 95% CI (df=n-1) in parse + figure pipelines | 15b1f4f |
| make_figures_data fails loud on cache_fraction != 0.25 | c81f741 |
| training_method era markers in log + results JSON | e68d4d9 |
| parse guard: same-identity era mixing warn + provenance | b1a0e9b |
| Bandit migrated to GpuTrainingCoordinator; old loop deleted | dadd253 |
| VALID_POLICIES registers rlcm + light-loop family comment | ab5df08 |
| parse_logs accepts rlcm and cacheus policies | 8ade801 |
| Figure rows for RLCM and CACHEUS-insp | cf7c0e1 |

## 8. v7 era note

**v7 era identity is the unified post-unification tree (2026-12-03 migration
note).** Collections on commit `d1bd7b1` (the nine-commit unification wave
`7c783ad`..`d1bd7b1`) constitute a new era because the VecEnv / training
wrapper plumbing was consolidated and the sampling-seed machinery became a
single shared stream (the A4 disclosure). The 65-identity matrix collected
on 2026-12-03 (`scripts/collect_v7.sh`) finished with zero failures.

**v7 is behavior-identical to v6 at seed 42.** Every coordinator seed-42 row
(`dqn`, `metis-v2`, `bandit`, `catcher`) matches its v6 counterpart
bit-for-bit in all training fields (`cache_hit_rate`, `avg_reward`, per-tier
shares, tier hit/write counts, `final_loss`). Only wall-time and
`steps_per_second` differ. Therefore v6↔v7 point-value comparisons are exact;
the ±20% soft-sanity rule still governs time fields. The light-loop trio
(`tiered-lru`, `cacheus`, `rlcm`) are bit-exact to v5 across all three eras
(v5, v6, v7) at seed 42, and `tiered-lru` is bit-exact across all five seeds.

**Noise rows are mostly flat but show a v7-specific change for two policies.**
`bandit`, `rlcm`, and `cacheus` are bit-flat across σ and bit-identical to
v5. `dqn` varies with σ, as it did in v5. However, `metis-v2` and `catcher`
show small σ-sensitivity in v7 that v5 did not: `metis-v2` drifts from
`0.22551` to `0.21733` at σ=0.05 and `0.23278` at σ=0.50; `catcher` drops
from `0.22060` to `0.19912` at σ=0.50. A code-traced review shows the cause is
not sampling-plumbing: `--noise-std` is drawn from the env-local `Pcg64` at
`src/env/io_buffer_env.rs:610`, seeded per-env at `:915`, with a single
consumer and σ-invariant draw counts; it never touches the shared seed
machinery that is consumed only by buffer sampling
(`burnme-rly/src/buffer.rs:48-91`). The three seed-derived streams (env noise,
buffer sampling, and burn exploration via `device.seed()`) are independent.
σ>0 perturbs latency rewards by ULP-scale amounts (σ=0.5 → ≤5×10⁻⁷ of the
normalized reward ≈ ~4 ULPs at f32), which per-batch min-max normalization
amplifies to O(1) target differences for near-constant batches, and
argmax-over-near-tied-Q / DDPG chaotic dynamics amplify further, while
`bandit`, `rlcm`, and `cacheus` absorb the ULP shifts through their
quantized/argmax tier selection. The v5-flat vs v7-sensitive contrast is due
to the **model change** — v7's honest multi-layer nets versus v5's truncated
single-layer era — not the sampling plumbing. The σ-sensitivity is therefore
**genuine (tiny-amplified) reward sensitivity of the v7 models — explained,
not a bug**; the follow-up ruling is closed. See
`docs/benchmark-v7-summary.md` for the full verified table and caveats.

**Record of record.** The full v7 collection record, including the v6
throughput and hit-rate columns needed for cross-era comparison, is now the
git-tracked `docs/benchmark-v7-summary.md`. It supersedes the untracked
`results-cuda-v6/README.md` as the authoritative v6-number record.
