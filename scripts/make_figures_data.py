#!/usr/bin/env python3
"""Reshape parse_logs.py aggregates.json into figures_data.json.

This script is stdlib-only and produces a deterministic JSON artifact that the
IEEE-paper figure generation script consumes.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Fixed ordering and display metadata for policies.
# Display-name disclosures:
#   "CACHEUS-insp": adaptation of Rodriguez et al. (FAST '21) expert
#       competition to tier placement — NOT the original CACHEUS
#       (single-tier replacement);
#   "RLCM": tabular Q-learning representative of the RLCM family (cut-dicl),
#       not the original SMACC system.
POLICY_ORDER: List[str] = [
    "metis-v2",
    "dqn",
    "catcher",
    "bandit",
    "lru",
    "rlcm",
    "cacheus",
]

POLICY_DISPLAY: Dict[str, str] = {
    "metis-v2": "MetisV2",
    "dqn": "DQN",
    "catcher": "Catcher (DDPG)",
    "bandit": "Bandit",
    "lru": "Tiered-LRU",
    "rlcm": "RLCM",
    "cacheus": "CACHEUS-insp",
}

DETERMINISTIC: Dict[str, bool] = {
    "metis-v2": False,
    "dqn": False,
    "catcher": False,
    "bandit": False,
    "lru": True,
    "rlcm": False,
    "cacheus": False,
}

TRACE_NAME = "NWChem-64_combined"
CACHE_FRACTION = 0.25
SEEDS = [42, 123, 456, 789, 1024]
NOISE_LEVELS = [0.0, 0.05, 0.1, 0.2, 0.5]
TIER_LABELS = ["T0 (RAM)", "T1 (NVMe)", "T2 (SSD)", "T3 (HDD)", "T4 (PFS)"]
NUM_CACHE_TIERS = 3

# Two-sided 95% t-distribution critical values for small samples (df = n-1).
# For df >= 10 the normal approximation z=1.96 is adequate.
_T_975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


def _t_ci_multiplier(n: int) -> float:
    """Return the 95% CI multiplier for a sample of size n (df = n-1)."""
    df = n - 1
    if df < 1:
        return 0.0  # n=1: single observation, std=0, CI is 0 by definition
    if df >= 10:
        return 1.96
    return _T_975[df]


DISCLOSURES = [
    "Cache-tier hit rewards span ~1e-5 of the reward range; per-tier placement learns via capacity/eviction dynamics over multiple steps.",
    "Noise levels 0.0-0.50 are latency noise (ms) against a 1e6 ms normalizer; measured placement invariance is by construction (MetisV2/Bandit placements bit-identical across all levels).",
    "CUDA same-seed runs are not bit-identical (kernel scheduling); 5-seed error bars absorb this.",
    "Episodes replay the first max_steps=500 trace-record window; all policies compared under identical windows.",
    "VecEnv policies (MetisV2, DQN, Catcher) run 64k steps (128 episodes, 32-env lockstep); Bandit/Tiered-LRU run 50k steps (100 episodes, single env).",
]


def _round4(value: Optional[float]) -> Optional[float]:
    """Round a float to four decimals, preserving None."""
    if value is None:
        return None
    return round(value, 4)


def _mean_std_ci(values: List[float]) -> Tuple[Optional[float], Optional[float], Optional[float], int]:
    """Return (mean, sample_std, ci95, n) for a list of floats.

    For a single observation std and ci95 are 0.0.
    """
    n = len(values)
    if n == 0:
        return None, None, None, 0
    mean = statistics.mean(values)
    if n == 1:
        return mean, 0.0, 0.0, 1
    std = statistics.stdev(values)
    ci95 = _t_ci_multiplier(n) * std / math.sqrt(n)
    return mean, std, ci95, n


def _load_aggregates(path: Path) -> Dict[str, Any]:
    """Load and return the aggregates JSON, exiting cleanly if absent."""
    if not path.exists():
        print("Run scripts/parse_logs.py first", file=sys.stderr)
        sys.exit(1)
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _select_runs(runs: List[Dict[str, Any]], **kwargs: Any) -> List[Dict[str, Any]]:
    """Filter runs by exact field matches."""
    return [r for r in runs if all(r.get(k) == v for k, v in kwargs.items())]


def _find_run(
    runs: List[Dict[str, Any]], policy: str, trace: str, noise_std: float, seed: Optional[int] = None
) -> Optional[Dict[str, Any]]:
    """Return the first run matching policy/trace/noise (and optional seed)."""
    for r in runs:
        if r.get("policy") != policy or r.get("trace") != trace:
            continue
        if r.get("noise_std") != noise_std:
            continue
        if seed is not None and r.get("seed") != seed:
            continue
        return r
    return None


def _enforce_cache_fraction(runs: List[Dict[str, Any]], context: str) -> None:
    """Fail loudly if any selected run has a cache_fraction that doesn't match
    the paper's configured value. The meta block asserts CACHE_FRACTION -- this
    enforces it. Catches the case where parse_logs.py was run without --frac
    and void-era (frac=None) or wrong-frac runs leaked into aggregates.json."""
    offenders = [
        r for r in runs
        if r.get("cache_fraction") != CACHE_FRACTION
    ]
    if offenders:
        details = "\n".join(
            f"  cache_fraction={r.get('cache_fraction')!r}  {r.get('source_log', r.get('policy', '?'))}"
            for r in offenders
        )
        print(f"ERROR: {context}: {len(offenders)} run(s) have cache_fraction != {CACHE_FRACTION}.\n"
              f"Re-run parse_logs.py with --frac {CACHE_FRACTION}.\n{details}", file=sys.stderr)
        sys.exit(1)


def _build_main_results(runs: List[Dict[str, Any]], warnings: List[str]) -> Dict[str, Any]:
    """Build the main_results figure block."""
    _enforce_cache_fraction(runs, "main_results")
    series: List[Dict[str, Any]] = []
    for order, internal in enumerate(POLICY_ORDER):
        display = POLICY_DISPLAY[internal]
        if internal == "lru":
            matches = _select_runs(runs, policy="lru", trace=TRACE_NAME)
            if not matches:
                warnings.append("Tiered-LRU baseline missing for NWChem-64_combined")
                series.append(
                    {
                        "policy": display,
                        "internal_policy": internal,
                        "order": order,
                        "deterministic": True,
                        "n": 0,
                        "mean": None,
                        "std": 0.0,
                        "ci95": 0.0,
                        "values": [],
                        "avg_reward_mean": None,
                        "avg_reward_std": None,
                    }
                )
                continue
            hit_rates = [r["cache_hit_rate"] for r in matches]
            rewards = [r["avg_reward"] for r in matches if r.get("avg_reward") is not None]
            mean, _, _, n = _mean_std_ci(hit_rates)
            reward_mean, reward_std, _, _ = _mean_std_ci(rewards)
            series.append(
                {
                    "policy": display,
                    "internal_policy": internal,
                    "order": order,
                    "deterministic": True,
                    "n": n,
                    "mean": _round4(mean),
                    "std": 0.0,
                    "ci95": 0.0,
                    "values": hit_rates,
                    "avg_reward_mean": _round4(reward_mean),
                    "avg_reward_std": _round4(reward_std) if reward_mean is not None else 0.0,
                }
            )
            continue

        matches = _select_runs(
            runs, policy=internal, label="seed", noise_std=0.0, trace=TRACE_NAME
        )
        by_seed = {r["seed"]: r for r in matches if isinstance(r.get("seed"), int)}
        values = []
        rewards = []
        missing_seeds = []
        for seed in SEEDS:
            run = by_seed.get(seed)
            if run is None:
                missing_seeds.append(seed)
                values.append(None)
                rewards.append(None)
            else:
                values.append(run["cache_hit_rate"])
                rewards.append(run.get("avg_reward"))
        if missing_seeds:
            warnings.append(
                f"main_results missing seeds {missing_seeds} for policy {display}"
            )
        numeric_values = [v for v in values if v is not None]
        numeric_rewards = [v for v in rewards if v is not None]
        mean, std, ci95, n = _mean_std_ci(numeric_values)
        reward_mean, reward_std, _, _ = _mean_std_ci(numeric_rewards)
        series.append(
            {
                "policy": display,
                "internal_policy": internal,
                "order": order,
                "deterministic": DETERMINISTIC[internal],
                "n": n,
                "mean": _round4(mean),
                "std": _round4(std),
                "ci95": _round4(ci95),
                "values": values,
                "avg_reward_mean": _round4(reward_mean),
                "avg_reward_std": _round4(reward_std),
            }
        )
    return {
        "kind": "bar_with_error_bars",
        "caption": "Cache hit rate by policy on NWChem-64 (cache_fraction=0.25), 5 seeds: mean with 95% CI (t(df=n-1)·std/√n; t for df<10, else z=1.96)",
        "xlabel": "Policy",
        "ylabel": "Cache hit rate (T0-T2)",
        "series": series,
    }


def _build_noise_robustness(runs: List[Dict[str, Any]], warnings: List[str]) -> Dict[str, Any]:
    """Build the noise_robustness figure block."""
    _enforce_cache_fraction(runs, "noise_robustness")
    series: List[Dict[str, Any]] = []
    for order, internal in enumerate(POLICY_ORDER):
        display = POLICY_DISPLAY[internal]
        if internal == "lru":
            run = _find_run(runs, "lru", TRACE_NAME, 0.0)
            base = run["cache_hit_rate"] if run else None
            if base is None:
                warnings.append("Tiered-LRU noise baseline missing for NWChem-64_combined")
            points = [base] + [None] * (len(NOISE_LEVELS) - 1)
            series.append(
                {
                    "policy": display,
                    "internal_policy": internal,
                    "order": order,
                    "points": points,
                }
            )
            continue

        matches = _select_runs(runs, policy=internal, label="noise", seed=42, trace=TRACE_NAME)
        by_noise = {r["noise_std"]: r for r in matches}
        # noise_std==0.0 is stored under the "seed" label for the base seed.
        if 0.0 not in by_noise:
            seed_zero = _find_run(runs, internal, TRACE_NAME, 0.0, seed=42)
            if seed_zero is not None and seed_zero.get("label") == "seed":
                by_noise[0.0] = seed_zero
        points = []
        missing_levels = []
        for level in NOISE_LEVELS:
            run = by_noise.get(level)
            if run is None:
                missing_levels.append(level)
                points.append(None)
            else:
                points.append(run["cache_hit_rate"])
        if missing_levels:
            warnings.append(
                f"noise runs missing for policy {display} at level(s) {missing_levels}"
            )
        # Only include policies that have at least one data point.
        if any(p is not None for p in points):
            series.append(
                {
                    "policy": display,
                    "internal_policy": internal,
                    "order": order,
                    "points": points,
                }
            )
    return {
        "kind": "multi_line",
        "caption": "Cache hit rate vs reward noise sigma (seed 42)",
        "xlabel": "Reward noise sigma (latency ms)",
        "ylabel": "Cache hit rate (T0-T2)",
        "x_values": NOISE_LEVELS,
        "series": series,
    }


def _build_per_tier_hits(runs: List[Dict[str, Any]], warnings: List[str]) -> Dict[str, Any]:
    """Build the per_tier_hits figure block."""
    _enforce_cache_fraction(runs, "per_tier_hits")
    series: List[Dict[str, Any]] = []
    for order, internal in enumerate(POLICY_ORDER):
        display = POLICY_DISPLAY[internal]
        if internal == "lru":
            run = _find_run(runs, "lru", TRACE_NAME, 0.0)
        else:
            run = _find_run(runs, internal, TRACE_NAME, 0.0, seed=42)
        if run is None:
            warnings.append(
                f"per_tier_hits missing {display} run for {TRACE_NAME} (seed 42, noise 0.0)"
            )
            shares: List[Optional[float]] = [None] * 5
            writes: List[Optional[int]] = [None] * 5
        else:
            raw_shares = run.get("per_tier_hit_shares")
            raw_writes = run.get("tier_write_counts")
            shares = list(raw_shares) if isinstance(raw_shares, list) else [None] * 5
            writes = list(raw_writes) if isinstance(raw_writes, list) else [None] * 5
            # Pad/truncate to exactly five tiers defensively.
            if len(shares) < 5:
                shares.extend([None] * (5 - len(shares)))
            if len(writes) < 5:
                writes.extend([None] * (5 - len(writes)))
            shares = shares[:5]
            writes = writes[:5]
        series.append(
            {
                "policy": display,
                "internal_policy": internal,
                "order": order,
                "shares": shares,
                "writes": writes,
            }
        )
    return {
        "kind": "stacked_bar_per_policy",
        "caption": "Per-tier hit shares by policy (seed 42, noise 0.0)",
        "xlabel": "Policy",
        "ylabel": "Share of total reads",
        "tiers": TIER_LABELS,
        "series": series,
    }


def _build_traces(runs: List[Dict[str, Any]], warnings: List[str]) -> Dict[str, Any]:
    """Build the traces figure block."""
    _enforce_cache_fraction(runs, "traces")
    # Collect the dedup winner set for each policy/trace.
    trace_values: Dict[str, Dict[str, List[float]]] = {p: {} for p in POLICY_ORDER}
    for r in runs:
        if r.get("label") not in ("multitrace", "baseline_lru"):
            continue
        pol = r.get("policy")
        trace = r.get("trace")
        if pol not in trace_values or trace is None:
            continue
        trace_values[pol].setdefault(trace, []).append(r["cache_hit_rate"])

    # Use arithmetic mean if a policy has multiple values for a trace.
    all_traces = sorted({t for tv in trace_values.values() for t in tv})
    series: List[Dict[str, Any]] = []
    for order, internal in enumerate(POLICY_ORDER):
        display = POLICY_DISPLAY[internal]
        tv = trace_values.get(internal, {})
        hit_rates: Dict[str, Optional[float]] = {}
        for trace in all_traces:
            vals = tv.get(trace, [])
            if vals:
                hit_rates[trace] = round(statistics.mean(vals), 4)
            else:
                hit_rates[trace] = None
        series.append(
            {
                "policy": display,
                "internal_policy": internal,
                "order": order,
                "hit_rates": hit_rates,
            }
        )
    return {
        "kind": "grouped_bar_matrix",
        "deferred_scope": True,
        "caveat": "Multitrace DEFERRED: these are window-limited (first-500-records) values; most traces are read-only or write-only in that window, so per-trace differentiation is only meaningful for NWChem-64/Chombo/ParaDiS. Do not use in the paper unless re-collected under trace-continuity.",
        "caption": "Per-trace hit rates (seed 42, window-limited)",
        "traces": all_traces,
        "series": series,
    }


def build_figures_data(aggregates: Dict[str, Any], source_path: Path) -> Dict[str, Any]:
    """Build the complete figures_data.json structure."""
    runs = aggregates.get("runs", [])
    warnings: List[str] = []

    main_results = _build_main_results(runs, warnings)
    noise_robustness = _build_noise_robustness(runs, warnings)
    per_tier_hits = _build_per_tier_hits(runs, warnings)
    traces = _build_traces(runs, warnings)

    data = {
        "meta": {
            "description": "Viz-ready data for IEEE paper figures: RL multi-tier cache replacement (eris)",
            "generated_by": "scripts/make_figures_data.py",
            "source_aggregates": str(source_path),
            "environment": "env-semantics v2: operation forced from trace record; write reward neutral (0.0); single-copy placement; HIT = read served from cache tiers T0-T2 (RAM/NVMe/SSD)",
            "trace": TRACE_NAME,
            "cache_fraction": CACHE_FRACTION,
            "seeds": SEEDS,
            "n_seeds": len(SEEDS),
            "noise_levels": NOISE_LEVELS,
            "tier_labels": TIER_LABELS,
            "num_cache_tiers": NUM_CACHE_TIERS,
            "disclosures": DISCLOSURES,
            "generated_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "warnings": warnings,
        },
        "figures": {
            "main_results": main_results,
            "noise_robustness": noise_robustness,
            "per_tier_hits": per_tier_hits,
            "traces": traces,
        },
    }
    return data


def main() -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Reshape parse_logs.py aggregates into figures_data.json."
    )
    parser.add_argument(
        "--aggregates",
        type=Path,
        default=Path("results/from-logs/aggregates.json"),
        help="Path to aggregates.json produced by parse_logs.py",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results/from-logs/figures_data.json"),
        help="Destination path for figures_data.json",
    )
    args = parser.parse_args()

    aggregates = _load_aggregates(args.aggregates)
    data = build_figures_data(aggregates, args.aggregates)

    out_path = args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)
        fh.write("\n")

    # Summary to stdout.
    figures = data["figures"]
    print(f"Wrote {out_path}")
    print(f"figures blocks: {len(figures)}")
    for key, block in figures.items():
        print(f"  {key}: {len(block.get('series', []))} series")
    print("main_results means:")
    for s in figures["main_results"]["series"]:
        print(f"  {s['policy']}: mean={s['mean']} n={s['n']}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
