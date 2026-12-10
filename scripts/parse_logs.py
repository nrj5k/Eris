#!/usr/bin/env python3
"""Parse CUDA experiment logs into train_model-compatible JSONs and aggregate tables."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
import sys
from pathlib import Path
from typing import Any, cast

# Label priority for identity dedup (higher index = higher priority).
LABEL_PRIORITY = {
    "baseline_lru": 0,
    "multitrace": 1,
    "hitrates": 2,
    "noise": 3,
    "seed": 4,
}

KNOWN_LABELS = {"seed", "noise", "hitrates", "multitrace", "baseline_lru"}
KNOWN_POLICIES = {"metis-v2", "dqn", "catcher", "bandit", "lru", "metis", "rlcm", "cacheus"}

# Two-sided 95% t-distribution critical values for small samples (df = n-1).
# For df >= 10 the normal approximation z=1.96 is adequate.
_T_975 = {
    1: 12.706,
    2: 4.303,
    3: 3.182,
    4: 2.776,
    5: 2.571,
    6: 2.447,
    7: 2.365,
    8: 2.306,
    9: 2.262,
}


def _t_ci_multiplier(n: int) -> float:
    """Return the 95% CI multiplier for a sample of size n (df = n-1)."""
    df = n - 1
    if df < 1:
        return 0.0  # n=1: single observation, std=0, CI is 0 by definition
    if df >= 10:
        return 1.96
    return _T_975[df]


def _split_right_suffix(stem: str, marker: str, pattern: str) -> tuple[str, Any] | None:
    """Return (remaining, value) if stem ends with marker<value> matching pattern."""
    if marker not in stem:
        return None
    prefix, _, part = stem.rpartition(marker)
    match = re.match(pattern, part)
    if not match:
        return None
    try:
        value = float(match.group(1)) if "." in match.group(1) else int(match.group(1))
    except ValueError:
        return None
    return prefix, value


def parse_filename(path: Path) -> dict[str, Any] | None:
    """Parse a log filename from the right (fixed fields) toward the left."""
    name = path.stem

    frac_split = _split_right_suffix(name, "_frac", r"([0-9.]+)$")
    cache_fraction = frac_split[1] if frac_split else None
    if frac_split:
        name = frac_split[0]

    noise_split = _split_right_suffix(name, "_noise", r"([0-9.]+)$")
    if noise_split is None:
        return None
    noise_std = noise_split[1]
    name = noise_split[0]

    seed_split = _split_right_suffix(name, "_seed", r"(\d+)$")
    if seed_split is None:
        return None
    seed = seed_split[1]
    name = seed_split[0]

    # name is now {label}_{policy}_{trace}. Try known labels first (longest first).
    for label in sorted(KNOWN_LABELS, key=lambda s: -len(s)):
        if name.startswith(label + "_"):
            rest = name[len(label) + 1 :]
            for policy in sorted(KNOWN_POLICIES, key=lambda s: -len(s)):
                if rest.startswith(policy + "_"):
                    trace = rest[len(policy) + 1 :]
                    return {
                        "label": label,
                        "policy": policy,
                        "trace": trace,
                        "seed": seed,
                        "noise_std": noise_std,
                        "cache_fraction": cache_fraction,
                    }
            # If no known policy matched but label did, fallback: first underscore.
            parts = rest.split("_", 1)
            if len(parts) == 2:
                return {
                    "label": label,
                    "policy": parts[0],
                    "trace": parts[1],
                    "seed": seed,
                    "noise_std": noise_std,
                    "cache_fraction": cache_fraction,
                }

    # Fallback: split name as label_policy_trace.
    parts = name.split("_", 2)
    if len(parts) < 3:
        return None
    label, policy, trace = parts
    return {
        "label": label,
        "policy": policy,
        "trace": trace,
        "seed": seed,
        "noise_std": noise_std,
        "cache_fraction": cache_fraction,
    }


TIER_HIT_RE = re.compile(r"\[TIER-STATS\] Tier (\d) hit share: ([0-9.eE+-]+)")
TIER_WRITE_RE = re.compile(r"\[TIER-USAGE\] Tier (\d): writes=(\d+)")
TOTAL_READS_RE = re.compile(r"\[TIER-STATS\] total_reads: (\d+)")
CACHE_HIT_RATE_RE = re.compile(
    r"\[TIER-STATS\] cache_hit_rate \(T0-T2\): ([0-9.eE+-]+)"
)
BACKEND_FRAC_RE = re.compile(
    r"\[TIER-STATS\] backend_fraction \(T3-T4 \+ not_found\): ([0-9.eE+-]+)"
)
NOT_FOUND_RE = re.compile(r"\[TIER-STATS\] not_found_reads: (\d+)")
CACHE_CONFIG_RE = re.compile(
    r"\[CACHE-CONFIG\] dataset_size=(\d+) bytes, cache_capacity=(\d+) bytes "
    r"\(([0-9.eE+-]+)% working set\), cache_fraction=([0-9.eE+-]+)"
)
CACHE_CONFIG_NO_FRAC_RE = re.compile(
    r"\[CACHE-CONFIG\] dataset_size=(\d+) bytes, cache_capacity=(\d+) bytes "
    r"\(([0-9.eE+-]+)% working set\)"
)
AVG_REWARD_RE = re.compile(r"Average reward: ([-0-9.eE+-]+)")
FINAL_LOSS_RE = re.compile(r"Final loss: ([-0-9.eE+-]+)")
TOTAL_EPISODES_RE = re.compile(r"Total episodes: (\d+)")
TOTAL_STEPS_RE = re.compile(r"Total steps: (\d+)")
COORDINATOR_STEPS_RE = re.compile(r"Episodes: \d+ \| Steps: (\d+)")
COORDINATOR_REWARD_RE = re.compile(
    r"Episodes: \d+ \| Steps: \d+ \| Avg Reward: ([-0-9.eE+-]+)"
)
COORDINATOR_LOSS_RE = re.compile(
    r"Episodes: \d+ \| Steps: \d+ \| Avg Reward: [-0-9.eE+-]+ \| Final Loss: ([-0-9.eE+-]+)"
)
ELAPSED_RE = re.compile(r"Elapsed time: ([0-9.eE+-]+)s")
THROUGHPUT_RE = re.compile(r"Throughput: ([0-9.eE+-]+) steps/sec")
TRAIN_METHOD_RE = re.compile(r"\[TRAIN-METHOD\] (coordinator|light-loop)")


def safe_float(value: Any) -> float | None:
    """Convert a value to float, returning None on failure."""
    if value is None:
        return None
    try:
        return float(value)
    except (ValueError, TypeError):
        return None


def safe_int(value: Any) -> int | None:
    """Convert a value to int, returning None on failure."""
    if value is None:
        return None
    try:
        return int(value)
    except (ValueError, TypeError):
        return None


def parse_log_file(path: Path, source_dir: Path) -> dict[str, Any]:
    """Parse a single log file into a result dict."""
    identity = parse_filename(path)
    if identity is None:
        raise ValueError(f"Unparseable filename: {path.name}")

    text = path.read_text(encoding="utf-8", errors="replace")

    # Validate: must have total_reads and no panic and be complete.
    if "panicked" in text.lower() or "Training thread panicked" in text:
        raise ValueError("panicked")
    if "Training complete" not in text and "Training Complete" not in text:
        raise ValueError("incomplete (no Training complete)")
    if not TOTAL_READS_RE.search(text):
        raise ValueError("incomplete (no total_reads)")

    per_tier_hit_shares: list[float | None] = [None] * 5
    for match in TIER_HIT_RE.finditer(text):
        tier = int(match.group(1))
        if 0 <= tier <= 4:
            per_tier_hit_shares[tier] = safe_float(match.group(2))

    tier_write_counts: list[int | None] = [None] * 5
    for match in TIER_WRITE_RE.finditer(text):
        tier = int(match.group(1))
        if 0 <= tier <= 4:
            tier_write_counts[tier] = safe_int(match.group(2))

    # Coordinator summary line values (earlier in VecEnv runs).
    coord_reward: float | None = None
    coord_loss: float | None = None
    for match in COORDINATOR_REWARD_RE.finditer(text):
        coord_reward = safe_float(match.group(1))
    for match in COORDINATOR_LOSS_RE.finditer(text):
        coord_loss = safe_float(match.group(1))

    # Final block values: take the LAST occurrence for scalar fields.
    avg_reward: float | None = None
    for match in AVG_REWARD_RE.finditer(text):
        avg_reward = safe_float(match.group(1))

    final_loss: float | None = None
    for match in FINAL_LOSS_RE.finditer(text):
        final_loss = safe_float(match.group(1))
    if final_loss is None:
        final_loss = coord_loss

    episodes: int | None = None
    for match in TOTAL_EPISODES_RE.finditer(text):
        episodes = safe_int(match.group(1))

    total_steps: int | None = None
    for match in TOTAL_STEPS_RE.finditer(text):
        total_steps = safe_int(match.group(1))
    if total_steps is None:
        for match in COORDINATOR_STEPS_RE.finditer(text):
            total_steps = safe_int(match.group(1))

    elapsed_secs: float | None = None
    for match in ELAPSED_RE.finditer(text):
        elapsed_secs = safe_float(match.group(1))

    steps_per_second: float | None = None
    for match in THROUGHPUT_RE.finditer(text):
        steps_per_second = safe_float(match.group(1))

    total_reads_match = None
    for match in TOTAL_READS_RE.finditer(text):
        total_reads_match = match
    total_reads = safe_int(total_reads_match.group(1)) if total_reads_match else None

    cache_hit_rate_match = None
    for match in CACHE_HIT_RATE_RE.finditer(text):
        cache_hit_rate_match = match
    cache_hit_rate = (
        safe_float(cache_hit_rate_match.group(1)) if cache_hit_rate_match else None
    )

    backend_frac_match = None
    for match in BACKEND_FRAC_RE.finditer(text):
        backend_frac_match = match
    backend_fraction = (
        safe_float(backend_frac_match.group(1)) if backend_frac_match else None
    )

    not_found_match = None
    for match in NOT_FOUND_RE.finditer(text):
        not_found_match = match
    not_found_reads = safe_int(not_found_match.group(1)) if not_found_match else None

    dataset_size_bytes: float | None = None
    cache_capacity_bytes: float | None = None
    working_set_fraction: float | None = None
    cache_fraction: float | None = identity["cache_fraction"]

    # Use the LAST [CACHE-CONFIG] line that has cache_fraction; otherwise use the last line.
    last_config: re.Match[str] | None = None
    last_config_with_frac: re.Match[str] | None = None
    for match in CACHE_CONFIG_RE.finditer(text):
        last_config_with_frac = match
        last_config = match
    if last_config is None:
        for match in CACHE_CONFIG_NO_FRAC_RE.finditer(text):
            last_config = match

    if last_config is not None:
        dataset_size_bytes = safe_float(last_config.group(1))
        cache_capacity_bytes = safe_float(last_config.group(2))
        working_set_fraction = safe_float(last_config.group(3))
        if last_config is last_config_with_frac and cache_fraction is None:
            cache_fraction = safe_float(last_config.group(4))

    # LRU policy has no final_loss, but it does have avg_reward. Catchers etc may have no
    # avg_reward if the final block is missing; fall back to coordinator reward.
    if avg_reward is None and coord_reward is not None:
        avg_reward = coord_reward

    # Training method (era marker; None for pre-R6 logs that lack the line).
    training_method: str | None = None
    for match in TRAIN_METHOD_RE.finditer(text):
        training_method = match.group(1)

    result: dict[str, Any] = {
        "policy": identity["policy"],
        "trace": identity["trace"],
        "seed": identity["seed"],
        "noise_std": identity["noise_std"],
        "cache_fraction": cache_fraction,
        "label": identity["label"],
        "source_log": f"{source_dir.name}/{path.name}",
        "training_method": training_method,
        "total_reads": total_reads,
        "cache_hit_rate": cache_hit_rate,
        "per_tier_hit_shares": per_tier_hit_shares,
        "backend_fraction": backend_fraction,
        "not_found_reads": not_found_reads,
        "tier_write_counts": tier_write_counts,
        "avg_reward": avg_reward,
        "final_loss": final_loss,
        "episodes": episodes,
        "total_steps": total_steps,
        "elapsed_secs": elapsed_secs,
        "steps_per_second": steps_per_second,
        "dataset_size_bytes": dataset_size_bytes,
        "cache_capacity_bytes": cache_capacity_bytes,
        "working_set_fraction": working_set_fraction,
    }
    return result


def _json_filename(run: dict[str, Any]) -> str:
    """Create a train_model-compatible JSON filename for a parsed run."""
    frac = run["cache_fraction"]
    frac_part = f"_frac{frac}" if frac is not None else ""
    return f"{run['policy']}_{run['trace']}_seed{run['seed']}_noise{run['noise_std']:.2f}{frac_part}.json"


def _identity_key(run: dict[str, Any]) -> tuple[str, str, int, float, float | None]:
    """Logical run identity for dedup."""
    return (
        run["policy"],
        run["trace"],
        run["seed"],
        run["noise_std"],
        run["cache_fraction"],
    )


def _mean_std(values: list[float]) -> tuple[float, float, float]:
    """Return (mean, sample std, 95% CI half-width)."""
    n = len(values)
    mean = statistics.mean(values)
    std = statistics.stdev(values) if n > 1 else 0.0
    ci = _t_ci_multiplier(n) * std / math.sqrt(n) if n > 0 else 0.0
    return mean, std, ci


def _format_mean_std(mean: float, std: float) -> str:
    """Format mean±std to three decimal places."""
    return f"{mean:.3f}±{std:.3f}"


def main() -> int:
    """Entry point."""
    parser = argparse.ArgumentParser(description="Parse CUDA experiment logs.")
    parser.add_argument(
        "--logs",
        type=Path,
        action="append",
        help="Directory to scan for *.log (can be given multiple times).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results/from-logs"),
        help="Output directory for JSONs and aggregates.",
    )
    parser.add_argument(
        "--frac",
        type=float,
        default=None,
        help="Only keep runs whose parsed cache_fraction matches this value "
        "(e.g. 0.25). Files without a _frac suffix parse as cache_fraction=None "
        "and are kept only when --frac is not given.",
    )
    parser.add_argument(
        "--include-hitrates",
        action="store_true",
        help="Include files with the 'hitrates' label.",
    )
    parser.add_argument(
        "--allow-era-mixing",
        action="store_true",
        help="Downgrade era-mixing detection from a fatal error to a warning "
        "(records provenance and continues). Use only when you have verified "
        "that the mixed rows are safe to aggregate.",
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="Verbose skip reasons."
    )
    args = parser.parse_args()

    log_dirs: list[Path] = []
    if args.logs:
        log_dirs = args.logs
    else:
        defaults = [Path("logs-v2.1"), Path("logs-v2.2")]
        existing = [d for d in defaults if d.is_dir()]
        if existing:
            log_dirs = existing
        else:
            parser.error(
                "No --logs provided and default dirs logs-v2.1/logs-v2.2 do not exist."
            )

    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    # Clean stale per-run JSONs so a re-run never leaves renamed or obsolete files behind.
    for stale in out_dir.glob("*.json"):
        if stale.name != "aggregates.json":
            stale.unlink()

    parsed_files: list[tuple[Path, int, dict[str, Any]]] = []
    skipped_panicked = 0
    skipped_incomplete = 0
    skipped_unparseable = 0
    files_scanned = 0
    skipped_logs: list[dict[str, Any]] = []

    # deterministic directory order
    for dir_index, log_dir in enumerate(log_dirs):
        if not log_dir.is_dir():
            if args.verbose:
                print(f"Skipping missing directory: {log_dir}", file=sys.stderr)
            continue
        for log_path in sorted(log_dir.glob("*.log")):
            files_scanned += 1
            identity = parse_filename(log_path)
            if identity is None:
                skipped_unparseable += 1
                reason = "unparseable filename"
                skipped_logs.append(
                    {"file": f"{log_dir.name}/{log_path.name}", "reason": reason}
                )
                if args.verbose:
                    print(f"SKIP {log_path}: {reason}", file=sys.stderr)
                continue
            if args.frac is not None and identity["cache_fraction"] != args.frac:
                skipped_unparseable += 1
                reason = f"frac filter ({identity['cache_fraction']} != {args.frac})"
                skipped_logs.append(
                    {"file": f"{log_dir.name}/{log_path.name}", "reason": reason}
                )
                if args.verbose:
                    print(f"SKIP {log_path}: {reason}", file=sys.stderr)
                continue
            if identity["label"] == "hitrates" and not args.include_hitrates:
                skipped_unparseable += 1
                reason = "hitrates excluded"
                skipped_logs.append(
                    {"file": f"{log_dir.name}/{log_path.name}", "reason": reason}
                )
                if args.verbose:
                    print(f"SKIP {log_path}: {reason}", file=sys.stderr)
                continue
            try:
                run = parse_log_file(log_path, log_dir)
            except ValueError as exc:
                reason = str(exc)
                reason_lower = reason.lower()
                if "panicked" in reason_lower:
                    skipped_panicked += 1
                elif "incomplete" in reason_lower:
                    skipped_incomplete += 1
                else:
                    skipped_unparseable += 1
                skipped_logs.append(
                    {"file": f"{log_dir.name}/{log_path.name}", "reason": reason}
                )
                if args.verbose:
                    print(f"SKIP {log_path}: {exc}", file=sys.stderr)
                continue
            parsed_files.append((log_path, dir_index, run))

    # Identity dedup: label priority + later directory wins.
    best: dict[
        tuple[str, str, int, float, float | None], tuple[int, int, dict[str, Any]]
    ] = {}
    for log_path, dir_index, run in parsed_files:
        key = _identity_key(run)
        label_priority = LABEL_PRIORITY.get(run["label"], -1)
        current = best.get(key)
        if current is None:
            best[key] = (label_priority, dir_index, run)
        else:
            cur_priority, cur_dir, _ = current
            if (label_priority, dir_index) > (cur_priority, cur_dir):
                best[key] = (label_priority, dir_index, run)

    unique_runs = [run for (_, _, run) in best.values()]

    # Era-mixing guard (spirit-promotion, 2026-12-10): error by default per
    # EVALUATION_PROTOCOL §5; --allow-era-mixing downgrades to warning.
    method_mismatches = []
    methods_by_identity: dict[tuple[str, str, int, float, float | None], set[str]] = {}
    labels_by_identity: dict[tuple[str, str, int, float, float | None], set[str]] = {}
    for _, _, run in parsed_files:
        identity_key = _identity_key(run)
        method = run.get("training_method")
        if method is not None:
            methods_by_identity.setdefault(identity_key, set()).add(method)
        labels_by_identity.setdefault(identity_key, set()).add(run.get("label", "?"))
    for identity_key, methods in methods_by_identity.items():
        if len(methods) > 1:
            mismatch_info = {
                "identity": str(identity_key),
                "methods": sorted(methods),
                "labels": sorted(labels_by_identity.get(identity_key, [])),
                "runs": [
                    r.get("source_log", "?")
                    for _, _, r in parsed_files
                    if _identity_key(r) == identity_key
                ],
            }
            method_mismatches.append(mismatch_info)
            print(
                f"WARNING: era mixing detected for {identity_key}: "
                f"training methods {sorted(methods)} — check collection directories",
                file=sys.stderr,
            )

    if method_mismatches and not args.allow_era_mixing:
        # Caveat: rows from pre-marker eras have training_method=None, so this
        # guard cannot see them; the following list reports only what was detected.
        mismatch_summary = "; ".join(
            f"{mm['identity']} (methods {mm['methods']}, labels {mm['labels']})"
            for mm in method_mismatches
        )
        print(
            f"ERROR: era mixing guard blocked aggregation. Detected mismatches: "
            f"{mismatch_summary}. Rows from pre-marker eras are invisible to "
            f"this guard. Use --allow-era-mixing to acknowledge and continue.",
            file=sys.stderr,
        )
        return 1

    # Write per-run JSONs.
    for run in unique_runs:
        json_path = out_dir / _json_filename(run)
        json_path.write_text(json.dumps(run, indent=2), encoding="utf-8")

    # Build aggregates.
    aggregates: dict[str, Any] = {
        "files_scanned": files_scanned,
        "parsed_unique_runs": len(unique_runs),
        "skipped": {
            "panicked": skipped_panicked,
            "incomplete": skipped_incomplete,
            "unparseable": skipped_unparseable,
        },
        "runs": unique_runs,
        "provenance": {
            "training_method_mismatches": method_mismatches,
        },
    }

    # Table 1: seeds (label=seed, noise=0.0) grouped by (policy, trace)
    seed_runs = [
        r for r in unique_runs if r["label"] == "seed" and r["noise_std"] == 0.0
    ]
    seed_groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for run in seed_runs:
        group_key = (str(run["policy"]), str(run["trace"]))
        seed_groups.setdefault(group_key, []).append(run)

    seed_table: list[dict[str, Any]] = []
    for (policy, trace), group in sorted(seed_groups.items()):
        hit_rates = [
            r["cache_hit_rate"] for r in group if r["cache_hit_rate"] is not None
        ]
        rewards = [r["avg_reward"] for r in group if r["avg_reward"] is not None]
        row: dict[str, Any] = {
            "policy": policy,
            "trace": trace,
            "n": len(group),
        }
        if hit_rates:
            mean, std, ci = _mean_std(hit_rates)
            row["cache_hit_rate_mean"] = mean
            row["cache_hit_rate_std"] = std
            row["cache_hit_rate_ci95"] = ci
        if rewards:
            mean, std, ci = _mean_std(rewards)
            row["avg_reward_mean"] = mean
            row["avg_reward_std"] = std
            row["avg_reward_ci95"] = ci
        seed_table.append(row)

    # Add deterministic LRU row from baseline_lru if available; prefer NWChem trace.
    lru_candidates = [
        r
        for r in unique_runs
        if r["policy"] == "lru"
        and r["label"] in ("baseline_lru", "multitrace")
        and r["noise_std"] == 0.0
    ]
    lru_seed = next(
        (r for r in lru_candidates if r["trace"] == "NWChem-64_combined"),
        lru_candidates[0] if lru_candidates else None,
    )
    if lru_seed is not None:
        seed_table.append(
            {
                "policy": "lru",
                "trace": lru_seed["trace"],
                "n": 1,
                "cache_hit_rate_mean": lru_seed["cache_hit_rate"],
                "cache_hit_rate_std": 0.0,
                "cache_hit_rate_ci95": 0.0,
                "avg_reward_mean": lru_seed["avg_reward"],
                "avg_reward_std": 0.0,
                "avg_reward_ci95": 0.0,
                "note": "deterministic, n=1",
            }
        )

    aggregates["table_seeds"] = seed_table

    # Table 2: noise sweep for seed=42 on the NWChem trace (noise experiments are NWChem-only).
    noise_levels = [0.0, 0.05, 0.10, 0.20, 0.50]
    seed42_nwchem = [
        r for r in unique_runs if r["seed"] == 42 and r["trace"] == "NWChem-64_combined"
    ]
    noise_table: list[dict[str, Any]] = []
    policies = sorted({r["policy"] for r in seed42_nwchem})
    for policy in policies:
        by_noise: dict[float, dict[str, Any]] = {}
        for run in seed42_nwchem:
            if run["policy"] == policy:
                by_noise[run["noise_std"]] = run
        noise_row: dict[str, Any] = {"policy": policy}
        for level in noise_levels:
            level_run = by_noise.get(level)
            noise_row[f"noise_{level:.2f}"] = (
                level_run["cache_hit_rate"] if level_run else None
            )
        noise_table.append(noise_row)
    aggregates["table_noise"] = noise_table

    # Table 3: traces (multitrace + baseline_lru labels)
    trace_runs = [
        r for r in unique_runs if r["label"] in ("multitrace", "baseline_lru")
    ]
    trace_policies = sorted({str(r["policy"]) for r in trace_runs})
    trace_names = sorted({str(r["trace"]) for r in trace_runs})
    trace_matrix: dict[str, dict[str, float | None]] = {}
    for policy in trace_policies:
        trace_matrix[policy] = {}
        for trace in trace_names:
            trace_run = next(
                (
                    r
                    for r in trace_runs
                    if r["policy"] == policy and r["trace"] == trace
                ),
                None,
            )
            trace_matrix[policy][trace] = (
                cast(float | None, trace_run["cache_hit_rate"]) if trace_run else None
            )
    aggregates["table_traces"] = {
        "policies": trace_policies,
        "traces": trace_names,
        "matrix": trace_matrix,
    }

    aggregates["skipped_logs"] = skipped_logs

    # Write aggregates.json
    (out_dir / "aggregates.json").write_text(
        json.dumps(aggregates, indent=2), encoding="utf-8"
    )

    # Write summary.csv
    csv_path = out_dir / "summary.csv"
    if unique_runs:
        fieldnames = list(unique_runs[0].keys())
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for run in unique_runs:
                writer.writerow(run)

    # Write summary.md
    md_path = out_dir / "summary.md"
    md_lines: list[str] = ["# CUDA Experiment Log Summary\n", ""]
    md_lines.append(f"- Files scanned: {files_scanned}\n")
    md_lines.append(f"- Parsed unique runs: {len(unique_runs)}\n")
    md_lines.append(
        f"- Skipped: panicked={skipped_panicked}, incomplete={skipped_incomplete}, "
        f"unparseable={skipped_unparseable}\n"
    )
    md_lines.append("\n")

    # Table 1
    md_lines.append("## Table 1: Seed variation (noise=0.0)\n\n")
    md_lines.append(
        "Rows are grouped by policy and trace. Values are mean ± sample std (n) and "
        "95% CI half-width = t(0.975, df=n-1)·std/√n (t for df<10, else z=1.96).\n\n"
    )
    md_lines.append(
        "| Policy | Trace | n | Hit Rate | Hit Rate 95% CI | Avg Reward | Avg Reward 95% CI |\n"
    )
    md_lines.append("| --- | --- | --- | --- | --- | --- | --- |\n")
    for row in seed_table:
        note = row.get("note", "")
        hit_rate = _format_mean_std(
            row.get("cache_hit_rate_mean", 0.0), row.get("cache_hit_rate_std", 0.0)
        )
        hit_ci = f"±{row.get('cache_hit_rate_ci95', 0.0):.4f}"
        reward = _format_mean_std(
            row.get("avg_reward_mean", 0.0), row.get("avg_reward_std", 0.0)
        )
        reward_ci = f"±{row.get('avg_reward_ci95', 0.0):.2f}"
        md_lines.append(
            f"| {row['policy']} | {row['trace']} | {row['n']} | {hit_rate} | {hit_ci} | "
            f"{reward} | {reward_ci} | {note}\n"
        )
    md_lines.append("\n")

    # Table 2
    md_lines.append("## Table 2: Noise sweep (seed=42)\n\n")
    md_lines.append(
        "| Policy | noise=0.00 | noise=0.05 | noise=0.10 | noise=0.20 | noise=0.50 |\n"
    )
    md_lines.append("| --- | --- | --- | --- | --- | --- |\n")
    for row in noise_table:
        cells = [row["policy"]]
        for level in noise_levels:
            val = row.get(f"noise_{level:.2f}")
            cells.append(f"{val:.4f}" if val is not None else "-")
        md_lines.append("| " + " | ".join(cells) + " |\n")
    md_lines.append("\n")

    # Table 3
    md_lines.append("## Table 3: Per-trace hit rates (multitrace / baseline_lru)\n\n")
    header = ["Policy"] + trace_names
    md_lines.append("| " + " | ".join(header) + " |\n")
    md_lines.append("| " + " | ".join(["---"] * len(header)) + " |\n")
    display_policies = trace_policies.copy()
    if "lru" in display_policies:
        display_policies.remove("lru")
        display_policies.append("tiered-lru")
    for policy in display_policies:
        lookup = "lru" if policy == "tiered-lru" else policy
        cells = [policy]
        for trace in trace_names:
            val = trace_matrix[lookup].get(trace)
            cells.append(f"{val:.4f}" if val is not None else "-")
        md_lines.append("| " + " | ".join(cells) + " |\n")
    md_lines.append("\n")

    # Skipped logs
    md_lines.append("## Skipped logs\n\n")
    if skipped_logs:
        for entry in skipped_logs:
            md_lines.append(f"- `{entry['file']}` — {entry['reason']}\n")
    else:
        md_lines.append("No skipped logs.\n")
    md_lines.append("\n")

    md_path.write_text("".join(md_lines), encoding="utf-8")

    # Summary to stdout
    print(f"Scanned {files_scanned} log files.")
    print(f"Parsed {len(unique_runs)} unique runs.")
    print(
        f"Skipped: {skipped_panicked} panicked, {skipped_incomplete} incomplete, {skipped_unparseable} unparseable."
    )
    print(f"Output written to: {out_dir.resolve()}")

    if not unique_runs:
        print("ERROR: no valid logs found.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
