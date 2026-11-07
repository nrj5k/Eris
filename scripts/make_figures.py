#!/usr/bin/env python3
"""Render IEEE paper figures from figures_data.json using figure_style.py."""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    import matplotlib
    import matplotlib.pyplot as plt
    import numpy as np
except ImportError as exc:  # pragma: no cover - environment sanity path
    print("pip3 install matplotlib")
    sys.exit(1)

# Allow importing sibling figure_style.py when run from repo root.
_SCRIPT_DIR = Path(__file__).parent
sys.path.insert(0, str(_SCRIPT_DIR))
from figure_style import apply_style, CONFIG  # noqa: E402


def _clean_output_dir(out_dir: Path, names: Optional[List[str]] = None) -> None:
    """Remove stale outputs for the figures THIS run regenerates (review WP-4.3).

    Previously every fig_* file was deleted unconditionally, so
    `--only main` silently destroyed fig_noise_robustness.*, fig_per_tier_hits.*
    and fig_combined.*. With `names`, only those figures' stale files go.
    """
    if not out_dir.exists():
        out_dir.mkdir(parents=True, exist_ok=True)
        return
    if names is None:
        # Legacy behavior: clean everything (kept for the "all" default).
        patterns = ["fig_*"]
    else:
        patterns = [f"fig_{name}" for name in names]
    for pattern in patterns:
        for fmt in ("pdf", "png"):
            for stale in out_dir.glob(f"{pattern}.{fmt}"):
                stale.unlink()


def _save_figure(fig: matplotlib.figure.Figure, base_name: str, cfg: Dict[str, Any]) -> List[Path]:
    """Save a figure in every configured format and return the paths written."""
    out_dir = Path(cfg["output"]["dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: List[Path] = []
    for fmt in cfg["output"]["formats"]:
        path = out_dir / f"{base_name}.{fmt}"
        kwargs: Dict[str, Any] = {}
        if fmt == "png":
            kwargs["dpi"] = cfg["output"]["png_dpi"]
        fig.savefig(path, format=fmt, **kwargs)
        paths.append(path)
    return paths


def plot_main(fig: matplotlib.figure.Figure, ax: matplotlib.axes.Axes, block: Dict[str, Any], cfg: Dict[str, Any]) -> None:
    """Bar chart with 95% CI error bars and jittered raw-value scatter."""
    series = block["series"]
    policy_colors = cfg["policy_colors"]
    bar_cfg = cfg["bar"]
    error_cfg = cfg["errorbar"]
    scatter_cfg = cfg["scatter"]

    # Skip policies with no data instead of crashing (review WP-4.3):
    # make_figures_data preserves missing seeds as None; a raw TypeError
    # here gave no hint of WHICH policy was missing.
    missing = [s["policy"] for s in series if s.get("mean") is None]
    if missing:
        print(f"WARNING: skipping policies with no data in main_results: {missing}")
    series = [s for s in series if s.get("mean") is not None]
    if not series:
        print("WARNING: main_results has no data at all — figure will be empty")

    xs = np.arange(len(series))
    means = [s["mean"] for s in series]
    labels = [s["policy"] for s in series]

    bar_width = bar_cfg["width"]
    colors = [policy_colors.get(s["internal_policy"], "#666666") for s in series]

    # Error bars use ci95; skip when deterministic, ci95 is null/0.
    errors: List[Optional[float]] = []
    for s in series:
        if s.get("deterministic", False):
            errors.append(None)
        else:
            ci = s.get("ci95")
            errors.append(float(ci) if ci not in (None, 0.0) else None)

    ax.bar(
        xs,
        means,
        width=bar_width,
        color=colors,
        edgecolor=bar_cfg["edge_color"],
        linewidth=bar_cfg["edge_width"],
        zorder=2,
    )

    for x, mean, err in zip(xs, means, errors):
        if err is None:
            continue
        ax.errorbar(
            x,
            mean,
            yerr=err,
            fmt="none",
            ecolor=error_cfg["ecolor"],
            capsize=error_cfg["capsize"],
            elinewidth=error_cfg["elinewidth"],
            zorder=3,
        )

    # Scatter raw values.
    jitter = scatter_cfg["jitter"]
    jitter_count = len(jitter)
    for i, s in enumerate(series):
        values = s.get("values", [])
        for j, val in enumerate(values):
            offset = jitter[j % jitter_count]
            ax.scatter(
                i + offset,
                val,
                color=scatter_cfg["color"],
                s=scatter_cfg["size"],
                alpha=scatter_cfg["alpha"],
                zorder=4,
            )

    ax.set_xticks(xs)
    ax.set_xticklabels(labels, rotation=cfg["xtick_rotation"], ha="right")
    if block.get("xlabel"):
        ax.set_xlabel(block["xlabel"])
    if block.get("ylabel"):
        ax.set_ylabel(block["ylabel"])

    upper = max(mean + (err or 0.0) for mean, err in zip(means, errors)) * 1.25
    ax.set_ylim(0, max(upper, 0.05))

    if cfg["grid"]["on"] and cfg["grid"]["axis"] in ("y", "both"):
        ax.grid(
            axis="y",
            alpha=cfg["grid"]["alpha"],
            linewidth=cfg["grid"]["linewidth"],
            zorder=0,
        )


def plot_noise(fig: matplotlib.figure.Figure, ax: matplotlib.axes.Axes, block: Dict[str, Any], cfg: Dict[str, Any]) -> None:
    """Multi-line plot of hit rate versus reward-noise sigma."""
    series = block["series"]
    x_values = block["x_values"]
    policy_colors = cfg["policy_colors"]
    policy_markers = cfg["policy_markers"]

    for s in series:
        points = s.get("points", [])
        xs = []
        ys = []
        for xv, yv in zip(x_values, points):
            if yv is not None:
                xs.append(xv)
                ys.append(yv)
        color = policy_colors.get(s["internal_policy"], "#666666")
        marker = policy_markers.get(s["internal_policy"], "o")
        ax.plot(
            xs,
            ys,
            marker=marker,
            markersize=3.5,
            linewidth=1.1,
            color=color,
            label=s["policy"],
            zorder=2,
        )

    ax.set_xlabel(block.get("xlabel", "Reward noise σ (ms)"))
    if block.get("ylabel"):
        ax.set_ylabel(block["ylabel"])

    legend_cfg = cfg["legend"]
    ax.legend(
        frameon=legend_cfg["frameon"],
        loc=legend_cfg["noise_loc"],
        ncol=legend_cfg["noise_ncol"],
        fontsize=cfg["sizes"]["legend"],
    )

    if cfg["grid"]["on"] and cfg["grid"]["axis"] in ("y", "both"):
        ax.grid(
            axis="y",
            alpha=cfg["grid"]["alpha"],
            linewidth=cfg["grid"]["linewidth"],
            zorder=0,
        )


def plot_tier(fig: matplotlib.figure.Figure, ax: matplotlib.axes.Axes, block: Dict[str, Any], cfg: Dict[str, Any]) -> None:
    """Stacked bar chart of per-tier hit shares with a miss remainder."""
    series = block["series"]
    tiers = block["tiers"]
    tier_colors = cfg["tier_colors"]
    miss_color = cfg["miss_color"]
    bar_cfg = cfg["bar"]

    # A policy with no data carries shares=None OR a list of Nones (the
    # old era's figures_data used [None]*len(tiers) for RLCM/CACHEUS; a
    # None ELEMENT breaks the stacked-bar arithmetic just the same).
    def _has_tier_data(s: Dict[str, Any]) -> bool:
        shares = s.get("shares")
        return shares is not None and len(shares) > 0 and all(v is not None for v in shares)

    missing = [s["policy"] for s in series if not _has_tier_data(s)]
    if missing:
        print(f"WARNING: skipping policies with no data in per_tier_hits: {missing}")
    series = [s for s in series if _has_tier_data(s)]
    if not series:
        print("WARNING: per_tier_hits has no data at all — figure will be empty")

    n = len(series)
    xs = np.arange(n)
    width = bar_cfg["width"]

    # shares[i][tier] -> per-series share.
    shares = [s["shares"] for s in series]
    n_tiers = len(tiers)
    bottom = np.zeros(n)

    for tier_idx in range(n_tiers):
        values = np.array([shares[i][tier_idx] for i in range(n)])
        ax.bar(
            xs,
            values,
            width=width,
            bottom=bottom,
            color=tier_colors[tier_idx],
            edgecolor=bar_cfg["edge_color"],
            linewidth=bar_cfg["edge_width"],
            label=tiers[tier_idx],
            zorder=2,
        )
        bottom += values

    miss = np.array([max(0.0, 1.0 - sum(shares[i])) for i in range(n)])
    ax.bar(
        xs,
        miss,
        width=width,
        bottom=bottom,
        color=miss_color,
        edgecolor=bar_cfg["edge_color"],
        linewidth=bar_cfg["edge_width"],
        label="Miss (not found)",
        zorder=2,
    )

    labels = [s["policy"] for s in series]
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, rotation=cfg["xtick_rotation"], ha="right")
    if block.get("xlabel"):
        ax.set_xlabel(block["xlabel"])
    if block.get("ylabel"):
        ax.set_ylabel(block["ylabel"])
    ax.set_ylim(0, 1.0)

    handles, labels = ax.get_legend_handles_labels()
    legend_cfg = cfg["legend"]
    # Figure-level legend: constrained_layout reserves space for it below the
    # axes automatically (loc="outside ..."), so it can never overlap the
    # y-axis regardless of label widths — no manual offsets.
    fig.legend(
        handles=handles,
        loc="outside lower center",
        ncol=legend_cfg["tier_ncol"],
        frameon=legend_cfg["frameon"],
        fontsize=cfg["sizes"]["legend"],
        handlelength=1.0,
        columnspacing=0.9,
        handletextpad=0.4,
    )

    if cfg["grid"]["on"] and cfg["grid"]["axis"] in ("y", "both"):
        ax.grid(
            axis="y",
            alpha=cfg["grid"]["alpha"],
            linewidth=cfg["grid"]["linewidth"],
            zorder=0,
        )


def plot_combined(
    fig: matplotlib.figure.Figure,
    axes: Tuple[matplotlib.axes.Axes, matplotlib.axes.Axes, matplotlib.axes.Axes],
    blocks: Dict[str, Dict[str, Any]],
    cfg: Dict[str, Any],
) -> None:
    """Render the 1×3 combined figure using the three single-panel plotters."""
    ax_main, ax_noise, ax_tier = axes
    plot_main(fig, ax_main, blocks["main_results"], cfg)
    plot_noise(fig, ax_noise, blocks["noise_robustness"], cfg)
    plot_tier(fig, ax_tier, blocks["per_tier_hits"], cfg)

    panel_size = cfg["sizes"]["panel_label"]
    for ax, label in zip(axes, ("(a)", "(b)", "(c)")):
        ax.text(
            -0.15,
            1.05,
            label,
            transform=ax.transAxes,
            fontweight="bold",
            fontsize=panel_size,
            va="top",
            ha="left",
        )


def _build_single_figure(
    plot_fn,
    block: Dict[str, Any],
    cfg: Dict[str, Any],
    figsize: List[float],
) -> Tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]:
    """Create a single-panel figure and return (fig, ax)."""
    fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    plot_fn(fig, ax, block, cfg)
    return fig, ax


def main(argv: Optional[List[str]] = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Render eris paper figures.")
    parser.add_argument(
        "--data",
        type=str,
        default="results/from-logs/figures_data.json",
        help="Path to figures_data.json",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Override output directory from figure_style.py",
    )
    parser.add_argument(
        "--only",
        type=str,
        choices=["all", "main", "noise", "tier", "combined"],
        default="all",
        help="Render only a single figure",
    )
    args = parser.parse_args(argv)

    data_path = Path(args.data)
    if not data_path.is_file():
        print("Run scripts/parse_logs.py and scripts/make_figures_data.py first")
        return 1

    with data_path.open("r", encoding="utf-8") as fh:
        payload: Dict[str, Any] = json.load(fh)

    cfg = apply_style()
    if args.out_dir is not None:
        cfg["output"]["dir"] = args.out_dir
    out_dir = Path(cfg["output"]["dir"])
    figures = payload.get("figures", {})
    only = args.only

    # Clean only what this run regenerates (review WP-4.3).
    if only == "all":
        _clean_output_dir(out_dir)
    else:
        name_for = {
            "main": "main_results",
            "noise": "noise_robustness",
            "tier": "per_tier_hits",
            "combined": "combined",
        }
        _clean_output_dir(out_dir, [name_for[only]])

    if only in ("all", "main"):
        block = figures["main_results"]
        fig, ax = _build_single_figure(plot_main, block, cfg, cfg["figures"]["main"])
        paths = _save_figure(fig, "fig_main_results", cfg)
        for path in paths:
            print(f"Saved {path} — {block['caption']}")
        plt.close(fig)

    if only in ("all", "noise"):
        block = figures["noise_robustness"]
        fig, ax = _build_single_figure(plot_noise, block, cfg, cfg["figures"]["noise"])
        paths = _save_figure(fig, "fig_noise_robustness", cfg)
        for path in paths:
            print(f"Saved {path} — {block['caption']}")
        plt.close(fig)

    if only in ("all", "tier"):
        block = figures["per_tier_hits"]
        fig, ax = _build_single_figure(plot_tier, block, cfg, cfg["figures"]["tier"])
        paths = _save_figure(fig, "fig_per_tier_hits", cfg)
        for path in paths:
            print(f"Saved {path} — {block['caption']}")
        plt.close(fig)

    if only in ("all", "combined"):
        if cfg["combined"]["enabled"]:
            fig, axes = plt.subplots(
                1,
                3,
                figsize=cfg["figures"]["combined"],
                constrained_layout=True,
            )
            plot_combined(fig, axes, figures, cfg)
            paths = _save_figure(fig, "fig_combined", cfg)
            for path in paths:
                print(
                    f"Saved {path} — "
                    "Combined: main results, noise robustness, per-tier hits"
                )
            plt.close(fig)

    traces = figures.get("traces")
    if traces:
        scope = traces.get("deferred_scope", False)
        print(
            f"Skipping traces figure (deferred_scope: {scope} "
            "window-limited data — see caveat)"
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
