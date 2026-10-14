# IEEE figure style config — edit values here; no need to touch make_figures.py.
"""Central IEEE-style matplotlib configuration for eris paper figures."""

from pathlib import Path
from typing import Any, Dict, Optional

import matplotlib.font_manager as fm
from matplotlib import rcParams


CONFIG: Dict[str, Any] = {
    # Fonts — IEEE requires serif; candidates tried in order, first available wins
    "font": {
        "family": "serif",
        "serif_candidates": [
            "Times New Roman",
            "STIXGeneral",
            "Nimbus Roman",
            "DejaVu Serif",
        ],
        "mathtext_fontset": "stix",
    },
    # Point sizes (IEEE camera-ready figures typically 7-8pt text)
    "sizes": {
        "base": 8,
        "axis_label": 8,
        "tick": 7,
        "panel_label": 8,
        "legend": 6.5,
    },
    # IEEE page geometry (inches)
    "page": {"single_col_in": 3.5, "double_col_in": 7.16},
    # Per-figure sizes [width_in, height_in]
    "figures": {
        "main": [3.5, 2.4],
        "noise": [3.5, 2.2],
        "tier": [3.5, 2.6],
        "combined": [7.16, 2.3],
    },
    "output": {
        "dir": "results/figures",
        "formats": ["pdf", "png"],
        "png_dpi": 600,
    },
    # Okabe-Ito colorblind-safe palette, keyed by internal_policy
    "policy_colors": {
        "metis-v2": "#0072B2",
        "dqn": "#E69F00",
        "catcher": "#009E73",
        "bandit": "#CC79A7",
        "lru": "#999999",
        "rlcm": "#D55E00",
        "cacheus": "#56B4E9",
    },
    "policy_markers": {
        "metis-v2": "o",
        "dqn": "s",
        "catcher": "^",
        "bandit": "D",
        "lru": "v",
        "rlcm": "P",
        "cacheus": "X",
    },
    # Tier stack: hot RAM -> cold PFS (diverging RdBu-like), then the miss remainder
    "tier_colors": ["#B2182B", "#EF8A62", "#F4A582", "#92C5DE", "#2166AC"],
    "miss_color": "#DDDDDD",
    "scatter": {
        "color": "#333333",
        "size": 6,
        "alpha": 0.75,
        "jitter": [-0.06, -0.03, 0.0, 0.03, 0.06],
    },
    "errorbar": {"capsize": 2.0, "elinewidth": 0.8, "ecolor": "black"},
    "bar": {"width": 0.62, "edge_color": "black", "edge_width": 0.5},
    "grid": {"on": True, "axis": "y", "alpha": 0.3, "linewidth": 0.4},
    "legend": {
        "frameon": False,
        "noise_loc": "lower right",
        "noise_ncol": 2,
        "tier_loc": "outside lower center",
        "tier_ncol": 3,
    },
    "xtick_rotation": 20,
    "combined": {"enabled": True, "wspace": 0.30},
}


def _available_serif_fonts(candidates):
    """Return candidates that matplotlib can actually resolve."""
    available = []
    for name in candidates:
        try:
            # findfont raises ValueError if the family cannot be resolved.
            fm.findfont(name, fallback_to_default=False)
            available.append(name)
        except (ValueError, RuntimeError):
            continue
    return available


def apply_style(cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Apply IEEE-style rcParams and return the configuration used.

    Args:
        cfg: Style configuration dictionary. If None, the module-level CONFIG is used.

    Returns:
        The configuration dictionary that was applied.
    """
    style = cfg if cfg is not None else CONFIG

    font_cfg = style["font"]
    size_cfg = style["sizes"]

    candidates = font_cfg["serif_candidates"]
    available = _available_serif_fonts(candidates)
    serif_list = available if available else candidates

    rcParams["font.family"] = font_cfg["family"]
    rcParams["font.serif"] = serif_list
    rcParams["mathtext.fontset"] = font_cfg["mathtext_fontset"]

    rcParams["font.size"] = size_cfg["base"]
    rcParams["axes.labelsize"] = size_cfg["axis_label"]
    rcParams["xtick.labelsize"] = size_cfg["tick"]
    rcParams["ytick.labelsize"] = size_cfg["tick"]
    rcParams["legend.fontsize"] = size_cfg["legend"]

    rcParams["axes.linewidth"] = 0.6
    rcParams["xtick.major.size"] = 2.5
    rcParams["ytick.major.size"] = 2.5
    rcParams["lines.linewidth"] = 1.1
    rcParams["savefig.bbox"] = "tight"
    rcParams["pdf.fonttype"] = 42
    rcParams["ps.fonttype"] = 42

    return style


if __name__ == "__main__":
    applied = apply_style()
    print(f"Applied IEEE style; output dir: {Path(applied['output']['dir']).resolve()}")
