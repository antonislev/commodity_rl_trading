"""
Thesis figure style.

* One colour per model, fixed for the whole thesis (colour follows the
  model, never its rank).  Palette validated for colour-vision deficiency
  (adjacent CVD ΔE ≥ 9.1, OKLab×100).  Slots 3–5 are below 3:1 contrast on
  white, so lines are always direct-labelled or accompanied by a table.
* The two non-learning references are neutrals, so all 8 hues stay for
  learned/rule models: buy & hold mid grey (drawn underneath), the
  forecast-Kelly rule (v3 without PPO) dark grey.
* Hairline solid grid, no top/right spines, one y-axis per panel.
* Every figure is saved as vector PDF (for LaTeX) and 200-dpi PNG.
"""

from __future__ import annotations

import os
from typing import Dict, Optional, Sequence

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

# Fixed model → colour map.  Order = categorical slot order.
MODEL_COLORS: Dict[str, str] = {
    "skill_ppo":    "#2a78d6",   # slot 1 blue    — proposed method (Phase 3)
    "v3_naive":     "#eb6834",   # slot 2 orange
    "std_ppo":      "#1baf7a",   # slot 3 aqua
    "vol_momentum": "#eda100",   # slot 4 yellow
    "momentum":     "#e87ba4",   # slot 5 magenta
    "skill_sac":    "#008300",   # slot 6 green   — proposed method (Phase 3)
    "oof_ppo":      "#4a3aa7",   # slot 7 violet  — ablation (Phase 3)
    "tsmom_12m":    "#e34948",   # slot 8 red     — classic futures benchmark (MOP 2012)
    "kelly_rule":   "#52514e",   # dark neutral — no-learning reference (v3 minus PPO)
    "buy_hold":     "#8a8984",   # neutral reference
    "bh_voltarget": "#b9b8b3",   # light neutral — vol-managed buy & hold
    "carry_rule":   "#9c5a14",   # brown — term-structure carry rule (real EIA curve)
    # sim-to-real agents (one blue family; only ever plotted with carry, B&H, TSMOM)
    "sim2real_sac": "#1c5cab",   # dark blue
    "sim2real_ppo": "#5fa0ea",   # light blue (direct-labelled: < 3:1 contrast)
    "sim2real_ens": "#3a7ccb",   # mid blue, drawn dashed
}
MODEL_LABELS: Dict[str, str] = {
    "skill_ppo": "Skill-calibrated PPO", "skill_sac": "Skill-calibrated SAC",
    "oof_ppo": "OOF-forecast PPO", "tsmom_12m": "TSMOM (12M)",
    "v3_naive": "v3 hybrid PPO", "std_ppo": "Standard PPO",
    "vol_momentum": "Vol-targeted momentum", "momentum": "Momentum (1M)",
    "kelly_rule": "Forecast-Kelly rule (no RL)", "buy_hold": "Buy & hold",
    "bh_voltarget": "Vol-targeted buy & hold", "carry_rule": "Carry rule (F1/F2)",
    "sim2real_sac": "Sim-to-real SAC", "sim2real_ppo": "Sim-to-real PPO",
    "sim2real_ens": "Sim-to-real ensemble",
}

INK, INK_2, INK_3 = "#0b0b0b", "#52514e", "#8a8984"
GRID = "#e6e5e1"
SURFACE = "#ffffff"

# Diverging blue ↔ red with neutral grey midpoint (for Sharpe / differences)
DIVERGING = LinearSegmentedColormap.from_list(
    "thesis_div", ["#104281", "#3987e5", "#cde2fb", "#f0efec", "#f6c9c4", "#e34948", "#8f1d1d"])
# Sequential single hue (blue) for magnitudes
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "thesis_seq", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])


def color(model: str) -> str:
    return MODEL_COLORS.get(model, INK_2)


def label(model: str) -> str:
    return MODEL_LABELS.get(model, model)


def apply_style() -> None:
    mpl.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.family": "DejaVu Sans", "font.size": 9.5,
        "axes.titlesize": 11, "axes.titleweight": "semibold", "axes.titlelocation": "left",
        "axes.labelsize": 9.5, "axes.labelcolor": INK_2, "axes.edgecolor": GRID,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
        "axes.axisbelow": True,
        "xtick.color": INK_2, "ytick.color": INK_2, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "xtick.major.size": 0, "ytick.major.size": 0,
        "lines.linewidth": 1.6, "lines.solid_capstyle": "round",
        "legend.frameon": False, "legend.fontsize": 8.5,
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
        "pdf.fonttype": 42,
    })


def save(fig, name: str, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"{name}.{ext}"))


def end_labels(ax, series: Dict[str, "np.ndarray"], x_end, min_gap: Optional[float] = None,
               fmt: str = "{label}") -> None:
    """Direct-label line ends in ink, nudging labels apart so they never
    collide; a coloured dot at the true end value carries identity."""
    import matplotlib.dates as mdates
    items = sorted(((float(v[-1]), k) for k, v in series.items()), key=lambda t: t[0])
    if not items:
        return
    x = mdates.date2num(x_end) if not isinstance(x_end, (int, float, np.floating)) else float(x_end)
    lo, hi = ax.get_ylim()
    x0, x1 = ax.get_xlim()
    gap = min_gap if min_gap is not None else (hi - lo) * 0.045
    ys = []
    for y, _ in items:
        ys.append(max(y, ys[-1] + gap) if ys else y)
    shift = max(ys[-1] - hi + gap * 0.5, 0.0)          # keep the stack inside the axes
    dx = (x1 - x0) * 0.012
    for (y0, k), y in zip(items, ys):
        ax.plot([x], [y0], "o", ms=4, color=color(k), clip_on=False, zorder=5)
        ax.annotate(fmt.format(label=label(k), value=y0), xy=(x, y0), xytext=(x + dx, y - shift),
                    va="center", ha="left", fontsize=8.5, color=INK, annotation_clip=False,
                    arrowprops=dict(arrowstyle="-", color=INK_3, lw=0.5, shrinkA=0, shrinkB=1))
