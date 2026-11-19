"""
Plots generated from real run / experiment data (matplotlib, PNG).

Colours follow a validated categorical palette (slot order fixed: blue, orange,
aqua); text uses neutral inks; one y-axis per chart; thresholds are drawn as
neutral reference bands/lines with direct labels.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]
SURFACE, INK, INK2, GRID, BAND = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e0", "#d9d8d2"


def _style(ax, title: str, ylabel: str, xlabel: str = "Iteration", subtitle: str = ""):
    ax.set_facecolor(SURFACE)
    ax.figure.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", color=INK, fontsize=12, fontweight="bold", pad=22 if subtitle else 10)
    if subtitle:
        ax.text(0, 1.03, subtitle, transform=ax.transAxes, fontsize=9, color=INK2)
    ax.set_ylabel(ylabel, color=INK2, fontsize=10)
    ax.set_xlabel(xlabel, color=INK2, fontsize=10)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(BAND)
    ax.tick_params(colors=INK2, labelsize=9)


def _records(history) -> list[dict]:
    out = []
    for r in history:
        d = r if isinstance(r, dict) else r.model_dump()
        out.append(d)
    return out


def plot_history(history: Iterable, out_dir: Path, min_fun: float = 70.0, title_suffix: str = "") -> list[Path]:
    """Three charts across iterations: first-player share, Fun Score, game length."""
    recs = _records(history)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    its = [r["iteration"] for r in recs]
    invalid = [r["iteration"] for r in recs if not r["valid"]]
    paths = []

    def mark_invalid(ax, y):
        if invalid:
            ax.scatter(invalid, [y] * len(invalid), marker="x", s=60, color=INK2, zorder=3, linewidths=2)
            ax.annotate("rejected by\nRules Lawyer", (invalid[0], y), textcoords="offset points", xytext=(6, 6),
                        fontsize=8, color=INK2)

    # 1) first-player advantage
    fig, ax = plt.subplots(figsize=(7, 3.8))
    _style(ax, "First-player advantage across iterations", subtitle=title_suffix, ylabel="Player 1 win rate")
    ax.axhspan(0.45, 0.55, color=BAND, alpha=0.6, zorder=0)
    ax.text(max(its) + 0.25 if its else 1, 0.5, "balanced\n45-55%", va="center", fontsize=8, color=INK2)
    for key, label, color in (("first_player_share", "share of decisive games", SERIES[0]),
                              ("first_player_win_rate", "raw win rate", SERIES[1])):
        pts = [(r["iteration"], r[key]) for r in recs if r.get(key) is not None]
        if pts:
            ax.plot(*zip(*pts), marker="o", markersize=8, linewidth=2, color=color, label=label)
    mark_invalid(ax, 0.02)
    ax.set_ylim(0, 1)
    ax.set_xticks(its)
    if its:
        ax.set_xlim(min(its) - 0.3, max(its) + 0.9)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout()
    p = out_dir / "first_player_win_rate.png"
    fig.savefig(p, dpi=160)
    plt.close(fig)
    paths.append(p)

    # 2) fun score
    fig, ax = plt.subplots(figsize=(7, 3.8))
    _style(ax, "Fun Score across iterations", subtitle=title_suffix, ylabel="Fun Score (0-100)")
    ax.axhline(min_fun, color=INK2, linestyle="--", linewidth=1)
    ax.text(its[0] if its else 1, min_fun + 2, f"acceptance threshold {min_fun:.0f}", fontsize=8, color=INK2)
    pts = [(r["iteration"], r["fun_score"]) for r in recs if r.get("fun_score") is not None]
    if pts:
        ax.plot(*zip(*pts), marker="o", markersize=8, linewidth=2, color=SERIES[0])
        for x, y in pts:
            ax.annotate(f"{y:.0f}", (x, y), textcoords="offset points", xytext=(0, 8), ha="center",
                        fontsize=8, color=INK)
    mark_invalid(ax, 2)
    ax.set_ylim(0, 100)
    ax.set_xticks(its)
    fig.tight_layout()
    p = out_dir / "fun_score.png"
    fig.savefig(p, dpi=160)
    plt.close(fig)
    paths.append(p)

    # 3) game length
    fig, ax = plt.subplots(figsize=(7, 3.8))
    _style(ax, "Average game length across iterations", subtitle=title_suffix, ylabel="Turns per game (MCTS self-play)")
    pts = [(r["iteration"], r["avg_turns"]) for r in recs if r.get("avg_turns") is not None]
    if pts:
        ax.plot(*zip(*pts), marker="o", markersize=8, linewidth=2, color=SERIES[0])
        for x, y in pts:
            ax.annotate(f"{y:.0f}", (x, y), textcoords="offset points", xytext=(0, 8), ha="center",
                        fontsize=8, color=INK)
    mark_invalid(ax, 0)
    ax.set_ylim(bottom=0)
    ax.set_xticks(its)
    fig.tight_layout()
    p = out_dir / "game_length.png"
    fig.savefig(p, dpi=160)
    plt.close(fig)
    paths.append(p)
    return paths


def plot_bars(labels: list[str], values: list[float], out_path: Path, title: str, xlabel: str,
              band: tuple[float, float] | None = None, line: float | None = None, fmt: str = "{:.0f}",
              xlim: tuple[float, float] | None = None) -> Path:
    """Horizontal single-series bar chart with direct value labels."""
    fig, ax = plt.subplots(figsize=(8, 0.55 * len(labels) + 1.6))
    _style(ax, "", "", xlabel)
    fig.suptitle(title, x=0.02, ha="left", color=INK, fontsize=12, fontweight="bold")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.grid(axis="y", visible=False)
    if band:
        ax.axvspan(*band, color=BAND, alpha=0.6, zorder=0)
    if line is not None:
        ax.axvline(line, color=INK2, linestyle="--", linewidth=1)
        ax.text(line, len(labels) - 0.45, f" threshold {line:g}", fontsize=8, color=INK2, va="bottom")
    if band is not None:
        ax.text(band[1], len(labels) - 0.45, " target band", fontsize=8, color=INK2, va="bottom")
    y = list(range(len(labels)))[::-1]
    ax.barh(y, values, height=0.6, color=SERIES[0], edgecolor=SURFACE, linewidth=2)
    span = (xlim[1] - xlim[0]) if xlim else max(values + [1])
    for yi, v in zip(y, values):
        ax.text(v + 0.01 * span, yi, fmt.format(v), va="center", fontsize=9, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, color=INK)
    if xlim:
        ax.set_xlim(*xlim)
    if "%" in fmt:
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path
