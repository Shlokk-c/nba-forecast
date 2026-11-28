"""Saves the calibration chart as a PNG in reports/, in the dashboard's dark style."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to a file, never open a window
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

BG, PANEL, LINE, TEXT, MUTED, CYAN = "#070b12", "#0e1520", "#1d2a3d", "#e6edf7", "#8193ad", "#22d3ee"


MIN_GAMES_TO_PLOT = 20  # a bin with a handful of games is noise, not calibration


def save_calibration_chart(table: pd.DataFrame, path: Path, title: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = table[table["games"] >= MIN_GAMES_TO_PLOT]
    fig, ax = plt.subplots(figsize=(6, 5), dpi=120, facecolor=BG)
    ax.set_facecolor(PANEL)
    ax.plot([0.5, 1], [0.5, 1], ls="--", color=MUTED, lw=1, label="perfect")
    ax.plot(table["predicted"], table["actual"], color=CYAN, lw=2, marker="o", label="model")
    for _, row in table.iterrows():
        ax.annotate(f"{int(row.games):,}", (row.predicted, row.actual), textcoords="offset points",
                    xytext=(6, -12), color=MUTED, fontsize=7)
    ax.set_xlim(0.5, 1)
    ax.set_ylim(0.4, 1)
    ax.set_xlabel("Forecast for the favorite", color=MUTED)
    ax.set_ylabel("How often the favorite won", color=MUTED)
    ax.set_title(title, color=TEXT, fontsize=11)
    ax.tick_params(colors=MUTED)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.grid(color=LINE)
    for spine in ax.spines.values():
        spine.set_color(LINE)
    ax.legend(facecolor=PANEL, edgecolor=LINE, labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(path, facecolor=BG)
    plt.close(fig)
    return path
