"""
plots.py: learning curves from the CSV logs that train.py writes.

    python plots.py                  # every log in logs/ -> plots/learning_curves.png
"""
from __future__ import annotations

import csv
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
BG, PANEL, TEXT, DIM, GRID = "#070a16", "#0e1326", "#e6e9f2", "#8a93b2", "#1e2645"
COLORS = {"q": "#4fc3f7", "sarsa": "#ff6eb4", "expected": "#b48cff"}


def load(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return {k: [float(r[k]) for r in rows] for k in rows[0]}


def main():
    logs = sorted(glob.glob(os.path.join(HERE, "logs", "phase1_*_seed*.csv")))
    if not logs:
        raise SystemExit("No logs yet. Run `python train.py` first.")
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": TEXT, "axes.labelcolor": DIM,
                         "xtick.color": DIM, "ytick.color": DIM})
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7.5), sharex=True,
                                   gridspec_kw={"height_ratios": [2.2, 1]})
    fig.patch.set_facecolor(BG)
    for ax in (ax1, ax2):
        ax.set_facecolor(PANEL)
        ax.grid(color=GRID, lw=0.8)
        for sp in ax.spines.values():
            sp.set_color(GRID)

    for path in logs:
        name = os.path.basename(path)[len("phase1_"):-4]          # e.g. q_seed0
        rule = name.split("_")[0]
        d = load(path)
        c = COLORS.get(rule, "#ffffff")
        ax1.plot(d["episode"], [100 * v for v in d["greedy_win"]], color=c, lw=2.4, label=f"{name}: greedy win")
        ax1.plot(d["episode"], [100 * v for v in d["train_win"]], color=c, lw=1.2, alpha=0.45, ls="--",
                 label=f"{name}: win while exploring")
        ax2.plot(d["episode"], d["greedy_steps"], color=c, lw=1.8, label=f"{name}: steps per greedy night")
        ax2b = ax2.twinx()
        ax2b.plot(d["episode"], d["epsilon"], color="#ffc94a", lw=1.2, alpha=0.8)
        ax2b.set_ylabel("epsilon", color="#ffc94a")
        ax2b.tick_params(colors="#ffc94a")
        for sp in ax2b.spines.values():
            sp.set_color(GRID)

    ax1.set_ylabel("win rate (%)")
    ax1.set_ylim(-3, 103)
    ax1.set_title("MIDNIGHT HEIST  ·  Phase 1 learning curves", color=TEXT, fontsize=15,
                  fontweight="bold", loc="left", pad=12)
    ax1.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT, fontsize=9, loc="lower right")
    ax2.set_ylabel("steps")
    ax2.set_xlabel("training episodes")
    ax2.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT, fontsize=9, loc="upper right")
    fig.tight_layout()
    os.makedirs(os.path.join(HERE, "plots"), exist_ok=True)
    out = os.path.join(HERE, "plots", "learning_curves.png")
    fig.savefig(out, dpi=140, facecolor=BG)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
