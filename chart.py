# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=1.26", "matplotlib>=3.8"]
# ///
"""Draw the chart used in the blog post, straight from the raw results.

Bars are geometric means over problems. Whiskers are the 95% interval of the paired change
from the "I type nothing" bar in the same group (from analyze.py's bootstrap), so a whisker that
crosses the dashed line means no clear change.

Usage:
    uv run chart.py
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyze import load, paired_ratio, per_problem

MODEL = "thinkingmachines/inkling-2-mini"
GROUPS = [
    ("high", "Effort set to high, I ask for low",
     [("none", "I type nothing"), ("user_plain", "“Reasoning: low.”"), ("user_native", "“Thinking effort level: 0.2”")]),
    ("low", "Effort set to low, I ask for high",
     [("none", "I type nothing"), ("user_plain", "“Reasoning: extra high.”"), ("user_native", "“Thinking effort level: 0.9”")]),
]
INK, MUTED, BASE, TYPED = "#1f1f1e", "#6b6a66", "#c3c2bc", "#2a78d6"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="effort-chart.png")
    args = parser.parse_args()
    rows = load(MODEL)

    plt.rcParams["font.family"] = ["Helvetica Neue", "Arial", "DejaVu Sans"]
    fig, ax = plt.subplots(figsize=(9, 5))
    y, ticks, labels = 0.0, [], []
    for effort, title, conditions in GROUPS:
        base = per_problem(rows, effort, "none", "reasoning_tokens")
        base_mean = float(np.exp(np.mean(np.log(np.array(list(base.values())) + 1))) - 1)
        ax.text(0, y - 0.72, title, fontsize=12.5, fontweight="bold", color=INK, va="center")
        ax.plot([base_mean] * 2, [y - 0.36, y + 2.36], color=MUTED, lw=1, ls=(0, (3, 3)), zorder=1)
        for injection, label in conditions:
            cond = per_problem(rows, effort, injection, "reasoning_tokens")
            ratio, lo, hi = paired_ratio(base, cond)
            value = base_mean * ratio
            ax.barh(y, value, height=0.62, color=BASE if injection == "none" else TYPED, zorder=2)
            end = value
            if injection != "none":
                ax.plot([base_mean * lo, base_mean * hi], [y, y], color=INK, lw=1.4, zorder=3)
                end = base_mean * hi
            ax.text(end + 110, y, f"{value:,.0f}", va="center", fontsize=12, color=INK)
            print(f"{effort:<5}{injection:<12} n={len(cond)} {value:7.0f}  x{ratio:.2f} [{lo:.2f}, {hi:.2f}]")
            ticks.append(y)
            labels.append(label)
            y += 1
        y += 1.1
    ax.set_yticks(ticks, labels, fontsize=11.5, color=INK)
    ax.set_ylim(y - 1.6, -1.2)
    ax.set_xlim(0, 8000)
    ax.set_xticks(range(0, 8001, 2000), [f"{t:,}" for t in range(0, 8001, 2000)], color=MUTED)
    ax.set_xlabel("Reasoning tokens per problem (geometric mean)", color=MUTED, fontsize=11)
    ax.grid(axis="x", color="#ecebe7", zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(False)
    fig.text(0.985, 0.012, "30 AIME 2026 problems, 2 tries each. Black lines: 95% interval of the change from typing nothing.",
             ha="right", fontsize=9, color=MUTED)
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.savefig(args.out, dpi=200, facecolor="white")


if __name__ == "__main__":
    main()
