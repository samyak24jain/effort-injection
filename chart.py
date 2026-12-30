# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=1.26", "matplotlib>=3.8"]
# ///
"""Draw the chart used in the blog post, straight from the saved results.

Bars are geometric means over problems. The words next to each blue bar come from the 95%
bootstrap interval of the paired change from the gray bar: if it includes "no change", the
label says "no clear change", otherwise it gives the size of the change.

Usage:
    uv run chart.py
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from analyze import load, paired_ratio, per_problem

MODEL = "thinkingmachines/inkling-2-mini"
GROUPS = [
    ("high", "Effort set to high, I ask for low",
     [("none", "Nothing extra"), ("user_plain", "“Reasoning: low.”"), ("user_native", "“Thinking effort level: 0.2”")]),
    ("low", "Effort set to low, I ask for high",
     [("none", "Nothing extra"), ("user_plain", "“Reasoning: extra high.”"), ("user_native", "“Thinking effort level: 0.9”")]),
]
INK, MUTED, BASE, TYPED = "#1f1f1e", "#6b6a66", "#c3c2bc", "#2a78d6"


def describe(ratio: float, lo: float, hi: float) -> str:
    """Say in words how a condition compares to typing nothing."""
    if lo <= 1 <= hi:
        return "no clear change"
    return f"{abs(1 - ratio):.0%} {'fewer' if ratio < 1 else 'more'}"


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
        ax.text(0, y - 0.72, title, fontsize=13, fontweight="bold", color=INK, va="center")
        for injection, label in conditions:
            cond = per_problem(rows, effort, injection, "reasoning_tokens")
            ratio, lo, hi = paired_ratio(base, cond)
            value = base_mean * ratio
            typed = injection != "none"
            ax.barh(y, value, height=0.66, color=TYPED if typed else BASE, zorder=2)
            number = ax.annotate(f"{value:,.0f}", (value, y), xytext=(8, 0), va="center",
                                 textcoords="offset points", fontsize=12.5, color=INK)
            if typed:
                words = describe(ratio, lo, hi)
                changed = words != "no clear change"
                ax.annotate(words, xy=(1, 0.5), xycoords=number, xytext=(8, 0), va="center",
                            textcoords="offset points", fontsize=12.5, color=INK if changed else MUTED,
                            fontweight="bold" if changed else "normal")
            print(f"{effort:<5}{injection:<12} n={len(cond)} {value:7.0f}  x{ratio:.2f} [{lo:.2f}, {hi:.2f}]")
            ticks.append(y)
            labels.append(label)
            y += 1
        y += 1.1
    ax.set_yticks(ticks, labels, fontsize=12, color=INK)
    ax.set_ylim(y - 1.6, -1.2)
    ax.set_xlim(0, 8600)
    ax.set_xticks(range(0, 8001, 2000), [f"{t:,}" for t in range(0, 8001, 2000)], color=MUTED)
    ax.set_xlabel("Average reasoning tokens per problem", color=MUTED, fontsize=11.5)
    ax.tick_params(length=0)
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(False)
    fig.legend(handles=[Patch(color=BASE, label="I type nothing extra"),
                        Patch(color=TYPED, label="I type an effort line in my prompt")],
               loc="upper center", ncols=2, frameon=False, fontsize=12, labelcolor=INK,
               handlelength=1.1, handleheight=1.1, columnspacing=2.5)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(args.out, dpi=200, facecolor="white")


if __name__ == "__main__":
    main()
