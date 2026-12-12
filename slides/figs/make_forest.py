"""Plot the E-91 paired cost ratios and bootstrap intervals from the paper table."""

import re
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

out = Path(__file__).resolve().parent
source = out.parents[1] / "paper/tables/specialists.tex"
rows = []
for line in source.read_text().splitlines():
    if r"~\cite" in line:
        name, goal, _, _, estimate, _, verdict = line.rstrip("\\ ").split(" & ")
        mean, low, high = map(float, re.findall(r"\d+\.\d+", estimate))
        rows.append((name.split("~")[0], goal, mean, low, high, verdict))
assert len(rows) == 16
colors = {"Lower": "#167d7f", "Mixed": "#bb5737", "Small subset": "#66757c"}
fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.1), sharex=True)
for ax, half in zip(axes, (rows[:8], rows[8:]), strict=True):
    labels = []
    ax.axvline(1, color="#344c58", linewidth=1, linestyle="--")
    for y, (name, goal, mean, low, high, verdict) in enumerate(half):
        labels.append(f"{name} · {goal}")
        ax.errorbar(
            mean,
            y,
            xerr=[[mean - low], [high - mean]],
            fmt="o",
            color=colors[verdict],
            capsize=3,
            markersize=6,
        )
    ax.set_yticks(range(len(half)), labels, fontsize=12.5)
    for tick in ax.get_yticklabels():
        if tick.get_text().startswith(("DDMT ", "MTMD ", "NFSP ")):
            tick.set_fontweight("bold")
    ax.invert_yaxis()
    ax.set_xlim(0.3, 1.1)
    ax.set_xticks([0.4, 0.6, 0.8, 1.0])
    ax.spines[["top", "left", "right"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#dde5e7", linewidth=0.6)
fig.legend(
    [Line2D([], [], marker="o", ls="", color=c) for c in colors.values()],
    colors,
    loc="lower center",
    ncol=3,
    frameon=False,
)
fig.subplots_adjust(left=0.18, right=0.99, wspace=0.90, top=0.96, bottom=0.18)
fig.savefig(out / "slide-forest.pdf")
