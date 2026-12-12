"""Draw the certified fluid-cost gaps from the report table used by the slides."""

import re
from pathlib import Path

import matplotlib.pyplot as plt

out = Path(__file__).resolve().parent
sets = {}
for line in (out / "optimum.tex").read_text().splitlines():
    for label, value in re.findall(r"([^&]+?)\s*&\s*([\d.]+)\\%\s*&\s*\d+", line):
        sets[label.strip()] = float(value)
order = [
    "Single dilution",
    "Single mixture",
    "Repeated demand",
    "Limited storage",
    "B2a",
    "B2b",
    "B3",
]
fig, ax = plt.subplots(figsize=(6, 3.8))
bars = ax.barh(order, [sets[k] for k in order], color="#167d7f")
ax.bar_label(bars, fmt="%.1f%%", padding=4, fontsize=12)
ax.invert_yaxis()
ax.set_xlim(0, 15)
ax.set_xticks([])
ax.tick_params(axis="y", length=0, labelsize=12)
ax.spines[:].set_visible(False)
fig.tight_layout()
fig.savefig(out / "slide-optimum.pdf")
