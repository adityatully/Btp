"""Generate the presentation-sized coverage chart from the E-91 benchmark table."""

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

output = Path(__file__).resolve().parent
tables = output.parents[1] / "paper" / "tables"
rows = re.findall(
    r"^([^~\n]+)~\\cite\{[^}]+\} & \w+ & (\d+) &",
    (tables / "specialists.tex").read_text(),
    re.MULTILINE,
)
assert len(rows) == 16
short = {"Robust aliquot": "Robust"}
pairs = sorted((int(n), short.get(name, name)) for name, n in rows)
stage_rows = (tables / "stages.tex").read_text().splitlines()
total = sum(
    int(line.split(" & ")[1]) for line in stage_rows if re.match(r"^[A-Z][^&]+ & \d+ &", line)
)
pairs.append((total, "Ours"))
counts, labels = zip(*pairs, strict=True)
fig, ax = plt.subplots(figsize=(8.6, 1.7))
fig.subplots_adjust(left=0.054, right=0.994, top=0.96, bottom=0.34)
bars = ax.bar(range(len(counts)), counts, width=0.74, color=["#74959f"] * len(rows) + ["#167D7F"])
ax.set_xticks(range(len(labels)), labels, rotation=32, ha="right", fontsize=12)
ax.set_yticks([0, 300, total])
ax.tick_params(axis="y", labelsize=12, length=0)
ax.tick_params(axis="x", length=0, pad=2)
ax.set_ylim(0, total * 1.24)
ax.margins(x=0.01)
ax.grid(axis="y", color="#c8d5d9", linewidth=0.6)
ax.set_axisbelow(True)
ax.spines[["top", "right", "left"]].set_visible(False)
ax.bar_label(bars, fontsize=10, color="#24505F", padding=1)
fig.savefig(output / "slide-coverage.pdf")
