"""Replay and draw the material flows for the E-78 example val_emrcm-0007."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml
from matplotlib.patches import Rectangle

from meda.core.actions import Mix, Output, Source
from meda.core.costs import CostWeights
from meda.core.dag import MixingDAG, validate
from meda.core.problem import Instance
from meda.core.rules import replay

PAPER = Path(__file__).resolve().parents[1]
PLANNER = [
    ("S", 5, "R", 3),
    ("S", 3, "M1", 1),
    ("M2", 4, "R", 4),
    ("M3", 1, "R", 5),
    ("R", 3, "B", 5),
    ("R", 7, "M5", 1),
    ("M4", 6, "M6", 1),
    ("M7", 7, "B", 1),
]
SEARCH = [
    ("S", 1, "R", 2),
    ("B", 1, "M1", 3),
    ("R", 1, "B", 2),
    ("M2", 1, "M3", 3),
    ("R", 3, "M4", 3),
    ("M2", 2, "M5", 6),
    ("M2", 1, "M6", 5),
    ("R", 2, "M7", 2),
]


def draw(ax, instance, title, mixes, expected):
    sources = {label: Source.reservoir(i) for i, label in enumerate("SRB")}
    actions = []
    for i, (a, k, b, l) in enumerate(mixes):
        actions.append(Mix(sources[a], k, sources[b], l))
        sources[f"M{i + 1}"] = Source.droplet(instance.num_fluids + i)
    actions.append(Output(sources["M8"], 0))
    state, cost, deltas = replay(instance, actions)
    validate(MixingDAG.from_deltas(instance, deltas, cost, title), instance).raise_if_invalid()
    s, r, b = cost.reagent_by_fluid
    weights = CostWeights.from_dict(
        yaml.safe_load((PAPER.parent / "configs/costs/geometric.yaml").read_text())
    )
    total = str(weights.scalar(cost, instance.fluids))
    assert state.is_success and cost.outputs == 1 and total == str(expected)
    ax.axis("off")
    ax.set(xlim=(0, 1), ylim=(-1.95, 9.75))
    ax.text(0, 9.2, title, size=10, weight="bold")
    ax.text(0.01, 8.45, "Mix", size=8)
    ax.text(0.18, 8.45, "Input volumes", size=8)
    ax.plot([0, 0.99], [8.22, 8.22], color="#455660", lw=0.6)
    for i, (a, k, b, l) in enumerate(mixes, 1):
        y = 8.5 - i
        if mixes == SEARCH and i == 2:
            ax.add_patch(Rectangle((0, y - 0.39), 0.69, 0.78, color="#dfedf0"))
        ax.text(0.01, y, f"M{i}", va="center", size=8)
        ax.text(0.18, y, f"{k} {a}  +  {l} {b}", va="center", size=8)
        if a == "M2" and mixes == SEARCH:
            lane = {4: 0.76, 6: 0.84, 7: 0.92}[i]
            ax.plot([0.68, lane, lane], [6.5, 6.5, y], color="#215870", lw=0.85)
            ax.text(0.98, y, str(k), ha="center", va="center", size=8, color="#215870")
            ax.annotate(
                "",
                (0.68, y),
                (lane + 0.007, y),
                arrowprops={"arrowstyle": "->", "color": "#215870", "lw": 0.85},
            )
    ax.plot([0, 0.99], [0, 0], color="#455660", lw=0.6)
    ax.text(0.01, -0.69, f"Reservoir draws: {s} S, {r} R, {b} B", size=8)
    ax.text(
        0.01,
        -1.51,
        f"Waste: {cost.waste_volume} units     Total cost: {total}",
        size=8,
        weight="bold",
    )


if __name__ == "__main__":
    records = json.loads((PAPER.parent / "benchmarks/val_emrcm_v1.json").read_text())
    case = Instance.from_dict(
        next(x for x in records["instances"] if x["instance_id"] == "val_emrcm-0007")
    )
    plt.rcParams["pdf.fonttype"] = 42
    fig, axes = plt.subplots(1, 2, figsize=(7.05, 2.53), layout="constrained")
    draw(axes[0], case, "(a) Standalone sharing planner", PLANNER, 734)
    draw(axes[1], case, "(b) Tree search with planner completions", SEARCH, 147)
    fig.savefig(PAPER / "figs/paired-plans.pdf", bbox_inches="tight", pad_inches=0.015)
    plt.close(fig)
