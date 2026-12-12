"""Draw the nine E-91 target compositions directly from the benchmark."""

import json
from pathlib import Path

out = Path(__file__).resolve().parent
instances = json.loads((out.parents[1] / "benchmarks/test_s5_v1.json").read_text())["instances"]
case = next(case for case in instances if case["instance_id"] == "test_s5-096")
colors = ["navy", "teal", "coral", "amber", "grey", "rule"]
lines = []
for index, target in enumerate(case["targets"]):
    x, y = (index % 3) * 2.8, -(index // 3) * 1.35
    lines.append(
        rf"\node[anchor=west,font=\small] at ({x},{y + 0.38})"
        rf"{{T{index + 1} $\times$ {target['demand']}}};"
    )
    composition = target["composition"]
    for amount, color in zip(composition["num"], colors, strict=True):
        width = 2.35 * amount / composition["den"]
        if width:
            lines.append(rf"\fill[{color}] ({x:.4f},{y:.3f}) rectangle ++({width:.4f},.23);")
        x += width
(out / "target-cards.tex").write_text("\n".join(lines) + "\n")
