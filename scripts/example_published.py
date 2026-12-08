"""E-126: every published method on the report's opening example, val_emrcm-0007.

Runs the published methods through `bench.published` (validated by replay) and prints, per
method, the fluid-goal cost, units of sample / reagent / buffer, mixes and waste, then the
intermediate compositions of each valid plan (to check whether the search's 1:2:1 droplet
appears in a published plan).

    uv run python scripts/example_published.py
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import bench  # noqa: E402
from meda.core.problem import Instance  # noqa: E402
from meda.core.rules import replay  # noqa: E402

INSTANCE = "val_emrcm-0007"


def main() -> None:
    records = json.loads((ROOT / "benchmarks/val_emrcm_v1.json").read_text())
    inst = Instance.from_dict(next(x for x in records["instances"] if x["instance_id"] == INSTANCE))
    results = bench.published(inst, list(bench.PUBLISHED), {})
    for name, st in sorted(
        results.items(), key=lambda kv: (kv[1].get("by_goal") or {}).get("fluid", 1e18)
    ):
        if not st.get("by_goal"):
            print(f"{name:8s} no plan: {st.get('na') or st.get('error')}"[:110])
            continue
        print(
            f"{name:8s} fluid {st['by_goal']['fluid']:7.0f}  "
            f"S{st['sample']} R{st['reagent']} B{st['buffer']} "
            f"mixes {st['mixes']} waste {st['waste']}"
        )
        _, _, deltas = replay(inst, bench.emit(inst, bench.PUBLISHED[name](inst)))
        mixes = [
            "/".join(map(str, n.composition.num)) + f" of {n.composition.den}"
            for d in deltas
            for n in d.nodes
            if n.type.name == "MIX"
        ]
        print(f"         intermediates: {', '.join(mixes)}")


if __name__ == "__main__":
    main()
