"""The graph report for a whole set (Stage B; plan 9.4, RE7; D-110): one row per plan with what
it needs from a chip (`meda.analysis.graph_report`), and a summary per set and producer.

Plans come from one of two places:
- `records=<a.jsonl>[,<b.jsonl>]`: records of the Stage A experiments (`scripts/stage_ab.py`),
  each holding the plans' DAGs (`dags`: producer -> DAG dict) and the problem as run
  (`problem`; records without it: read from the benchmark file by `set` and `id`, chip-free
  when `mode` is `free`). Rows are grouped by the mode, with RE2's budget and RE6's M.
- otherwise the plain sharing pass is run on `sets` (default the RE1 sets) in `mode` (`free`,
  the default, or `limits`).

Every plan is validated before its report (rule 7). Physical assumptions come from config: the
mixer library from `configs/platform/<grid>.yaml` (default `meda_grid`), durations of the full-
speed schedule from `configs/eval/<eval>.yaml` (default `default`), costs from
`configs/costs/<costs>.yaml` (default `geometric`).

    uv run python scripts/graph_report.py out=outputs/stage_ab/re7_share.jsonl
    uv run python scripts/graph_report.py records=outputs/stage_ab/re2.jsonl \
        out=outputs/stage_ab/re7_search.jsonl

Other arguments: `limit=N` problems per set, `order_states` (budget of the exact minimum
storage order search, default `graph_report.ORDER_STATES`).
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from statistics import mean
from typing import Any

import yaml

from meda.analysis.dag_metrics import ScheduleConfig
from meda.analysis.graph_report import ORDER_STATES, graph_report
from meda.core.costs import CostWeights
from meda.core.dag import MixingDAG
from meda.core.problem import Instance
from meda.core.rules import replay
from meda.generators.benchmark_io import BenchmarkSet
from meda.pipeline.geometry import GridPlatform
from meda.solvers.baselines.share import share_plan

ROOT = Path(__file__).resolve().parents[1]
SETS = ("val_s3_v2", "val_s4_v2", "val_s5_v2", "heldout_combo_v2", "val_emrcm_v1")
COLUMNS = (
    "depth",
    "intermediates",
    "shared",
    "largest_mix",
    "peak_mixer_area",
    "peak_mixers",
    "makespan",
    "inventory_peak",
    "live_peak",
    "min_sequential_peak",
    "full_speed_peak",
    "full_speed_peak_volume",
    "waiting_time",
)


def load(rel: str) -> Any:
    return yaml.safe_load((ROOT / "configs" / rel).read_text())


def commit() -> str:
    out = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=ROOT
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no"],
        capture_output=True,
        text=True,
        cwd=ROOT,
    ).stdout.strip()
    return out + ("+dirty" if dirty else "")


def problem(set_name: str, instance_id: str, mode: str, cache: dict[str, BenchmarkSet]) -> Instance:
    if set_name not in cache:
        cache[set_name] = BenchmarkSet.read(set_name)
    inst = next(i for i in cache[set_name].instances if i.instance_id == instance_id)
    return inst.without_execution_limits() if mode == "free" else inst


def label(rec: dict[str, Any]) -> str:
    """The record's mode, with RE2's budget and RE6's M when present (rows group by it)."""
    parts = [rec["mode"]]
    if "budget" in rec:
        parts.append(rec["budget"])
    if "M" in rec:
        parts.append(f"M{rec['M']}")
    return "-".join(parts)


def plans_from_records(paths: list[str]) -> list[tuple[str, str, Instance, MixingDAG]]:
    cache: dict[str, BenchmarkSet] = {}
    out = []
    for path in paths:
        for line in Path(path).read_text().splitlines():
            rec = json.loads(line)
            if not rec.get("dags"):
                continue  # e.g. RE6 at an M no plan reaches
            if "problem" in rec:  # the problem as run
                inst = Instance.from_dict(rec["problem"])
            else:  # older records: the benchmark file
                inst = problem(rec["set"], rec["id"], rec["mode"], cache)
            for producer, dag in rec["dags"].items():
                if dag is not None:  # the record's name for the producer labels the row
                    made = replace(MixingDAG.from_dict(dag), producer=producer)
                    out.append((rec["set"], label(rec), inst, made))
    return out


def plans_from_planner(
    sets: list[str], mode: str, limit: int | None, weights: CostWeights
) -> list[tuple[str, str, Instance, MixingDAG]]:
    out = []
    for name in sets:
        bench = BenchmarkSet.read(name)
        for inst in bench.instances[:limit]:
            inst = inst.without_execution_limits() if mode == "free" else inst
            plan = share_plan(inst, weights)
            if plan is None:
                raise RuntimeError(f"instance '{inst.instance_id}': the sharing pass found no plan")
            _, totals, deltas = replay(inst, plan)
            out.append((name, mode, inst, MixingDAG.from_deltas(inst, deltas, totals, "share")))
    return out


def summary(rows: list[dict[str, Any]]) -> str:
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        groups[(r["set"], r["mode"], r["producer"])].append(r)
    lines = ["set mode producer n " + " ".join(COLUMNS) + " exact_order_share"]
    for (name, mode, producer), rs in sorted(groups.items()):
        means = " ".join(f"{mean(r[c] for r in rs):.2f}" for c in COLUMNS)
        exact = sum(r["min_sequential_exact"] for r in rs) / len(rs)
        lines.append(f"{name} {mode} {producer} {len(rs)} {means} {exact:.2f}")
    return "\n".join(lines)


def main(argv: list[str]) -> None:
    args = dict(a.split("=", 1) for a in argv)
    known = {"records", "sets", "mode", "limit", "order_states", "costs", "eval", "grid", "out"}
    if set(args) - known:  # a mistyped option must not run silently with the default
        raise SystemExit(f"unknown arguments {sorted(set(args) - known)}; see the docstring")
    weights = CostWeights.from_dict(load(f"costs/{args.get('costs', 'geometric')}.yaml"))
    schedule = ScheduleConfig.from_dict(
        load(f"eval/{args.get('eval', 'default')}.yaml")["schedule"]
    )
    platform = GridPlatform.load(args.get("grid", "meda_grid"))
    states = int(args.get("order_states", ORDER_STATES))
    limit = int(args["limit"]) if "limit" in args else None
    if "records" in args:
        plans = plans_from_records(args["records"].split(","))
    else:
        mode = args.get("mode", "free")
        if mode not in ("free", "limits"):
            raise SystemExit(f"mode must be free or limits, got {mode!r}")
        sets = args.get("sets", ",".join(SETS)).split(",")
        plans = plans_from_planner(sets, mode, limit, weights)
    stamp = commit()
    rows = []
    for name, mode, inst, dag in plans:
        row = graph_report(dag, inst, weights, schedule, platform, states).as_row()
        rows.append({"set": name, "mode": mode, "commit": stamp, **row})
    if "out" in args:
        out = Path(args["out"])
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(summary(rows))


if __name__ == "__main__":
    main(sys.argv[1:])
