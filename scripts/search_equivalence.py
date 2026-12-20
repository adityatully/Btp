"""Equivalence check for the library search (plan 9.2, D-110): `meda.solvers.search` must make
the same plans as method-v3 run through the learning environment by `scripts/search_check.py`.

Both run under the problems' own limits (storage and step limit), with a fixed number of
simulations per move and no CPU cap, and with the finisher's time-based switch pinned (greedy
MRCM at every leaf, `switch_mean` = inf), so both are deterministic. Per problem the check
compares the answer (plan, its exact cost, how many actions came from a finish), the number of
leaves, the costs in the improvement trace (not their times) and the root's own finish.

Pass bar, fixed in advance: every compared field equal on every problem. Only then are the
limits switched off in the experiments (plan 9.5).

    OMP_NUM_THREADS=1 uv run python scripts/search_equivalence.py sims=8 per_set=5 workers=4 \
        out=outputs/search_equivalence/records.jsonl

Arguments are key=value: `sets` (default val_s3_v2,val_s4_v2,val_s5_v2,val_emrcm_v1),
`per_set` (problems per set, the first by id; default 5), `sims` (default 8), `workers`
(default 1), `out` (JSONL records; optional).
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path
from typing import Any

from meda.core.actions import Action
from meda.generators.benchmark_io import BenchmarkSet
from meda.solvers.search import SearchSettings, SearchSolver

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import search_check as sc  # noqa: E402

SETS = ("val_s3_v2", "val_s4_v2", "val_s5_v2", "val_emrcm_v1")
FIELDS = ("plan", "cost", "tail", "leaves", "trace_costs", "root_finish")


def _plan(actions: tuple[Action, ...] | None) -> list[str] | None:
    return None if actions is None else [repr(a) for a in actions]


def old_run(task: dict[str, Any], sims: int) -> dict[str, Any]:
    opts = {
        "agent": None,
        "seconds": 1e12,  # no cap: the search stops when its moves reach the end
        "hints": "planner",
        "reward_scale": 0.01,
        "keep_plan": True,
        "switch_mean": math.inf,  # the switch pinned: greedy MRCM at every leaf
        "switch_min_leaves": sc.SWITCH_MIN_LEAVES,
        "tier_share": sc.TIER_SHARE,
        "first_plan": True,
        "jumps": 0,
        "grow": 1,
    }
    rec = sc.run_task(task, "uniform", sims, opts, "switch")
    root = rec["root_finish"]
    return {
        "plan": _plan(rec["plan"]),
        "cost": rec.get("search_exact"),
        "tail": rec["planner_tail"],
        "leaves": rec["leaves"],
        "trace_costs": [c for _, c in rec["trace"]],
        "root_finish": None if root is None else [_plan(root[0]), str(root[1])],
        "seconds": rec["search_seconds"],
    }


def new_run(task: dict[str, Any], sims: int) -> dict[str, Any]:
    from meda.core.problem import Instance

    inst = Instance.from_json(task["instance"])
    settings = SearchSettings(sims=sims, seconds=None, switch_mean=math.inf)
    r = SearchSolver(sc.WEIGHTS, settings).run(inst)
    root = r.root_finish
    return {
        "plan": _plan(r.plan),
        "cost": None if r.cost is None else str(r.cost),
        "tail": r.tail,
        "leaves": r.leaves,
        "trace_costs": [c for _, c in r.trace],
        "root_finish": None if root is None else [_plan(root[0]), str(root[1])],
        "seconds": r.seconds,
    }


def check(args: tuple[dict[str, Any], int]) -> dict[str, Any]:
    task, sims = args
    old, new = old_run(task, sims), new_run(task, sims)
    same = {f: old[f] == new[f] for f in FIELDS}
    return {
        "set": task["set"],
        "id": task["id"],
        "sims": sims,
        "same": same,
        "ok": all(same.values()),
        "old": old,
        "new": new,
    }


def tasks(sets: list[str], per_set: int) -> list[dict[str, Any]]:
    out = []
    for name in sets:
        bench = BenchmarkSet.read(name)
        for inst in sorted(bench.instances, key=lambda i: i.instance_id)[:per_set]:
            out.append(
                {
                    "set": name,
                    "id": inst.instance_id,
                    "cell": "",
                    "instance": inst.to_json(),
                    "optimum": None,
                    "planner": 0.0,  # only read for set T; not used here
                    "mrcm": None,
                    "greedy": None,
                }
            )
    return out


def main(argv: list[str]) -> None:
    args = dict(a.split("=", 1) for a in argv)
    unknown = set(args) - {"sets", "per_set", "sims", "workers", "out"}
    if unknown:  # a mistyped option must not run silently with the default
        raise SystemExit(f"unknown arguments {sorted(unknown)}; see the module docstring")
    sets = args.get("sets", ",".join(SETS)).split(",")
    sims = int(args.get("sims", 8))
    todo = [(t, sims) for t in tasks(sets, int(args.get("per_set", 5)))]
    workers = int(args.get("workers", 1))
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=ROOT
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "status", "--porcelain"], capture_output=True, text=True, cwd=ROOT
    ).stdout.strip()
    commit += "+dirty" if dirty else ""  # untracked files count: the solver may be one
    out = Path(args["out"]) if "out" in args else None
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
    records = []
    with Pool(workers) as pool:
        for rec in pool.imap_unordered(check, todo):  # printed as each finishes
            rec["commit"] = commit
            records.append(rec)
            diff = ",".join(k for k, v in rec["same"].items() if not v)
            flag = "same" if rec["ok"] else f"DIFFERENT {diff}"
            print(
                f"{rec['id']}: {flag}; cost {rec['new']['cost']}, leaves {rec['new']['leaves']}, "
                f"old {rec['old']['seconds']:.1f} s, library {rec['new']['seconds']:.1f} s",
                flush=True,
            )
            if out is not None:
                with out.open("a") as fh:
                    fh.write(json.dumps(rec) + "\n")
    bad = [r["id"] for r in records if not r["ok"]]
    old_s = sum(r["old"]["seconds"] for r in records)
    new_s = sum(r["new"]["seconds"] for r in records)
    print(
        f"{len(records) - len(bad)} of {len(records)} problems identical at {sims} sims per move; "
        f"CPU seconds old {old_s:.1f}, library {new_s:.1f}"
    )
    if bad:
        raise SystemExit(f"different: {', '.join(bad)}")


if __name__ == "__main__":
    main(sys.argv[1:])
