"""Stage A experiments RE1-RE6 (plan 9.5; D-110): the planner and the search with and without
the chip's execution limits, where the savings come from, certified optima, the published
methods, and the mixer size M. RE7, the graph report, is `scripts/graph_report.py` run on these
records. RE1-RE7 are the internal plan's E1-E7 (renamed: Track 2 already has E1-E3).

Every plan is replayed by the engine and its DAG validated (rule 7) before it counts; each
record stores the problem as run (`problem`: chip-free, or at RE6's M), the DAGs (`dags`, for
RE7), the exact costs under the run's costs, and the commit the run was made on (`+dirty` if
the tree had uncommitted changes). `mode` is `limits` (the
problem as stored: storage limit and step limit) or `free` (`without_execution_limits()`).
Costs are `configs/costs/geometric.yaml` unless `costs=` names another file.

- **RE1** planner, limits vs free (sets: `RE1_SETS`). The plain sharing pass in both modes.
  Read: per set, how many graphs change (dependencies and volumes: `signature`, not only the
  cost), how many costs go down or up, the summed and mean cost ratio free / limits. Light.
- **RE2** search, limits vs free (same sets). Our method (`SearchSolver`, method-v3) in both
  modes at `budget=cpu` (method-v3 as frozen: 256 simulations per move, 900 s CPU cap) and
  `budget=sims` (256 simulations per move in both modes, with only a safety cap of
  `SIMS_CAP_SECONDS` CPU seconds: equal simulations; pairs where either run hit it are left
  out of that comparison and counted). Read: as RE1, plus leaves, CPU time, how often the CPU
  cap stopped the search and how often the chip-free plan-length cap bound, to tell lost
  quality from an easier or harder search. **Workstation** (`budget=cpu` alone is about 2 x
  900 CPU s per problem at most; run it first).
- **RE3** where the savings come from, free (same sets): the cheapest construction (no
  sharing), the plain sharing pass, our method, and our method without MRCM's tree at the
  leaves (`search_plain`). Read: mean ratio of each to the construction. Search: workstation.
- **RE4** certified optima and gaps, free (`tiny` = `tiny_exact_v1`, `e2` = the 223 small
  problems of Track 2 E2 with an optimum proved under their limits). Per problem: the exact
  optimum under the limits (fresh, `exact_seconds`), the root lower bound, exact search free
  seeded with that optimum (discards dropped) and the plain pass's plan; status `optimal` or a
  proved interval [L, U]; the plain pass and our method free, with gaps (cost - L) / L.
- **RE5** published methods vs our method, free (sets: `RE5_SETS`). Every published method of
  `bench.PUBLISHED` on the free problem (a method that declines records why) and our method.
  **Workstation.**
- **RE6** the mixer size M from 2 to 10, free, on `RE6_PER_SET` problems of each of
  `RE6_SETS`: the plain pass (and our method unless `search=0`): cost, mixes, waste, time. A
  record says `impossible` only when proved (a mixed target droplet larger than M),
  `unsupported` when the problem cannot be posed at that M, else each method's own status;
  the search runs even when the planner fails. Search: workstation.

    OMP_NUM_THREADS=1 uv run python scripts/stage_ab.py exp=RE1 workers=4 \
        out=outputs/stage_ab/re1.jsonl
    OMP_NUM_THREADS=1 uv run python scripts/stage_ab.py exp=RE2 workers=30 \
        out=outputs/stage_ab/re2.jsonl
    uv run python scripts/stage_ab.py summary=outputs/stage_ab/re2.jsonl

Arguments are key=value: `exp`, `sets`, `limit=N` problems per set, `workers`, `out` (records
are appended; a problem with all its rows in `out` is skipped, so a stopped run resumes with
the same command; a different run, uncommitted code or damaged records stop it, see
`resume`), `costs`,
`budget` (RE2: `cpu,sims`), `seconds` and `sims` (override method-v3's for light trials only;
recorded), `exact_seconds` (RE4, default 60), `search=0` (RE4, RE6: no search), `methods`
(RE5, default all), `ms` (RE6, default 2-10).
"""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import subprocess
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path
from statistics import mean
from typing import Any

import yaml

from meda.core.actions import Action
from meda.core.composition import Composition, Rational, linf_distance
from meda.core.costs import CostWeights
from meda.core.dag import MixingDAG, NodeType, validate
from meda.core.fluids import FluidKind
from meda.core.problem import Instance
from meda.core.rules import IllegalActionError, replay
from meda.core.state import PrepState
from meda.generators.benchmark_io import BenchmarkSet
from meda.solvers.base import SolveBudget, without_discards
from meda.solvers.baselines.share import share_plan
from meda.solvers.exact_search import ExactSearch, SearchStats, fluid_bound_heuristic
from meda.solvers.fallback import cheapest_construction
from meda.solvers.search import METHOD_V3, SearchNoStartError, SearchSettings, SearchSolver

ROOT = Path(__file__).resolve().parents[1]
RE1_SETS = ("val_s3_v2", "val_s4_v2", "val_s5_v2", "heldout_combo_v2", "val_emrcm_v1")
RE4_SETS = ("tiny", "e2")
RE5_SETS = (
    "test_s1_v1",
    "test_s2_v1",
    "test_s3_v1",
    "test_s4_v1",
    "test_s5_v1",
    "test_heldout_v1",
    "test_emrcm_v1",
    "litbench_paper_v1",
)
RE6_SETS = ("val_s1_v2", "val_s2_v2", "val_s3_v2", "val_s4_v2", "val_s5_v2")
RE6_PER_SET = 8
CLOCK = time.process_time
SIMS_CAP_SECONDS = 3600.0
"""RE2 at equal simulations: a safety cap only; a capped pair is left out of that comparison."""
OPTIONS = ("budget", "seconds", "sims", "exact_seconds", "search", "methods", "ms")
NOW: dict[str, Any] = {}  # per worker: weights and options, set by `_init`


# --------------------------------------------------------------------------- plans


def _digest(text: str) -> str:
    return hashlib.sha1(text.encode()).hexdigest()[:16]


def signature(dag: MixingDAG) -> str:
    """The graph up to node ids and step order. Reservoirs, mixes and outputs (waste is left
    out: a discard does not change what the plan makes) start with their own description
    (fluid; or composition, volume, target), then every label is refined by the labels of the
    node's inputs and consumers with the units on each edge, until the classes stop splitting
    (Weisfeiler-Lehman refinement). Consumers count, so two equal intermediates that feed
    targets {A, B} and {C, D} differ from ones that feed {A, C} and {B, D}.

    Equal graphs always get equal signatures (renumbered nodes, reordered steps). The reverse
    holds for every graph this refinement can tell apart, which is not quite all graphs: a
    "graphs changed" count from it is a lower bound on the true count."""
    kept = {n.id: n for n in dag.nodes if n.type is not NodeType.WASTE}
    ins: dict[int, list[tuple[int, int]]] = defaultdict(list)
    outs: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for e in dag.edges:
        if e.src in kept and e.dst in kept:
            ins[e.dst].append((e.src, e.volume))
            outs[e.src].append((e.dst, e.volume))
    label = {
        i: f"R{n.fluid_id}"
        if n.type is NodeType.RESERVOIR
        else f"{n.type.value}({n.composition},{n.volume},{n.target_id})"
        for i, n in kept.items()
    }
    classes = len(set(label.values()))
    for _ in range(len(kept)):
        label = {
            i: _digest(
                f"{label[i]}<{sorted(f'{label[s]}*{v}' for s, v in ins[i])}"
                f">{sorted(f'{label[d]}*{v}' for d, v in outs[i])}"
            )
            for i in kept
        }
        split = len(set(label.values()))
        if split == classes:  # refinement only splits classes: stable now
            break
        classes = split
    return _digest("|".join(sorted(label.values())))


def plan_record(
    inst: Instance, name: str, plan: tuple[Action, ...] | None, seconds: float
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """(stats, DAG dict) of a plan, replayed and validated; (no-plan stats, None) without one."""
    if plan is None:
        return {"cost": None, "seconds": round(seconds, 3)}, None
    _, totals, deltas = replay(inst, plan)
    dag = MixingDAG.from_deltas(inst, deltas, totals, name)
    validate(dag, inst).raise_if_invalid()
    cost = NOW["weights"].scalar(totals, inst.fluids)
    units = {
        k.name.lower(): sum(totals.reagent_by_fluid[f.id] for f in inst.fluids if f.kind is k)
        for k in FluidKind
    }
    return {
        "cost": float(cost),
        "exact": str(cost),
        **units,
        "mixes": totals.mix_ops,
        "waste": totals.waste_volume,
        "steps": len(plan),
        "signature": signature(dag),
        "seconds": round(seconds, 3),
    }, dag.to_dict()


def _first(made: tuple[tuple[Action, ...], Any] | None) -> tuple[Action, ...] | None:
    return None if made is None else made[0]


def timed(
    make: Callable[..., tuple[Action, ...] | None], *args: Any
) -> tuple[tuple[Action, ...] | None, float]:
    """`make(*args)` and the CPU seconds it took."""
    t0 = CLOCK()
    plan = make(*args)
    return plan, CLOCK() - t0


def search_settings(budget: str = "cpu", **extra: Any) -> SearchSettings:
    s = METHOD_V3
    if budget == "sims":
        s = replace(s, seconds=SIMS_CAP_SECONDS)
    if "sims" in NOW["opts"]:
        s = replace(s, sims=int(NOW["opts"]["sims"]))
    if "seconds" in NOW["opts"] and budget == "cpu":
        s = replace(s, seconds=float(NOW["opts"]["seconds"]))
    return replace(s, **extra)


def run_search(inst: Instance, settings: SearchSettings, name: str = "search") -> dict[str, Any]:
    report = SearchSolver(NOW["weights"], settings).run(inst)
    st, dag = plan_record(inst, name, report.plan, report.seconds)
    st.update(
        leaves=report.leaves,
        capped=report.capped,
        played_to_end=report.played_to_end,
        trace=report.trace,
        tail=report.tail,
        plan_length_cap=report.plan_length_cap,
        cap_hits=report.cap_hits,
        finish_mode=report.finish_mode,
        switched_at=report.switched_at,
        first_cost=None if report.first is None else float(report.first[1]),
        settings={f: getattr(settings, f) for f in SearchSettings.__dataclass_fields__},
    )
    return {"stats": st, "dag": dag}


# --------------------------------------------------------------------------- experiments


def re1(inst: Instance) -> list[dict[str, Any]]:
    out = []
    for mode, problem in (("limits", inst), ("free", inst.without_execution_limits())):
        plan, secs = timed(share_plan, problem, NOW["weights"])
        st, dag = plan_record(problem, "share", plan, secs)
        out.append(
            {
                "mode": mode,
                "problem": problem.to_dict(),
                "producers": {"share": st},
                "dags": {"share": dag},
            }
        )
    return out


def re2(inst: Instance) -> list[dict[str, Any]]:
    out = []
    for budget in NOW["opts"].get("budget", "cpu,sims").split(","):
        for mode, problem in (("limits", inst), ("free", inst.without_execution_limits())):
            found = run_search(problem, search_settings(budget))
            out.append(
                {
                    "mode": mode,
                    "budget": budget,
                    "problem": problem.to_dict(),
                    "producers": {"search": found["stats"]},
                    "dags": {"search": found["dag"]},
                }
            )
    return out


def re3(inst: Instance) -> list[dict[str, Any]]:
    free = inst.without_execution_limits()
    w = NOW["weights"]
    producers: dict[str, Any] = {}
    dags: dict[str, Any] = {}
    for name, (plan, secs) in (
        ("construction", timed(lambda: _first(cheapest_construction(free, w)))),
        ("share", timed(share_plan, free, w)),
    ):
        producers[name], dags[name] = plan_record(free, name, plan, secs)
    for name, settings in (
        ("search", search_settings()),
        ("search_plain", search_settings(mrcm=False)),
    ):
        found = run_search(free, settings, name)
        producers[name], dags[name] = found["stats"], found["dag"]
    return [{"mode": "free", "problem": free.to_dict(), "producers": producers, "dags": dags}]


def _status(cost: Rational | None, stats: SearchStats) -> str:
    """`optimal` when the search finished, or when a budget stopped it with its proved lower
    bound already at the plan's cost (the interval [L, U] is one point); else `timeout`."""
    if not stats.stopped:
        return "optimal"
    closed = cost is not None and stats.lower_bound is not None and stats.lower_bound >= cost
    return "optimal" if closed else "timeout"


def re4(inst: Instance, known: str | None = None) -> list[dict[str, Any]]:
    w = NOW["weights"]
    budget = SolveBudget(max_seconds=float(NOW["opts"].get("exact_seconds", 60)))
    free = inst.without_execution_limits()
    t0 = CLOCK()
    lim_plan, lim_cost, lim_stats = ExactSearch(w).search(inst, budget)
    limits = {
        "status": _status(lim_cost, lim_stats),
        "cost": None if lim_cost is None else str(lim_cost),
        "lower_bound": None if lim_stats.lower_bound is None else str(lim_stats.lower_bound),
        "seconds": round(CLOCK() - t0, 3),
        "on_record": known,
    }
    if (
        known is not None
        and lim_cost is not None
        and limits["status"] == "optimal"
        and abs(float(lim_cost) - float(known)) > 1e-9
    ):
        raise RuntimeError(  # rule 9: a fresh optimum that differs from the record is a bug
            f"instance '{inst.instance_id}': optimum under the limits {lim_cost} differs "
            f"from the one on record {known} (notes/headroom/records.jsonl)"
        )
    seeds = [] if lim_plan is None else [without_discards(inst, lim_plan)]
    share, share_secs = timed(share_plan, free, w)
    if share is not None:
        seeds.append(share)
    root = fluid_bound_heuristic(w)(PrepState.initial(free), free)
    t0 = CLOCK()
    plan, cost, stats = ExactSearch(w).search(free, budget, seeds)
    secs = CLOCK() - t0
    lower = cost if not stats.stopped else stats.lower_bound
    exact_st, exact_dag = plan_record(free, "exact", plan, secs)
    exact_st.update(
        status=_status(cost, stats),
        lower_bound=None if lower is None else str(lower),
        nodes=stats.nodes_expanded,
    )
    producers = {"exact": exact_st}
    dags = {"exact": exact_dag}
    producers["share"], dags["share"] = plan_record(free, "share", share, share_secs)
    if NOW["opts"].get("search", "1") != "0":
        found = run_search(free, search_settings())
        producers["search"], dags["search"] = found["stats"], found["dag"]
    for st in producers.values():
        if st.get("cost") is not None and lower is not None and lower > 0:
            c = Rational.parse(st["exact"])
            if c < lower:  # a plan below a proved bound is a bug (rule 9)
                raise RuntimeError(f"instance '{inst.instance_id}': cost {c} < bound {lower}")
            st["gap"] = float(c - lower) / float(lower)  # report only; c and lower stay exact
    return [
        {
            "mode": "free",
            "problem": free.to_dict(),
            "root_bound": str(root),
            "limits_exact": limits,
            "producers": producers,
            "dags": dags,
        }
    ]


SCRIPTS = str(ROOT / "scripts")


def _scripts_importable() -> None:
    """Make `scripts/` importable (`bench`, `headroom_share`), adding it to `sys.path` once:
    repeated calls leave the import path as it is."""
    if SCRIPTS not in sys.path:
        sys.path.insert(0, SCRIPTS)


def published_methods(opts: dict[str, str]) -> list[str]:
    """RE5's published methods: every one in `bench.PUBLISHED` when `methods` is left out or
    is `all`, else the names given, in `bench.PUBLISHED`'s order. An unknown name raises, so
    a typo stops the run before anything is written. `main` resolves the list once and passes
    it on explicitly, so execution, identity and validation use the same names."""
    _scripts_importable()
    import bench

    known = list(bench.PUBLISHED)
    given = opts.get("methods", "all")
    if given == "all":
        return known
    names = given.split(",")
    unknown = sorted(set(names) - set(known))
    if unknown or not names:
        raise ValueError(f"RE5: unknown methods {unknown}; known: {', '.join(known)} or all")
    return [k for k in known if k in names]


class _RE5Options(dict[str, str]):
    """Keep the resolved order for workers and the same CSV string for JSON records."""

    def __init__(self, opts: dict[str, str], methods: list[str]) -> None:
        self.methods = tuple(methods)
        super().__init__(opts, methods=",".join(self.methods))


def _method_names(opts: dict[str, str]) -> tuple[str, ...]:
    # Direct callers of re5, run_identity and resume can also pass raw CLI options.
    return opts.methods if isinstance(opts, _RE5Options) else tuple(published_methods(opts))


def re5(inst: Instance) -> list[dict[str, Any]]:
    _scripts_importable()
    import bench
    from meda.solvers.baselines.paper_graph import NotApplicable, emit

    free = inst.without_execution_limits()
    producers: dict[str, Any] = {}
    dags: dict[str, Any] = {}
    for name in _method_names(NOW["opts"]):
        make = bench.PUBLISHED[name]
        t0 = CLOCK()
        try:
            plan = emit(free, make(free))
            producers[name], dags[name] = plan_record(free, name, plan, CLOCK() - t0)
        except NotApplicable as e:
            producers[name] = {"cost": None, "na": str(e)[:200], "seconds": round(CLOCK() - t0, 3)}
        except (IllegalActionError, ValueError, AssertionError) as e:
            producers[name] = {"cost": None, "error": f"{type(e).__name__}: {e}"[:200]}
    found = run_search(free, search_settings())
    producers["search"], dags["search"] = found["stats"], found["dag"]
    return [{"mode": "free", "problem": free.to_dict(), "producers": producers, "dags": dags}]


RE6_MS = "2,3,4,5,6,7,8,9,10"


def _impossible(inst: Instance, m: int) -> str | None:
    """A proved reason that no plan exists at mixer size `m`: a target that no pure stock
    satisfies (by the output rule's own exact test, `linf_distance <= tolerance`) needs a mixed
    droplet, a mixed droplet holds at most M units, and an output takes from one droplet. A
    target a pure stock satisfies may be delivered straight from its reservoir, whatever M."""
    n = len(inst.fluids)
    for t in inst.targets:
        if t.droplet_volume <= m:
            continue
        pure = any(
            linf_distance(Composition.pure(f, n), t.composition) <= t.tolerance for f in range(n)
        )
        if not pure:
            return (
                f"target {t.id} needs a mixed droplet of {t.droplet_volume} units (no pure stock "
                f"is within its tolerance), M is {m}"
            )
    return None


def _search_status(problem: Instance) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Our method's stats and graph with a `status`: `ok` (a validated plan), `timeout` (the
    CPU cap stopped it without a plan), `no_plan` (it ended without one) or `no_start` (the
    search refused to start: `SearchNoStartError`). Nothing else is caught: invalid settings or
    an invalid graph stop the run (rule 9)."""
    settings = search_settings()  # invalid settings raise here, never become a status
    try:
        found = run_search(problem, settings)
    except SearchNoStartError as e:
        return {"cost": None, "status": "no_start", "reason": str(e)[:300]}, None
    st = found["stats"]
    if st["cost"] is not None:
        st["status"] = "ok"
    else:
        st["status"] = "timeout" if st["capped"] else "no_plan"
    return st, found["dag"]


def re6(inst: Instance) -> list[dict[str, Any]]:
    """One record per M. `status`: `impossible` (proved: `_impossible`), `unsupported` (the
    problem cannot be posed at this M; the error is kept) or `run`; then each method's own
    `status`. The search runs whatever the planner did: a planner failure is not a proof."""
    out = []
    ms = [int(m) for m in NOW["opts"].get("ms", RE6_MS).split(",")]
    for m in ms:
        chip = replace(inst.chip, max_mix_volume=m, min_mix_volume=min(inst.chip.min_mix_volume, m))
        rec: dict[str, Any] = {"mode": "free", "M": m, "producers": {}, "dags": {}}
        reason = _impossible(inst, m)
        if reason is not None:
            out.append({**rec, "status": "impossible", "reason": reason})
            continue
        try:
            problem = replace(inst, chip=chip).without_execution_limits()
        except ValueError as e:
            out.append({**rec, "status": "unsupported", "reason": str(e)[:300]})
            continue
        rec["status"] = "run"
        rec["problem"] = problem.to_dict()
        plan, secs = timed(share_plan, problem, NOW["weights"])
        share, rec["dags"]["share"] = plan_record(problem, "share", plan, secs)
        share["status"] = "ok" if plan is not None else "no_plan"
        rec["producers"]["share"] = share
        if NOW["opts"].get("search", "1") != "0":
            rec["producers"]["search"], rec["dags"]["search"] = _search_status(problem)
        out.append(rec)
    return out


EXPERIMENTS: dict[str, Callable[..., list[dict[str, Any]]]] = {
    "RE1": re1,
    "RE2": re2,
    "RE3": re3,
    "RE4": re4,
    "RE5": re5,
    "RE6": re6,
}
DEFAULT_SETS = {
    "RE1": RE1_SETS,
    "RE2": RE1_SETS,
    "RE3": RE1_SETS,
    "RE4": RE4_SETS,
    "RE5": RE5_SETS,
    "RE6": RE6_SETS,
}


# --------------------------------------------------------------------------- driver


def problems(exp: str, sets: list[str], limit: int | None) -> list[dict[str, Any]]:
    """Each task: set, id, the instance as JSON, and (RE4 `e2`) the optimum on record."""
    out: list[dict[str, Any]] = []
    for name in sets:
        if name == "e2":
            _scripts_importable()
            import headroom_share as hs

            recs = [json.loads(x) for x in (ROOT / "notes/headroom/records.jsonl").open()]
            proved = {r["id"]: r["optimum"] for r in recs if r.get("source") == "e2"}
            found = []
            for t in hs.tasks({"e2"}, None):
                rid = f"{t['rec']['cell']}-{t['rec']['index']}"
                if proved.get(rid) is None:
                    continue
                inst, _, _ = hs.load_task(t)
                if inst is not None:
                    found.append({"set": "e2", "id": rid, "instance": inst.to_json(),
                                  "known": str(proved[rid])})  # fmt: skip
            out += found[:limit]
            continue
        bench = BenchmarkSet.read("tiny_exact_v1" if name == "tiny" else name)
        insts = bench.instances
        if exp == "RE6":
            insts = tuple(sorted(insts, key=lambda i: i.instance_id)[:RE6_PER_SET])
        out += [{"set": name, "id": i.instance_id, "instance": i.to_json()} for i in insts[:limit]]
    return out


def _init(costs: str, opts: dict[str, str]) -> None:
    NOW["weights"] = CostWeights.from_dict(
        yaml.safe_load((ROOT / "configs/costs" / f"{costs}.yaml").read_text())
    )
    NOW["opts"] = opts


def _run(args: tuple[str, dict[str, Any]]) -> list[dict[str, Any]]:
    exp, task = args
    inst = Instance.from_json(task["instance"])
    fn = EXPERIMENTS[exp]
    found = fn(inst, task.get("known")) if exp == "RE4" else fn(inst)
    base = {"exp": exp, "set": task["set"], "id": task["id"]}
    return [{**base, **r} for r in found]


# --------------------------------------------------------------------------- records and resume
#
# One JSON line per record; a problem gives one record (RE3-RE5), one per mode (RE1), per
# budget and mode (RE2) or per M (RE6). A problem counts as done only when ALL its expected
# rows are on file. Every record carries the identity of the run that made it (`run`); a
# restart must match it exactly. Safe to change between restarts: `workers` (and nothing
# else; `out` names the file itself).


def _row(r: dict[str, Any]) -> tuple[Any, ...]:
    """Which of a problem's records `r` is."""
    return (r.get("budget"), r.get("mode"), r.get("M"))


def expected_rows(exp: str, opts: dict[str, str]) -> set[tuple[Any, ...]]:
    """The rows one problem must have for `exp` with these options."""
    if exp == "RE1":
        return {(None, "limits", None), (None, "free", None)}
    if exp == "RE2":
        budgets = opts.get("budget", "cpu,sims").split(",")
        return {(b, mode, None) for b in budgets for mode in ("limits", "free")}
    if exp == "RE6":
        return {(None, "free", int(m)) for m in opts.get("ms", RE6_MS).split(",")}
    return {(None, "free", None)}


def effective_options(exp: str, opts: dict[str, str]) -> dict[str, str]:
    """`opts` with every default this experiment uses written out, so that a later change of
    a default cannot pass for the same run."""
    eff = dict(opts)
    if exp != "RE1":
        eff.setdefault("sims", str(METHOD_V3.sims))
        eff.setdefault("seconds", str(METHOD_V3.seconds))
    defaults = {
        "RE2": {"budget": "cpu,sims", "sims_cap_seconds": str(SIMS_CAP_SECONDS)},
        "RE4": {"exact_seconds": "60", "search": "1"},
        "RE6": {"ms": RE6_MS, "search": "1", "per_set": str(RE6_PER_SET)},
    }
    for k, v in defaults.get(exp, {}).items():
        eff.setdefault(k, v)
    if exp == "RE5":  # resolved once: left out and `all` are the same run; a typo raises
        eff["methods"] = ",".join(_method_names(opts))
    return eff


def expected_producers(exp: str, opts: dict[str, str], r: dict[str, Any]) -> set[str]:
    """The producers record `r` must hold. A producer that ran and failed or did not apply is
    present (its stats say so); a missing one means the record is incomplete."""
    search = {"search"} if opts.get("search", "1") != "0" else set()
    if exp == "RE1":
        return {"share"}
    if exp == "RE2":
        return {"search"}
    if exp == "RE3":
        return {"construction", "share", "search", "search_plain"}
    if exp == "RE4":
        return {"exact", "share"} | search
    if exp == "RE5":
        return set(_method_names(opts)) | {"search"}
    return {"share"} | search if r.get("status") == "run" else set()  # RE6


RE6_STATUSES = {"run", "impossible", "unsupported"}
"""RE6 record statuses; only `impossible` and `unsupported` skip the methods, with a reason."""
RE6_METHOD_STATUSES = {
    "share": {"ok", "no_plan"},
    "search": {"ok", "no_plan", "no_start", "timeout"},
}


def check_record(exp: str, opts: dict[str, str], r: dict[str, Any]) -> tuple[list[str], list[str]]:
    """(malformed, incomplete): what is wrong with record `r`. Malformed is what this runner
    never writes (an unknown or missing status, a skipped M without its reason, a status that
    contradicts the cost); incomplete is what a cut-short run leaves (an expected producer
    missing, a successful plan without its graph). A producer that ran and failed, timed out
    without a plan or did not apply is present and complete: its stats say so."""
    bad: list[str] = []
    missing: list[str] = []
    producers = r.get("producers")
    if not isinstance(producers, dict):
        return ["no producers field"], []
    dags = r.get("dags", {})
    if not isinstance(dags, dict):
        return ["invalid dags field"], []
    if exp == "RE6":
        status = r.get("status")
        if not isinstance(status, str) or status not in RE6_STATUSES:
            return [f"RE6 status {status!r} is not one of {sorted(RE6_STATUSES)}"], []
        if status != "run":
            reason = r.get("reason")
            if not isinstance(reason, str) or not reason.strip():
                bad.append(f"RE6 status {status!r} without a reason")
            if producers or dags:
                bad.append(f"RE6 status {status!r} cannot have producers or graphs")
            return bad, missing

    expected = expected_producers(exp, opts, r)
    for name in sorted(expected - set(producers)):
        missing.append(f"producer {name} missing")
    if exp == "RE6":
        for name in sorted((set(producers) | set(dags)) - expected):
            bad.append(f"unexpected RE6 method {name}")
    for name, st in sorted(producers.items()):
        if not isinstance(st, dict):
            bad.append(f"producer {name} has invalid stats")
            continue
        has_plan = st.get("cost") is not None
        if exp == "RE6" and name in expected:
            allowed = RE6_METHOD_STATUSES[name]
            method_status = st.get("status")
            if not isinstance(method_status, str) or method_status not in allowed:
                bad.append(f"{name} status {method_status!r} is not one of {sorted(allowed)}")
            elif (method_status == "ok") != has_plan:
                bad.append(f"{name} status {method_status!r} with cost {st.get('cost')!r}")
            if not has_plan and dags.get(name) is not None:
                bad.append(f"{name} has a graph without a plan")
        if has_plan and not dags.get(name):
            missing.append(f"producer {name} has a plan but no graph")
    return bad, missing


def run_identity(
    exp: str, sets: list[str], limit: int | None, costs: str, opts: dict[str, str]
) -> dict[str, Any]:
    """Everything that can change a result: code, experiment, inputs, costs (by content),
    options with their defaults."""
    cost_file = ROOT / "configs/costs" / f"{costs}.yaml"
    return {
        "commit": commit(),
        "exp": exp,
        "sets": list(sets),
        "limit": limit,
        "costs": costs,
        "costs_sha256": hashlib.sha256(cost_file.read_bytes()).hexdigest(),
        "options": effective_options(exp, opts),
    }


def read_records(path: Path) -> tuple[list[dict[str, Any]], str | None]:
    """The records in `path` and the unfinished last line, if any (a write cut off before its
    newline, e.g. a crash). Any other line that is not JSON is an error: the file was edited
    or damaged, and nothing guesses what it meant. Duplicate rows are an error too."""
    lines = path.read_text().split("\n")
    tail = lines.pop()  # "" when the file ends with a newline
    recs = []
    for no, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            recs.append(json.loads(line))
        except json.JSONDecodeError as e:
            raise ValueError(
                f"{path}: line {no} is not valid JSON ({e}) and is not the last line, so it is "
                f"not an interrupted write; the file was edited or damaged"
            ) from None
    seen: dict[tuple[Any, ...], int] = {}
    for i, r in enumerate(recs):
        key = (r.get("exp"), r.get("set"), r.get("id"), *_row(r))
        if key in seen:
            same = "identical" if recs[seen[key]] == r else "conflicting"
            raise ValueError(f"{path}: {same} duplicate records for {key}")
        seen[key] = i
    return recs, (tail if tail.strip() else None)


def resume(path: Path, identity: dict[str, Any], opts: dict[str, str]) -> set[tuple[str, str]]:
    """The (set, id) of every problem `path` already holds in full. Refuses (before anything
    is written) records from another run, or any resume from uncommitted code. Incomplete
    problems and an unfinished last line are dropped from `path` to be run again, after the
    original file is copied to `<out>.bak-<time>` (nothing is lost)."""
    if not path.exists():
        return set()
    recs, tail = read_records(path)
    if recs and identity["commit"].endswith("+dirty"):
        raise ValueError(
            f"{path}: holds records, and the code has uncommitted changes ({identity['commit']}"
            f"), so they cannot be shown to come from the same code; commit, or use a new out"
        )
    for r in recs:
        if r.get("run") != identity:
            theirs = r.get("run")
            diff = (
                "they predate run identities"
                if theirs is None
                else ", ".join(
                    f"{k}: {theirs.get(k)!r} on file, {v!r} now"
                    for k, v in identity.items()
                    if theirs.get(k) != v
                )
            )
            raise ValueError(
                f"{path}: records from another run ({diff}); start a new out file (only "
                f"`workers` may change between restarts)"
            )
    want = expected_rows(identity["exp"], opts)
    rows: dict[tuple[str, str], set[tuple[Any, ...]]] = defaultdict(set)
    for r in recs:
        rows[(r["set"], r["id"])].add(_row(r))
    for key, have in rows.items():
        if not have <= want:
            raise ValueError(f"{path}: problem {key} has rows {sorted(map(str, have - want))} "
                             f"that this run does not make")  # fmt: skip
    lacking = set()
    for r in recs:
        bad, missing = check_record(identity["exp"], opts, r)
        if bad:  # never written by this runner: stop, leave the file as it is
            raise ValueError(f"{path}: malformed record {(r['set'], r['id'], *_row(r))}: "
                             f"{'; '.join(bad)}")  # fmt: skip
        if missing:  # what a cut-short run leaves: run the problem again
            lacking.add((r["set"], r["id"]))
    done = {key for key, have in rows.items() if have == want and key not in lacking}
    partial = sorted(key for key in rows if key not in done)
    if partial or tail is not None:
        backup = _backup(path)
        kept = [r for r in recs if (r["set"], r["id"]) in done]
        tmp = path.with_name(f"{path.name}.tmp")
        tmp.write_text("".join(json.dumps(r) + "\n" for r in kept))
        os.replace(tmp, path)
        names = ", ".join(f"{s}/{i}" for s, i in partial)
        print(
            f"{path}: {len(partial)} incomplete problems ({names})"
            f"{' and an unfinished last line' if tail is not None else ''} dropped to run "
            f"again; the original file is kept as {backup}"
        )
    return done


def _backup(path: Path) -> Path:
    """A copy of `path` under a name no earlier backup has (`<out>.bak-<time>`, then `-1`,
    `-2`, ...), created exclusively, so two recoveries in the same second keep both."""
    data = path.read_bytes()
    stamp = time.strftime("%Y%m%dT%H%M%S")
    for n in itertools.count():
        backup = path.with_name(f"{path.name}.bak-{stamp}" + (f"-{n}" if n else ""))
        try:
            with backup.open("xb") as fh:
                fh.write(data)
        except FileExistsError:
            continue
        return backup
    raise AssertionError("unreachable")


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


# --------------------------------------------------------------------------- summary


def _ratio_lines(
    pairs: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]], what: str
) -> list[str]:
    lines = []
    for name, ps in sorted(pairs.items()):
        both = [(a, b) for a, b in ps if a.get("cost") is not None and b.get("cost") is not None]
        if not both:
            lines.append(f"{name}: no pair with two plans ({len(ps)} problems)")
            continue
        changed = sum(a["signature"] != b["signature"] for a, b in both)
        lower = sum(b["cost"] < a["cost"] for a, b in both)
        higher = sum(b["cost"] > a["cost"] for a, b in both)
        total = sum(b["cost"] for _, b in both) / sum(a["cost"] for a, _ in both)
        ratio = mean(b["cost"] / a["cost"] for a, b in both)
        lines.append(
            f"{name}: {len(both)} pairs; graphs changed {changed}; {what} cheaper {lower}, "
            f"dearer {higher}; summed cost ratio {total:.4f}, mean {ratio:.4f}"
        )
    return lines


def _proved_under_limits(limits: dict[str, Any]) -> Rational | None:
    """RE4: the optimum under the limits if proved, by this run or on record, else None."""
    if limits["status"] == "optimal" and limits["cost"] is not None:
        return Rational.parse(limits["cost"])
    if limits.get("on_record") is not None:
        return Rational.parse(limits["on_record"])
    return None


def _counts(c: Counter[str]) -> str:
    return ", ".join(f"{k} {v}" for k, v in sorted(c.items()))


def _re6_status(r: dict[str, Any]) -> str:
    """A record's status; records made before statuses existed carry `unreachable`."""
    if "status" in r:
        return str(r["status"])
    return "unreachable (old record)" if "unreachable" in r else "run"


def _method_status(r: dict[str, Any], p: str) -> str | None:
    """RE6: method `p`'s status on a record, None if it did not run."""
    st = r["producers"].get(p)
    if st is None:
        return None
    if "status" in st:
        return str(st["status"])
    return "ok" if st.get("cost") is not None else "no_plan"


def summarise(path: Path) -> str:
    recs, tail = read_records(path)
    if tail is not None:
        print(f"{path}: an unfinished last line is left out of the summary", file=sys.stderr)
    if not recs:
        return "no records"
    exp = recs[0]["exp"]
    opts = sorted({json.dumps(r.get("opts", {}), sort_keys=True) for r in recs})
    lines = [
        f"{exp}: {len(recs)} records, commits {sorted({r['commit'] for r in recs})}, "
        f"options {' '.join(opts)}"
    ]
    if exp in ("RE1", "RE2"):
        prod = "share" if exp == "RE1" else "search"
        by: dict[tuple[str, str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
        for r in recs:
            by[(r["set"], r["id"], r.get("budget", ""))][r["mode"]] = r["producers"][prod]
        pairs: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
        left_out: dict[str, int] = defaultdict(int)
        for (name, _, budget), modes in by.items():
            if "limits" in modes and "free" in modes:
                key = f"{name} {budget}".strip()
                if budget == "sims" and (modes["limits"]["capped"] or modes["free"]["capped"]):
                    left_out[key] += 1  # not equal simulations any more
                    continue
                pairs[key].append((modes["limits"], modes["free"]))
        lines += _ratio_lines(pairs, "free")
        for key, n in sorted(left_out.items()):
            lines.append(f"{key}: {n} pairs left out (a run hit the safety cap)")
        if exp == "RE2":
            for budget in sorted({r["budget"] for r in recs}):
                for mode in ("limits", "free"):
                    rs = [
                        r["producers"]["search"]
                        for r in recs
                        if r["mode"] == mode and r["budget"] == budget
                    ]
                    if not rs:
                        continue
                    lines.append(
                        f"{budget} {mode}: mean leaves {mean(r['leaves'] for r in rs):.0f}, "
                        f"mean CPU s {mean(r['seconds'] for r in rs):.1f}, CPU cap hit "
                        f"{sum(r['capped'] for r in rs)}, plan-length cap bound on "
                        f"{sum(r['cap_hits'] > 0 for r in rs)}"
                    )
    elif exp in ("RE3", "RE5"):
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in recs:
            groups[r["set"]].append(r)
        ref = "construction" if exp == "RE3" else "search"
        for name, rs in sorted(groups.items()):
            names = sorted({p for r in rs for p in r["producers"]})
            parts = []
            for p in names:
                both = [
                    (r["producers"][p]["cost"], r["producers"][ref]["cost"])
                    for r in rs
                    if r["producers"].get(p, {}).get("cost") is not None
                    and r["producers"].get(ref, {}).get("cost") is not None
                ]
                if both:
                    parts.append(f"{p} {mean(a / b for a, b in both):.4f} (n {len(both)})")
            lines.append(f"{name}: mean cost / {ref}: " + "; ".join(parts))
    elif exp == "RE4":
        for name in sorted({r["set"] for r in recs}):
            rs = [r for r in recs if r["set"] == name]
            opt = sum(r["producers"]["exact"].get("status") == "optimal" for r in rs)
            parts = [f"{name}: {len(rs)} problems, {opt} certified chip-free"]
            for p in ("exact", "share", "search"):
                gaps = [r["producers"][p]["gap"] for r in rs if "gap" in r["producers"].get(p, {})]
                if gaps:
                    parts.append(f"{p} mean gap {mean(gaps):.4f}, max {max(gaps):.4f}")
            # the free optimum against a PROVED optimum under the limits (this run's, or the
            # one on record); a timed-out run's incumbent is not an optimum. Dropping the limits
            # only adds plans, so "above" means a bug and is printed by name, never folded in.
            below = equal = unproved = 0
            above: list[str] = []
            for r in rs:
                if r["producers"]["exact"].get("status") != "optimal":
                    continue
                limits = _proved_under_limits(r["limits_exact"])
                free = Rational.parse(r["producers"]["exact"]["exact"])
                if limits is None:
                    unproved += 1
                elif free < limits:
                    below += 1
                elif free == limits:
                    equal += 1
                else:
                    above.append(r["id"])
            lim_opt = sum(r["limits_exact"]["status"] == "optimal" for r in rs)
            parts.append(
                f"this run certified {lim_opt} under the limits; of the {opt} certified chip-free, "
                f"the free optimum is below the proved optimum under the limits on {below}, "
                f"equal on {equal}, no proved optimum under the limits on {unproved}"
            )
            if above:
                parts.append(
                    f"ABOVE the proved optimum under the limits (a bug) on {len(above)}: "
                    f"{', '.join(above)}"
                )
            lines.append("; ".join(parts))
    elif exp == "RE6":
        by_m: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for r in recs:
            # Earlier files predate run identities and explicit method statuses.
            if "run" in r:
                record_opts = r["run"].get("options", r.get("opts", {}))
                bad, missing = check_record("RE6", record_opts, r)
                if bad or missing:
                    raise ValueError(
                        f"{path}: invalid RE6 record {(r['set'], r['id'], r['M'])}: "
                        f"{'; '.join(bad + missing)}"
                    )
            by_m[r["M"]].append(r)
        for m, rs in sorted(by_m.items()):
            kinds = Counter(_re6_status(r) for r in rs)
            parts = [f"M {m}: {len(rs)} problems ({_counts(kinds)})"]
            for p in ("share", "search"):
                done = Counter(s for r in rs if (s := _method_status(r, p)) is not None)
                if not done:
                    continue
                part = f"{p} {_counts(done)}"
                st = [r["producers"][p] for r in rs if _method_status(r, p) == "ok"]
                if st:
                    part += (
                        f"; on ok: mean cost {mean(s['cost'] for s in st):.1f}, "
                        f"mixes {mean(s['mixes'] for s in st):.2f}, "
                        f"waste {mean(s['waste'] for s in st):.2f}, "
                        f"CPU s {mean(s['seconds'] for s in st):.2f}"
                    )
                parts.append(part)
            lines.append("; ".join(parts))
        # paired view: the raw means above are over different problems at each M (a small M
        # reaches fewer, easier ones), so each M is also compared with the largest M run, per
        # method, only on the problems where that method has a validated plan at both
        top = max(by_m)
        best = {(r["set"], r["id"]): r for r in by_m[top]}
        for p in ("share", "search"):
            parts = []
            for m, rs in sorted(by_m.items()):
                ratios = [
                    r["producers"][p]["cost"] / best[(r["set"], r["id"])]["producers"][p]["cost"]
                    for r in rs
                    if (r["set"], r["id"]) in best
                    and _method_status(r, p) == "ok"
                    and _method_status(best[(r["set"], r["id"])], p) == "ok"
                ]
                if ratios:
                    parts.append(f"M {m} {mean(ratios):.4f} (n {len(ratios)})")
            if parts:
                lines.append(
                    f"{p} mean cost / cost at M {top}, paired on matched successes: "
                    + "; ".join(parts)
                )
    return "\n".join(lines)


def main(argv: list[str]) -> None:
    args = dict(a.split("=", 1) for a in argv)
    unknown = set(args) - {"exp", "sets", "limit", "workers", "out", "costs", "summary", *OPTIONS}
    if unknown:  # a mistyped option must not run silently with the default
        raise SystemExit(f"unknown arguments {sorted(unknown)}; see the module docstring")
    if "summary" in args:
        print(summarise(Path(args["summary"])))
        return
    exp = args.get("exp", "").upper()
    if exp not in EXPERIMENTS:
        raise SystemExit(f"exp must be one of {sorted(EXPERIMENTS)} (RE7: graph_report.py)")
    sets = args.get("sets", ",".join(DEFAULT_SETS[exp])).split(",")
    limit = int(args["limit"]) if "limit" in args else None
    costs = args.get("costs", "geometric")
    opts = {k: v for k, v in args.items() if k in OPTIONS}
    if exp == "RE5":  # resolved once here: workers, identity and checks all see this list
        opts = _RE5Options(opts, published_methods(opts))
    out = Path(args.get("out", f"outputs/stage_ab/{exp.lower()}.jsonl"))
    out.parent.mkdir(parents=True, exist_ok=True)
    identity = run_identity(exp, sets, limit, costs, opts)
    done = resume(out, identity, opts)
    todo = [t for t in problems(exp, sets, limit) if (t["set"], t["id"]) not in done]
    stamp = identity["commit"]
    print(f"{exp}: {len(todo)} problems to run ({len(done)} already in {out}); commit {stamp}")
    with Pool(int(args.get("workers", 1)), _init, (costs, opts)) as pool:
        for recs in pool.imap_unordered(_run, [(exp, t) for t in todo]):
            write_problem(out, recs, exp, opts, {"commit": stamp, "costs": costs, "opts": opts,
                                                 "run": identity})  # fmt: skip
            print(f"{recs[0]['set']} {recs[0]['id']}: done", flush=True)
    print(summarise(out))


def write_problem(
    out: Path, recs: list[dict[str, Any]], exp: str, opts: dict[str, str], stamp: dict[str, Any]
) -> None:
    """Append one problem's records in a single write, after checking that they are exactly
    the expected rows, each a valid, complete record (`check_record`). A crash mid-write leaves an
    unfinished last line or a problem with rows missing, which `resume` finds and runs again."""
    want = expected_rows(exp, opts)
    rows = [_row(r) for r in recs]
    if len(set(rows)) != len(rows) or set(rows) != want:
        raise RuntimeError(
            f"instance '{recs[0]['id']}': the experiment returned rows {sorted(map(str, rows))}, "
            f"expected {sorted(map(str, want))}"
        )
    for r in recs:
        bad, missing = check_record(exp, opts, r)
        if bad or missing:
            raise RuntimeError(
                f"instance '{r['id']}': row {_row(r)} not written: {'; '.join(bad + missing)}"
            )
    text = "".join(json.dumps({**r, **stamp}) + "\n" for r in recs)
    with out.open("a") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())


if __name__ == "__main__":
    main(sys.argv[1:])
