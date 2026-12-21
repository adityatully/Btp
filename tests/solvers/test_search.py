"""Our method as a library solver (`meda.solvers.search`, SPEC 10.5, plan 9.2): the plans are
legal and never dearer than the method's own first plan, runs are deterministic with the
finisher's switch pinned, chip-free problems are searched without discards, the budgets do what
they say, and the plans match method-v3 run through the environment by `search_check.py`."""

from __future__ import annotations

import importlib.util
import math
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from meda.core.actions import Discard
from meda.core.composition import Rational
from meda.core.costs import CostWeights
from meda.core.dag import MixingDAG, validate
from meda.core.problem import Instance
from meda.core.rules import replay
from meda.generators.benchmark_io import BenchmarkSet
from meda.solvers.base import SolveBudget
from meda.solvers.fallback import cheapest_construction
from meda.solvers.search import METHOD_V3, SearchReport, SearchSettings, SearchSolver
from tests.core.helpers import chip, dilution, load_yaml

ROOT = Path(__file__).resolve().parents[2]
GEOMETRIC = CostWeights.from_dict(load_yaml("costs/geometric.yaml"))
# deterministic: greedy MRCM at every leaf (switch pinned), no CPU cap
PINNED = SearchSettings(sims=16, seconds=None, switch_mean=math.inf)
# 7/100 sample at M = 5 (D-110): the plain sharing pass pays 216, the best known plan 81
SEVEN = dilution([(7, 100)], chip_limits=chip(max_mix_volume=5))


def checked(instance: Instance, report: SearchReport) -> Rational:
    """The report's plan replays to success, validates, and costs what the report says."""
    assert report.plan is not None and report.cost is not None
    final, totals, deltas = replay(instance, report.plan)
    assert final.is_success
    validate(MixingDAG.from_deltas(instance, deltas, totals, "search"), instance).raise_if_invalid()
    assert GEOMETRIC.scalar(totals, instance.fluids) == report.cost
    return report.cost


def test_method_v3_settings() -> None:
    v3 = METHOD_V3
    assert (v3.sims, v3.seconds, v3.first_plan) == (256, 900.0, True)  # D-79
    assert (v3.switch_mean, v3.switch_min_leaves, v3.tier_share) == (20.0, 3, 0.5)  # D-75, D-74
    assert v3.max_plan_length is None and v3.mrcm


@pytest.mark.parametrize("free", [False, True], ids=["limits", "chip_free"])
def test_beats_its_first_plan_on_seven_hundredths(free: bool) -> None:
    inst = SEVEN.without_execution_limits() if free else SEVEN
    report = SearchSolver(GEOMETRIC, PINNED).run(inst)
    assert report.first is not None and report.first[1] == Rational.of(216)
    cost = checked(inst, report)
    assert Rational.of(81) <= cost < Rational.of(216)  # 81: the proved optimum at S = 2
    assert report.played_to_end and not report.capped
    assert [c for _, c in report.trace] == sorted({c for _, c in report.trace}, reverse=True)
    if free:
        assert not any(isinstance(a, Discard) for a in report.plan or ())
        assert report.plan_length_cap == 4 * len(report.first[0])
    else:
        assert report.plan_length_cap is None and report.cap_hits == 0


def test_deterministic_with_the_switch_pinned() -> None:
    inst = SEVEN.without_execution_limits()
    a = SearchSolver(GEOMETRIC, PINNED).run(inst)
    b = SearchSolver(GEOMETRIC, PINNED).run(inst)
    assert (a.plan, a.cost, a.leaves, a.moves) == (b.plan, b.cost, b.leaves, b.moves)
    assert [c for _, c in a.trace] == [c for _, c in b.trace]


def test_solve_returns_a_validated_dag() -> None:
    res = SearchSolver(GEOMETRIC, PINNED).solve(SEVEN.without_execution_limits())
    assert res.status == "feasible" and res.producer == "search"
    assert res.dag is not None and res.cost is not None and res.nodes_expanded > 0
    assert validate(res.dag, SEVEN.without_execution_limits()).ok


def test_budgets() -> None:
    with pytest.raises(ValueError, match=r"test-dilution.*max_nodes"):
        SearchSolver(GEOMETRIC, PINNED).solve(SEVEN, SolveBudget(max_nodes=10))
    ticks = iter(range(10**9))  # a fake CPU clock: each read is one more second
    fake = SearchSolver(GEOMETRIC, PINNED, clock=lambda: float(next(ticks)))
    report = fake.run(SEVEN, replace(PINNED, seconds=50))
    assert report.capped and not report.played_to_end
    assert report.cost is not None and report.cost <= Rational.of(216)  # the first plan at least
    res = fake.solve(SEVEN, SolveBudget(max_seconds=50))
    assert res.status == "feasible" and res.cost is not None and res.cost <= Rational.of(216)


def test_plan_length_cap_without_a_first_plan(monkeypatch: pytest.MonkeyPatch) -> None:
    # the planner finds nothing from the empty chip: the cap is sized from the construction,
    # and with no construction either the search refuses to guess a cap
    import meda.solvers.search as search_module

    free = SEVEN.without_execution_limits()
    real = search_module.finish_from

    def no_plan_from_empty(state: Any, *args: Any, **kwargs: Any) -> Any:
        return None if state.step == 0 else real(state, *args, **kwargs)

    monkeypatch.setattr(search_module, "finish_from", no_plan_from_empty)
    made = cheapest_construction(free, GEOMETRIC)
    assert made is not None
    report = SearchSolver(GEOMETRIC, PINNED).run(free)
    assert report.first is None and report.plan_length_cap == 4 * len(made[0])
    checked(free, report)
    monkeypatch.setattr(search_module, "cheapest_construction", lambda *_: None)
    with pytest.raises(
        search_module.SearchNoStartError, match=r"test-dilution.*set max_plan_length"
    ):
        SearchSolver(GEOMETRIC, PINNED).run(free)


def test_plan_length_cap_binds_and_is_counted() -> None:
    inst = SEVEN.without_execution_limits()
    report = SearchSolver(GEOMETRIC, PINNED).run(inst, replace(PINNED, max_plan_length=5))
    assert report.plan_length_cap == 5 and report.cap_hits > 0
    assert report.plan is not None and len(report.plan) <= 5
    checked(inst, report)


@pytest.mark.parametrize(
    "bad",
    [
        {"sims": 0},
        {"seconds": 0},
        {"switch_min_leaves": 0},
        {"tier_share": 2},
        {"max_plan_length": 0},
    ],
)
def test_bad_settings_raise(bad: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="search settings"):
        SearchSettings(**bad)


def _search_check() -> Any:
    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(
        "search_equivalence", ROOT / "scripts/search_equivalence.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["search_equivalence"] = module
    spec.loader.exec_module(module)
    return module


def test_same_plans_as_the_old_script() -> None:
    """Plan 9.2's check on one quick problem (the full check is `scripts/search_equivalence.py`
    on 20): with the problem's limits, fixed simulations and the switch pinned, the library
    search and `search_check.py` through the environment agree field by field."""
    eq = _search_check()
    bench = BenchmarkSet.read("val_s4_v2")
    inst = min(bench.instances, key=lambda i: i.instance_id)
    rec = eq.check((eq.tasks(["val_s4_v2"], 1)[0], 4))
    assert rec["id"] == inst.instance_id
    assert rec["ok"], rec["same"]


def test_without_mrcm_the_leaves_get_the_plain_pass() -> None:
    """The RE3 ablation: same search, plain sharing pass at every leaf."""
    inst = SEVEN.without_execution_limits()
    report = SearchSolver(GEOMETRIC, replace(PINNED, mrcm=False)).run(inst)
    assert report.finish_mode == "share" and report.switched_at is None
    assert checked(inst, report) <= Rational.of(216)
