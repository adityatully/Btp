"""The graph report (Stage B, SPEC 12.4, plan 9.4): hand-worked graphs whose numbers are known,
the exact order search against brute force over every order, and the fallback bound.

Every expected number below was worked out by hand from the plan, not read off the code."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from meda.analysis.dag_metrics import ScheduleConfig
from meda.analysis.graph_report import graph_report, min_sequential_peak
from meda.core.actions import Action, Mix, Output, Source
from meda.core.costs import CostWeights
from meda.core.dag import DagValidationError, MixingDAG, NodeType
from meda.core.problem import Instance
from meda.core.rules import replay
from meda.pipeline.geometry import GridPlatform, SizeRule
from tests.core.helpers import FINISHING_INSTANCES, chip, dilution, load_yaml, random_rollout

S, B = Source.reservoir(0), Source.reservoir(1)
UNLIMITED = ScheduleConfig(mix_duration=1, output_duration=1, max_concurrent_mixes=None)
GEOMETRIC = CostWeights.from_dict(load_yaml("costs/geometric.yaml"))
GRID = GridPlatform.load()


def D(uid: int) -> Source:
    return Source.droplet(uid)


def dag_of(instance: Instance, plan: list[Action]) -> MixingDAG:
    _, totals, deltas = replay(instance, plan)
    return MixingDAG.from_deltas(instance, deltas, totals, "hand")


# 7/100 at M = 5, chip-free (D-110): a chain 1/2 (2), 1/10 (3), 3/10 (4), 7/50 (5), 7/100 (6)
SEVEN = dilution([(7, 100)], chip_limits=chip(max_mix_volume=5)).without_execution_limits()
SEVEN_PLAN: list[Action] = [
    Mix(S, 1, B, 1),
    Mix(D(2), 1, B, 4),
    Mix(D(2), 1, D(3), 1),
    Mix(D(3), 4, D(4), 1),
    Mix(D(5), 1, B, 1),
    Output(D(6), 0),
]

# 1/8 and 7/8 at M = 2, two chains built interleaved: 1/2 (2), 1/2 (3), 1/4 (4) from 2,
# 3/4 (5) from 3, 1/8 (6) from 4, 7/8 (7) from 5, then both outputs
TWO_CHAINS = dilution([(1, 8), (7, 8)], chip_limits=chip("dmfb_m2")).without_execution_limits()
TWO_CHAINS_PLAN: list[Action] = [
    Mix(S, 1, B, 1),
    Mix(S, 1, B, 1),
    Mix(D(2), 1, B, 1),
    Mix(D(3), 1, S, 1),
    Mix(D(4), 1, B, 1),
    Mix(D(5), 1, S, 1),
    Output(D(6), 0),
    Output(D(7), 1),
]


def test_seven_hundredths_report() -> None:
    r = graph_report(dag_of(SEVEN, SEVEN_PLAN), SEVEN, GEOMETRIC, UNLIMITED, GRID)
    assert str(r.cost) == "81"
    assert (r.sample_volume, r.buffer_volume, r.mixes, r.outputs, r.waste_volume) == (1, 6, 5, 1, 6)
    assert (r.depth, r.intermediates, r.shared) == (5, 4, 0)
    assert r.fan_out == {2: 2, 1: 3}  # 1/2 and 1/10 feed two mixes each
    assert r.mix_sizes == {2: 3, 5: 2} and r.largest_mix == 5
    assert r.modules == {"3x3": 3, "4x4": 2} and r.largest_module == "4x4"
    assert (r.peak_mixers, r.peak_mixer_area, r.makespan) == (1, 16, 6)
    # after each step: 1/2; 1/2 + 1/10; 1/10 + 3/10 + (spent 1/2 gone); 3/10 left + 7/50;
    # + 7/100: three droplets on chip, two of them only leftovers
    assert r.inventory_peak == 3
    assert r.live_peak == 2 and r.min_sequential.peak == 2 and r.min_sequential.exact
    # full speed: 1/2 waits slot 1 (1 unit left), 1/10 waits slot 2 (4 units left)
    assert (r.full_speed_peak, r.full_speed_peak_volume, r.waiting_time) == (1, 4, 2)


def test_two_chains_order_matters() -> None:
    """Built interleaved, two products wait at once; one chain after the other, one."""
    dag = dag_of(TWO_CHAINS, TWO_CHAINS_PLAN)
    r = graph_report(dag, TWO_CHAINS, GEOMETRIC, UNLIMITED, GRID)
    assert r.inventory_peak == 6  # every 2-unit mix leaves a unit behind
    assert r.live_peak == 2
    assert r.min_sequential.peak == 1 and r.min_sequential.exact
    order = r.min_sequential.order
    assert sorted(order) == [2, 3, 4, 5, 6, 7]
    assert order.index(2) < order.index(4) < order.index(6)  # it respects the graph
    assert order.index(3) < order.index(5) < order.index(7)
    # full speed: both chains run side by side, each product drawn at once
    assert (r.full_speed_peak, r.waiting_time, r.peak_mixers, r.makespan) == (0, 0, 2, 4)


def _brute_force(dag: MixingDAG) -> int:
    """The smallest live peak over every order of the mixes (outputs as soon as possible),
    by plain enumeration and plain sets."""
    mixes = {n.id for n in dag.nodes if n.type is NodeType.MIX}
    parents = {m: {e.src for e in dag.edges if e.dst == m and e.src in mixes} for m in mixes}
    kids = {m: {e.dst for e in dag.edges if e.src == m and e.dst in mixes} for m in mixes}
    best = len(mixes) + 1

    def walk(done: frozenset[int], peak: int) -> None:
        nonlocal best
        if peak >= best:
            return
        if done == mixes:
            best = peak
            return
        for m in mixes - done:
            if parents[m] <= done:
                now = done | {m}
                alive = sum(1 for x in now if kids[x] - now)
                walk(now, max(peak, alive))

    walk(frozenset(), 0)
    return best


def _random_graphs(count: int, max_mixes: int) -> list[tuple[Instance, MixingDAG]]:
    """Complete graphs of output-preferring random play, small enough to enumerate."""
    found: list[tuple[Instance, MixingDAG]] = []
    for seed in range(200):
        for name in sorted(FINISHING_INSTANCES):
            inst = FINISHING_INSTANCES[name]
            run = random_rollout(inst, seed, prefer_outputs=True)
            if not run or not run[-1][2].is_success:
                continue
            dag = dag_of(inst, [a for _, a, *_ in run])
            if 2 <= sum(n.type is NodeType.MIX for n in dag.nodes) <= max_mixes:
                found.append((inst, dag))
            if len(found) == count:
                return found
    return found


def test_exact_order_search_matches_brute_force() -> None:
    graphs = _random_graphs(count=24, max_mixes=10)
    assert len(graphs) == 24
    for inst, dag in graphs:
        exact = min_sequential_peak(dag)
        assert exact.exact and exact.peak == _brute_force(dag), inst.instance_id
        r = graph_report(dag, inst, GEOMETRIC, UNLIMITED, GRID)
        assert r.inventory_peak >= r.live_peak >= r.min_sequential.peak


def test_budget_falls_back_to_a_marked_upper_bound() -> None:
    dag = dag_of(TWO_CHAINS, TWO_CHAINS_PLAN)
    bound = min_sequential_peak(dag, order_states=0)
    assert not bound.exact and bound.peak >= 1
    assert sorted(bound.order) == [2, 3, 4, 5, 6, 7]


def test_a_mix_larger_than_the_library_is_refused() -> None:
    small = replace(GRID, mixer_library=(SizeRule(4, (3, 3), 3),))
    with pytest.raises(ValueError, match=r"test-dilution.*no mixer for volume 5"):
        graph_report(dag_of(SEVEN, SEVEN_PLAN), SEVEN, GEOMETRIC, UNLIMITED, small)


def test_an_invalid_graph_is_refused() -> None:
    dag = dag_of(SEVEN, SEVEN_PLAN[:3])  # demand not met
    with pytest.raises(DagValidationError):
        graph_report(dag, SEVEN, GEOMETRIC, UNLIMITED, GRID)


def test_row_is_json_ready() -> None:
    row = graph_report(dag_of(SEVEN, SEVEN_PLAN), SEVEN, GEOMETRIC, UNLIMITED, GRID).as_row()
    back = json.loads(json.dumps(row))
    assert back["cost"] == "81" and back["min_sequential_peak"] == 2
    assert back["modules"] == {"3x3": 3, "4x4": 2}
