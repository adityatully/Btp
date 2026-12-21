"""The graph report (Stage B; SPEC 12.4; plan 9.4, D-110): what a finished mixing graph needs
from a chip, read from the graph alone. It never changes the graph.

The 2026-12-10 review asked that storage needs and mixing area be derived from the plan rather
than imposed on it. Four groups of numbers, all exact integers:

- **Preparation:** cost and fluid by kind, mixes, outputs, waste (as `dag_metrics`).
- **Structure:** depth (most mixes on one chain from the reservoirs to an output), mixes
  feeding another mix ("intermediates"), fan-out (useful draws per mix product), mix products
  reaching two or more targets ("shared", `dag_metrics`' sharing count), mix sizes.
- **Mixer modules:** the module each mix needs, from the mixer library of the grid platform
  (`configs/platform/meda_grid.yaml`: up to 4 units 3 x 3, 5-8 units 4 x 4, 9-10 units 4 x 5,
  the last extrapolated), the largest module, and the peak mixer area and mixers running at once
  when every mix runs as early as it can (`dag_metrics.list_schedule`, the `eval` schedule).
- **Storage, four numbers.** One rule for all: a mix product counts from the moment it is made
  until its last useful draw (by a mix or an output); a leftover goes to waste right after that
  draw, so it never counts as stored. Counts are taken after each operation.
  1. *Inventory peak, construction order:* droplets on chip at once when the plan runs one
     action at a time in its own (step) order, leftovers included until the end, as the engine
     holds them without discards. Kept only for comparison with the old storage numbers.
  2. *Live peak, construction order:* the same order, counting only products still waiting for
     a useful draw.
  3. *Minimum one-at-a-time peak:* the smallest live peak over every order that runs one
     operation at a time and respects the graph (outputs as soon as their droplet exists, which
     never raises a count). Exact by a minimax search over the sets of mixes done, within
     `order_states`; beyond it, an upper bound from the better of two orders, marked `exact`
     false.
  4. *Full speed:* with every mix as early as it can (the list schedule), the peak number of
     waiting products, their peak volume, and the total waiting time (slots each product waits
     between its mix's end and its last useful draw). A product in its mixer is not waiting.
     (12.1's `peak_droplets` also counts products during their mix.)

Inventory >= live (construction) >= minimum one-at-a-time always holds; the tests check it.
The smallest chip a graph fits on needs placement and routing: that is Stage C, not here.
"""

from __future__ import annotations

import heapq
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

from meda.analysis.dag_metrics import ScheduleConfig, _sharing_count, list_schedule
from meda.core.composition import Rational
from meda.core.costs import CostWeights
from meda.core.dag import DagNode, MixingDAG, NodeType, validate
from meda.core.fluids import FluidKind
from meda.core.problem import Instance
from meda.pipeline.geometry import GridPlatform

ORDER_STATES = 500_000
"""Default budget of the exact order search (sets of mixes settled) before it falls back to an
upper bound. About 20-25 mixes fit for typical graphs; wide graphs reach it sooner."""


@dataclass(frozen=True, slots=True)
class OrderPeak:
    """The minimum one-at-a-time live peak (`exact`) or an upper bound on it (not `exact`),
    with an order of the MIX node ids that reaches it and the order states searched."""

    peak: int
    exact: bool
    order: tuple[int, ...]
    states: int


@dataclass(frozen=True, slots=True)
class GraphReport:
    """See the module docstring. Volumes in units, times in schedule slots, areas in cells."""

    instance_id: str
    producer: str
    # preparation
    cost: Rational
    sample_volume: int
    reagent_volume: int
    buffer_volume: int
    mixes: int
    outputs: int
    waste_volume: int
    # structure
    depth: int
    intermediates: int
    shared: int
    fan_out: Mapping[int, int]  # useful draws per mix product -> how many products
    mix_sizes: Mapping[int, int]  # mix volume -> how many mixes
    largest_mix: int
    # mixer modules
    modules: Mapping[str, int]  # "RxC" -> how many mixes need that module
    largest_module: str
    peak_mixer_area: int
    peak_mixers: int
    makespan: int
    # storage
    inventory_peak: int
    live_peak: int
    min_sequential: OrderPeak
    full_speed_peak: int
    full_speed_peak_volume: int
    waiting_time: int

    def as_row(self) -> dict[str, Any]:
        """One flat record (JSON-ready: the cost as an exact string, histograms as dicts)."""
        row = asdict(self)
        row["cost"] = str(self.cost)
        ms = row.pop("min_sequential")
        row["min_sequential_peak"] = ms["peak"]
        row["min_sequential_exact"] = ms["exact"]
        row["min_sequential_states"] = ms["states"]
        for key in ("fan_out", "mix_sizes", "modules"):
            row[key] = {str(k): v for k, v in sorted(row[key].items())}
        return row


class _Graph:
    """Parents and children by node id, useful consumers of each MIX node."""

    def __init__(self, dag: MixingDAG) -> None:
        self.nodes = {n.id: n for n in dag.nodes}
        self.parents: dict[int, list[int]] = defaultdict(list)
        self.children: dict[int, list[int]] = defaultdict(list)
        self.draw: dict[tuple[int, int], int] = {}
        for e in dag.edges:
            self.parents[e.dst].append(e.src)
            self.children[e.src].append(e.dst)
            self.draw[(e.src, e.dst)] = e.volume
        self.order = sorted(dag.nodes, key=lambda n: (n.step, n.id))
        self.mixes = [n for n in self.order if n.type is NodeType.MIX]

    def useful(self, mix_id: int) -> list[int]:
        """The consumers that draw from it on purpose: MIX and OUTPUT children."""
        return [
            c
            for c in self.children[mix_id]
            if self.nodes[c].type in (NodeType.MIX, NodeType.OUTPUT)
        ]

    def mix_children(self, mix_id: int) -> list[int]:
        return [c for c in self.children[mix_id] if self.nodes[c].type is NodeType.MIX]

    def mix_parents(self, node_id: int) -> list[int]:
        return [p for p in self.parents[node_id] if self.nodes[p].type is NodeType.MIX]


# --------------------------------------------------------------------------- storage


def _inventory_peak(g: _Graph) -> int:
    """Droplets on chip after each step of the plan's own order, leftovers included (the
    engine's count, as `dag._check_replay` replays it)."""
    remaining: dict[int, int] = {}
    peak = 0
    by_step: dict[int, list[DagNode]] = defaultdict(list)
    for n in g.order:
        if n.type is not NodeType.RESERVOIR:
            by_step[n.step].append(n)
    for step in sorted(by_step):
        for n in by_step[step]:
            for p in g.parents[n.id]:
                if p in remaining:
                    remaining[p] -= g.draw[(p, n.id)]
                    if remaining[p] == 0:
                        del remaining[p]
            if n.type is NodeType.MIX:
                remaining[n.id] = n.volume
        peak = max(peak, len(remaining))
    return peak


def _live_peak(g: _Graph) -> int:
    """Products still waiting for a useful draw, after each MIX or OUTPUT in the plan's order."""
    left = {m.id: len(g.useful(m.id)) for m in g.mixes}
    alive = peak = 0
    for n in g.order:
        if n.type not in (NodeType.MIX, NodeType.OUTPUT):
            continue
        for p in g.mix_parents(n.id):
            left[p] -= 1
            if left[p] == 0:
                alive -= 1
        if n.type is NodeType.MIX and left[n.id] > 0:
            alive += 1
        peak = max(peak, alive)
    return peak


class _Orders:
    """One-at-a-time orders of the mixes, outputs as soon as possible: a product waits while
    some MIX child of it is not done (bitmasks over the mixes in construction order)."""

    def __init__(self, g: _Graph) -> None:
        self.ids = [m.id for m in g.mixes]
        index = {m: i for i, m in enumerate(self.ids)}
        self.n = len(self.ids)
        self.full = (1 << self.n) - 1
        self.pred = [0] * self.n
        self.succ = [0] * self.n
        self.parents: list[list[int]] = [[] for _ in range(self.n)]
        for i, m in enumerate(self.ids):
            for p in g.mix_parents(m):
                j = index[p]
                if not self.pred[i] >> j & 1:
                    self.pred[i] |= 1 << j
                    self.parents[i].append(j)
            for c in g.mix_children(m):
                self.succ[i] |= 1 << index[c]

    def ready(self, done: int) -> list[int]:
        return [
            i for i in range(self.n) if not done >> i & 1 and self.pred[i] & done == self.pred[i]
        ]

    def after(self, done: int, alive: int, i: int) -> int:
        """Waiting products once mix `i` is done too: it waits if it has a MIX child, and each
        parent stops waiting once its last MIX child is done."""
        now = done | 1 << i
        alive += 1 if self.succ[i] else 0
        for j in self.parents[i]:
            if self.succ[j] & ~now == 0:
                alive -= 1
        return alive

    def peak_of(self, order: list[int]) -> int:
        done = alive = peak = 0
        for i in order:
            alive = self.after(done, alive, i)
            done |= 1 << i
            peak = max(peak, alive)
        return peak

    def greedy(self) -> list[int]:
        """At each step the ready mix that leaves the fewest products waiting (ties: the
        construction order)."""
        done = alive = 0
        order: list[int] = []
        while done != self.full:
            i = min(self.ready(done), key=lambda k: (self.after(done, alive, k), k))
            alive = self.after(done, alive, i)
            done |= 1 << i
            order.append(i)
        return order

    def minimum(self, budget: int) -> OrderPeak:
        """Minimax search over the sets of mixes done: the first full set popped has the
        smallest possible peak. Falls back to the better of the construction and greedy
        orders when more than `budget` sets are settled."""
        best: dict[int, int] = {0: 0}
        parent: dict[int, tuple[int, int]] = {}
        heap: list[tuple[int, int, int, int]] = [(0, 0, 0, 0)]  # peak, tie, done, alive
        settled: set[int] = set()
        tie = 0
        while heap:
            peak, _, done, alive = heapq.heappop(heap)
            if done in settled:
                continue
            if done == self.full:
                return OrderPeak(peak, True, self._ids(self._path(parent, done)), len(settled))
            settled.add(done)
            if len(settled) > budget:
                break
            for i in self.ready(done):
                nxt = done | 1 << i
                if nxt in settled:
                    continue
                a = self.after(done, alive, i)
                p = max(peak, a)
                if p < best.get(nxt, self.n + 1):
                    best[nxt] = p
                    parent[nxt] = (done, i)
                    tie += 1
                    heapq.heappush(heap, (p, tie, nxt, a))
        orders = [list(range(self.n)), self.greedy()]
        top = min(orders, key=self.peak_of)
        return OrderPeak(self.peak_of(top), False, self._ids(top), len(settled))

    @staticmethod
    def _path(parent: dict[int, tuple[int, int]], done: int) -> list[int]:
        order: list[int] = []
        while done in parent:
            done, i = parent[done]
            order.append(i)
        return order[::-1]

    def _ids(self, order: list[int]) -> tuple[int, ...]:
        return tuple(self.ids[i] for i in order)


def min_sequential_peak(dag: MixingDAG, order_states: int = ORDER_STATES) -> OrderPeak:
    """Storage 3 of the module docstring, for a validated complete graph."""
    return _Orders(_Graph(dag)).minimum(order_states)


def _full_speed(
    g: _Graph, start: Mapping[int, int], finish: Mapping[int, int]
) -> tuple[int, int, int]:
    """(peak waiting products, peak waiting volume, total waiting slots) under a schedule. A
    product waits from its mix's finish until its last useful draw starts; at equal times a
    draw happens before the count (a product made and drawn at once never waits)."""
    times: set[int] = set()
    spans: list[tuple[int, int, int, list[tuple[int, int]]]] = []  # made, last, volume, draws
    waiting = 0
    for m in g.mixes:
        uses = g.useful(m.id)
        if not uses:
            continue
        made = finish[m.id]
        last = max(start[c] for c in uses)
        draws = sorted((start[c], g.draw[(m.id, c)]) for c in uses)
        spans.append((made, last, m.volume, draws))
        waiting += max(0, last - made)
        times.update({made, *(t for t, _ in draws)})
    peak = peak_volume = 0
    for t in sorted(times):
        count = volume = 0
        for made, last, vol, draws in spans:
            if made <= t < last:
                count += 1
                volume += vol - sum(v for s, v in draws if s <= t)
        peak, peak_volume = max(peak, count), max(peak_volume, volume)
    return peak, peak_volume, waiting


# --------------------------------------------------------------------------- report


def _depth(g: _Graph) -> int:
    depth: dict[int, int] = {}
    for n in g.order:
        if n.type is NodeType.MIX:
            depth[n.id] = 1 + max((depth[p] for p in g.mix_parents(n.id)), default=0)
    return max(depth.values(), default=0)


def _module(platform: GridPlatform, volume: int, instance_id: str) -> tuple[str, int]:
    try:
        (rows, cols), _ = platform.mixer(volume)
    except ValueError as e:
        raise ValueError(f"instance '{instance_id}': {e}") from e
    return f"{rows}x{cols}", rows * cols


def graph_report(
    dag: MixingDAG,
    instance: Instance,
    weights: CostWeights,
    schedule: ScheduleConfig,
    platform: GridPlatform,
    order_states: int = ORDER_STATES,
) -> GraphReport:
    """The report of a complete graph. It is validated first (rule 7): a report of an invalid
    graph would describe a plan that cannot run."""
    validate(dag, instance).raise_if_invalid()
    g = _Graph(dag)
    drawn = dict.fromkeys(FluidKind, 0)
    outputs = waste = 0
    for n in dag.nodes:
        if n.type is NodeType.RESERVOIR:
            assert n.fluid_id is not None
            drawn[instance.fluids[n.fluid_id].kind] += n.volume
        elif n.type is NodeType.OUTPUT:
            outputs += 1
        elif n.type is NodeType.WASTE:
            waste += n.volume

    modules: Counter[str] = Counter()
    area_of: dict[int, int] = {}
    largest = ("", 0)
    for m in g.mixes:
        name, area = _module(platform, m.volume, instance.instance_id)
        modules[name] += 1
        area_of[m.id] = area
        if area > largest[1]:
            largest = (name, area)

    sched = list_schedule(dag, schedule)
    events = sorted({sched.start[m.id] for m in g.mixes})
    peak_area = peak_mixers = 0
    for t in events:
        running = [m.id for m in g.mixes if sched.start[m.id] <= t < sched.finish[m.id]]
        peak_area = max(peak_area, sum(area_of[i] for i in running))
        peak_mixers = max(peak_mixers, len(running))
    makespan = max(
        (f for nid, f in sched.finish.items() if g.nodes[nid].type is not NodeType.WASTE),
        default=0,
    )
    full_peak, full_volume, waiting = _full_speed(g, sched.start, sched.finish)

    return GraphReport(
        instance_id=instance.instance_id,
        producer=dag.producer,
        cost=weights.scalar(dag.totals, instance.fluids),
        sample_volume=drawn[FluidKind.SAMPLE],
        reagent_volume=drawn[FluidKind.REAGENT],
        buffer_volume=drawn[FluidKind.BUFFER],
        mixes=len(g.mixes),
        outputs=outputs,
        waste_volume=waste,
        depth=_depth(g),
        intermediates=sum(1 for m in g.mixes if g.mix_children(m.id)),
        shared=_sharing_count(dag),
        fan_out=dict(Counter(len(g.useful(m.id)) for m in g.mixes)),
        mix_sizes=dict(Counter(m.volume for m in g.mixes)),
        largest_mix=max((m.volume for m in g.mixes), default=0),
        modules=dict(modules),
        largest_module=largest[0],
        peak_mixer_area=peak_area,
        peak_mixers=peak_mixers,
        makespan=makespan,
        inventory_peak=_inventory_peak(g),
        live_peak=_live_peak(g),
        min_sequential=_Orders(g).minimum(order_states),
        full_speed_peak=full_peak,
        full_speed_peak_volume=full_volume,
        waiting_time=waiting,
    )
