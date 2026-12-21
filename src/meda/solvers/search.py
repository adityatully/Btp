"""Our method as a library solver: tree search over engine actions with planner finishes at the
leaves (method-v3, paper log D-79; SPEC 10.5; plan 9.2, D-110, D-111).

The search is the one `scripts/search_check.py` ran through the learning environment
(`Search`, flat prior, `finisher=switch`, `first_plan`), moved onto `core.rules` directly: no
environment, no observation encoding, no network, so a chip-free problem (no storage limit, no
step limit) can be searched too. Only what method-v3 froze is kept:

- MCTS with PUCT (`C_PUCT` 1.5) and a flat prior over the legal actions in canonical order, one
  tree per real move, kept across moves; `sims` simulations per move (256), ties broken by
  candidate order (no randomness).
- A new node's value is `(c0 - total) / c0`, floored at -1, where total = cost so far + the
  leaf finisher's cost to finish and `c0` is the root's own total; a dead end, a truncation, or
  no finish scores -1. An unvisited child is valued at its parent's value.
- The leaf finisher (D-75, `SwitchFinish`): the sharing pass with MRCM's tree and greedy recipe
  choice at every leaf until those finishes (the root's left out) average more than
  `switch_mean` seconds over at least `switch_min_leaves`; then every leaf gets the plain pass
  and also greedy MRCM while MRCM has used at most `tier_share` of the time (D-74).
- Before the root, the plain sharing pass from the empty chip gives a whole plan at once
  (`first_plan`, D-79). The answer is the cheapest whole plan seen: a terminal success or a
  leaf plus its finish.
- Budgets are CPU time of this process (D-78): `seconds` (900) stops the search with the best
  plan so far.

Options that past experiments rejected (a network prior or value, expert iteration, planner
jumps, extra passes with more simulations, the other finishers) are left out. The finisher's
switch depends on measured time, so runs differ slightly between machines (as before, D-75);
`switch_mean=math.inf` pins greedy MRCM at every leaf and, with `seconds=None`, makes a run
deterministic (the equivalence check against the old script, plan 9.2).

With no step limit the solver bounds plan length itself (`max_plan_length`, a solver setting,
not a problem rule; default `PLAN_LENGTH_FACTOR` times the length of the first plan, or of the
cheapest construction if the planner finds none; with neither it raises): a node at
that length that has not met all demand is a dead end for the search, and a finish that would
make the plan longer is not taken as an answer. `SearchReport.cap_hits` counts how often it
bound. With a step limit, the instance's own limit applies as before.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from meda.core.actions import Action
from meda.core.composition import ZERO, Rational
from meda.core.costs import CostWeights
from meda.core.dag import MixingDAG, validate
from meda.core.problem import Instance
from meda.core.rules import apply, legal_actions, replay
from meda.core.state import PrepState
from meda.solvers.base import SolveBudget, SolveResult
from meda.solvers.baselines.share import finish_from
from meda.solvers.fallback import cheapest_construction

C_PUCT = 1.5
"""Exploration constant of PUCT (method-v3; swept 0.25-8 in D-98's J2 curves)."""

PLAN_LENGTH_FACTOR = 4
"""Default plan-length cap without a step limit: this many times the first plan's length."""

Finish = tuple[tuple[Action, ...], Rational]
"""A leaf finisher's answer: the actions that complete the plan and their exact cost."""

CLOCK: Callable[[], float] = time.process_time
"""CPU time of this process (D-78): other jobs on the machine do not change a run's result."""


class SearchNoStartError(ValueError):
    """No step limit, explicit cap or initial plan is available to bound the search."""


@dataclass(frozen=True, slots=True)
class SearchSettings:
    """method-v3's settings (D-79). `seconds` None = no CPU cap (stop only when the plan is
    played to its end); `switch_mean` inf = greedy MRCM at every leaf, never switched. `mrcm`
    False = the ablation without MRCM's tree (RE3): the plain sharing pass at every leaf."""

    sims: int = 256
    seconds: float | None = 900.0
    first_plan: bool = True
    switch_mean: float = 20.0
    switch_min_leaves: int = 3
    tier_share: float = 0.5
    max_plan_length: int | None = None
    mrcm: bool = True

    def __post_init__(self) -> None:
        if self.sims < 1:
            raise ValueError(f"search settings: sims must be >= 1, got {self.sims}")
        if self.seconds is not None and self.seconds <= 0:
            raise ValueError(f"search settings: seconds must be None or > 0, got {self.seconds}")
        if self.switch_min_leaves < 1:
            raise ValueError("search settings: switch_min_leaves must be >= 1")
        if not 0 <= self.tier_share <= 1:
            raise ValueError("search settings: tier_share must be in [0, 1]")
        if self.max_plan_length is not None and self.max_plan_length < 1:
            raise ValueError("search settings: max_plan_length must be None or >= 1")


METHOD_V3 = SearchSettings()


# --------------------------------------------------------------------------- leaf finishers


class GreedyMrcmFinish:
    """The sharing pass from the current chip with MRCM's tree among the recipes, chosen
    greedily (D-65), one MRCM cache per problem."""

    def __init__(self, instance: Instance, weights: CostWeights) -> None:
        self.instance, self.weights = instance, weights
        self.cache: dict[Any, list[Any]] = {}
        self.fails = 0  # finishes for which no target order finished

    def __call__(self, state: PrepState) -> Finish | None:
        found = finish_from(state, self.instance, self.weights, lookahead=0, mrcm=self.cache)
        if found is None:
            self.fails += 1
        return found


class PlainFinish:
    """The plain sharing pass from the current chip at every leaf (the ablation without
    MRCM's tree; not method-v3)."""

    mode = "share"
    tiered = None
    switched_at = None

    def __init__(self, instance: Instance, weights: CostWeights, clock: Callable[[], float]):
        self.instance, self.weights, self.clock = instance, weights, clock
        self.calls = self.fails = 0
        self.root_seconds: float | None = None

    def __call__(self, state: PrepState) -> Finish | None:
        self.calls += 1
        t0 = self.clock()
        found = finish_from(state, self.instance, self.weights)
        if self.calls == 1:
            self.root_seconds = round(self.clock() - t0, 3)
        if found is None:
            self.fails += 1
        return found


class TieredFinish:
    """Every leaf gets the plain sharing pass and, while greedy MRCM has used at most `share`
    of the time since this finisher began, greedy MRCM as well; the cheaper answer counts
    (D-74). The root is always checked with both, unless `calls` starts past it."""

    def __init__(
        self,
        instance: Instance,
        weights: CostWeights,
        share: float,
        mrcm: GreedyMrcmFinish,
        clock: Callable[[], float],
    ) -> None:
        self.instance, self.weights, self.share, self.mrcm = instance, weights, share, mrcm
        self.clock = clock
        self.start = clock()
        self.mrcm_seconds = 0.0
        self.mrcm_calls = self.mrcm_wins = self.calls = 0

    def __call__(self, state: PrepState) -> Finish | None:
        self.calls += 1
        plain = finish_from(state, self.instance, self.weights)
        if plain is None:
            self.mrcm.fails += 1
        elapsed = self.clock() - self.start
        if self.calls > 1 and self.mrcm_seconds > self.share * elapsed:
            return plain
        t0 = self.clock()
        found = self.mrcm(state)
        self.mrcm_seconds += self.clock() - t0
        self.mrcm_calls += 1
        if found is not None and (plain is None or found[1] < plain[1]):
            self.mrcm_wins += 1
            return found
        return plain


class SwitchFinish:
    """method-v3's leaf finisher (D-75): greedy MRCM at every leaf until MRCM's leaf finishes,
    the root's left out (it fills MRCM's cache), average more than `mean` seconds over at least
    `min_leaves` leaves; from then on `TieredFinish`, keeping MRCM's cache."""

    def __init__(
        self,
        instance: Instance,
        weights: CostWeights,
        mean: float,
        min_leaves: int,
        share: float,
        clock: Callable[[], float] = CLOCK,
    ) -> None:
        self.instance, self.weights = instance, weights
        self.mean, self.min_leaves, self.share, self.clock = mean, min_leaves, share, clock
        self.mrcm = GreedyMrcmFinish(instance, weights)
        self.tiered: TieredFinish | None = None
        self.calls = 0
        self.leaf_seconds = 0.0
        self.root_seconds: float | None = None
        self.switched_at: int | None = None

    @property
    def mode(self) -> str:
        return "share_mrcm" if self.tiered is None else "tiered"

    @property
    def fails(self) -> int:
        return self.mrcm.fails

    def __call__(self, state: PrepState) -> Finish | None:
        self.calls += 1
        if self.tiered is not None:
            return self.tiered(state)
        t0 = self.clock()
        found = self.mrcm(state)
        took = self.clock() - t0
        if self.calls == 1:
            self.root_seconds = round(took, 3)
            return found
        self.leaf_seconds += took
        if self.leaf_seconds > self.mean * max(self.calls - 1, self.min_leaves):
            self.switched_at = self.calls
            self.tiered = TieredFinish(
                self.instance, self.weights, self.share, self.mrcm, self.clock
            )
            self.tiered.calls = 1  # MRCM's cache is filled: no forced root check
        return found


# --------------------------------------------------------------------------- the search


@dataclass(eq=False, slots=True)
class _Node:
    state: PrepState
    cost: Rational  # exact cost of the actions so far
    actions: tuple[Action, ...]  # from the start
    legal: tuple[Action, ...]  # the candidates, in canonical order (empty if terminal)
    value: float  # the leaf value when the node was made
    terminal: bool
    best: float = math.inf  # cheapest whole plan seen through this node
    prior: np.ndarray = field(init=False)
    visits: np.ndarray = field(init=False)
    total: np.ndarray = field(init=False)
    children: dict[int, _Node] = field(default_factory=dict)

    def __post_init__(self) -> None:
        n = len(self.legal)
        self.prior = np.full(n, 1.0 / max(n, 1))
        self.visits = np.zeros(n, dtype=np.int64)
        self.total = np.zeros(n)


@dataclass(frozen=True, slots=True)
class SearchReport:
    """One run: the answer and what the search did. `plan` and `cost` are the cheapest whole
    plan seen (None if none); `trace` holds (CPU seconds, cost) each time it improved;
    `tail` = how many of the plan's actions came from a finish; `capped` = the CPU cap stopped
    the search; `played_to_end` = the moves reached a terminal node; `root_finish` and `first`
    are the root's finish and the first plan (D-79's novelty check reads them)."""

    instance_id: str
    plan: tuple[Action, ...] | None
    cost: Rational | None
    tail: int
    trace: tuple[tuple[float, float], ...]
    leaves: int
    moves: tuple[Action, ...]
    capped: bool
    played_to_end: bool
    seconds: float
    first: Finish | None
    root_finish: Finish | None
    plan_length_cap: int | None
    cap_hits: int
    finish_mode: str
    root_finish_seconds: float | None
    switched_at: int | None
    mrcm_calls: int | None
    mrcm_wins: int | None
    mrcm_seconds: float | None
    finish_fails: int


class _Run:
    """One search of one instance (the state of `Search` in the old script)."""

    def __init__(
        self,
        instance: Instance,
        weights: CostWeights,
        settings: SearchSettings,
        clock: Callable[[], float],
    ) -> None:
        self.instance, self.weights, self.settings, self.clock = instance, weights, settings, clock
        self.t0 = clock()
        self.deadline = math.inf if settings.seconds is None else self.t0 + settings.seconds
        self.finish: SwitchFinish | PlainFinish = (
            SwitchFinish(
                instance,
                weights,
                settings.switch_mean,
                settings.switch_min_leaves,
                settings.tier_share,
                clock,
            )
            if settings.mrcm
            else PlainFinish(instance, weights, clock)
        )
        self.best: tuple[float, tuple[Action, ...], int] | None = None  # cost, plan, tail
        self.trace: list[tuple[float, float]] = []
        self.c0 = 1.0
        self.leaves = 0
        self.cap_hits = 0
        self.root_finish: Finish | None = None
        self.first: Finish | None = None
        self.cap: int | None = instance.step_limit
        if self.cap is None:
            self.first = finish_from(PrepState.initial(instance), instance, weights)
            self.cap = self._plan_length_cap()

    def _plan_length_cap(self) -> int:
        """`max_plan_length`, else `PLAN_LENGTH_FACTOR` times the first plan's length, else
        (the planner found no plan from the empty chip) times the cheapest construction's."""
        if self.settings.max_plan_length is not None:
            return self.settings.max_plan_length
        if self.first is not None:
            return PLAN_LENGTH_FACTOR * len(self.first[0])
        made = cheapest_construction(self.instance, self.weights)
        if made is None:
            raise SearchNoStartError(
                f"instance '{self.instance.instance_id}': no step limit, and neither the planner "
                f"nor a construction makes a plan to size the search's plan-length cap from; "
                f"set max_plan_length"
            )
        return PLAN_LENGTH_FACTOR * len(made[0])

    def _fits(self, length: int) -> bool:
        return self.cap is None or length <= self.cap

    def _offer(self, cost: float, actions: tuple[Action, ...], tail: int = 0) -> None:
        if self.best is None or cost < self.best[0]:
            self.best = (cost, actions, tail)
            self.trace.append((round(self.clock() - self.t0, 3), cost))

    def score(self, cost: float) -> float:
        return max(-1.0, (self.c0 - cost) / self.c0)

    def leaf(self, state: PrepState, cost: Rational, actions: tuple[Action, ...]) -> _Node:
        """A node for `state`: terminal (success, truncation, dead end) or valued by its
        finish. Checked in the engine's order (SPEC 5.8): success, step limit, no action."""
        self.leaves += 1
        if state.is_success:
            plan_cost = float(cost)
            self._offer(plan_cost, actions)
            return _Node(state, cost, actions, (), self.score(plan_cost), True, plan_cost)
        if self.cap is not None and state.step >= self.cap:
            if self.instance.step_limit is None:
                self.cap_hits += 1
            return _Node(state, cost, actions, (), -1.0, True)
        legal = legal_actions(state, self.instance)
        if not legal:
            return _Node(state, cost, actions, (), -1.0, True)
        found = self.finish(state)
        if not actions:
            self.root_finish = found
        best = math.inf
        if found is None:
            value = -1.0
        else:
            total = float(cost + found[1])
            if self._fits(state.step + len(found[0])):
                self._offer(total, actions + found[0], len(found[0]))
                best = total
            elif self.instance.step_limit is None:
                self.cap_hits += 1
            value = self.score(total)
        return _Node(state, cost, actions, legal, value, False, best)

    def child(self, node: _Node, i: int) -> _Node:
        action = node.legal[i]
        nxt, step_cost, _ = apply(node.state, action, self.instance)
        cost = node.cost + self.weights.scalar(step_cost, self.instance.fluids)
        return self.leaf(nxt, cost, (*node.actions, action))

    def simulate(self, root: _Node) -> None:
        path: list[tuple[_Node, int]] = []
        node = root
        while True:
            n = node.visits.sum()
            q = np.where(node.visits > 0, node.total / np.maximum(node.visits, 1), node.value)
            u = C_PUCT * node.prior * math.sqrt(n + 1) / (1 + node.visits)
            i = int(np.argmax(q + u))
            path.append((node, i))
            if i not in node.children:
                node.children[i] = self.child(node, i)
                end = node.children[i]
                break
            node = node.children[i]
            if node.terminal:
                end = node
                break
        for nd, j in path:
            nd.visits[j] += 1
            nd.total[j] += end.value
            nd.best = min(nd.best, end.best)

    def run(self) -> SearchReport:
        inst = self.instance
        if self.settings.first_plan:
            if self.first is None:
                self.first = finish_from(PrepState.initial(inst), inst, self.weights)
            if self.first is not None and self._fits(len(self.first[0])):
                self._offer(float(self.first[1]), self.first[0], len(self.first[0]))
        root = self.leaf(PrepState.initial(inst), ZERO, ())
        # the score's scale comes from the root's own finish, so a first plan leaves the
        # search itself unchanged (D-79)
        if math.isfinite(root.best):
            self.c0 = max(root.best, 1.0)
        else:
            self.c0 = max(self.best[0], 1.0) if self.best else 1.0
        root.value = 0.0
        capped = False
        while not root.terminal:
            for _ in range(self.settings.sims):
                if self.clock() > self.deadline:
                    capped = True
                    break
                self.simulate(root)
            if capped or root.visits.sum() == 0:
                break
            root = root.children[int(np.argmax(root.visits))]
        return self._report(root, capped)

    def _report(self, root: _Node, capped: bool) -> SearchReport:
        fin = self.finish
        tiered = fin.tiered
        plan = None if self.best is None else self.best[1]
        cost = None
        if plan is not None:
            _, totals, _ = replay(self.instance, plan)
            cost = self.weights.scalar(totals, self.instance.fluids)
        return SearchReport(
            instance_id=self.instance.instance_id,
            plan=plan,
            cost=cost,
            tail=0 if self.best is None else self.best[2],
            trace=tuple(self.trace),
            leaves=self.leaves,
            moves=root.actions,
            capped=capped,
            played_to_end=root.terminal,
            seconds=round(self.clock() - self.t0, 3),
            first=self.first if self.settings.first_plan else None,
            root_finish=self.root_finish,
            plan_length_cap=self.cap if self.instance.step_limit is None else None,
            cap_hits=self.cap_hits,
            finish_mode=fin.mode,
            root_finish_seconds=fin.root_seconds,
            switched_at=fin.switched_at,
            mrcm_calls=None if tiered is None else tiered.mrcm_calls,
            mrcm_wins=None if tiered is None else tiered.mrcm_wins,
            mrcm_seconds=None if tiered is None else round(tiered.mrcm_seconds, 3),
            finish_fails=fin.fails,
        )


class SearchSolver:
    """`Solver` for our method (SPEC 10.5): status `feasible` with the cheapest whole plan the
    search saw (replayed and validated), or `infeasible` if it saw none, which only means this
    search found nothing. `budget.max_seconds` replaces the CPU cap; the search has no node
    budget, so `budget.max_nodes` is refused rather than ignored."""

    name = "search"

    def __init__(
        self,
        weights: CostWeights,
        settings: SearchSettings = METHOD_V3,
        clock: Callable[[], float] = CLOCK,
    ) -> None:
        self.weights, self.settings, self.clock = weights, settings, clock

    def run(self, instance: Instance, settings: SearchSettings | None = None) -> SearchReport:
        return _Run(instance, self.weights, settings or self.settings, self.clock).run()

    def solve(self, instance: Instance, budget: SolveBudget | None = None) -> SolveResult:
        settings = self.settings
        if budget is not None:
            if budget.max_nodes is not None:
                raise ValueError(
                    f"instance '{instance.instance_id}': the search's budget is CPU seconds; "
                    f"max_nodes {budget.max_nodes} is not supported"
                )
            if budget.max_seconds is not None:
                settings = replace(settings, seconds=budget.max_seconds)
        start = time.perf_counter()
        report = self.run(instance, settings)
        wall = time.perf_counter() - start  # SolveResult's field is wall time; the cap is CPU
        if report.plan is None:
            return SolveResult(
                instance.instance_id,
                self.name,
                "infeasible",
                None,
                None,
                None,
                wall,
                report.leaves,
            )
        _, totals, deltas = replay(instance, report.plan)
        dag = MixingDAG.from_deltas(instance, deltas, totals, self.name)
        validate(dag, instance).raise_if_invalid()
        return SolveResult(
            instance.instance_id,
            self.name,
            "feasible",
            dag,
            totals,
            report.cost,
            wall,
            report.leaves,
        )
