"""Action-driven, deterministic routing on the chip clock (SPEC 14.8)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from itertools import combinations

from meda.pipeline.geometry import Rect, at
from meda.pipeline.router import (
    INF,
    MOVES,
    Body,
    ChipState,
    Region,
    RouteRequest,
    exempt_until,
    piece_ids,
    twins,
)


@dataclass(frozen=True, slots=True)
class RoutingFrame:
    tick: int
    bodies: tuple[tuple[int, Rect], ...]
    regions: tuple[Region, ...]
    done: bool


@dataclass(frozen=True, slots=True)
class Action:
    """Land one neighbouring move, or pivot through (dr, dc); zero motion waits."""

    dr: int = 0
    dc: int = 0
    turn: bool = False


@dataclass(frozen=True, slots=True)
class _Drop:
    req: RouteRequest
    body: Body  # identity and ancestry for spacing exemptions
    rect: Rect
    since: int  # tick the present footprint was reached
    arrival: int | None


class RoutingEnv:
    """Drive physical bodies one tick at a time. Omitted actions wait.

    Choose split requests at reset. A move or turn can land after its required
    dwell ticks. Goals, release, merge, disappearance at waste and termination
    follow from the requests and actions. The input state stays available for retry.
    """

    def __init__(self, requests: tuple[RouteRequest, ...], state: ChipState) -> None:
        self.requests = {q.body_id: q for q in requests}
        if len(self.requests) != len(requests):
            raise ValueError("duplicate request body ID")
        self.state = state.copy()
        self.gp = state.gp
        self.start = min((q.release for q in requests), default=0)
        self._active: dict[int, _Drop] = {}
        self._split: frozenset[int] = frozenset()
        self._due: set[tuple[int, int]] = set()
        self.tick = self.start
        self.done = True

    def _spawn(self, q: RouteRequest) -> _Drop:
        body = Body(
            q.body_id,
            q.shape,
            q.volume,
            q.release,
            (q.source,),
            INF,
            q.role,
            q.dest,
            q.parent,
            q.droplet,
        )
        return _Drop(
            q, body, at(q.source, q.shape), q.release, q.release if q.source == q.goal else None
        )

    def _release(self, drops: dict[int, _Drop], tick: int) -> None:
        for i, q in self.requests.items():
            if q.release != tick:
                continue
            if i not in self._split:
                drops[i] = self._spawn(q)
                continue
            half = self.gp.half(q.volume)
            assert half is not None
            for pid, src, goal in zip(
                piece_ids(i),
                self.gp.piece_anchors(q.source, q.shape, half),
                self.gp.piece_anchors(q.goal, q.shape, half),
                strict=True,
            ):
                drops[pid] = self._spawn(
                    replace(
                        q,
                        body_id=pid,
                        volume=q.volume // 2,
                        shape=half,
                        source=src,
                        goal=goal,
                        role="piece",
                        to_waste=False,
                    )
                )

    def _merge(self, drops: dict[int, _Drop], tick: int) -> None:
        for i in self._split:
            a, b = piece_ids(i)
            if a in drops and drops[a].arrival is not None and drops[b].arrival is not None:
                del drops[a], drops[b]
                q = self.requests[i]
                drops[i] = self._spawn(replace(q, source=q.goal, release=tick))

    def reset(self, split: frozenset[int] = frozenset()) -> RoutingFrame:
        if any(
            i not in self.requests or self.gp.half(self.requests[i].volume) is None for i in split
        ):
            raise ValueError("invalid split request")
        self._split = frozenset(split)
        self._active = {}
        self._due = set()
        self.tick = self.start
        self.done = True
        drops: dict[int, _Drop] = {}
        self._release(drops, self.tick)
        self._merge(drops, self.tick)
        self._due = self._check(drops, {}, self.tick)
        self._active = drops
        self.done = self._finished(drops)
        return self.frame()

    def abort(self) -> RoutingFrame:
        """Roll the entire call back, including releases and arrivals."""
        self._active = {}
        self.tick = self.start
        self.done = True
        return self.frame()

    def frame(self) -> RoutingFrame:
        bodies = {
            b.id: r for b in self.state.bodies.values() if (r := b.rect(self.tick)) is not None
        }
        bodies.update(
            {
                i: d.rect
                for i, d in self._active.items()
                if not d.req.to_waste or d.arrival is None or self.tick <= d.arrival
            }
        )
        return RoutingFrame(
            self.tick,
            tuple(sorted(bodies.items())),
            tuple(r for r in self.state.regions if r.active(self.tick)),
            self.done,
        )

    def _finished(self, drops: dict[int, _Drop]) -> bool:
        return all(i in drops and drops[i].arrival is not None for i in self.requests)

    def _land(self, d: _Drop, action: Action, t: int) -> _Drop:
        if action == Action():
            return d
        if d.arrival is not None:
            raise ValueError("body already arrived")
        r = d.rect
        pos = (r.r + action.dr, r.c + action.dc)
        shape = (r.h, r.w)
        if action.turn:
            if not self.gp.can_turn(shape) or pos not in self.gp.turn_anchors((r.r, r.c), shape):
                raise ValueError("illegal pivot")
            duration = self.gp.morph_ticks(shape)
            shape = self.gp.turned(shape)
        else:
            if (action.dr, action.dc) not in MOVES:
                raise ValueError("move must land at a neighbour")
            if (
                action.dr
                and action.dc
                and any(
                    r.covers((rr + dr, cc + dc))
                    for rr, cc in self.state.chip.dead
                    for dr, dc in ((0, 1), (1, 0), (0, -1), (-1, 0))
                )
            ):
                raise ValueError("diagonal beside a dead cell")
            duration = self.gp.move_ticks(shape, action.dr, action.dc)
        if t - d.since < duration or (
            d.req.role == "piece" and t - d.req.release < self.gp.split_ticks
        ):
            raise ValueError("landing too early")
        arrived = pos == d.req.goal and shape == d.req.shape
        return _Drop(d.req, d.body, at(pos, shape), t, t if arrived else None)

    def _can_arrive(self, d: _Drop, tick: int) -> bool:
        """Can this half land at its goal in its own orientation on this tick?"""
        dr = d.req.goal[0] - d.rect.r
        dc = d.req.goal[1] - d.rect.c
        turn = (d.rect.h, d.rect.w) != d.req.shape
        try:
            return self._land(d, Action(dr, dc, turn), tick).arrival == tick
        except ValueError:
            return False

    @property
    def arrivals(self) -> dict[int, int]:
        """Actual arrival ticks of completed whole requests, including waste."""
        return {
            i: d.arrival
            for i, d in self._active.items()
            if i in self.requests and d.arrival is not None
        }

    def _check(
        self, drops: dict[int, _Drop], prev: dict[int, _Drop], t: int
    ) -> set[tuple[int, int]]:
        visible = {
            i: d
            for i, d in drops.items()
            if not d.req.to_waste or d.arrival is None or t <= d.arrival
        }
        bodies = dict(self.state.bodies)
        bodies.update((i, d.body) for i, d in prev.items())
        bodies.update((i, d.body) for i, d in drops.items())

        def conflict(i: int, a: Rect, j: int, b: Rect, tick: int) -> bool:
            return a.gap(b) < self.gp.spacing and tick >= exempt_until(
                bodies[i], bodies[j], self.gp, bodies
            )

        due: set[tuple[int, int]] = set()
        for i, d in visible.items():
            r = d.rect
            if not self.state.chip.inside(r) or any(r.covers(c) for c in self.state.chip.dead):
                raise ValueError(f"body {i} outside usable chip")
            if any(
                g.owner != d.req.dest and g.active(t) and r.gap(g.rect) < self.gp.spacing
                for g in self.state.regions
            ):
                raise ValueError(f"body {i} enters a reserved region")
            for b in self.state.bodies.values():
                if b.id == i:
                    continue
                for u in (t - 1, t, t + 1):
                    rb = b.rect(u)
                    if rb is not None and conflict(i, r, b.id, rb, min(t, u)):
                        raise ValueError(f"body {i} conflicts with reservation {b.id}")
            for j, old in prev.items():
                if j == i or (old.req.to_waste and old.arrival is not None and old.arrival < t - 1):
                    continue
                if conflict(i, r, j, old.rect, t - 1):
                    if twins(bodies[i], bodies[j]) and (
                        d.arrival is not None or drops[j].arrival is not None
                    ):
                        continue
                    raise ValueError(f"bodies {i}, {j} violate inter-tick spacing")
        for (i, first), (j, second) in combinations(visible.items(), 2):
            if conflict(i, first.rect, j, second.rect, t):
                if not twins(bodies[i], bodies[j]):
                    raise ValueError(f"bodies {i}, {j} violate spacing")
                if first.arrival is None and second.arrival is None:
                    # Twins may approach one tick before the first corner arrival.
                    if not (self._can_arrive(first, t + 1) or self._can_arrive(second, t + 1)):
                        raise ValueError("halves approach too far from their goal corners")
                    due.add((i, j))
        return due

    def _next(self, actions: Mapping[int, Action]) -> tuple[dict[int, _Drop], set[tuple[int, int]]]:
        if self.done:
            raise StopIteration("routing call has ended")
        if actions.keys() - self._active.keys():
            raise ValueError("action for unreleased or merged body")
        t = self.tick + 1
        drops = {
            i: self._land(d, actions[i], t) if i in actions else d for i, d in self._active.items()
        }
        for a, b in self._due:
            if drops[a].arrival is None and drops[b].arrival is None:
                raise ValueError("approaching halves must reach a goal corner")
        self._release(drops, t)
        self._merge(drops, t)
        due = self._check(drops, self._active, t)
        return drops, due

    def legal(self, actions: Mapping[int, Action]) -> bool:
        """Joint action mask predicate; omitted bodies wait."""
        if self.done:
            return False
        try:
            self._next(actions)
        except ValueError:
            return False
        return True

    def step(self, actions: Mapping[int, Action]) -> RoutingFrame:
        drops, due = self._next(actions)
        self._active, self._due = drops, due
        self.tick += 1
        self.done = self._finished(drops)
        return self.frame()
