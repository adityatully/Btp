"""Tick-by-tick reference episodes for saved routing calls on a deterministic chip."""

from __future__ import annotations

from meda.envs.routing import RoutingFrame
from meda.pipeline.geometry import Chip, GridPlatform
from meda.pipeline.route_bench import RouteCall
from meda.pipeline.router import AStarRouter, Body


class RouteReplay:
    """Replay A*'s committed physical bodies, including halves before a merge.

    Construction checks the recorded result and starts at the first release. Failed
    calls have just the initial frame because the router commits them atomically.
    """

    def __init__(self, call: RouteCall, chip: Chip, gp: GridPlatform) -> None:
        self._state = call.state(chip, gp)
        self.result = AStarRouter().route(list(call.requests), self._state)
        if self.result != call.result:
            raise ValueError(f"{chip.instance_id}: A* differs from the saved routing result")
        self._start = min((q.release for q in call.requests), default=0)
        self._end = self._start + self.result.ticks
        self._tick = self._start
        previous = {b.id for b in call.bodies}
        self._trajectories = tuple(b for i, b in self._state.bodies.items() if i not in previous)

    def trajectories(self) -> tuple[Body, ...]:
        """Physical trajectories committed by the reference for this call only."""
        return self._trajectories

    def reset(self) -> RoutingFrame:
        self._tick = self._start
        return self.frame()

    def frame(self) -> RoutingFrame:
        tick = self._tick
        return RoutingFrame(
            tick,
            tuple(
                (b.id, r) for b in self._state.bodies.values() if (r := b.rect(tick)) is not None
            ),
            tuple(g for g in self._state.regions if g.active(tick)),
            tick == self._end,
        )

    def step(self) -> RoutingFrame:
        if self._tick >= self._end:
            raise StopIteration("routing call has ended")
        self._tick += 1
        return self.frame()
