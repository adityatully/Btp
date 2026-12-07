from dataclasses import replace

import pytest

from meda.envs.routing import Action, RoutingEnv
from meda.pipeline.geometry import Rect
from meda.pipeline.router import INF, Body, Region, RouteRequest, piece_ids
from tests.pipeline.test_grid import _bare


def test_independent_detour_and_atomic_illegal_action() -> None:
    state = _bare(8, 12)
    q = RouteRequest(1, (1, 2), 2, (2, 3), (2, 4), 10)
    env = RoutingEnv((q,), state)
    start = env.reset()
    assert not env.legal({1: Action(0, 1)})
    with pytest.raises(ValueError, match="too early"):
        env.step({1: Action(0, 1)})
    assert env.frame() == start
    # A caller can deliberately take a longer path. Horizontal travel takes two ticks.
    env.step({1: Action(1, 0)})
    env.step({})
    env.step({1: Action(0, 1)})
    end = env.step({1: Action(-1, 0)})
    assert end.done and end.tick == 14 and end.bodies == ((1, Rect(2, 4, 1, 2)),)
    assert env.reset() == start
    assert env.abort().bodies == () and state.bodies == {}


def test_dynamic_spacing_and_future_reservation() -> None:
    state = _bare(8, 12)
    q = RouteRequest(1, (1, 1), 1, (2, 1), (2, 8), 0)
    other = replace(q, body_id=2, source=(2, 3), goal=(2, 9))
    env = RoutingEnv((q, other), state)
    env.reset()
    # Both land with a guard cell, but the follower enters the previous guard.
    assert not env.legal({1: Action(0, 1), 2: Action(0, 1)})
    assert env.legal({2: Action(0, 1)})
    state.bodies[7] = Body(7, (1, 1), 1, 2, ((2, 3),), INF, "stored")
    env = RoutingEnv((q,), state)
    env.reset()
    assert not env.legal({1: Action(0, 1)})
    assert env.legal({1: Action(1, 0)})


def test_turn_region_and_static_obstacle() -> None:
    state = _bare(8, 12)
    state.chip = replace(state.chip, dead=frozenset({(4, 1)}))
    state.regions.append(Region(Rect(1, 1, 1, 1), 0, 5, 3, "detect"))
    q = RouteRequest(1, (1, 2), 2, (3, 1), (3, 7), 0)
    env = RoutingEnv((q,), state)
    env.reset()
    assert not env.legal({1: Action(-1, 0)})
    env.step({})
    assert not env.legal({1: Action(1, 1)})
    assert not env.legal({1: Action(0, 0, True)})
    assert env.legal({1: Action(0, 1, True)})
    assert env.step({1: Action(0, 1, True)}).bodies == ((1, Rect(3, 2, 2, 1)),)


def test_split_merge_staggered_release_and_waste() -> None:
    state = _bare(8, 12)
    state.gp = replace(state.gp, splits=True, split_ticks=2)
    q = RouteRequest(1, (1, 2), 2, (2, 1), (2, 3), 5, dest=7, to_waste=True)
    later = RouteRequest(2, (1, 1), 1, (6, 1), (6, 2), 9)
    env = RoutingEnv((q, later), state)
    a, b = piece_ids(1)
    frame = env.reset(frozenset({1}))
    assert set(dict(frame.bodies)) == {a, b}
    move = {a: Action(0, 1), b: Action(0, 1)}
    assert not env.legal(move)
    assert not env.legal({2: Action(0, 1)})
    env.step({})
    env.step(move)
    frame = env.step(move)
    assert frame.tick == 8 and frame.bodies == ((1, Rect(2, 3, 1, 2)),)
    frame = env.step({})
    assert frame.bodies == ((2, Rect(6, 1, 1, 1)),)
    assert env.step({2: Action(0, 1)}).done
    with pytest.raises(ValueError, match="invalid split"):
        env.reset(frozenset({2}))


def test_unrelated_twins_must_separate_after_split_window() -> None:
    state = _bare(8, 12)
    state.gp = replace(state.gp, splits=True, split_ticks=1)
    q = RouteRequest(1, (1, 2), 2, (2, 1), (2, 9), 0)
    env = RoutingEnv((q,), state)
    env.reset(frozenset({1}))
    assert not env.legal({})  # adjacent and still eight cells from the merge
    a, b = piece_ids(1)
    assert env.legal({a: Action(-1, -1), b: Action(1, 1)})


def test_recorded_expert_drives_an_independent_env_to_identical_arrivals() -> None:
    from collections import Counter

    from scripts.replay_routes import check_actions

    from meda.envs.route_replay import RouteReplay
    from meda.pipeline.route_bench import RecordingRouter
    from meda.pipeline.router import AStarRouter

    state = _bare(8, 16)
    state.gp = replace(state.gp, splits=True, turns=False)
    rec = RecordingRouter(AStarRouter())
    reqs = [
        RouteRequest(1, (1, 2), 2, (2, 0), (2, 12), 5, to_waste=True),
        RouteRequest(2, (1, 1), 1, (6, 0), (6, 3), 9),
    ]
    assert rec.route(reqs, state.copy()).ok
    call = rec.calls[0]
    replay = RouteReplay(call, state.chip, state.gp)
    counts: Counter[str] = Counter()
    env = RoutingEnv(tuple(reqs), state)
    check_actions(replay, env, counts)
    assert counts["split_trips"] == 1
    assert counts["frames"] == 1 + call.result.ticks
    assert env.arrivals[2] == 12 < env.arrivals[1]


def test_failed_release_exposes_original_state_on_abort() -> None:
    state = _bare(8, 12)
    q = RouteRequest(1, (1, 1), 1, (3, 3), (3, 8), 4)
    state.bodies[9] = Body(9, (1, 1), 1, 0, ((3, 3),), INF, "stored")
    env = RoutingEnv((q,), state)
    with pytest.raises(ValueError, match="reservation 9"):
        env.reset()
    frame = env.abort()
    assert frame.tick == 4 and frame.done
    assert frame.bodies == ((9, Rect(3, 3, 1, 1)),)
    assert env.arrivals == {}
    assert not env.legal({})
    with pytest.raises(StopIteration):
        env.step({})
