from dataclasses import replace

import pytest

from meda.envs.route_replay import RouteReplay
from meda.pipeline.geometry import Rect
from meda.pipeline.route_bench import RecordingRouter
from meda.pipeline.router import AStarRouter, Region, RouteRequest, piece_ids
from tests.pipeline.test_grid import _bare


def test_staggered_release_waste_and_region_expiry() -> None:
    state = _bare(8, 16)
    region = Region(Rect(7, 15, 1, 1), 3, 4, 99, "detect")
    state.regions.append(region)
    requests = [
        RouteRequest(0, (1, 1), 1, (0, 0), (0, 1), 3, to_waste=True),
        RouteRequest(1, (1, 1), 1, (5, 5), (5, 6), 7),
    ]
    rec = RecordingRouter(AStarRouter())
    result = rec.route(requests, state)
    episode = RouteReplay(rec.calls[0], state.chip, state.gp)
    first = episode.reset()
    assert first.tick == 3 and first.regions == (region,)
    assert first.bodies == ((0, Rect(0, 0, 1, 1)),)
    frame = episode.step()
    assert frame.regions == () and frame.bodies == ((0, Rect(0, 1, 1, 1)),)
    frame = episode.step()
    assert frame.bodies == ()
    while not frame.done:
        frame = episode.step()
    assert frame.tick == 3 + result.ticks and frame.bodies == ((1, Rect(5, 6, 1, 1)),)
    with pytest.raises(StopIteration):
        episode.step()
    assert episode.reset() == first


def test_pieces_visible_until_merge() -> None:
    state = _bare(8, 16)
    state.gp = replace(state.gp, splits=True, turns=False)
    req = RouteRequest(1, (1, 2), 2, (2, 0), (2, 12), 5)
    rec = RecordingRouter(AStarRouter())
    assert rec.route([req], state).ok
    replay = RouteReplay(rec.calls[0], state.chip, state.gp)
    frame = replay.reset()
    while not frame.done:
        assert set(dict(frame.bodies)) == set(piece_ids(1))
        frame = replay.step()
    assert frame.bodies == ((1, Rect(2, 12, 1, 2)),)


def test_failed_call_rolls_back_and_reference_drift_is_reported() -> None:
    state = _bare(8, 16)
    req = RouteRequest(1, (1, 1), 1, (1, 1), (1, 2), 0)
    rec = RecordingRouter(AStarRouter())
    result = rec.route([req, replace(req, body_id=2)], state)
    assert not result.ok and result.failed == 1
    call = rec.calls[0]
    frame = RouteReplay(call, state.chip, state.gp).reset()
    assert frame.done and frame.bodies == ()
    with pytest.raises(ValueError, match="hand"):
        RouteReplay(replace(call, result=replace(result, failed=0)), state.chip, state.gp)


def test_turn_holds_old_footprint_until_it_lands() -> None:
    state = _bare(8, 12)
    req = RouteRequest(1, (1, 2), 2, (3, 0), (3, 6), 0, to_waste=True)
    rec = RecordingRouter(AStarRouter())
    result = rec.route([req], state)
    episode = RouteReplay(rec.calls[0], state.chip, state.gp)
    frame = episode.reset()
    for i, (pos, shape) in enumerate(zip(result.paths[0], result.shapes[0], strict=True)):
        assert frame.bodies == ((1, Rect(*pos, *shape)),)
        assert frame.tick == i
        if not frame.done:
            frame = episode.step()
    assert frame.done and result.shapes[0][2] == (2, 1)
