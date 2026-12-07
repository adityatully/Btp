"""Replay every saved routing call for the problem IDs in one fold.

    uv run python scripts/replay_routes.py outputs/route_bench/val_split057.jsonl --fold 0

Add `--actions` to drive RoutingEnv from expert actions and compare every frame
and request arrival. Failed calls contribute a rollback frame.
Accepts JSONL or gzipped JSONL. A disagreement stops the run and identifies the call.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

from meda.core.problem import Instance
from meda.envs.route_replay import RouteReplay
from meda.envs.routing import Action, RoutingEnv
from meda.pipeline.geometry import GridPlatform, layout
from meda.pipeline.route_bench import RouteCall
from meda.pipeline.router import whole_of


def fold(instance_id: str) -> int:
    return int.from_bytes(hashlib.sha256(instance_id.encode()).digest(), "big") % 5


def check_actions(episode: RouteReplay, env: RoutingEnv, totals: Counter[str]) -> None:
    expected = episode.reset()
    paths = episode.trajectories()
    split = frozenset(i for b in paths if (i := whole_of(b.id)) is not None)
    if episode.result.ok:
        frame = env.reset(split)
    else:
        # A failed recording has no expert actions. Exercise rollback from a
        # live state when its sources permit it, then compare the terminal frame.
        try:
            env.reset()
        except ValueError:
            totals["blocked_resets"] += 1
        else:
            if env.legal({}):
                env.step({})
                totals["rollbacks_after_wait"] += 1
        frame = env.abort()
    totals["split_trips"] += len(split)
    while True:
        if (
            frame.tick != expected.tick
            or dict(frame.bodies) != dict(expected.bodies)
            or frame.regions != expected.regions
            or frame.done != expected.done
        ):
            raise ValueError(f"action-driven frame differs at tick {expected.tick}")
        totals["frames"] += 1
        if frame.done:
            arrivals = {b.id: b.arrival for b in paths if b.id in env.requests}
            if env.arrivals != arrivals:
                raise ValueError(f"expected arrivals {arrivals}, got {env.arrivals}")
            return
        actions = {}
        for b in paths:
            index = frame.tick - b.start
            if not 0 <= index < len(b.path) - 1:
                continue
            old, new = b.path[index : index + 2]
            turn = b.shape_at(index) != b.shape_at(index + 1)
            if new != old or turn:
                actions[b.id] = Action(new[0] - old[0], new[1] - old[1], turn)
                totals["turns" if turn else "moves"] += 1
        try:
            frame = env.step(actions)
        except ValueError as exc:
            raise ValueError(f"at tick {expected.tick + 1} actions {actions}: {exc}") from exc
        expected = episode.step()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    parser.add_argument("--fold", type=int, choices=range(5), default=0)
    parser.add_argument(
        "--actions", action="store_true", help="drive and compare the routing environment"
    )
    args = parser.parse_args()
    totals: Counter[str] = Counter()
    problems: set[str] = set()
    calls = two = failures = ticks = runs = 0
    opener = gzip.open if args.records.suffix == ".gz" else open
    with opener(args.records, "rt") as fh:
        for line in fh:
            row = json.loads(line)
            if fold(row["id"]) != args.fold:
                continue
            problems.add(row["id"])
            runs += 1
            gp = GridPlatform.from_dict(row["platform"])
            chip = layout(Instance.from_json(row["instance"]), gp)
            for i, data in enumerate(row["calls"]):
                call = RouteCall.from_json(data)
                try:
                    episode = RouteReplay(call, chip, gp)
                    if args.actions:
                        check_actions(
                            episode, RoutingEnv(call.requests, call.state(chip, gp)), totals
                        )
                except ValueError as exc:
                    raise ValueError(
                        f"{row['id']} {row['producer']} {gp.name} call {i}: {exc}"
                    ) from exc
                if not args.actions:
                    frame = episode.reset()
                    while not frame.done:
                        frame = episode.step()
                ticks += call.result.ticks
                calls += 1
                two += len(call.requests) == 2
                failures += not call.result.ok
    if not calls:
        parser.exit(1, "no calls in the selected fold\n")
    print(
        json.dumps(
            dict(
                problems=sorted(problems),
                runs=runs,
                calls=calls,
                two_requests=two,
                failed_calls=failures,
                ticks=ticks,
                **totals,
            )
        )
    )


if __name__ == "__main__":
    main()
