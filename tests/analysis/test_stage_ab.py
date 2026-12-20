"""`scripts/stage_ab.py` (plan 9.5, D-110): the Stage A experiments record validated plans in
both modes, the graph signature ignores node ids and step order, certified optima come with
gaps, a fresh optimum that differs from the record stops the run, the mixer sweep records what
no plan reaches, and the summaries read the records."""

from __future__ import annotations

import importlib.util
import json
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

from meda.core.actions import Action, Discard, Mix, Output, Source
from meda.core.dag import MixingDAG
from meda.core.problem import Instance
from meda.core.rules import replay
from tests.core.helpers import chip, dilution

ROOT = Path(__file__).resolve().parents[2]


def load() -> Any:
    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("stage_ab", ROOT / "scripts/stage_ab.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["stage_ab"] = module
    spec.loader.exec_module(module)
    return module


AB = load()
# light settings: few simulations and a short CPU cap (trials only, never results)
LIGHT = {"sims": "8", "seconds": "2", "exact_seconds": "20"}
AB._init("geometric", dict(LIGHT))


@contextmanager
def options(**extra: str) -> Iterator[None]:
    AB.NOW["opts"] = {**LIGHT, **extra}
    try:
        yield
    finally:
        AB.NOW["opts"] = dict(LIGHT)


def tiny(instance_id: str) -> Instance:
    (task,) = [t for t in AB.problems("RE4", ["tiny"], None) if t["id"] == instance_id]
    return Instance.from_json(task["instance"])


# 7/100 sample at M = 5 (D-110): the plain pass pays 216, the best plan 81
SEVEN = dilution([(7, 100)], chip_limits=chip(max_mix_volume=5, storage_capacity=2))
S, B = Source.reservoir(0), Source.reservoir(1)
# the 81 plan at storage 2 (tests/solvers/test_exact_search.py SEVEN_S2): the spent 3/10 is
# discarded before the last mix, which renumbers the last droplet
SEVEN_S2 = (
    Mix(S, 1, B, 1),
    Mix(Source.droplet(2), 1, B, 4),
    Mix(Source.droplet(2), 1, Source.droplet(3), 1),
    Mix(Source.droplet(3), 4, Source.droplet(4), 1),
    Discard(4),
    Mix(Source.droplet(5), 1, B, 1),
    Output(Source.droplet(7), 0),
)
# the same graph chip-free: no discard (tests/core/test_rules.py SEVEN_HUNDREDTHS)
SEVEN_FREE = (
    Mix(S, 1, B, 1),
    Mix(Source.droplet(2), 1, B, 4),
    Mix(Source.droplet(2), 1, Source.droplet(3), 1),
    Mix(Source.droplet(3), 4, Source.droplet(4), 1),
    Mix(Source.droplet(5), 1, B, 1),
    Output(Source.droplet(6), 0),
)


def dag_of(instance: Instance, plan: tuple[Action, ...]) -> MixingDAG:
    _, totals, deltas = replay(instance, plan)
    return MixingDAG.from_deltas(instance, deltas, totals, "test")


def test_signature_ignores_ids_and_order_but_not_the_graph() -> None:
    free = SEVEN.without_execution_limits()
    sig = AB.signature(dag_of(free, SEVEN_FREE))
    assert sig == AB.signature(dag_of(SEVEN, SEVEN_S2))  # other ids, a discard: same graph
    share = AB.share_plan(free, AB.NOW["weights"])
    assert AB.signature(dag_of(free, share)) != sig  # 216 against 81: another graph


def test_signature_tells_which_equal_producer_fed_which_target() -> None:
    # two equal 1:1 mixes, four targets of the same 1/2: {A, B} from one and {C, D} from the
    # other is another sharing than {A, C} and {B, D}; renumbering and reordering are not
    four = dilution([(1, 2)] * 4, step_limit=None)

    def sig(sources: list[int], first: Mix | None = None) -> str:
        first = first or Mix(S, 1, B, 1)
        outs = tuple(Output(Source.droplet(d), t) for t, d in enumerate(sources))
        return str(AB.signature(dag_of(four, (first, Mix(S, 1, B, 1), *outs))))

    ab_cd = sig([2, 2, 3, 3])
    assert sig([3, 3, 2, 2]) == ab_cd  # the two mixes swapped: the same graph
    assert sig([2, 2, 3, 3], first=Mix(B, 1, S, 1)) == ab_cd  # inputs in the other order
    assert sig([2, 3, 2, 3]) != ab_cd  # A with C, B with D


def test_re1_records_both_modes_with_validated_graphs() -> None:
    limits, free = AB.re1(SEVEN)
    assert (limits["mode"], free["mode"]) == ("limits", "free")
    for rec in (limits, free):
        st = rec["producers"]["share"]
        assert st["cost"] == 216.0 and st["exact"] == "216"
        assert MixingDAG.from_dict(rec["dags"]["share"]).instance_id == SEVEN.instance_id


def test_re4_certifies_and_gaps_are_against_the_proved_optimum() -> None:
    # 3/10 at M = 8: the plain pass pays 139, the optimum is 77 with and without the limits
    (rec,) = AB.re4(tiny("tiny-three-tenths-m8"), known="77.0")
    exact = rec["producers"]["exact"]
    assert exact["status"] == "optimal" and exact["exact"] == "77" and exact["gap"] == 0.0
    assert rec["limits_exact"]["status"] == "optimal" and rec["limits_exact"]["cost"] == "77"
    share = rec["producers"]["share"]
    assert share["exact"] == "139" and share["gap"] == pytest.approx((139 - 77) / 77)
    assert rec["producers"]["search"]["gap"] >= 0.0


def test_re4_without_a_proof_reports_the_interval() -> None:
    # no time to prove anything: the seeds (the limits' incumbent without its discards, the
    # plain pass) give the upper end, the root bound the lower end
    with options(exact_seconds="1e-9", search="0"):
        (rec,) = AB.re4(SEVEN)
    exact = rec["producers"]["exact"]
    assert rec["limits_exact"]["status"] == exact["status"] == "timeout"
    assert rec["root_bound"] == exact["lower_bound"] == "67"
    assert exact["gap"] == pytest.approx((float(exact["exact"]) - 67) / 67)
    assert rec["producers"]["share"]["gap"] == pytest.approx((216 - 67) / 67)
    assert "search" not in rec["producers"]


def test_re4_stops_on_an_optimum_that_differs_from_the_record() -> None:
    with pytest.raises(RuntimeError, match="differs from the one on record"):
        AB.re4(tiny("tiny-three-tenths-m8"), known="76.0")


def test_re6_statuses_separate_proofs_from_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    with options(ms="2,3,8", search="0"):
        big = AB.re6(dilution([(1, 2)], droplet_volume=4, step_limit=None))
    by_m = {r["M"]: r for r in big}
    # a 4-unit droplet of a mixture needs a 4-unit mix: proved impossible below M = 4
    assert [by_m[m]["status"] for m in (2, 3, 8)] == ["impossible", "impossible", "run"]
    assert "needs a mixed droplet of 4 units, M is 2" in by_m[2]["reason"]
    assert by_m[8]["producers"]["share"]["status"] == "ok"

    # 1/3 at M = 2: the planner fails, which proves nothing, so the search still runs; here
    # nothing gives it a starting plan, and the record says so instead of "unreachable"
    with options(ms="2,3"):
        third = {r["M"]: r for r in AB.re6(dilution([(1, 3)], step_limit=None))}
    assert third[2]["status"] == "run"
    assert third[2]["producers"]["share"]["status"] == "no_plan"
    search = third[2]["producers"]["search"]
    assert search["status"] == "no_start" and "set max_plan_length" in search["reason"]
    assert third[3]["producers"]["share"]["status"] == third[3]["producers"]["search"]["status"]

    # a failed planner and a search that succeeds: both statuses kept, the plan validated
    monkeypatch.setattr(AB, "share_plan", lambda problem, weights: None)
    with options(ms="4"):
        (rec,) = AB.re6(dilution([(1, 4)], step_limit=None))
    assert rec["producers"]["share"]["status"] == "no_plan"
    assert rec["producers"]["search"]["status"] == "ok" and rec["dags"]["search"] is not None


def test_re6_summary_reports_coverage_and_pairs_matched_successes(tmp_path: Path) -> None:
    def rec(pid: str, m: int, share: float | None, search: str = "ok") -> dict[str, Any]:
        s1 = {"cost": share, "status": "ok" if share else "no_plan", "mixes": 1, "waste": 0,
              "seconds": 0.1}  # fmt: skip
        s2 = {"cost": 50.0 if search == "ok" else None, "status": search, "mixes": 1,
              "waste": 0, "seconds": 1.0}  # fmt: skip
        return {"exp": "RE6", "set": "s", "id": pid, "commit": "c", "M": m, "status": "run",
                "producers": {"share": s1, "search": s2}}  # fmt: skip

    rows = [
        rec("a", 4, 120.0),
        rec("a", 8, 100.0),
        rec("b", 4, None, "no_start"),  # planner and search both fail at 4: excluded
        rec("b", 8, 100.0),
        {
            "exp": "RE6",
            "set": "s",
            "id": "c",
            "commit": "c",
            "M": 4,
            "status": "impossible",
            "reason": "r",
            "producers": {},
        },
        rec("c", 8, 80.0),
    ]
    path = tmp_path / "re6.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    text = AB.summarise(path)
    assert "M 4: 3 problems (impossible 1, run 2); share no_plan 1, ok 1" in text
    assert "search no_start 1, ok 1" in text
    assert "share mean cost / cost at M 8, paired on matched successes: M 4 1.2000 (n 1)" in text


def test_summaries_read_the_records(tmp_path: Path) -> None:
    path = tmp_path / "re1.jsonl"
    rows = [{"exp": "RE1", "set": "s", "id": "p", "commit": "c", **r} for r in AB.re1(SEVEN)]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    text = AB.summarise(path)
    assert "s: 1 pairs; graphs changed 0; free cheaper 0, dearer 0" in text


def test_the_graph_report_reads_the_records_with_their_problems(tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location(
        "graph_report_cli", ROOT / "scripts/graph_report.py"
    )
    assert spec is not None and spec.loader is not None
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    with options(ms="3,8", search="0"):
        rows = AB.re6(dilution([(1, 3)], step_limit=None))
    path = tmp_path / "re6.jsonl"
    path.write_text("".join(json.dumps({"set": "s", "id": "p", **r}) + "\n" for r in rows))
    plans = cli.plans_from_records([str(path)])
    assert [(label, inst.chip.max_mix_volume) for _, label, inst, _ in plans] == [
        ("free-M3", 3),
        ("free-M8", 8),
    ]
    assert all(inst.chip.storage_capacity is None for _, _, inst, _ in plans)


def test_re2_equal_simulations_leave_out_capped_pairs(tmp_path: Path) -> None:
    assert AB.search_settings("sims").seconds == AB.SIMS_CAP_SECONDS  # a safety cap only

    def rec(budget: str, mode: str, pid: str, cost: float, capped: bool) -> dict[str, Any]:
        st = {"cost": cost, "signature": f"{pid}{cost}", "leaves": 9, "seconds": 1.0}
        st.update(capped=capped, cap_hits=0)
        return {"exp": "RE2", "set": "s", "id": pid, "commit": "c", "budget": budget,
                "mode": mode, "producers": {"search": st}}  # fmt: skip

    rows = [
        rec("sims", "limits", "a", 100.0, False),
        rec("sims", "free", "a", 90.0, False),
        rec("sims", "limits", "b", 100.0, True),  # not equal simulations any more
        rec("sims", "free", "b", 50.0, False),
        rec("cpu", "limits", "b", 100.0, True),  # at equal CPU a capped pair still counts
        rec("cpu", "free", "b", 50.0, True),
    ]
    path = tmp_path / "re2.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    text = AB.summarise(path)
    assert "s sims: 1 pairs; graphs changed 1; free cheaper 1, dearer 0" in text
    assert "s sims: 1 pairs left out (a run hit the safety cap)" in text
    assert "s cpu: 1 pairs; graphs changed 1; free cheaper 1, dearer 0" in text


def test_re4_summary_compares_with_a_proved_optimum_only(tmp_path: Path) -> None:
    # under the limits the run timed out at 90 (not an optimum); the record proves 80, which the
    # free optimum equals: that is "equal", not "below"
    def rec(pid: str, limits: dict[str, Any]) -> dict[str, Any]:
        exact = {"cost": 80.0, "exact": "80", "status": "optimal", "gap": 0.0}
        return {"exp": "RE4", "set": "e2", "id": pid, "commit": "c", "limits_exact": limits,
                "producers": {"exact": exact}}  # fmt: skip

    rows = [
        rec("a", {"status": "timeout", "cost": "90", "on_record": "80.0"}),
        rec("b", {"status": "optimal", "cost": "85", "on_record": None}),
        rec("c", {"status": "timeout", "cost": "90", "on_record": None}),
    ]
    path = tmp_path / "re4.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    text = AB.summarise(path)
    assert "below the proved optimum under the limits on 1, equal on 1, no proved optimum under " \
        "the limits on 1" in text  # fmt: skip
    assert "ABOVE" not in text
    # a free optimum above a proved optimum under the limits is impossible: named, not "equal"
    rows.append(rec("d", {"status": "optimal", "cost": "75", "on_record": None}))
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert "ABOVE the proved optimum under the limits (a bug) on 1: d" in AB.summarise(path)


# --------------------------------------------------------------------------- resume (fixtures only)


@pytest.fixture
def fixed_commit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(AB, "commit", lambda: "abc1234")  # the test checkout may be dirty


def re2_row(pid: str, budget: str, mode: str, identity: dict[str, Any]) -> dict[str, Any]:
    st = {"cost": 100.0 if mode == "limits" else 90.0, "signature": mode, "leaves": 9,
          "seconds": 1.0, "capped": False, "cap_hits": 0}  # fmt: skip
    return {"exp": "RE2", "set": "fixture", "id": pid, "budget": budget, "mode": mode,
            "producers": {"search": st}, "commit": "abc1234", "run": identity}  # fmt: skip


def write(path: Path, rows: list[dict[str, Any]], tail: str = "") -> str:
    text = "".join(json.dumps(r) + "\n" for r in rows) + tail
    path.write_text(text)
    return text


def ident(**opts: str) -> dict[str, Any]:
    return dict(AB.run_identity("RE2", ["fixture"], None, "geometric", opts))


def test_resume_partial_re2(tmp_path: Path, fixed_commit: None) -> None:
    run = ident(budget="cpu")
    out = tmp_path / "re2.jsonl"
    original = write(out, [re2_row("case-01", "cpu", "limits", run)])  # the free row is missing
    # before the fix: any row marked the problem done, so the free row was never made
    assert AB.resume(out, run, {"budget": "cpu"}) == set()
    assert out.read_text() == ""  # the half pair is dropped to be run again ...
    (backup,) = tmp_path.glob("re2.jsonl.bak-*")
    assert backup.read_text() == original  # ... and the original is kept
    want = AB.expected_rows("RE2", {"budget": "cpu"})
    pair = [re2_row("case-01", "cpu", m, run) for m in ("limits", "free")]
    AB.write_problem(out, [{k: v for k, v in r.items() if k not in ("commit", "run")}
                           for r in pair], want, {"commit": "abc1234", "run": run})  # fmt: skip
    # restart again: nothing to do, no new backup, and the summary counts the pair once
    assert AB.resume(out, run, {"budget": "cpu"}) == {("fixture", "case-01")}
    assert len(list(tmp_path.glob("re2.jsonl.bak-*"))) == 1
    assert "fixture cpu: 1 pairs" in AB.summarise(out)


def test_resume_checks_every_budget_and_every_m(tmp_path: Path, fixed_commit: None) -> None:
    run = ident()  # RE2 by default runs both budgets
    out = tmp_path / "re2.jsonl"
    write(out, [re2_row("case-01", "cpu", m, run) for m in ("limits", "free")])
    assert AB.resume(out, run, {}) == set()  # the sims pair is missing
    six = dict(AB.run_identity("RE6", ["fixture"], None, "geometric", {"ms": "2,3,8"}))
    rows = [{"exp": "RE6", "set": "fixture", "id": "case-01", "mode": "free", "M": m,
             "status": "impossible" if m < 3 else "run", "producers": {}, "run": six}
            for m in (2, 3)]  # fmt: skip
    out6 = tmp_path / "re6.jsonl"
    write(out6, rows)
    assert AB.resume(out6, six, {"ms": "2,3,8"}) == set()  # M = 8 is missing
    write(out6, [*rows, {**rows[1], "M": 8}])
    assert AB.resume(out6, six, {"ms": "2,3,8"}) == {("fixture", "case-01")}  # failures count


def test_resume_refuses_bad_data_and_keeps_it(tmp_path: Path, fixed_commit: None) -> None:
    run = ident(budget="cpu")
    out = tmp_path / "re2.jsonl"
    a, b = (re2_row("case-01", "cpu", m, run) for m in ("limits", "free"))
    for rows, words in (
        ([a, b, a], "identical duplicate"),
        ([a, b, {**a, "producers": {}}], "conflicting duplicate"),
        ([a, b, {**a, "budget": "sims"}], "that this run does not make"),
    ):
        text = write(out, rows)
        with pytest.raises(ValueError, match=words):
            AB.resume(out, run, {"budget": "cpu"})
        assert out.read_text() == text  # nothing touched
    text = write(out, [a]) + "{not json\n" + json.dumps(b) + "\n"
    out.write_text(text)
    with pytest.raises(ValueError, match="line 2 is not valid JSON"):
        AB.resume(out, run, {"budget": "cpu"})
    assert out.read_text() == text
    # a write cut off mid-line (a crash): the unfinished line and its half pair are redone
    write(out, [a], tail=json.dumps(b)[:40])
    assert AB.resume(out, run, {"budget": "cpu"}) == set() and out.read_text() == ""


def test_resume_refuses_records_from_another_run(
    tmp_path: Path, fixed_commit: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = ident(budget="cpu")
    out = tmp_path / "re2.jsonl"
    rows = [re2_row("case-01", "cpu", m, run) for m in ("limits", "free")]
    for other, words in (
        ({**run, "commit": "def5678"}, "commit: 'def5678' on file, 'abc1234' now"),
        (ident(budget="cpu", sims="64"), "options"),
        ({**run, "sets": ["fixture", "more"]}, "sets"),
        ({**run, "costs_sha256": "0" * 64}, "costs_sha256"),
        (None, "they predate run identities"),
    ):
        text = write(out, [{**r, "run": other} for r in rows])
        with pytest.raises(ValueError, match=words):
            AB.resume(out, run, {"budget": "cpu"})
        assert out.read_text() == text
    # the defaults are written out, so a run that names them is the same run
    assert ident(budget="cpu", sims="256") == run
    # uncommitted code cannot resume: two dirty trees share one commit label
    write(out, rows)
    monkeypatch.setattr(AB, "commit", lambda: "abc1234+dirty")
    with pytest.raises(ValueError, match="uncommitted changes"):
        AB.resume(out, {**run, "commit": "abc1234+dirty"}, {"budget": "cpu"})


def test_write_problem_refuses_a_wrong_group(tmp_path: Path) -> None:
    want = AB.expected_rows("RE2", {"budget": "cpu"})
    out = tmp_path / "re2.jsonl"
    with pytest.raises(RuntimeError, match="expected"):
        AB.write_problem(out, [{"id": "x", "budget": "cpu", "mode": "limits"}], want, {})
    assert not out.exists()


def test_main_runs_only_what_is_missing(
    tmp_path: Path, fixed_commit: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    tasks = [{"set": "fixture", "id": f"case-0{i}", "instance": ""} for i in (1, 2)]
    ran: list[str] = []

    def fake_run(args: tuple[str, dict[str, Any]]) -> list[dict[str, Any]]:
        ran.append(args[1]["id"])
        rows = [re2_row(args[1]["id"], "cpu", m, {}) for m in ("limits", "free")]
        return [{k: v for k, v in r.items() if k not in ("commit", "run")} for r in rows]

    class SerialPool:  # no worker processes: the stubs live in this one
        def __init__(self, *args: Any) -> None:
            pass

        def __enter__(self) -> SerialPool:
            return self

        def __exit__(self, *args: Any) -> None:
            pass

        def imap_unordered(self, fn: Any, items: list[Any]) -> Any:
            return map(fn, items)

    monkeypatch.setattr(AB, "problems", lambda exp, sets, limit: tasks)
    monkeypatch.setattr(AB, "_run", fake_run)
    monkeypatch.setattr(AB, "Pool", SerialPool)
    out = tmp_path / "re2.jsonl"
    run = ident(budget="cpu")
    write(out, [re2_row("case-01", "cpu", "limits", run)]
          + [re2_row("case-02", "cpu", m, run) for m in ("limits", "free")])  # fmt: skip
    argv = ["exp=RE2", "sets=fixture", "budget=cpu", f"out={out}"]
    AB.main(argv)
    assert ran == ["case-01"]  # the half pair only
    recs, _ = AB.read_records(out)
    assert sorted((r["id"], r["mode"]) for r in recs) == [
        ("case-01", "free"), ("case-01", "limits"), ("case-02", "free"), ("case-02", "limits")
    ]  # fmt: skip
    AB.main(argv)
    assert ran == ["case-01"]  # complete: no more work
