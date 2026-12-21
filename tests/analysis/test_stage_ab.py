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
from multiprocessing.dummy import Pool as ThreadPool
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from meda.core.actions import Action, Discard, Mix, Output, Source
from meda.core.composition import Rational
from meda.core.dag import DagValidationError, MixingDAG, validate
from meda.core.problem import Instance
from meda.core.rules import replay
from meda.solvers.baselines.paper_graph import NotApplicable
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
    assert "needs a mixed droplet of 4 units (no pure stock" in by_m[2]["reason"]
    assert by_m[8]["producers"]["share"]["status"] == "ok"

    # 1/3 at M = 2: the planner fails, which proves nothing, so the search still runs; here
    # nothing gives it a starting plan, and the record says so instead of "unreachable"
    with options(ms="2,3"):
        third = {r["M"]: r for r in AB.re6(dilution([(1, 3)], step_limit=None))}
    assert third[2]["status"] == "run"
    assert third[2]["producers"]["share"]["status"] == "no_plan"
    search = third[2]["producers"]["search"]
    assert search["status"] == "no_start" and "plan-length cap" in search["reason"]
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
            "producers": {"search": st}, "dags": {"search": {"graph": mode}},
            "commit": "abc1234", "run": identity}  # fmt: skip


# RE6 methods that ran and failed: present and complete
RE6_FAILED = {
    "share": {"cost": None, "status": "no_plan"},
    "search": {"cost": None, "status": "no_start", "reason": "fixture"},
}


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
    pair = [re2_row("case-01", "cpu", m, run) for m in ("limits", "free")]
    AB.write_problem(out, [{k: v for k, v in r.items() if k not in ("commit", "run")}
                           for r in pair], "RE2", {"budget": "cpu"},
                     {"commit": "abc1234", "run": run})  # fmt: skip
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
             "status": "impossible" if m < 3 else "run", "run": six, "reason": "fixture",
             "producers": {} if m < 3 else RE6_FAILED}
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
    out = tmp_path / "re2.jsonl"
    cpu = {"budget": "cpu"}
    with pytest.raises(RuntimeError, match="expected"):
        AB.write_problem(out, [{"id": "x", "budget": "cpu", "mode": "limits"}], "RE2", cpu, {})
    rows = [{"id": "x", "budget": "cpu", "mode": m, "producers": {}} for m in ("limits", "free")]
    with pytest.raises(RuntimeError, match="producer search missing"):
        AB.write_problem(out, rows, "RE2", cpu, {})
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


# --------------------------------------------------------------------------- review of 9b2e2f6
# The eight checks from the review of PR #5 (2026-12-20), in this file's conventions.


def test_re5_all_is_the_default_and_a_typo_stops(monkeypatch: pytest.MonkeyPatch) -> None:
    def baseline(i: Instance) -> Any:
        raise NotApplicable("synthetic baseline")

    fake = SimpleNamespace(PUBLISHED={"a": baseline, "b": baseline})
    monkeypatch.setitem(sys.modules, "bench", fake)
    monkeypatch.setattr(AB, "run_search", lambda *args: {"stats": {}, "dag": None})
    instance = dilution([(1, 2)])

    def producers(**opts: str) -> set[str]:
        with options(**opts):
            return set(AB.re5(instance)[0]["producers"])

    assert producers() == {"a", "b", "search"}  # left out: every published method
    assert producers(methods="all") == producers()  # was {"search"} on 9b2e2f6
    assert producers(methods="b") == {"b", "search"}
    with pytest.raises(ValueError, match="unknown methods"):
        producers(methods="a,typo")
    # the run identity holds the resolved list, so `all` and the default are one run
    eff = AB.effective_options
    assert eff("RE5", {"methods": "all"})["methods"] == eff("RE5", {})["methods"] == "a,b"
    with pytest.raises(ValueError, match="unknown methods"):
        eff("RE5", {"methods": "typo"})  # before any record is written


def test_re5_resume_never_accepts_a_missing_baseline(
    tmp_path: Path, fixed_commit: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "bench", SimpleNamespace(PUBLISHED={"a": 0, "b": 0}))
    run = dict(AB.run_identity("RE5", ["fixture"], None, "geometric", {"methods": "all"}))
    assert AB.run_identity("RE5", ["fixture"], None, "geometric", {}) == run
    out = tmp_path / "re5.jsonl"
    row = {"exp": "RE5", "set": "fixture", "id": "case", "mode": "free", "run": run}
    write(out, [{**row, "producers": {"search": {}}}])  # the baselines are missing
    assert AB.resume(out, run, {}) == set()
    # a baseline that did not apply is present: the problem is done
    na = {"cost": None, "na": "synthetic"}
    write(out, [{**row, "producers": {"a": na, "b": na, "search": {}}}])
    assert AB.resume(out, run, {}) == {("fixture", "case")}


def test_re6_a_pure_stock_within_tolerance_is_not_impossible() -> None:
    # M = 2, a 3-unit target of 99% sample, tolerance 1%: pure sample qualifies, no mix needed
    near = dilution([(99, 100)], chip_limits=chip(max_mix_volume=2), droplet_volume=3,
                    tolerance=Rational.of(1, 100)).without_execution_limits()  # fmt: skip
    final, costs, deltas = replay(near, (Output(Source.reservoir(0), 0),))
    assert final.is_success and costs.mix_ops == 0
    validate(MixingDAG.from_deltas(near, deltas, costs, "fixture"), near).raise_if_invalid()
    assert AB._impossible(near, 2) is None
    # just outside the tolerance a mix is needed, and none at M = 2 holds 3 units
    far = dilution([(99, 100)], droplet_volume=3, tolerance=Rational.of(99, 10000))
    assert AB._impossible(far, 2)
    assert AB._impossible(dilution([(1, 2)], droplet_volume=3), 2)  # a strict mixture
    assert AB._impossible(dilution([(1, 1)], droplet_volume=3), 2) is None  # a pure stock


def test_re6_only_a_missing_start_is_no_start(monkeypatch: pytest.MonkeyPatch) -> None:
    with options(sims="0"), pytest.raises(ValueError, match="sims"):
        AB._search_status(dilution([(1, 2)], step_limit=None))  # bad settings surface

    def invalid(*args: Any) -> Any:
        raise DagValidationError("synthetic invalid graph")

    with monkeypatch.context() as m:
        m.setattr(AB, "run_search", invalid)
        with pytest.raises(DagValidationError):
            AB._search_status(dilution([(1, 2)], step_limit=None))  # an invalid graph too
    # the genuine case: 1/3 at M = 2 gives neither a planner plan nor a construction
    third = dilution([(1, 3)], chip_limits=chip(max_mix_volume=2), step_limit=None)
    st, dag = AB._search_status(third)
    assert st["status"] == "no_start" and "plan-length cap" in st["reason"] and dag is None


def test_two_recoveries_in_one_second_keep_both_backups(
    tmp_path: Path, fixed_commit: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = ident(budget="cpu")
    out = tmp_path / "re2.jsonl"
    monkeypatch.setattr(AB.time, "strftime", lambda *args: "same-second")
    originals = set()
    for pid in ("first", "second"):
        originals.add(write(out, [re2_row(pid, "cpu", "limits", run)]))  # half pairs
        assert AB.resume(out, run, {"budget": "cpu"}) == set()
    backups = {p.read_text() for p in tmp_path.glob("re2.jsonl.bak-*")}
    assert backups == originals


# --------------------------------------------------------------------------- review of 0d99f22


def test_published_methods_resolve_once_and_keep_the_path_stable() -> None:
    default = AB.published_methods({})
    assert len(set(default)) == 17
    assert AB.published_methods({"methods": "all"}) == default
    assert AB.published_methods({"methods": "mtda,dfm"}) == ["dfm", "mtda"]  # registry order
    before = list(sys.path)
    for _ in range(3):
        AB.published_methods({})
        AB.effective_options("RE5", {})
    assert sys.path == before  # no repeated inserts


def test_main_resolves_re5_methods_once(
    tmp_path: Path, fixed_commit: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = 0
    resolve = AB.published_methods

    def counted(opts: dict[str, str]) -> list[str]:
        nonlocal calls
        calls += 1
        return list(resolve(opts))

    # Exercise workers and validation in the same process as the call counter.
    instance = json.dumps(dilution([(1, 2)]).to_dict())
    tasks = [{"set": "fixture", "id": pid, "instance": instance} for pid in ("one", "two")]
    monkeypatch.setattr(AB, "NOW", {})
    monkeypatch.setattr(AB, "published_methods", counted)
    monkeypatch.setattr(AB, "problems", lambda *args: tasks)
    monkeypatch.setattr(AB, "Pool", ThreadPool)
    path = tmp_path / "re5.jsonl"
    args = ["exp=RE5", "sets=fixture", "methods=mtda,dfm", "sims=1", f"out={path}"]
    AB.main(args)
    assert calls == 1
    original = path.read_bytes()
    rows = [json.loads(line) for line in original.splitlines()]
    assert len(rows) == 2
    for row in rows:
        assert row["opts"]["methods"] == row["run"]["options"]["methods"] == "dfm,mtda"
        assert list(row["producers"]) == ["dfm", "mtda", "search"]
    AB.main(args)
    assert calls == 2
    assert path.read_bytes() == original


@pytest.mark.parametrize(
    ("status", "producers", "dags"),
    [
        ("run", {**RE6_FAILED, "search": None}, {}),
        ("run", {**RE6_FAILED, "share": []}, {}),
        ("run", RE6_FAILED, {"search": {"graph": 1}}),
        ("impossible", {"share": {"status": "ok", "cost": 67}}, {"share": {"graph": 1}}),
        ("unsupported", RE6_FAILED, {}),
        ("unsupported", {}, {"search": {"graph": 1}}),
    ],
)
def test_re6_rejects_contradictions_before_write_resume_or_summary(
    tmp_path: Path, status: str, producers: dict[str, Any], dags: dict[str, Any]
) -> None:
    opts = {"ms": "2"}
    run = {"exp": "RE6", "commit": "fixture", "options": opts}
    row = dict(
        exp="RE6",
        set="demo",
        id="case",
        mode="free",
        M=2,
        status=status,
        reason="fixture",
        producers=producers,
        dags=dags,
        run=run,
        commit="fixture",
    )
    path = tmp_path / "re6.jsonl"
    with pytest.raises(RuntimeError, match="not written"):
        AB.write_problem(path, [row], "RE6", opts, {})
    assert not path.exists()
    original = write(path, [row])
    with pytest.raises(ValueError, match="malformed record"):
        AB.resume(path, run, opts)
    with pytest.raises(ValueError, match="invalid RE6 record"):
        AB.summarise(path)
    assert path.read_text() == original


def test_re6_planner_only_records_respect_search_option(tmp_path: Path) -> None:
    opts = {"ms": "2", "search": "0"}
    run = {"exp": "RE6", "commit": "fixture", "options": opts}
    path = tmp_path / "re6.jsonl"
    row = dict(
        exp="RE6",
        set="demo",
        id="case",
        mode="free",
        M=2,
        status="run",
        producers={"share": RE6_FAILED["share"]},
    )
    AB.write_problem(path, [row], "RE6", opts, {"run": run, "commit": "fixture"})
    assert AB.resume(path, run, opts) == {("demo", "case")}
    assert "share no_plan 1" in AB.summarise(path)
    with pytest.raises(RuntimeError, match="unexpected RE6 method search"):
        AB.write_problem(path, [{**row, "producers": RE6_FAILED}], "RE6", opts, {})


@pytest.mark.parametrize("status", [None, "typo", "run", "unsupported", "impossible"])
def test_re6_records_need_a_known_status(status: str | None, tmp_path: Path) -> None:
    run = {"exp": "RE6", "commit": "fixture"}
    row: dict[str, Any] = {"exp": "RE6", "set": "demo", "id": "case", "mode": "free", "M": 2,
                           "run": run, "producers": {}}  # fmt: skip
    if status is not None:
        row.update(status=status, reason="fixture")
    path = tmp_path / "r.jsonl"
    text = write(path, [row])
    if status in (None, "typo"):  # never written by the runner: refused, file untouched
        with pytest.raises(ValueError, match="RE6 status"):
            AB.resume(path, run, {"ms": "2"})
        assert path.read_text() == text
        with pytest.raises(RuntimeError, match="RE6 status"):
            AB.write_problem(tmp_path / "w.jsonl", [row], "RE6", {"ms": "2"}, {})
        return
    done = AB.resume(path, run, {"ms": "2"})
    # only impossible and unsupported may skip the methods; "run" without them is redone
    assert (("demo", "case") in done) == (status in ("impossible", "unsupported"))


def test_re6_skipped_m_needs_its_reason_and_statuses_match_costs(tmp_path: Path) -> None:
    base = {"id": "case", "mode": "free", "M": 2}
    with pytest.raises(RuntimeError, match="without a reason"):
        bad = [{**base, "status": "impossible", "producers": {}}]
        AB.write_problem(tmp_path / "w.jsonl", bad, "RE6", {"ms": "2"}, {})
    wrong = {"share": {"cost": None, "status": "ok"}, "search": RE6_FAILED["search"]}
    with pytest.raises(RuntimeError, match="share status 'ok' with cost None"):
        bad = [{**base, "status": "run", "producers": wrong}]
        AB.write_problem(tmp_path / "w.jsonl", bad, "RE6", {"ms": "2"}, {})
    assert not (tmp_path / "w.jsonl").exists()


def test_a_successful_plan_needs_its_graph(tmp_path: Path) -> None:
    run = {"exp": "RE5", "commit": "fixture"}
    producers = {"search": {"cost": 67, "exact": "67"}, "dfm": {"cost": None, "na": "fixture"}}
    row = {"exp": "RE5", "set": "demo", "id": "case", "mode": "free", "run": run,
           "producers": producers, "dags": {}}  # fmt: skip
    path = tmp_path / "r.jsonl"
    write(path, [row])
    assert AB.resume(path, run, {"methods": "dfm"}) == set()  # recovered, run again
    with pytest.raises(RuntimeError, match="search has a plan but no graph"):
        AB.write_problem(tmp_path / "w.jsonl", [row], "RE5", {"methods": "dfm"}, {})
    # with its graph the record is complete; the inapplicable baseline needs none
    write(path, [{**row, "dags": {"search": {"graph": 1}, "dfm": None}}])
    assert AB.resume(path, run, {"methods": "dfm"}) == {("demo", "case")}


def test_re6_search_initializes_the_planner_once(monkeypatch: pytest.MonkeyPatch) -> None:
    from meda.solvers import search

    plain: list[Any] = []
    orig = search.finish_from

    def track(state: Any, *args: Any, **kwargs: Any) -> Any:
        if state.step == 0 and kwargs.get("mrcm") is None:
            plain.append(state)
        return orig(state, *args, **kwargs)

    monkeypatch.setattr(search, "finish_from", track)
    monkeypatch.setattr(AB, "finish_from", track, raising=False)  # if the runner imports it again
    with options(sims="1", seconds="1"):
        stats, dag = AB._search_status(dilution([(1, 2)]).without_execution_limits())
    assert stats["status"] == "ok" and dag
    assert len(plain) == 1  # the search's own root finish, no extra untimed call
