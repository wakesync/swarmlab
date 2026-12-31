"""Referee charges, event labels and leg hints in the Phase 1 A/B audit."""

import json
import sqlite3
from collections.abc import Callable, Sequence
from contextlib import closing
from pathlib import Path
from typing import cast

import pytest

from swarmlab.cluster.fleet_dvr import FLEET_EVENT_KINDS, project_fleet_payload
from swarmlab.core.referee import RefereeConfig
from swarmlab.harness.live_agent import BudgetMeter, ChatClient, LLMClientError, TurnRefereeInput
from swarmlab.harness.referee_adapter import make_two_gate_referee_factory
from swarmlab.rsi.ab_report_verifier import ARMS, REFEREE
from swarmlab.telemetry.schema import EventKind
from swarmlab.telemetry.store import TelemetryStore
from test_ab_report_verifier import (
    TIE,
    WIN,
    Row,
    _events,
    _save,
    _turns,
    check,
    fixture,
    get,
    inconclusive,
    outcome,
)


def _judge(reply: str) -> Callable[[list[dict[str, object]]], str]:
    def ask(messages: list[dict[str, object]]) -> str:
        if reply == "raise":
            raise RuntimeError("offline")
        return reply

    return ask


def _verdict(case: str) -> Row:
    """Run the shipped referee after turn 2 and return the fields the agent writes."""
    replies = {
        "gate2_stop": '{"action": "stop_plateau", "confidence": 95, "reason": "stuck"}',
        "gate2_continue": '{"action": "continue", "confidence": 60, "reason": "wait"}',
        "gate2_invalid": "not json",
        "gate2_raised": "raise",
        "gate2_throttled": "not json",
    }
    config = RefereeConfig(
        enabled=case != "disabled",
        min_tool_calls=1,
        min_turns=1,
        stall_window=2,
        check_interval_turns=2,
        gate1_only=case == "gate1_stop",
    )
    judge = _judge(replies[case]) if case in replies else None
    hook = make_two_gate_referee_factory(config, llm_client=judge)()
    seen = TurnRefereeInput(
        turn=2,
        max_turns=12,
        tool_calls=2,
        steps=(),
        turns_without_edit=0 if case == "gate1_pass" else 2,
        baseline_metric=None,
        incumbent_metric=None,
        problem_id="p",
        budget=BudgetMeter(1.0),
    )
    result = hook(seen)
    if case == "gate2_throttled":
        result = hook(seen)
    return dict(
        turn=2,
        max_turns=12,
        tool_calls=2,
        turns_without_edit=seen.turns_without_edit,
        stop=result.stop,
        action=result.action,
        gate=result.gate,
        confidence=result.confidence,
        reason=result.reason,
    )


def _event(payload: Row, stored: bool, kind: str = "referee.verdict") -> Row:
    """Shape an event as the agent emits it, or as the event store keeps it."""
    if stored:
        body = {"event": kind, **project_fleet_payload(kind, payload)}
        return dict(kind="metric.sample", payload=body)
    return dict(kind=kind, payload=dict(payload))


def _with_referee(
    root: Path, tied: bool, turn_usd: float, events: Sequence[Row], *, at: int = 1
) -> list[Path]:
    """Legs book 0.10 and 0.20. Leg 1 gets two turns totalling turn_usd, then events.

    at is the leg that the events precede and name. at=2 puts them after the last
    completion, naming leg 1.
    """
    roots = fixture(root, 6, (6, 6, 6) if tied else (7, 7, 6), report=True)
    _turns(roots, (0.1, turn_usd / 2))
    for path in (block / arm / "ledger.jsonl" for block in roots for arm in ARMS):
        rows = _events(path)
        first = [i for i, row in enumerate(rows) if row.get("kind") == "llm.turn"][1]
        rows.insert(first + 1, dict(rows[first], payload=dict(rows[first]["payload"], turn=1)))
        legs = [i for i, row in enumerate(rows) if "kind" not in row]
        place = legs[at] if at < 2 else len(rows)
        ts_ms = rows[min(place, len(rows) - 1)]["ts_ms"]
        name = dict(rollout_id=str(min(at, 1)))
        extra = [dict(event, ts_ms=ts_ms, payload=name | event["payload"]) for event in events]
        _save(path, rows[:place] + extra + rows[place:])
    return roots


def _expect(
    roots: list[Path], tied: bool, issues: Sequence[str], flags: Sequence[str] = ()
) -> None:
    result = check(roots)
    certified = TIE if tied else WIN
    assert outcome(result) == (None if issues or flags else certified)
    assert result["flags"] == list(flags) and not result["report_disagreements"]
    assert all(arm["model_issues"] == list(issues) for block in result["blocks"] for arm in block)


def _refused(roots: list[Path], reason: str, block: int = 6, arm: str = ARMS[2]) -> None:
    result = check(roots)
    assert result["verdict"] == "REFUSED"
    assert result["location"] == dict(arm=arm, block=block, file="ledger.jsonl", reason=reason)


def _bill(calls: object, cost: object, source: object) -> Row:
    return dict(judge_calls=calls, cost_usd=cost, cost_source=source)


PAID = _bill(1, 0.18, "pricing")
NO_CALL = _bill(0, 0, "no_call")
INVALID = "invalid_referee_evidence"
MISPLACED = "ambiguous_referee_assignment"
UNPRICED = "unpriced_referee_spend"
GAP = "unexplained_leg_spend"
MISSING = object()
_CALLED = ("gate2_stop", "gate2_continue", "gate2_invalid", "gate2_raised")
_SILENT = ("disabled", "gate1_pass", "gate2_throttled")
both_verdicts = pytest.mark.parametrize("tied", [False, True], ids=["winning", "tied"])
both_shapes = pytest.mark.parametrize("stored", [False, True], ids=["raw", "metric_sample"])


def test_referee_cases_reach_the_named_gates() -> None:
    cases = (*_CALLED, *_SILENT, "gate1_stop", "gate2_unavailable")
    fallback = ("gate2_invalid", "gate2_raised", "gate2_unavailable")
    for case in cases:
        assert _verdict(case)["gate"] == ("gate2_fallback" if case in fallback else case)


@both_verdicts
@both_shapes
@pytest.mark.parametrize("case", [*_CALLED, "error"])
@pytest.mark.parametrize("source", ["provider", "pricing", "free", "not_billed"])
def test_one_judge_call(tmp_path: Path, tied: bool, stored: bool, case: str, source: str) -> None:
    paid = source in ("provider", "pricing")
    bill = _bill(1, 0.18 if paid else 0, source)
    if case == "error":
        event = _event(dict(turn=2, error="RuntimeError", detail="x") | bill, stored, REFEREE[1])
    else:
        event = _event(_verdict(case) | bill, stored)
    _expect(_with_referee(tmp_path, tied, 0.02 if paid else 0.2, [event]), tied, [])


@both_verdicts
@both_shapes
@pytest.mark.parametrize("case", ["gate1_stop", "gate2_unavailable", "error"])
def test_no_judge_call(tmp_path: Path, tied: bool, stored: bool, case: str) -> None:
    kind = REFEREE[case == "error"]
    payload = dict(turn=2, error="TypeError") if case == "error" else _verdict(case)
    event = _event(payload | NO_CALL, stored, kind)
    _expect(_with_referee(tmp_path / "honest", tied, 0.2, [event]), tied, [])
    paid = _event(payload | dict(NO_CALL, cost_usd=0.18), stored, kind)
    _expect(_with_referee(tmp_path / "masked", tied, 0.02, [paid]), tied, sorted([INVALID, GAP]))


@both_verdicts
@both_shapes
@pytest.mark.parametrize(
    ("case", "change"),
    [
        ("gate1_stop", {}),
        *((case, {}) for case in _SILENT),
        ("gate2_continue", {"gate": "gate2"}),
        ("gate2_continue", {"gate": None}),
        ("gate2_continue", {"gate": "adapter_error"}),
        ("gate2_continue", {"gate": "gate2_stop"}),
        ("gate2_continue", {"stop": True}),
        ("gate2_continue", {"action": "stop_plateau"}),
        ("gate2_continue", {"step": 1}),
        ("gate2_continue", {"judge_calls": None}),
        ("gate2_continue", {"judge_calls": True}),
        ("gate2_continue", {"judge_calls": 1.0}),
        ("gate2_continue", {"judge_calls": "1"}),
        ("gate2_continue", {"judge_calls": 2}),
        ("gate2_continue", {"judge_calls": -1}),
        ("gate2_continue", {"judge_calls": 0}),
        ("gate2_invalid", {"judge_calls": 0}),
        ("gate2_continue", {"cost_source": None}),
        *(
            ("gate2_continue", {"cost_source": source})
            for source in ("free", "not_billed", "no_call", "held")
        ),
    ],
)
def test_unsupported_charge(
    tmp_path: Path, tied: bool, stored: bool, case: str, change: Row
) -> None:
    event = _event(_verdict(case) | PAID | change, stored)
    # The charge neither fills a gap nor is ignored when the leg already balances.
    _expect(_with_referee(tmp_path / "gap", tied, 0.02, [event]), tied, [INVALID, GAP])
    _expect(_with_referee(tmp_path / "balanced", tied, 0.2, [event]), tied, [INVALID])


@both_verdicts
@pytest.mark.parametrize(
    ("case", "bill"),
    [
        *((case, NO_CALL) for case in _SILENT),
        ("gate2_stop", NO_CALL),
        ("gate2_continue", NO_CALL),
        ("gate2_continue", _bill(1, 0, "provider")),
        ("gate2_continue", _bill(1, 0, "no_call")),
        ("gate2_invalid", _bill(0, 0, "free")),
        ("gate2_invalid", _bill(0, None, "no_call")),
        ("gate1_stop", _bill(1, 0, "free")),
    ],
)
def test_zero_cost_still_needs_a_valid_record(
    tmp_path: Path, tied: bool, case: str, bill: Row
) -> None:
    event = _event(_verdict(case) | bill, True)
    _expect(_with_referee(tmp_path, tied, 0.2, [event]), tied, [INVALID])


@both_verdicts
@both_shapes
@pytest.mark.parametrize("case", ["gate2_continue", "gate2_invalid", "error"])
@pytest.mark.parametrize(
    "bill",
    [{"judge_calls": 1, "cost_source": "unknown"}, {"cost_source": "unknown"}, {}],
    ids=["one_call", "unknown_calls", "legacy"],
)
def test_unknown_cost_withholds_even_if_balanced(
    tmp_path: Path, tied: bool, stored: bool, case: str, bill: Row
) -> None:
    payload = dict(turn=2, error="RuntimeError") if case == "error" else _verdict(case)
    event = _event(payload | bill, stored, REFEREE[case == "error"])
    _expect(_with_referee(tmp_path / "balanced", tied, 0.2, [event]), tied, [UNPRICED])
    _expect(_with_referee(tmp_path / "gap", tied, 0.02, [event]), tied, [GAP, UNPRICED])


@both_verdicts
@both_shapes
def test_custom_hook_with_unknown_calls(tmp_path: Path, tied: bool, stored: bool) -> None:
    custom = _verdict("gate2_continue") | dict(gate="custom", cost_source="unknown")
    event = _event(custom, stored)
    _expect(_with_referee(tmp_path / "balanced", tied, 0.2, [event]), tied, [UNPRICED])
    _expect(_with_referee(tmp_path / "gap", tied, 0.02, [event]), tied, [GAP, UNPRICED])
    copies = [_event(custom, False), _event(custom, True)]
    _expect(_with_referee(tmp_path / "copies", tied, 0.2, copies), tied, [UNPRICED])


@both_verdicts
@both_shapes
@pytest.mark.parametrize(
    "bill",
    [
        {"judge_calls": 0, "cost_source": "unknown"},
        {"judge_calls": 2, "cost_source": "unknown"},
        {"cost_usd": 0.18, "cost_source": "unknown"},
        _bill(1, 0.18, "unknown"),
        _bill(1, 0, "unknown"),
        {"judge_calls": 1, "cost_source": "pricing"},
        {"cost_source": "pricing"},
    ],
)
def test_malformed_unknown_cost(tmp_path: Path, tied: bool, stored: bool, bill: Row) -> None:
    event = _event(_verdict("gate2_invalid") | bill, stored)
    _expect(_with_referee(tmp_path / "balanced", tied, 0.2, [event]), tied, [INVALID])
    _expect(_with_referee(tmp_path / "gap", tied, 0.02, [event]), tied, [INVALID, GAP])


@both_verdicts
@pytest.mark.parametrize("cost", [-0.18, True, "0.18", float("nan"), float("inf")])
def test_malformed_cost_is_refused(tmp_path: Path, tied: bool, cost: object) -> None:
    event = _event(_verdict("gate2_continue") | _bill(1, cost, "pricing"), True)
    assert check(_with_referee(tmp_path, tied, 0.02, [event]))["verdict"] == "REFUSED"


@both_verdicts
@both_shapes
@pytest.mark.parametrize(
    ("cost", "at", "issues", "flags"),
    [
        (0.1, 1, [GAP], []),
        (0.3, 1, [], ["turn_spend_mismatch"]),
        (0.18, 0, [MISPLACED, GAP], []),
        (0.18, 2, [MISPLACED, GAP], []),
    ],
    ids=["short", "excess", "wrong_leg", "late"],
)
def test_charge_must_fit_its_leg(
    tmp_path: Path,
    tied: bool,
    stored: bool,
    cost: float,
    at: int,
    issues: list[str],
    flags: list[str],
) -> None:
    event = _event(_verdict("gate2_continue") | dict(PAID, cost_usd=cost), stored)
    _expect(_with_referee(tmp_path, tied, 0.02, [event], at=at), tied, issues, flags)


@both_verdicts
@both_shapes
@pytest.mark.parametrize("bill", [dict(PAID, cost_usd=5), dict(PAID, cost_usd=0.2), NO_CALL])
def test_event_after_a_balanced_leg(tmp_path: Path, tied: bool, stored: bool, bill: Row) -> None:
    case = "gate2_continue" if bill["judge_calls"] else "gate2_unavailable"
    event = _event(_verdict(case) | bill, stored)
    _expect(_with_referee(tmp_path, tied, 0.2, [event], at=2), tied, [MISPLACED])


@both_verdicts
@both_shapes
@pytest.mark.parametrize("turn", [None, True, 0, 1, 3, "2"])
def test_event_follows_its_model_turn(
    tmp_path: Path, tied: bool, stored: bool, turn: object
) -> None:
    event = _event(_verdict("gate2_continue") | PAID | dict(turn=turn), stored)
    _expect(_with_referee(tmp_path, tied, 0.02, [event]), tied, [MISPLACED, GAP])


@both_verdicts
@pytest.mark.parametrize("name", [None, "unknown"])
def test_event_must_name_its_rollout(tmp_path: Path, tied: bool, name: str | None) -> None:
    event = _event(_verdict("gate2_continue") | PAID, True)
    roots = _with_referee(tmp_path, tied, 0.02, [event])
    for path in (root / arm / "ledger.jsonl" for root in roots for arm in ARMS):
        rows = _events(path)
        payload = next(row["payload"] for row in rows if "gate" in row["payload"])
        del payload["rollout_id"]
        if name is not None:
            payload["rollout_id"] = name
        _save(path, rows)
    result = check(roots)
    assert inconclusive(result)
    for arm in (arm for block in result["blocks"] for arm in block):
        assert {MISPLACED, GAP} <= set(arm["model_issues"])


@both_verdicts
@pytest.mark.parametrize("shapes", [(False, True), (True, False), (False, False), (True, True)])
def test_copies_of_one_call(tmp_path: Path, tied: bool, shapes: tuple[bool, bool]) -> None:
    payload = _verdict("gate2_continue") | PAID
    pair = [_event(payload, stored) for stored in shapes]
    _expect(_with_referee(tmp_path / "same", tied, 0.02, pair), tied, [])
    half = [_event(dict(payload, cost_usd=0.09), stored) for stored in shapes]
    _expect(_with_referee(tmp_path / "half", tied, 0.02, half), tied, [GAP])
    # Two invalid copies agree with each other but not with the contract.
    bad = [_event(dict(payload, judge_calls=0), stored) for stored in shapes]
    _expect(_with_referee(tmp_path / "bad", tied, 0.02, bad), tied, [INVALID, GAP])
    changes: list[Row] = [
        {"cost_usd": 0.05},
        {"cost_usd": None},
        {"judge_calls": True},
        {"cost_source": "provider"},
        {"gate": "gate2_fallback"},
        {"reason": "other"},
        {"step": 1},
    ]
    for i, change in enumerate(changes):
        for order in (1, -1):
            events = [_event(payload, shapes[0]), _event(payload | change, shapes[1])][::order]
            roots = _with_referee(tmp_path / f"{i}{order}", tied, 0.02, events)
            _refused(roots, "conflicting_referee_copies", 1, ARMS[0])
    error = _event(dict(turn=2, error="RuntimeError") | PAID, shapes[1], REFEREE[1])
    roots = _with_referee(tmp_path / "kind", tied, 0.02, [_event(payload, shapes[0]), error])
    _refused(roots, "conflicting_referee_copies", 1, ARMS[0])


@both_verdicts
def test_late_copy_is_validated(tmp_path: Path, tied: bool) -> None:
    payload = _verdict("gate2_continue") | PAID
    roots = _with_referee(tmp_path, tied, 0.02, [_event(payload, False)])
    for path in (root / arm / "ledger.jsonl" for root in roots for arm in ARMS):
        rows = _events(path)
        copy = _event(dict(payload, rollout_id="1"), True)
        _save(path, [*rows, dict(copy, ts_ms=rows[-1]["ts_ms"])])
    _expect(roots, tied, [MISPLACED])


@both_verdicts
@both_shapes
def test_two_judge_calls_on_two_turns(tmp_path: Path, tied: bool, stored: bool) -> None:
    payload = _verdict("gate2_continue") | dict(PAID, cost_usd=0.09)
    roots = _with_referee(tmp_path, tied, 0.02, [_event(payload, stored)])
    for path in (root / arm / "ledger.jsonl" for root in roots for arm in ARMS):
        rows = _events(path)
        at = [i for i, row in enumerate(rows) if row.get("kind") == "llm.turn"][-1]
        first = _event(dict(payload, turn=1, rollout_id="1"), stored)
        rows.insert(at, dict(first, ts_ms=rows[at]["ts_ms"]))
        _save(path, rows)
    _expect(roots, tied, [])


def _store(path: Path, run: str, rows: Sequence[Row], export: Path | None = None) -> None:
    """Write rows through the shipped event store, and optionally its NDJSON export."""
    with closing(TelemetryStore(path)) as store:
        for row in rows:
            kind = row.get("kind", "leg.completed")
            store.append(
                run,
                kind=FLEET_EVENT_KINDS[kind],
                tick=0,
                ts_ms=row["ts_ms"],
                payload={"event": kind, **project_fleet_payload(kind, row["payload"])},
            )
        if export is not None:
            store.export_ndjson(run, export)


def _stored(path: Path) -> list[Row]:
    with closing(sqlite3.connect(path)) as db:
        lines = db.execute("SELECT event_json FROM events ORDER BY seq").fetchall()
    return [json.loads(line) for (line,) in lines]


@both_verdicts
def test_real_event_store(tmp_path: Path, tied: bool) -> None:
    events = [_event(_verdict("gate2_stop") | PAID, False)]
    roots = _with_referee(tmp_path, tied, 0.02, events)
    for folder in (root / arm for root in roots for arm in ARMS):
        ledger = folder / "ledger.jsonl"
        rows = _events(ledger)
        ledger.unlink()
        _store(folder / "telemetry.sqlite", get(folder / "meta.json")["run_id"], rows)
    _expect(roots, tied, [])


@both_verdicts
@pytest.mark.parametrize("bad", ["neither", "telemetry.sqlite", "ledger.jsonl", "both"])
@pytest.mark.parametrize(
    ("case", "bill", "field", "issues"),
    [
        ("gate2_continue", PAID, "judge_calls", [INVALID, GAP]),
        ("gate2_unavailable", NO_CALL, "judge_calls", [INVALID]),
        ("gate2_continue", PAID, "turn", [MISPLACED, GAP]),
        ("gate2_unavailable", NO_CALL, "turn", [MISPLACED]),
    ],
    ids=["paid_calls", "no_calls", "paid_turn", "no_call_turn"],
)
def test_dual_exports_need_strict_integers(
    tmp_path: Path, tied: bool, bad: str, case: str, bill: Row, field: str, issues: list[str]
) -> None:
    # A decimal equals its integer, so comparing the files does not reveal it.
    event = _event(_verdict(case) | bill, False)
    roots = _with_referee(tmp_path / "ab", tied, 0.02 if bill is PAID else 0.2, [event])
    for i, folder in enumerate(root / arm for root in roots for arm in ARMS):
        ledger = folder / "ledger.jsonl"
        valid = _events(ledger)
        decimal = _events(ledger)
        payload = next(row["payload"] for row in decimal if row.get("kind") == REFEREE[0])
        payload[field] = float(payload[field])
        ledger.unlink()
        run = get(folder / "meta.json")["run_id"]
        for name in ("telemetry.sqlite", "ledger.jsonl"):
            rows = decimal if bad in (name, "both") else valid
            if name == "telemetry.sqlite":
                _store(folder / name, run, rows)
            else:
                _store(tmp_path / f"{i}.sqlite", run, rows, ledger)
            path = folder / name
            stored = _stored(path) if name == "telemetry.sqlite" else _events(path)
            kept = next(row["payload"] for row in stored if "gate" in row["payload"])
            assert type(kept[field]) is (float if rows is decimal else int)
    _expect(roots, tied, [] if bad == "neither" else issues)


@both_verdicts
def test_dual_exports_compare_costs_by_value(tmp_path: Path, tied: bool) -> None:
    roots = _with_referee(
        tmp_path / "ab", tied, 0.2, [_event(_verdict("gate1_stop") | NO_CALL, False)]
    )
    for i, folder in enumerate(root / arm for root in roots for arm in ARMS):
        ledger = folder / "ledger.jsonl"
        rows = _events(ledger)
        ledger.unlink()
        run = get(folder / "meta.json")["run_id"]
        _store(folder / "telemetry.sqlite", run, rows)
        next(row["payload"] for row in rows if row.get("kind") == REFEREE[0])["cost_usd"] = 0.0
        _store(tmp_path / f"{i}.sqlite", run, rows, ledger)
    _expect(roots, tied, [])


@both_verdicts
@pytest.mark.parametrize(
    ("kind", "label"),
    [
        ("referee.verdict", "llm.turn"),
        ("referee.verdict", "referee.error"),
        ("referee.verdict", None),
        ("llm.turn", "referee.verdict"),
        ("llm.turn", "tool.exec"),
        ("metric.sample", "llm.turn"),
        ("metric.sample", "leg.completed"),
        ("tool.exec", "referee.verdict"),
        ("leg.completed", "llm.turn"),
    ],
)
def test_event_label_must_match_kind(
    tmp_path: Path, tied: bool, kind: str, label: str | None
) -> None:
    event = _event(_verdict("gate2_continue") | PAID, False)
    roots = _with_referee(tmp_path, tied, 0.02, [event])
    path = roots[-1] / ARMS[2] / "ledger.jsonl"
    rows = _events(path)
    for row in rows:
        row["payload"]["event"] = row.get("kind", "leg.completed")
    at = next(i for i, row in enumerate(rows) if row.get("kind") == "referee.verdict")
    # Labels of events that this audit does not count are left alone.
    for other, name in (("vm.lifecycle", "vm.session"), ("metric.sample", "oracle.started")):
        rows.insert(at, dict(kind=other, ts_ms=rows[at]["ts_ms"], payload=dict(event=name)))
    _save(path, rows)
    _expect(roots, tied, [])
    target = next(row for row in rows if row["payload"]["event"] == "referee.verdict")
    if kind == "leg.completed":
        target = rows[-1]
    else:
        target["kind"] = kind
    target["payload"]["event"] = label
    _save(path, rows)
    _refused(roots, "conflicting_event_kind")


def _relabel(event: Row, change: Row) -> Row:
    """Change a stored event. MISSING removes a field."""
    payload = event["payload"] | change
    return dict(event, payload={k: v for k, v in payload.items() if v is not MISSING})


@both_verdicts
@pytest.mark.parametrize("label", [MISSING, None, "", 7, "tool.exec", "oracle.started"])
@pytest.mark.parametrize("case", ["gate2_continue", "gate2_stop", "error"])
@pytest.mark.parametrize("bill", [{}, PAID], ids=["no_bill", "paid"])
def test_referee_metric_name_without_its_label(
    tmp_path: Path, tied: bool, label: object, case: str, bill: Row
) -> None:
    payload = dict(turn=2, error="RuntimeError") if case == "error" else _verdict(case)
    good = _event(payload | bill, True, REFEREE[case == "error"])
    names = {"gate2_continue": "referee_verdict:continue", "error": "referee_error"}
    assert good["payload"]["name"] == names.get(case, "referee_verdict:stop_plateau")
    event = _relabel(good, dict(event=label))
    _expect(_with_referee(tmp_path / "balanced", tied, 0.2, [event]), tied, [INVALID])
    _expect(_with_referee(tmp_path / "gap", tied, 0.02, [event]), tied, [INVALID, GAP])


@both_verdicts
@pytest.mark.parametrize(
    "change",
    [
        {"name": "referee_error"},
        {"name": "referee_verdict:stop_plateau"},
        {"name": "referee_verdict_other"},
        {"name": "loss"},
        {"name": None},
        {"name": MISSING},
        {"event": "referee.error"},
        {"event": MISSING, "name": "referee_verdict"},
    ],
)
def test_inconsistent_referee_labels(tmp_path: Path, tied: bool, change: Row) -> None:
    good = _event(_verdict("gate2_continue") | PAID, True)
    _expect(_with_referee(tmp_path / "valid", tied, 0.02, [good]), tied, [])
    bad = _with_referee(tmp_path / "bad", tied, 0.02, [_relabel(good, change)])
    _expect(bad, tied, [INVALID, GAP])


@both_verdicts
def test_mislabelled_copy_of_a_valid_call(tmp_path: Path, tied: bool) -> None:
    payload = _verdict("gate2_continue") | PAID
    raw = _event(payload, False)
    copy = _relabel(_event(payload, True), dict(event=MISSING))
    for i, pair in enumerate(([raw, copy], [copy, raw])):
        _expect(_with_referee(tmp_path / str(i), tied, 0.02, pair), tied, [INVALID])


@both_verdicts
@pytest.mark.parametrize("label", [MISSING, "tool.exec", "referee.verdict"])
def test_event_store_keeps_referee_metric_name(tmp_path: Path, tied: bool, label: object) -> None:
    valid = label == "referee.verdict"
    bill = PAID if valid else {}
    event = _relabel(_event(_verdict("gate2_continue") | bill, True), dict(event=label))
    roots = _with_referee(tmp_path / "ab", tied, 0.02 if valid else 0.2, [event])
    for folder in (root / arm for root in roots for arm in ARMS):
        ledger = folder / "ledger.jsonl"
        rows = _events(ledger)
        ledger.unlink()
        run = get(folder / "meta.json")["run_id"]
        with closing(TelemetryStore(folder / "telemetry.sqlite")) as store:
            for row in rows:
                kind = row.get("kind", "leg.completed")
                store.append(
                    run,
                    kind=FLEET_EVENT_KINDS.get(kind, EventKind.METRIC_SAMPLE),
                    tick=0,
                    ts_ms=row["ts_ms"],
                    payload=row["payload"],
                )
            store.export_ndjson(run, ledger)
    _expect(roots, tied, [] if valid else [INVALID])


@both_verdicts
@pytest.mark.parametrize("label", [MISSING, "tool.exec", "oracle.started"])
@pytest.mark.parametrize("name", ["loss", "referee", "referee_errors", "my_referee_verdict", 7])
def test_unrelated_metrics_are_ignored(
    tmp_path: Path, tied: bool, label: object, name: object
) -> None:
    metric = dict(kind="metric.sample", payload=dict(name=name, value=1.0))
    paid = _event(_verdict("gate2_continue") | PAID, True)
    events = [_relabel(metric, dict(event=label)), paid]
    _expect(_with_referee(tmp_path, tied, 0.02, events), tied, [])


@both_verdicts
@pytest.mark.parametrize("source", ["serial", "llm.turn", "referee.verdict", "metric.sample"])
@pytest.mark.parametrize("hint", ["0", "unknown", None, 1])
def test_leg_hint_must_match_assignment(
    tmp_path: Path, tied: bool, source: str, hint: str | int | None
) -> None:
    if source == "serial":
        roots = fixture(tmp_path, 6, (6, 6, 6) if tied else (7, 7, 6))
        _turns(roots, (0.1, 0.2), ids=False)
    else:
        event = _event(_verdict("gate2_continue") | PAID, source == "metric.sample")
        roots = _with_referee(tmp_path, tied, 0.02, [event])

    def name_leg(leg: str | int | None) -> None:
        kind = "llm.turn" if source == "serial" else source
        for path in (root / arm / "ledger.jsonl" for root in roots for arm in ARMS):
            rows = _events(path)
            [row for row in rows if row.get("kind") == kind][-1]["payload"]["leg_id"] = leg
            _save(path, rows)

    name_leg("1")
    _expect(roots, tied, [])
    name_leg(hint)
    _expect(roots, tied, ["conflicting_leg_id"])


@both_verdicts
@both_shapes
@pytest.mark.parametrize("other", ["sibling", "unknown", None, 7])
def test_referee_payload_from_another_run(
    tmp_path: Path, tied: bool, stored: bool, other: str | int | None
) -> None:
    event = _event(_verdict("gate2_continue") | PAID, stored)
    roots = _with_referee(tmp_path, tied, 0.02, [event])
    folder = roots[-1] / ARMS[2]
    rows = _events(folder / "ledger.jsonl")
    referee = next(row for row in rows if "gate" in row["payload"])
    referee["payload"]["run_id"] = get(folder / "meta.json")["run_id"]
    _save(folder / "ledger.jsonl", rows)
    _expect(roots, tied, [])
    if other == "sibling":
        other = get(roots[-1] / ARMS[0] / "meta.json")["run_id"]
    referee["payload"]["run_id"] = other
    _save(folder / "ledger.jsonl", rows)
    _refused(roots, "conflicting_turn_run_id")


def _timeout_reservation() -> float:
    """Return what the shipped meter books as spent when a judge call times out."""
    meter = BudgetMeter(1.0)

    class TimedOut:
        def complete(self, *_: object, budget: BudgetMeter, **__: object) -> object:
            assert budget.reserve(0.18)
            budget.hold(0.18)
            raise LLMClientError("chat completions timed out after 1s")

    config = RefereeConfig(min_tool_calls=1, min_turns=1, stall_window=2)
    hook = make_two_gate_referee_factory(config, llm_client=cast(ChatClient, TimedOut()))()
    result = hook(
        TurnRefereeInput(
            turn=2,
            max_turns=12,
            tool_calls=2,
            steps=(),
            turns_without_edit=2,
            baseline_metric=None,
            incumbent_metric=None,
            problem_id="p",
            budget=meter,
        )
    )
    assert result.gate == "gate2_fallback" and result.reason == "judge error: LLMClientError"
    assert meter.held_calls == 1 and meter.held_usd == meter.spent_usd
    return meter.spent_usd


@both_verdicts
@both_shapes
@pytest.mark.parametrize("case", ["gate2_raised", "error"])
@pytest.mark.parametrize("calls", [{"judge_calls": 1}, {}], ids=["one_call", "no_count"])
@pytest.mark.parametrize("source", [None, "unknown", "held"])
def test_timeout_reservation_is_not_spend(
    tmp_path: Path, tied: bool, stored: bool, case: str, calls: Row, source: str | None
) -> None:
    payload = dict(turn=2, error="LLMClientError") if case == "error" else _verdict(case)
    payload = payload | calls | dict(cost_usd=_timeout_reservation())
    if source is not None:
        payload["cost_source"] = source
    event = _event(payload, stored, REFEREE[case == "error"])
    # The reservation equals the booked gap exactly, as a meter delta would.
    issues = [GAP, UNPRICED] if source is None else [INVALID, GAP]
    _expect(_with_referee(tmp_path, tied, 0.02, [event]), tied, issues)


@both_verdicts
@both_shapes
@pytest.mark.parametrize(
    "case", [*_CALLED, *_SILENT, "gate1_stop", "gate2_unavailable", "adapter_error", "error"]
)
@pytest.mark.parametrize(
    "bill",
    [
        {},
        {"cost_usd": 0},
        {"judge_calls": 0},
        {"judge_calls": 0, "cost_usd": 0},
        {"cost_usd": 0.18},
    ],
    ids=["bare", "zero_cost", "zero_calls", "looks_free", "priced"],
)
def test_legacy_referee_event_is_unknown(
    tmp_path: Path, tied: bool, stored: bool, case: str, bill: Row
) -> None:
    if case == "error":
        payload: Row = dict(turn=2, error="RuntimeError")
    elif case == "adapter_error":
        payload = _verdict("gate2_raised") | dict(gate=case)
    else:
        payload = _verdict(case)
    event = _event(payload | bill, stored, REFEREE[case == "error"])
    control = _with_referee(tmp_path / "control", tied, 0.2, [])
    _expect(control, tied, [])
    legacy = _with_referee(tmp_path / "legacy", tied, 0.2, [event])
    _expect(legacy, tied, [UNPRICED])
    # Only the verdict and its reason change. Every statistic stays available.
    before, after = check(control), check(legacy)
    assert after["comparisons"] == before["comparisons"]
    for old, new in zip(before["blocks"], after["blocks"], strict=True):
        assert [arm | dict(model_issues=[]) for arm in new] == old


@both_verdicts
@both_shapes
def test_success_after_unresolved_timeout(tmp_path: Path, tied: bool, stored: bool) -> None:
    meter = BudgetMeter(1.0)
    # The first attempt holds its reservation. The second settles a known cost.
    assert meter.reserve(0.15)
    meter.hold(0.15)
    assert meter.reserve(0.15)
    meter.settle(0.15, 0.03)
    assert meter.held_calls == 1 and abs(meter.spent_usd - 0.18) < 1e-9
    unknown = dict(judge_calls=1, cost_source="unknown")
    for case in ("gate2_continue", "gate2_stop"):
        event = _event(_verdict(case) | unknown, stored)
        _expect(_with_referee(tmp_path / case, tied, 0.02, [event]), tied, [GAP, UNPRICED])
        roots = _with_referee(tmp_path / f"{case}-balanced", tied, 0.2, [event])
        _expect(roots, tied, [UNPRICED])
        # Neither the meter total nor the settled part may be stated as the cost.
        for cost in (meter.spent_usd, 0.03):
            event = _event(_verdict(case) | unknown | dict(cost_usd=cost), stored)
            roots = _with_referee(tmp_path / f"{case}-{cost}", tied, 0.02, [event])
            _expect(roots, tied, [INVALID, GAP])


@both_verdicts
def test_mislabelled_reservation_is_a_writer_trust_limit(tmp_path: Path, tied: bool) -> None:
    # Known limit: the same amount labelled as settled looks like a real charge.
    bill = _bill(1, _timeout_reservation(), "provider")
    event = _event(_verdict("gate2_raised") | bill, True)
    _expect(_with_referee(tmp_path, tied, 0.02, [event]), tied, [])


@both_verdicts
@pytest.mark.parametrize("ids", [False, True], ids=["serial", "rollout_ids"])
@pytest.mark.parametrize("source", [None, "held", "unknown", "free", "not_billed", True])
def test_model_turn_needs_a_settled_cost(
    tmp_path: Path, tied: bool, ids: bool, source: object
) -> None:
    roots = fixture(tmp_path, 6, (6, 6, 6) if tied else (7, 7, 6), report=True)
    _turns(roots, (0.1, 0.2), ids=ids)

    def label(value: object) -> None:
        path = roots[-1] / ARMS[2] / "ledger.jsonl"
        rows = _events(path)
        turn = [row["payload"] for row in rows if row.get("kind") == "llm.turn"][-1]
        turn.pop("cost_source", None)
        if value is not None:
            turn["cost_source"] = value
        _save(path, rows)

    for settled in ("provider", "pricing"):
        label(settled)
        _expect(roots, tied, [])
    label(source)
    result = check(roots)
    assert inconclusive(result) and not result["flags"]
    assert result["blocks"][-1][2]["model_issues"] == ["unsettled_turn_cost"]
