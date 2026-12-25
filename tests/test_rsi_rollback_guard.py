"""Synthetic adapter panels: no producer of the combined envelope exists yet."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Literal

import pytest
from pydantic import ValidationError

from swarmlab.contracts.hashing import canonical_sha256, sha256_text
from swarmlab.rsi.rollback_guard import (
    Attempt,
    Entry,
    Evidence,
    Loop,
    Plan,
    Result,
    Window,
    _tail,
    evaluate,
)

type Outcome = Literal["pass", "fail", "timeout", "infra"]


def _window(
    artifact: str,
    slot: int,
    outcome: Outcome = "fail",
    cost: int = 100,
    *,
    number: int = 1,
    n: int = 16,
    loop: Loop = "loop1_policy",
    tasks: int = 16,
) -> Window:
    attempts = tuple(
        Attempt(
            attempt_id=sha256_text(f"{slot}:{i}"),
            task_sha256=sha256_text(f"task{i % tasks}"),
            replicate=i // tasks,
            outcome=outcome,
            cost_microusd=cost,
        )
        for i in range(n)
    )
    return Window(
        loop=loop,
        artifact_sha256=sha256_text(artifact),
        number=number,
        start_ns=slot,
        end_ns=slot + 1,
        task_set_sha256=canonical_sha256(sorted(a.key for a in attempts)),
        pack_sha256=sha256_text("pack"),
        lock_sha256=sha256_text("lock"),
        attempts=attempts,
        verified=True,
    )


def _entry(
    name: str,
    index: int,
    previous: str | None,
    accepted: Window | None = None,
    *,
    target: int | None = None,
    loop: Loop = "loop1_policy",
) -> Entry:
    return Entry(
        loop=loop,
        sequence=index,
        entry_digest=sha256_text(str(index)),
        parent_digest=sha256_text(str(index - 1)),
        artifact_sha256=sha256_text(name),
        previous_artifact_sha256=sha256_text(previous) if previous else None,
        kind="rollback" if target else "promotion",
        returns_to=sha256_text(str(target)) if target else None,
        quarantined=False,
        accepted=accepted,
    )


def _data(
    before: Outcome = "pass",
    after: Outcome = "fail",
    cost: int = 100,
    *,
    n: int = 16,
    looks: int = 1,
    loop: Loop = "loop1_policy",
    tasks: int = 16,
) -> Evidence:
    base = _window("a", 1, before, n=n, loop=loop, tasks=tasks)
    lineage = (_entry("a", 1, None, base, loop=loop), _entry("b", 2, "a", loop=loop))
    plan = Plan(
        lineage=lineage,
        max_looks=3,
        alpha=0.05,
        design_effect=1,
        pass_drop=0.1,
        timeout_increase=0.05,
        cost_ratio=1.5,
        infra_rate=0.2,
    )
    return Evidence(
        plan=plan,
        windows=tuple(
            _window("b", i + 1, after, cost, number=i, n=n, loop=loop, tasks=tasks)
            for i in range(1, looks + 1)
        ),
    )


def _run(data: Evidence) -> Result:
    previous = canonical_sha256(data.windows[:-1]) if len(data.windows) > 1 else None
    return evaluate(
        data, trusted_head=data.plan.head(), look=len(data.windows), previous_windows=previous
    )


def _plan(data: Evidence, **updates: object) -> Evidence:
    return data.model_copy(update={"plan": data.plan.model_copy(update=updates)})


def _change(data: Evidence, **updates: object) -> Evidence:
    return data.model_copy(
        update={"windows": (*data.windows[:-1], data.windows[-1].model_copy(update=updates))}
    )


@pytest.mark.parametrize(
    ("before", "after", "cost", "index"),
    [("pass", "fail", 100, 0), ("fail", "timeout", 100, 1), ("fail", "fail", 200, 2)],
)
def test_each_signal_and_improvement(
    before: Outcome, after: Outcome, cost: int, index: int
) -> None:
    bad = _run(_data(before, after, cost, loop="loop2_checkpoint"))
    assert bad.verdict == "ROLLBACK" and bad.last_good_sha256 == sha256_text("a")
    assert bad.loop == "loop2_checkpoint"
    assert [s.significant and s.practical for s in bad.signals] == [i == index for i in range(3)]
    assert bad.signals[index].p_value == 1 / 65536
    assert bad.signals[index].change == (2 if index == 2 else 1)
    good = _run(_data(after, before, 50 if index == 2 else 100))
    assert good.verdict == "HOLD" and good.signals[index].p_value == 1


def test_hand_tails_and_budget() -> None:
    assert _tail(3, 1) == 5 / 16 and _tail(1, 3) == 15 / 16 and _tail(0, 0) == 1
    data = _data(looks=3, n=8)
    result = _run(data)
    assert result.verdict == "ROLLBACK" and result.alpha_per_test == 0.05 / 9
    assert _run(_data(looks=4)).verdict == "REFUSED"
    assert _run(_data(n=7)).verdict == "WARN"
    assert _run(_plan(data, max_looks=5)).verdict == "WARN"
    assert _run(_plan(_data("fail", "fail", 101), cost_ratio=1.5)).verdict == "WARN"
    assert evaluate(data, trusted_head=data.plan.head(), look=2).verdict == "REFUSED"


def test_unknown_design_and_cluster_repeats() -> None:
    assert _run(_plan(_data(), design_effect=None)).verdict == "WARN"
    limited = _run(_plan(_data(), design_effect=4))
    assert limited.verdict == "WARN" and limited.voting_tasks == 4
    one = _run(_data(tasks=1))
    assert one.verdict == "WARN" and one.signals[0].p_value == 0.5


def test_infra() -> None:
    data = _data()
    rows = data.windows[0].attempts
    mixed = tuple(a.model_copy(update={"outcome": "infra"}) for a in rows[:4]) + rows[4:]
    result = _run(_change(data, attempts=mixed))
    assert result.verdict == "WARN" and result.matched_pairs == 12
    assert result.current and result.current.infrastructure_errors == 4
    assert result.signals[0].significant
    assert _run(_data(after="infra")).verdict == "REFUSED"
    assert _run(_data(before="infra")).verdict == "REFUSED"
    assert _run(_change(data, attempts=())).verdict == "REFUSED"


def test_anchor_binds_projection_and_budget() -> None:
    data = _data()
    for pin in (None, sha256_text("other"), data.plan.lineage[-1].entry_digest):
        result = evaluate(data, trusted_head=pin, look=1)
        assert result.verdict == "REFUSED" and not result.anchored and not result.last_good_sha256
    altered = _plan(data, alpha=0.9)
    assert evaluate(altered, trusted_head=data.plan.head(), look=1).verdict == "REFUSED"
    a, b = data.plan.lineage
    for chain in (
        (),
        (a, b.model_copy(update={"parent_digest": sha256_text("broken")})),
        (a, b.model_copy(update={"loop": "loop2_checkpoint"})),
        (a.model_copy(update={"accepted": None}), b),
        (a.model_copy(update={"quarantined": True}), b),
    ):
        refusal = _run(_plan(data, lineage=chain))
        assert refusal.verdict == "REFUSED" and refusal.last_good_sha256 is None


def test_two_rollbacks_skip_both_removed_artifacts() -> None:
    chain = (
        _entry("a", 1, None, _window("a", 1, "pass")),
        _entry("b", 2, "a", _window("b", 2)),
        _entry("c", 3, "b", _window("c", 3)),
        _entry("d", 4, "c", _window("d", 4)),
        _entry("c", 5, "d", target=3),
        _entry("b", 6, "c", target=2),
    )
    data = _plan(_data(), lineage=chain).model_copy(update={"windows": (_window("b", 7),)})
    result = _run(data)
    assert result.verdict == "ROLLBACK" and result.last_good_sha256 == sha256_text("a")
    bad = (*chain[:-1], _entry("b", 6, "c", target=1))
    assert _run(_plan(data, lineage=bad)).verdict == "REFUSED"


@pytest.mark.parametrize(
    "field", ["pack_sha256", "lock_sha256", "artifact_sha256", "task_set_sha256"]
)
def test_digest_mismatch(field: str) -> None:
    assert _run(_change(_data(), **{field: sha256_text("changed")})).verdict == "REFUSED"


def test_window_validation_and_determinism() -> None:
    data = _data(looks=3)
    a, b, c = data.windows
    for windows in ((), (a, c), (a, b, b), (b, a, c)):
        assert _run(data.model_copy(update={"windows": windows})).verdict == "REFUSED"
    for changed in (
        _change(data, start_ns=b.start_ns),
        _change(data, verified=False),
        _change(data, attempts=b.attempts),
        _change(data, attempts=(c.attempts[0],) * 16),
    ):
        assert _run(changed).verdict == "REFUSED"
    shuffled = _change(data, attempts=c.attempts[::-1])
    for markdown in (True, False):
        assert _run(data).render(markdown) == _run(shuffled).render(markdown)
    with pytest.raises(ValidationError):
        Evidence.model_validate_json(data.model_dump_json().replace('"alpha":0.05', '"alpha":NaN'))


def _cli(*args: str, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    script = Path(__file__).resolve().parents[1] / "scripts" / "check_rsi_rollback.py"
    return subprocess.run(
        [sys.executable, script, *args],
        cwd=cwd,
        text=True,
        capture_output=True,
        check=False,
        timeout=15,
    )


def test_cli_outside_worktree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PYTHONVERBOSE", "1")
    help_run = _cli("--help", cwd=tmp_path)
    assert help_run.returncode == 0, help_run.stderr
    source = Path(__file__).resolve().parents[1] / "src" / "swarmlab" / "rsi"
    assert str(source / "rollback_guard.py") in help_run.stderr
    monkeypatch.delenv("PYTHONVERBOSE")
    data = _data("fail")
    (tmp_path / "input").write_text(data.model_dump_json())
    (tmp_path / "sub").mkdir()
    run = _cli("sub/../input", "--look", "1", "--trusted-head", data.plan.head(), cwd=tmp_path)
    assert run.returncode == 0 and run.stdout == _run(data).render(), run.stderr


def test_cli_refuses_nonregular_files(tmp_path: Path) -> None:
    fifo = tmp_path / "fifo"
    os.mkfifo(fifo)
    for path in (fifo, tmp_path, Path("/dev/null")):
        run = _cli(str(path), "--look", "1", "--trusted-head", _data().plan.head())
        assert run.returncode == 4 and json.loads(run.stdout)["verdict"] == "REFUSED"


def test_cli(tmp_path: Path) -> None:
    path = tmp_path / "private-input"
    assert _cli().returncode == 2
    for data, code, label in (
        (_data("fail"), 0, "HOLD"),
        (_data(n=2), 5, "WARN"),
        (_data(), 3, "ROLLBACK"),
        (_data(looks=4), 4, "REFUSED"),
    ):
        path.write_text(data.model_dump_json())
        args = (str(path), "--look", str(len(data.windows)), "--trusted-head", data.plan.head())
        run = _cli(*args)
        assert run.returncode == code and json.loads(run.stdout)["verdict"] == label, run.stderr
        assert run.stdout == _run(data).render()
    assert _cli(str(path), "--look", "1", "--markdown").stdout.startswith("# REFUSED")
    valid = _data()
    raw = valid.model_dump_json()
    path.write_text(raw)
    link = tmp_path / "link"
    link.symlink_to(path)
    assert _cli(str(link), "--look", "1", "--trusted-head", _data().plan.head()).returncode == 4
    directory = tmp_path / "linked-dir"
    directory.symlink_to(tmp_path, target_is_directory=True)
    assert (
        _cli(
            str(directory / path.name), "--look", "1", "--trusted-head", valid.plan.head()
        ).returncode
        == 4
    )
    for malformed in (
        raw.replace('"alpha":', '"alpha":0.01,"alpha":'),
        raw.replace('"alpha":0.05', '"alpha":1e999'),
        "{",
        " " * 8_388_609,
    ):
        path.write_text(malformed)
        run = _cli(str(path), "--look", "1", "--trusted-head", valid.plan.head())
        assert run.returncode == 4 and "private-input" not in run.stdout and not run.stderr


def _baseline(data: Evidence, **updates: object) -> Evidence:
    a, b = data.plan.lineage
    assert a.accepted
    return _plan(
        data, lineage=(a.model_copy(update={"accepted": a.accepted.model_copy(update=updates)}), b)
    )


def test_skipped_artifacts_and_recency() -> None:
    history = (
        _entry("a", 1, None, _window("a", 1, "pass")),
        _entry("b", 2, "a", _window("b", 2, "pass")),
        _entry("c", 3, "b", _window("c", 3, "pass")),
    )
    active = _entry("d", 4, "c")
    data = _plan(_data(), lineage=(*history, active)).model_copy(
        update={"windows": (_window("d", 5),)}
    )
    assert _run(data).last_good_sha256 == sha256_text("c")
    restore = _entry("a", 4, "c", target=1)
    restored = _plan(data, lineage=(*history, restore)).model_copy(
        update={"windows": (_window("a", 5),)}
    )
    assert _run(restored).verdict == "REFUSED" and not _run(restored).last_good_sha256
    later = _plan(data, lineage=(*history, restore, _entry("d", 5, "a")))
    assert _run(later).last_good_sha256 == sha256_text("a")
    retired = _plan(data, lineage=(*history, restore, _entry("b", 5, "a", target=2))).model_copy(
        update={"windows": (_window("b", 6),)}
    )
    assert _run(retired).verdict == "REFUSED"


def test_lineage_invariants() -> None:
    data = _data()
    a, b = data.plan.lineage
    for updated in (
        b.model_copy(update={"sequence": 3}),
        b.model_copy(update={"quarantined": True}),
        b.model_copy(update={"previous_artifact_sha256": sha256_text("x")}),
        b.model_copy(update={"accepted": _window("b", 2)}),
    ):
        bad = _plan(data, lineage=(a, updated)).model_copy(update={"windows": (_window("b", 3),)})
        assert _run(bad).verdict == "REFUSED"
    reuse = _plan(data, lineage=(a, b, _entry("b", 3, "b")))
    assert _run(reuse).verdict == "REFUSED"


def test_worst_case_is_warning_only() -> None:
    data = _data(after="pass", n=100, tasks=100)
    rows = data.windows[0].attempts

    def changed(outcome: Outcome) -> tuple[Attempt, ...]:
        return tuple(a.model_copy(update={"outcome": outcome}) for a in rows[:19]) + rows[19:]

    masked = _run(_change(data, attempts=changed("infra")))
    assert masked.verdict == "WARN" and masked.worst_case_pass_alarm and masked.matched_pairs == 81
    assert _run(_change(data, attempts=changed("fail"))).verdict == "ROLLBACK"
    with pytest.raises(ValidationError):
        Plan.model_validate(data.plan.model_copy(update={"infra_rate": 0.21}))
    base = _window("a", 1, "pass").attempts
    mixed = tuple(a.model_copy(update={"outcome": "infra"}) for a in base[:4]) + base[4:]
    high = _run(_baseline(_data(), attempts=mixed))
    assert high.verdict == "WARN" and high.matched_pairs == 12 and high.signals[0].significant
    assert high.baseline and high.baseline.infrastructure_errors == 4
    failed = _window("a", 1, "fail", n=100, tasks=100).attempts
    hidden = tuple(a.model_copy(update={"outcome": "infra"}) for a in failed[:19]) + failed[19:]
    assert _run(_baseline(_data("fail", n=100, tasks=100), attempts=hidden)).worst_case_pass_alarm


def test_prefix_commitment_and_replay(tmp_path: Path) -> None:
    data = _data(looks=2)
    pin = data.plan.head()
    assert evaluate(data, trusted_head=pin, look=1).verdict == "REFUSED"
    first = _run(_data())
    assert first.verdict == "ROLLBACK" and first.windows_sha256
    recovered = _change(data, attempts=_window("b", 3, "pass").attempts)
    result = evaluate(recovered, trusted_head=pin, look=2, previous_windows=first.windows_sha256)
    assert result.verdict == "WARN" and result.earlier_regressions == (1,)
    assert result.windows_sha256 == canonical_sha256(recovered.windows)
    assert evaluate(recovered, trusted_head=pin, look=2).verdict == "REFUSED"
    rewritten = _data(after="pass", looks=2)
    assert (
        evaluate(rewritten, trusted_head=pin, look=2, previous_windows=first.windows_sha256).verdict
        == "REFUSED"
    )
    assert _run(rewritten).verdict == "HOLD"
    path = tmp_path / "prefix"
    path.write_text(recovered.model_dump_json())
    args = (str(path), "--trusted-head", pin, "--look", "2")
    assert _cli(*args).returncode == 4
    assert _cli(*args, "--previous-windows", first.windows_sha256).stdout == result.render()


def test_small_samples_and_task_design_effect() -> None:
    for n in (1, 7, 8):
        result = _run(_data("fail", n=n))
        assert result.verdict == ("WARN" if n < 8 else "HOLD")
        assert ("unanimous" in result.reason) == (n < 8)
    data = _data("fail", n=64, tasks=16)
    assert _run(_plan(data, design_effect=4)).voting_tasks == 4
    zero = _run(_plan(data, design_effect=20))
    assert zero.verdict == "WARN" and zero.voting_tasks == 0 and "insufficient" in zero.reason
    # A practical change alone, with enough tasks for a significant result.
    rows = data.windows[0].attempts
    changed = tuple(a.model_copy(update={"outcome": "timeout"}) for a in rows[:4]) + rows[4:]
    assert _run(_change(data, attempts=changed)).verdict == "WARN"


def test_cost_ratios_and_absolute_floor() -> None:
    def priced(window: Window, costs: list[int]) -> tuple[Attempt, ...]:
        return tuple(
            a.model_copy(update={"cost_microusd": cost})
            for a, cost in zip(window.attempts, costs, strict=True)
        )

    data = _data("fail", n=17, tasks=17)
    base = _window("a", 1, n=17, tasks=17)
    data = _baseline(data, attempts=priced(base, [100] * 9 + [1000] * 8))
    skewed = _run(_change(data, attempts=priced(data.windows[0], [1001] + [101] * 8 + [1001] * 8)))
    assert skewed.verdict == "WARN" and skewed.signals[2].change == 1.01
    for cost in (1, 10):
        result = _run(
            _baseline(_data("fail", cost=cost), attempts=_window("a", 1, cost=0).attempts)
        )
        assert result.verdict == ("WARN" if cost == 1 else "ROLLBACK")
        assert (
            result.signals[2].change == "unbounded"
            and result.signals[2].median_increase_microusd == cost
        )
    repeats = _data("fail", n=48)
    raised = priced(repeats.windows[0], [1, 200, 200] * 16)
    assert _run(_change(repeats, attempts=raised)).verdict == "ROLLBACK"


def test_independent_window_checks() -> None:
    data = _data()
    assert _run(_change(data, loop="loop2_checkpoint")).verdict == "REFUSED"
    assert _run(_change(data, end_ns=2)).verdict == "REFUSED"
    assert _run(_change(data, number=2)).verdict == "REFUSED"
    wrong = sha256_text("wrong panel")
    assert (
        _run(_baseline(_change(data, task_set_sha256=wrong), task_set_sha256=wrong)).verdict
        == "REFUSED"
    )

    def duplicate(w: Window) -> tuple[Attempt, ...]:
        return tuple(
            a.model_copy(update={"task_sha256": sha256_text("duplicate")}) for a in w.attempts
        )

    repeated = duplicate(data.windows[0])
    digest = canonical_sha256([a.key for a in repeated])
    bad = _change(data, attempts=repeated, task_set_sha256=digest)
    assert (
        _run(_baseline(bad, attempts=duplicate(_window("a", 1)), task_set_sha256=digest)).verdict
        == "REFUSED"
    )


def _mark(w: Window, n: int, outcome: Outcome) -> tuple[Attempt, ...]:
    return tuple(
        a.model_copy(update={"outcome": outcome}) if i < n else a for i, a in enumerate(w.attempts)
    )


def test_timeout_sensitivity_is_warning_only_and_local() -> None:
    for original in ("pass", "fail"):
        data = _data(original, original, n=100, tasks=100)
        w = data.windows[0]
        masked = _change(data, attempts=_mark(w, 8, "infra"))
        alarm = _run(masked)
        assert alarm.worst_case_timeout_alarm and not alarm.worst_case_pass_alarm
        assert alarm.verdict == "WARN" and alarm.code == "infra_could_conceal"
        assert _run(_change(data, attempts=_mark(w, 8, "timeout"))).verdict == "ROLLBACK"
        clean = _window("b", 3, original, number=2, n=100, tasks=100)
        later = _run(masked.model_copy(update={"windows": (*masked.windows, clean)}))
        assert later.verdict == "HOLD" and not later.causes and not later.earlier_regressions


def test_concealment_needs_both_criteria_and_respects_design() -> None:
    data = _data(after="pass", n=100, tasks=100)
    w = data.windows[0]
    # Eight unanimous drops are significant, but fall below both custom thresholds.
    small = _plan(_change(data, attempts=_mark(w, 8, "infra")), timeout_increase=0.09)
    result = _run(small)
    assert (
        result.verdict == "HOLD"
        and not result.worst_case_pass_alarm
        and not result.worst_case_timeout_alarm
    )
    # The missing tasks are outside the first ten voting positions.
    reversed_rows = tuple(a.model_copy(update={"outcome": "infra"}) for a in w.attempts[-19:])
    capped = _run(_plan(_change(data, attempts=w.attempts[:-19] + reversed_rows), design_effect=10))
    assert (
        capped.verdict == "HOLD"
        and not capped.worst_case_pass_alarm
        and not capped.worst_case_timeout_alarm
    )
    tiny = _data(after="pass", n=20, tasks=20)
    below = _run(_change(tiny, attempts=_mark(tiny.windows[0], 3, "infra")))
    assert (
        below.verdict == "HOLD"
        and not below.worst_case_pass_alarm
        and not below.worst_case_timeout_alarm
    )
    boundary = _run(_change(tiny, attempts=_mark(tiny.windows[0], 4, "infra")))
    assert boundary.verdict == "WARN" and boundary.code == "infra_high"


def test_warning_priority_and_history() -> None:
    data = _data(looks=3, n=20, tasks=20)
    first = data.windows[0]
    second = _window("b", 3, "pass", number=2, n=20, tasks=20)
    third = _window("b", 4, "pass", number=3, n=20, tasks=20)
    recovered = data.model_copy(update={"windows": (first, second, third)})
    prior = _run(recovered)
    assert prior.verdict == "WARN" and prior.earlier_regressions == (1,)
    assert prior.code == "earlier_regression" and prior.causes == ("earlier_regression",)
    marginal = _change(recovered, attempts=_mark(third, 1, "timeout"))
    both = _run(marginal)
    assert both.verdict == "WARN" and both.earlier_regressions == (1,)
    assert both.code == "earlier_regression" and both.reason.startswith("Earlier")
    assert both.causes == ("earlier_regression", "practical_not_significant")
    assert _run(data).earlier_regressions == (1, 2)
    only_significant = _run(_data("fail", "fail", 101, looks=3))
    assert (
        not only_significant.earlier_regressions
        and only_significant.code == "significant_not_practical"
    )
    only_practical = _run(_data(n=6, looks=2))
    assert not only_practical.earlier_regressions and only_practical.causes == (
        "sample_too_small",
        "practical_not_significant",
    )
    unknown = _run(_plan(_data(n=6), design_effect=None))
    assert unknown.code == "dependence_unknown" and unknown.causes == (
        "dependence_unknown",
        "sample_too_small",
        "practical_not_significant",
    )


def test_first_look_and_exact_vote_boundary() -> None:
    data = _data()
    assert (
        evaluate(
            data, trusted_head=data.plan.head(), look=1, previous_windows=canonical_sha256(())
        ).verdict
        == "REFUSED"
    )
    exact = _run(_plan(data, design_effect=2, alpha=9 / 256))
    assert exact.voting_tasks == 8 and exact.signals[0].p_value == exact.alpha_per_test == 1 / 256
    assert exact.verdict == "ROLLBACK"
    assert _run(_plan(_data("fail"), design_effect=2, alpha=9 / 256)).verdict == "HOLD"


def test_repeated_restore_preserves_active_digest() -> None:
    entries = (
        _entry("a", 1, None, _window("a", 1, "pass")),
        _entry("b", 2, "a", _window("b", 2)),
        _entry("c", 3, "b"),
        _entry("b", 4, "c", target=2),
        _entry("d", 5, "b"),
        _entry("b", 6, "d", target=2),
    )
    data = _plan(_data(), lineage=entries).model_copy(update={"windows": (_window("b", 7),)})
    result = _run(data)
    assert result.verdict == "ROLLBACK" and result.last_good_sha256 == sha256_text("a")


def test_zero_cost_and_default_floor() -> None:
    for amount, verdict in ((0, "HOLD"), (9, "WARN"), (10, "ROLLBACK")):
        data = _baseline(_data("fail", cost=amount), attempts=_window("a", 1, cost=0).attempts)
        result = _run(data)
        assert result.verdict == verdict and result.signals[2].minimum_increase_microusd == 10
        assert result.signals[2].change == ("unbounded" if amount else 1)


@pytest.mark.parametrize(
    ("outcome", "infra", "expected"),
    [
        ("pass", True, ("infra_high",)),
        ("fail", True, ("regression_unconfirmed", "infra_high")),
        ("pass", False, ("dependence_unknown",)),
        ("fail", False, ("regression_unconfirmed", "dependence_unknown")),
    ],
)
def test_blocked_regression_is_distinct(
    outcome: Outcome, infra: bool, expected: tuple[str, ...]
) -> None:
    data = _data(after=outcome, n=20, tasks=20)
    if infra:
        data = _change(data, attempts=_mark(data.windows[0], 4, "infra"))
    else:
        data = _plan(data, design_effect=None)
    result = _run(data)
    assert result.verdict == "WARN" and result.causes == expected and result.code == expected[0]
    assert ("blocks rollback" in result.reason) == (outcome == "fail")


def test_prior_regression_precedes_current_blockers() -> None:
    data = _data(looks=2, n=20, tasks=20)
    mixed = _change(data, attempts=_mark(data.windows[-1], 4, "infra"))
    result = _run(_plan(mixed, design_effect=None))
    assert result.verdict == "WARN" and result.code == "earlier_regression"
    assert result.causes == (
        "earlier_regression",
        "regression_unconfirmed",
        "infra_high",
        "dependence_unknown",
    )
    repeated = _run(data)
    assert repeated.verdict == "ROLLBACK" and repeated.code is None
    assert repeated.causes == ("earlier_regression",) and "Earlier regression" in repeated.reason


def test_concealment_cannot_veto_independent_regression() -> None:
    data = _data(after="pass", n=100, tasks=100)
    failures = _mark(data.windows[0], 28, "fail")
    panel = data.windows[0].model_copy(update={"attempts": failures})
    result = _run(_change(data, attempts=_mark(panel, 8, "infra")))
    assert result.signals[0].significant and result.signals[0].practical
    assert result.worst_case_timeout_alarm and result.causes == ("infra_could_conceal",)
    assert result.verdict == "ROLLBACK" and result.code is None


def test_detected_signal_is_not_concealed() -> None:
    cases: tuple[tuple[Outcome, Outcome], ...] = (("pass", "fail"), ("fail", "timeout"))
    for before, after in cases:
        data = _data(before, after, n=20, tasks=20)
        result = _run(_change(data, attempts=_mark(data.windows[0], 1, "infra")))
        assert result.verdict == "ROLLBACK" and result.causes == ()


def test_recovered_timeouts_offset_imputed_timeouts_only() -> None:
    data = _data(after="pass", n=100, tasks=100)
    base = _window("a", 1, "pass", n=100, tasks=100)
    data = _baseline(data, attempts=_mark(base, 12, "timeout"))
    # Twelve recovered timeouts offset the twelve possible new ones, but
    # the corresponding lost passes remain a practical and significant drop.
    rows = data.windows[0].attempts
    now = (
        _mark(data.windows[0], 12, "fail")[:12]
        + tuple(a.model_copy(update={"outcome": "infra"}) for a in rows[12:24])
        + rows[24:]
    )
    result = _run(_change(data, attempts=now))
    assert result.worst_case_pass_alarm and not result.worst_case_timeout_alarm
    assert result.verdict == "WARN" and result.causes == ("infra_could_conceal",)


def test_missing_baseline_at_exact_timeout_threshold() -> None:
    data = _plan(_data("fail", n=100, tasks=100), timeout_increase=0.08)
    base = _window("a", 1, n=100, tasks=100)
    data = _baseline(data, attempts=_mark(base, 8, "infra"))
    result = _run(_change(data, attempts=_mark(data.windows[0], 8, "timeout")))
    assert result.worst_case_timeout_alarm and not result.worst_case_pass_alarm
    assert result.verdict == "WARN" and result.causes == ("infra_could_conceal",)


def test_mixed_criterion_warnings_use_first_reason() -> None:
    data = _data("fail", "fail", 102, n=20, tasks=20)
    result = _run(_change(data, attempts=_mark(data.windows[0], 1, "timeout")))
    assert result.causes == ("significant_not_practical", "practical_not_significant")
    assert result.code == "significant_not_practical" and result.reason.startswith(
        "Significant change"
    )
