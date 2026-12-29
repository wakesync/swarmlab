"""The harness modules obey the core decisions: each broken decision fails a runtime scenario."""

import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import pytest

from swarmlab.contracts import (
    Attempt,
    LedgerStore,
    ModelInfo,
    SandboxKind,
    ToolStep,
    TrajectoryRecord,
    Verdict,
    VerificationReceipt,
    compute_attempt_id,
    compute_receipt_id,
    compute_trajectory_id,
    sha256_text,
)
from swarmlab.core import harness_grounding as core
from swarmlab.harness import grounding, rlvr_pilot, scrub, trajectories
from swarmlab.harness.grounding import (
    A11yNode,
    A11ySnapshot,
    CuaTrajectoryStep,
    GroundedAction,
    Source,
    ground_target,
    trajectory_jsonl,
)
from swarmlab.harness.rlvr_pilot import (
    RlvrPilotError,
    build_grpo_training_examples,
    load_verified_rlvr_trajectories,
    prepare_grpo_pilot_dataset,
)
from swarmlab.harness.scrub import ScrubError, scrub_trajectory
from swarmlab.harness.trajectories import (
    TrajectoryExporter,
    TrajectoryIntegrityError,
    TrajectoryStore,
    build_trajectory,
    compute_reward_scalar,
)

NOW = datetime(2026, 1, 1, tzinfo=UTC)
MAIL = "dev@example.com"
HELD_TEXT = "method Held(x: int) ensures x == x { }"


def record(
    verdict: Verdict = Verdict.PASS,
    diff: str = "+x\n",
    *,
    delta: float = 0.0,
    best: float | None = None,
    promoted: bool = False,
    duplicate: bool = False,
) -> tuple[TrajectoryRecord, VerificationReceipt]:
    attempt = Attempt(
        attempt_id="0" * 64,
        problem_id="train-1",
        base_sha="a" * 40,
        contributor_id="tester",
        model=ModelInfo(family="open", model_name="toy"),
        hypothesis="try",
        patch_diff=diff,
        created_at=NOW,
    )
    attempt = attempt.model_copy(update={"attempt_id": compute_attempt_id(attempt)})
    receipt = VerificationReceipt(
        receipt_id="0" * 64,
        attempt_id=attempt.attempt_id,
        problem_id=attempt.problem_id,
        verdict=verdict,
        metric_value=1.0 if verdict is Verdict.PASS else None,
        stdout_sha256=sha256_text(""),
        stderr_sha256=sha256_text(""),
        environment_digest=sha256_text("env"),
        replayed_from_base_sha=attempt.base_sha,
        sandbox_kind=SandboxKind.LOCAL_PROCESS,
        security_acceptance=False,
        allow_unsandboxed_reason="unit-test",
        duration_seconds=0.5,
        verified_at=NOW,
    )
    receipt = receipt.model_copy(update={"receipt_id": compute_receipt_id(receipt)})
    step = ToolStep(step_index=0, tool_name="verify", input_summary="in", output_summary="out")
    built = build_trajectory(
        attempt,
        receipt,
        (step,),
        "prompt",
        delta,
        reference_best=best,
        promoted=promoted,
        is_duplicate=duplicate,
        recorded_at=NOW,
    )
    return built, receipt


def edited(rec: TrajectoryRecord, **update: object) -> TrajectoryRecord:
    """An edit by someone who also recomputes the address."""
    rec = rec.model_copy(update=update)
    return rec.model_copy(update={"trajectory_id": compute_trajectory_id(rec)})


def load(
    tmp: Path, *records: TrajectoryRecord, ledger: LedgerStore | None = None
) -> tuple[TrajectoryRecord, ...]:
    path = tmp / "rows.jsonl"
    path.write_text("".join(rec.model_dump_json() + "\n" for rec in records), encoding="utf-8")
    rows, _ = load_verified_rlvr_trajectories(
        path,
        held_out_problem_ids=["held-1"],
        allowed_train_problem_ids=["train-1"],
        held_out_forbidden_texts=[("held-1", HELD_TEXT)],
        ledger=ledger,
    )
    return rows


def button(key: str, name: str) -> A11yNode:
    return A11yNode(node_id=key, role="button", name=name, actionable=True)


def snap(*nodes: A11yNode, previous: A11ySnapshot | None = None) -> A11ySnapshot:
    return A11ySnapshot(nodes, width=10, height=10, previous=previous)


def refs_follow_elements(_: Path) -> None:
    first = snap(button("a", "Save"), button("b", "Load"))
    second = snap(button("b", "Load"), previous=first)
    third = snap(button("a", "Save"), button("b", "Load"), previous=second)
    assert {ref: node.node_id for ref, node in third.refs.items()} == {"@e3": "a", "@e2": "b"}


def ambiguity_never_reaches_pixels(_: Path) -> None:
    view = snap(button("a", "Save"), button("b", "Load"))
    calls: list[str] = []

    def pixels(_: A11ySnapshot, query: str) -> tuple[float, float]:
        calls.append(query)
        return (1, 1)

    assert ground_target(view, "save", pixels).ref == "@e1"
    assert ground_target(view, "@e2", pixels).ref == "@e2"
    assert ground_target(view, "button", pixels).source == "ungrounded"
    assert ground_target(view, "@e9", pixels).source == "ungrounded"
    assert ground_target(view, "canvas", pixels).source == "pixel_fallback"
    assert calls == ["canvas"]


def departed_ref_is_refused(_: Path) -> None:
    first = snap(button("a", "Save"))
    second = snap(button("b", "Save"), previous=first)
    data = {"kind": "click_ref", "ref": "@e1"}
    assert GroundedAction.parse(data, first).ref == "@e1"
    with pytest.raises(ValueError, match="unknown accessibility reference"):
        GroundedAction.parse(data, second)


def steps_keep_order_and_source(_: Path) -> None:
    view = snap(button("a", "Save"))
    cases: list[tuple[dict[str, object], Source]] = [
        ({"kind": "click_ref", "ref": "@e1"}, "a11y_ref"),
        ({"kind": "click_xy", "x": 1, "y": 2}, "pixel_fallback"),
        ({"kind": "shell", "payload": f"mail {MAIL}"}, "ungrounded"),
    ]
    steps = [
        CuaTrajectoryStep(
            step_idx=i,
            observation=f"screen {i} {MAIL}",
            action=GroundedAction.parse(data, view),
            source=source,
        )
        for i, (data, source) in enumerate(cases)
    ]
    lines = list(trajectory_jsonl(steps))
    assert MAIL not in "".join(lines)
    rows = [json.loads(line) for line in lines]
    assert [(r["step_idx"], r["observation"][:8], r["action"]["kind"]) for r in rows] == [
        (0, "screen 0", "click_ref"),
        (1, "screen 1", "click_xy"),
        (2, "screen 2", "shell"),
    ]
    with pytest.raises(ValueError, match="source does not match"):
        CuaTrajectoryStep(step_idx=0, observation="", action=steps[0].action, source="ungrounded")


def rewards_follow_verdicts(_: Path) -> None:
    fixed = {
        Verdict.REJECTED_HOSTILE: -1.0,
        Verdict.REJECTED_VACUOUS: -1.0,
        Verdict.ERROR: -0.5,
        Verdict.TIMEOUT: -0.5,
        Verdict.FAIL: 0.0,
        Verdict.PASS: 0.1,
    }
    assert {verdict: compute_reward_scalar(verdict) for verdict in fixed} == fixed
    assert compute_reward_scalar(Verdict.PASS, 0.5, reference_best=1.0) == 1.5
    assert compute_reward_scalar(Verdict.PASS, promoted=True) == 1.0
    assert compute_reward_scalar(Verdict.PASS, is_duplicate=True) == 0.0


def free_text_redacted_identifiers_refused(_: Path) -> None:
    rec, _receipt = record()
    clean = scrub_trajectory(rec.model_copy(update={"patch_diff": f"+{MAIL}\n"}))
    assert clean.patch_diff == "+[REDACTED:email]\n"
    with pytest.raises(ScrubError, match="problem_id"):
        scrub_trajectory(rec.model_copy(update={"problem_id": MAIL}))


def foreign_receipt_never_builds(_: Path) -> None:
    rec, receipt = record()
    attempt = Attempt(
        attempt_id="f" * 64,
        problem_id=rec.problem_id,
        base_sha=rec.base_sha,
        contributor_id="tester",
        model=rec.model,
        hypothesis="other",
        patch_diff="",
        created_at=NOW,
    )
    with pytest.raises(ValueError, match="Attempt ID mismatch"):
        build_trajectory(attempt, receipt, (), "prompt")


def store_moves_only_proven_records(tmp: Path) -> None:
    rec, _receipt = record()
    store = TrajectoryStore(tmp / "ledger")
    raw = edited(rec, patch_diff=f"+{MAIL}\n", scrubbed=False)
    with pytest.raises(ValueError, match="unscrubbed"):
        store.save(raw)
    saved = store.load(store.save(raw, scrub_on_fly=True).stem)
    assert saved.patch_diff == "+[REDACTED:email]\n" and saved.trajectory_id != raw.trajectory_id
    assert saved.trajectory_id == compute_trajectory_id(saved)
    assert load(tmp, saved) == (saved,)
    # An ID that never matched its content is not repaired.
    for forged in (
        raw.model_copy(update={"reward_scalar": 2.0}),
        rec.model_copy(update={"reward_scalar": 2.0}),
    ):
        with pytest.raises(TrajectoryIntegrityError):
            store.save(forged, scrub_on_fly=True)
    assert len(store.load_all()) == 1


def store_checks_the_id_before_scrubbing(tmp: Path) -> None:
    """Scrubbing maps many records to one, so a match after it proves nothing."""
    rec, _receipt = record(diff="+[REDACTED:email]\n")
    secret = f"+{MAIL}\n"
    unflagged = rec.model_copy(update={"scrubbed": False})
    raw = rec.model_copy(update={"scrubbed": False, "patch_diff": secret})
    mislabeled = rec.model_copy(update={"patch_diff": secret})
    for forged in (unflagged, raw, mislabeled):
        assert compute_trajectory_id(scrub_trajectory(forged)) == forged.trajectory_id
        assert compute_trajectory_id(forged) != forged.trajectory_id
    store = TrajectoryStore(tmp / "ledger")
    for forged, on_fly in (
        (unflagged, True),
        (raw, True),
        (mislabeled, False),
        (mislabeled, True),
        # A false scrubbed flag is refused even under the true ID of the raw content.
        (edited(mislabeled), False),
        (edited(mislabeled), True),
    ):
        with pytest.raises(TrajectoryIntegrityError):
            store.save(forged, scrub_on_fly=on_fly)
    assert store.load_all() == []
    assert store.load(store.save(rec).stem) == rec


def export_keeps_source_id_and_load_refuses(tmp: Path) -> None:
    rec, _receipt = record()
    raw = edited(rec, patch_diff=f"+{MAIL}\n", scrubbed=False)
    out = tmp / "export.jsonl"
    with pytest.raises(ValueError, match="unscrubbed"):
        TrajectoryExporter.export_rlvr_jsonl([raw], out)
    assert TrajectoryExporter.export_rlvr_jsonl([raw], out, scrub_on_fly=True) == 1
    row = TrajectoryRecord.model_validate_json(out.read_text())
    assert row.trajectory_id == raw.trajectory_id and MAIL not in row.patch_diff
    with pytest.raises(RlvrPilotError, match="trajectory_id mismatch"):
        load(tmp, row)


def every_admission_check_refuses(tmp: Path) -> None:
    rec, receipt = record()
    ledger = LedgerStore(tmp / "receipts")
    ledger.save_receipt(receipt)
    assert load(tmp, rec, ledger=ledger) == (rec,)
    leaky = rec.steps[0].model_copy(update={"tool_name": HELD_TEXT})
    cases: list[tuple[str, TrajectoryRecord]] = [
        ("unscrubbed", edited(rec, scrubbed=False)),
        ("canonical Witness receipt_id", edited(rec, receipt_id=None)),
        ("trajectory_id mismatch", rec.model_copy(update={"patch_diff": "+y\n"})),
        ("held-out leakage", edited(rec, problem_id="held-1")),
        ("outside allowed train split", edited(rec, problem_id="other")),
        ("verdict/reward mismatch", edited(rec, reward_scalar=2.0)),
        ("verdict/reward mismatch", edited(rec, marginal_delta=0.5)),
        ("receipt attempt_id mismatch", edited(rec, attempt_id="e" * 64)),
        ("receipt verdict mismatch", edited(rec, verdict=Verdict.FAIL, reward_scalar=0.0)),
        ("receipt metric_value mismatch", edited(rec, metric_value=9.0)),
        ("receipt base_sha mismatch", edited(rec, base_sha="b" * 40)),
        ("secret check", edited(rec, patch_diff=f"+{MAIL}\n")),
        ("content leakage.*tool_name", edited(rec, steps=(leaky,))),
    ]
    for message, bad in cases:
        with pytest.raises(RlvrPilotError, match=message):
            load(tmp, bad, ledger=ledger)
    with pytest.raises(RlvrPilotError, match="duplicate trajectory_id"):
        load(tmp, rec, rec)


def every_earned_reward_is_admitted(tmp: Path) -> None:
    rows = [record(verdict, f"+{verdict.value}\n")[0] for verdict in Verdict]
    rows += [
        record(diff="+gain\n", delta=0.5, best=1.0)[0],
        record(diff="+tiny\n", delta=1e-30, best=1.0)[0],
        record(diff="+first\n", promoted=True)[0],
        record(diff="+again\n", duplicate=True)[0],
    ]
    assert load(tmp, *rows) == tuple(rows)


def improving_reward_is_bounded_by_delta(tmp: Path) -> None:
    rec, _receipt = record(delta=0.5, best=1.0)
    for delta, reward, ok in (
        (1e-15, 1.0, True),
        (1e-15, 1.000001, True),
        (1e-15, 1.00001, False),
        (1e-15, 2.0, False),
        (5e-10, 1.5, True),
        (5e-10, 1.6, False),
        (1e-9, 2.0, True),
        (0.5, 1.0, True),
        (0.5, 1.5, True),
        (0.5, 2.0, True),
        (0.5, 2.1, False),
        (0.5, 0.9, False),
    ):
        row = edited(rec, marginal_delta=delta, reward_scalar=reward)
        if ok:
            assert load(tmp, row) == (row,)
        else:
            with pytest.raises(RlvrPilotError, match="verdict/reward mismatch"):
                load(tmp, row)
    # The bound is attained by a reference at zero.
    top, _receipt = record(delta=1e-15, best=0.0)
    assert abs(top.reward_scalar - 1.000001) < 1e-12
    assert load(tmp, top) == (top,)


def dataset_needs_audit_and_signal(tmp: Path) -> None:
    good, bad = record(diff="+good\n")[0], record(Verdict.FAIL, "+bad\n")[0]
    path = tmp / "pair.jsonl"
    assert TrajectoryExporter.export_rlvr_jsonl([good, bad], path) == 2

    def prepare(*, audit: Path | None = None, override: bool = False) -> str:
        manifest, _, _ = prepare_grpo_pilot_dataset(
            path,
            tmp / "out",
            held_out_problem_ids=["held-1"],
            risk1_audit_path=audit,
            allow_unaudited_input=override,
        )
        return manifest.risk1_audit_status

    def audit(passes: int) -> Path:
        target = tmp / "audit.json"
        target.write_text(
            json.dumps(
                {
                    "source_jsonl_sha256": sha256_text(path.read_text()),
                    "status": "audited",
                    "audited_passes": passes,
                    "vacuous_passes": 0,
                    "vacuous_pass_rate": 0.0,
                    "grpo_export_frozen": False,
                    "passed": True,
                }
            )
        )
        return target

    with pytest.raises(RlvrPilotError, match="refusing unaudited"):
        prepare()
    assert prepare(override=True) == "unaudited_override"
    assert prepare(audit=audit(1)) == "audited"
    with pytest.raises(RlvrPilotError, match="PASS count"):
        prepare(audit=audit(2), override=True)

    grouped = build_grpo_training_examples([good, bad])
    assert (grouped.informative_groups, len(grouped.examples)) == (1, 2)
    assert sum(ex.advantage for ex in grouped.examples) == 0.0
    flat = build_grpo_training_examples([good, record(diff="+good2\n")[0]])
    assert (flat.informative_groups, flat.zero_variance_groups) == (0, 1)
    single = build_grpo_training_examples([good])
    assert (single.undersized_groups_dropped, single.dropped_records) == (1, 1)


SCENARIOS: tuple[Callable[[Path], None], ...] = (
    refs_follow_elements,
    ambiguity_never_reaches_pixels,
    departed_ref_is_refused,
    steps_keep_order_and_source,
    rewards_follow_verdicts,
    free_text_redacted_identifiers_refused,
    foreign_receipt_never_builds,
    store_moves_only_proven_records,
    store_checks_the_id_before_scrubbing,
    export_keeps_source_id_and_load_refuses,
    every_admission_check_refuses,
    every_earned_reward_is_admitted,
    improving_reward_is_bounded_by_delta,
    dataset_needs_audit_and_signal,
)


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_runtime(scenario: Callable[[Path], None], tmp_path: Path) -> None:
    scenario(tmp_path)


def always(value: object) -> Callable[..., object]:
    def replacement(*args: object, **kwargs: object) -> object:
        return value

    return replacement


def recycled(previous: int | None, serial: int) -> tuple[int, int]:
    return previous or 1, max(serial, 2)


def renumbered(previous: int | None, serial: int) -> tuple[int, int]:
    return serial + 1, serial + 1


def eager_pixels(exact: bool, matches: int, perception: bool) -> str:
    return "a11y_ref" if matches == 1 else "pixel_fallback"


def lenient_audit(supplied: bool, valid: bool, override: bool) -> str:
    return "audited" if valid or override else "refused"


def skip(name: str) -> Callable[[int, str, bool], int]:
    original = core.admit

    def mutant(position: int, check: str, passed: bool) -> int:
        return original(position, check, passed or check == name)

    return mutant


MUTANTS: dict[str, tuple[object, str, Callable[..., object], Callable[[Path], None]]] = {
    "ref recycled": (
        grounding,
        "assign_ref",
        recycled,
        refs_follow_elements,
    ),
    "ref not kept": (
        grounding,
        "assign_ref",
        renumbered,
        refs_follow_elements,
    ),
    "pixels on ambiguity": (
        grounding,
        "route",
        eager_pixels,
        ambiguity_never_reaches_pixels,
    ),
    "stale ref": (grounding, "ref_usable", always(True), departed_ref_is_refused),
    "source constant": (
        grounding,
        "source_for",
        always("ungrounded"),
        steps_keep_order_and_source,
    ),
    "raw steps": (scrub, "redaction", always("keep"), steps_keep_order_and_source),
    "identifiers rewritten": (
        scrub,
        "redaction",
        always("redact"),
        free_text_redacted_identifiers_refused,
    ),
    "reward constant": (trajectories, "reward_class", always("flat"), rewards_follow_verdicts),
    "foreign receipt built": (
        trajectories,
        "first_mismatch",
        always(None),
        foreign_receipt_never_builds,
    ),
    "unscrubbed accepted": (
        trajectories,
        "may_scrub",
        always(True),
        export_keeps_source_id_and_load_refuses,
    ),
    "address kept": (trajectories, "readdress", always(False), store_moves_only_proven_records),
    "address laundered": (
        trajectories,
        "readdress",
        always(True),
        store_moves_only_proven_records,
    ),
    "any reward": (
        trajectories,
        "reward_classes",
        always(frozenset(("improving", "flat", "fail"))),
        every_admission_check_refuses,
    ),
    "rewards too narrow": (
        trajectories,
        "reward_classes",
        always(frozenset(("flat",))),
        every_earned_reward_is_admitted,
    ),
    "foreign receipt loaded": (
        rlvr_pilot,
        "first_mismatch",
        always(None),
        every_admission_check_refuses,
    ),
    "residual secret": (rlvr_pilot, "redaction", always("keep"), every_admission_check_refuses),
    "never admitted": (rlvr_pilot, "admitted", always(False), every_earned_reward_is_admitted),
    "override beats audit": (
        rlvr_pilot,
        "audit_status",
        lenient_audit,
        dataset_needs_audit_and_signal,
    ),
    "groups all informative": (
        rlvr_pilot,
        "group_outcome",
        always("informative"),
        dataset_needs_audit_and_signal,
    ),
    **{
        f"skipped {name}": (rlvr_pilot, "admit", skip(name), every_admission_check_refuses)
        for name in core.CHECKS
    },
}


@pytest.mark.parametrize("name", MUTANTS)
def test_broken_core_decision_fails_runtime(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module, target, mutant, scenario = MUTANTS[name]
    monkeypatch.setattr(module, target, mutant)
    with pytest.raises((AssertionError, pytest.fail.Exception, ValueError, ZeroDivisionError)):
        scenario(tmp_path)


def test_unwired_check_blocks_admission(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A check added to the core without evidence from the loader admits nothing."""
    monkeypatch.setattr(core, "CHECKS", (*core.CHECKS, "new"))
    with pytest.raises(RlvrPilotError, match="incomplete admission"):
        load(tmp_path, record()[0])


def test_checks_cannot_be_reordered() -> None:
    with pytest.raises(ValueError, match="out of order"):
        core.admit(0, "leakage", True)
    with pytest.raises(ValueError, match="out of order"):
        core.admit(core.REFUSED, "scrubbed", True)


def test_uncounted_redaction_refused_on_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Changed text is refused even if the scrubber reports no hits."""
    rec, _receipt = record(diff="+odd\n")

    def uncounted(text: str) -> tuple[str, int]:
        return text.replace("odd", "even"), 0

    monkeypatch.setattr(rlvr_pilot, "scrub_text", uncounted)
    with pytest.raises(RlvrPilotError, match=r"secret check in patch_diff"):
        load(tmp_path, rec)


def test_dirty_identifier_refused_on_load(tmp_path: Path) -> None:
    rec, _receipt = record()
    path = tmp_path / "rows.jsonl"
    path.write_text(edited(rec, problem_id=MAIL).model_dump_json() + "\n")
    with pytest.raises(RlvrPilotError, match=r"secret check.*problem_id"):
        load_verified_rlvr_trajectories(path, held_out_problem_ids=["held-1"])
