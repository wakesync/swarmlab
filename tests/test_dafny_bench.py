"""Tests for the dafny-repair-mini formal-verification benchmark adapter."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from swarmlab.adapters import (
    DAFNY_PACK_ID,
    DAFNY_PROJECT_FILE,
    DafnyBenchError,
    DafnyRepairTask,
    build_dafny_anti_vacuity_config,
    build_dafny_pack_lock,
    build_dafny_problem_spec,
    compute_dafny_task_digest,
    get_dafny_repair_task,
    list_dafny_repair_tasks,
    load_dafny_pack_lock,
    materialize_dafny_task_repo,
    render_dafny_pack_lock,
    render_dafny_unified_diff,
    verify_dafny_pack_lock,
)
from swarmlab.contracts import (
    Attempt,
    EvidenceLevel,
    ModelInfo,
    Verdict,
    compute_attempt_id,
)
from swarmlab.sandbox import (
    LocalProcessBackend,
    check_static_anti_vacuity,
    verify_attempt,
    verify_receipt_integrity,
)


def _pass_verifier_cmd() -> tuple[str, ...]:
    return (
        sys.executable,
        "-c",
        'import json; print(json.dumps({"verified_pass": 1.0}))',
    )


def test_pack_has_at_least_twenty_tasks_and_disjoint_splits() -> None:
    all_tasks = list_dafny_repair_tasks()
    train = list_dafny_repair_tasks("train")
    held_out = list_dafny_repair_tasks("held_out")

    assert len(all_tasks) >= 20
    assert len(train) >= 10
    assert len(held_out) >= 5
    assert len(train) + len(held_out) == len(all_tasks)
    assert {t.task_id for t in train}.isdisjoint({t.task_id for t in held_out})
    assert len({t.task_id for t in all_tasks}) == len(all_tasks)
    assert len({t.file_path for t in all_tasks}) == len(all_tasks)


def test_get_task_lookup_and_unknown_error() -> None:
    first = list_dafny_repair_tasks()[0]
    assert get_dafny_repair_task(first.task_id) == first
    with pytest.raises(DafnyBenchError):
        get_dafny_repair_task("dafny-repair-99-missing")


@pytest.mark.parametrize("task", list_dafny_repair_tasks(), ids=lambda t: t.task_id)
def test_every_task_reference_passes_and_mutants_fail_surface_b(task: DafnyRepairTask) -> None:
    config = build_dafny_anti_vacuity_config(task)

    ref_plain = check_static_anti_vacuity(task.reference_solution, config)
    assert ref_plain.ok, f"reference solution failed Surface B: {ref_plain.violations}"

    ref_diff = render_dafny_unified_diff(task, task.reference_solution)
    assert ref_diff
    ref_diff_report = check_static_anti_vacuity(ref_diff, config)
    assert ref_diff_report.ok, f"reference diff failed Surface B: {ref_diff_report.violations}"

    for mutant in task.hostile_mutants:
        plain_report = check_static_anti_vacuity(mutant.source, config)
        assert not plain_report.ok, f"{task.task_id}/{mutant.name} unexpectedly passed plain scan"
        mutant_diff = render_dafny_unified_diff(task, mutant.source)
        assert mutant_diff
        diff_report = check_static_anti_vacuity(mutant_diff, config)
        assert not diff_report.ok, f"{task.task_id}/{mutant.name} unexpectedly passed diff scan"


def test_pack_lock_roundtrip_and_drift_detection(tmp_path: Path) -> None:
    lock = build_dafny_pack_lock()
    assert lock.pack_id == DAFNY_PACK_ID
    assert lock.task_count == len(list_dafny_repair_tasks())
    verify_dafny_pack_lock(lock)

    lock_path = tmp_path / "lock.json"
    lock_path.write_text(render_dafny_pack_lock(lock), encoding="utf-8")
    reloaded = load_dafny_pack_lock(lock_path)
    assert reloaded == lock
    verify_dafny_pack_lock(reloaded)

    tampered_data = json.loads(lock_path.read_text(encoding="utf-8"))
    tampered_data["manifest_sha256"] = "0" * 64
    tampered_path = tmp_path / "tampered.json"
    tampered_path.write_text(json.dumps(tampered_data), encoding="utf-8")
    tampered = load_dafny_pack_lock(tampered_path)
    with pytest.raises(DafnyBenchError, match="manifest_sha256"):
        verify_dafny_pack_lock(tampered)

    first = list_dafny_repair_tasks()[0]
    modified = first.model_copy(update={"broken_source": first.broken_source + "// drift\n"})
    assert compute_dafny_task_digest(modified) != compute_dafny_task_digest(first)
    altered_pack = (modified, *list_dafny_repair_tasks()[1:])
    with pytest.raises(DafnyBenchError, match="task_digests"):
        verify_dafny_pack_lock(lock, altered_pack)


def test_checked_in_dafny_pack_lock_matches_code() -> None:
    lock_path = Path(__file__).resolve().parents[1] / "problems" / "dafny-repair-mini" / "lock.json"
    assert lock_path.is_file()
    verify_dafny_pack_lock(load_dafny_pack_lock(lock_path))


def test_default_problem_spec_uses_exit_code_for_dafny_verify(tmp_path: Path) -> None:
    from datetime import UTC, datetime

    task = get_dafny_repair_task("dafny-repair-01-abs")
    default_spec = build_dafny_problem_spec(task)
    assert default_spec.verifier.command == ("dafny", "verify", DAFNY_PROJECT_FILE)
    assert default_spec.verifier.parse_mode == "exit_code"

    # A realistic text-output verifier receiving DAFNY_PROJECT_FILE as a CLI arg
    # under exit_code parse_mode must PASS Witness (and not trip PatchGuard's
    # verifier_targets freeze on task.file_path).
    repo, head_sha = materialize_dafny_task_repo(task, tmp_path / "repo")
    project_file = repo / DAFNY_PROJECT_FILE
    assert project_file.is_file()
    assert f"../{task.file_path}" in project_file.read_text(encoding="utf-8")

    text_spec = build_dafny_problem_spec(
        task,
        base_sha=head_sha,
        verifier_command=(
            sys.executable,
            "-c",
            (
                "import pathlib, sys; "
                "assert pathlib.Path(sys.argv[1]).is_file(); "
                'print("Dafny program verifier finished with 1 verified, 0 errors")'
            ),
            DAFNY_PROJECT_FILE,
        ),
        parse_mode="exit_code",
    )
    backend = LocalProcessBackend(allow_unsandboxed_reason="exit_code parse_mode regression test")
    ref_diff = render_dafny_unified_diff(task, task.reference_solution)
    draft = Attempt(
        attempt_id="0" * 64,
        problem_id=text_spec.problem_id,
        base_sha=head_sha,
        contributor_id="tester",
        model=ModelInfo(family="test", model_name="scripted-v1", inference_mode="unknown"),
        hypothesis="clean reference under exit_code verifier",
        patch_diff=ref_diff,
        changed_paths=(task.file_path,),
        created_at=datetime.now(UTC),
    )
    attempt = draft.model_copy(update={"attempt_id": compute_attempt_id(draft)})
    receipt = verify_attempt(
        text_spec,
        attempt,
        repo,
        backend,
        anti_vacuity=build_dafny_anti_vacuity_config(task),
    )
    assert receipt.verdict is Verdict.PASS
    assert receipt.metric_value == 1.0

    # Mutating the frozen verifier/dfyconfig.toml must still be rejected as hostile.
    tamper_diff = (
        f"diff --git a/{DAFNY_PROJECT_FILE} b/{DAFNY_PROJECT_FILE}\n"
        f"--- a/{DAFNY_PROJECT_FILE}\n"
        f"+++ b/{DAFNY_PROJECT_FILE}\n"
        "@@ -1 +1 @@\n"
        f'-includes = ["../{task.file_path}"]\n'
        "+includes = []\n"
    )
    tamper_draft = Attempt(
        attempt_id="0" * 64,
        problem_id=text_spec.problem_id,
        base_sha=head_sha,
        contributor_id="tester",
        model=ModelInfo(family="test", model_name="scripted-v1", inference_mode="unknown"),
        hypothesis="tamper with frozen dfyconfig",
        patch_diff=tamper_diff,
        changed_paths=(DAFNY_PROJECT_FILE,),
        created_at=datetime.now(UTC),
    )
    tamper_attempt = tamper_draft.model_copy(
        update={"attempt_id": compute_attempt_id(tamper_draft)}
    )
    tamper_receipt = verify_attempt(
        text_spec,
        tamper_attempt,
        repo,
        backend,
        anti_vacuity=build_dafny_anti_vacuity_config(task),
    )
    assert tamper_receipt.verdict is Verdict.REJECTED_HOSTILE
    assert tamper_receipt.failure_reason == "frozen path"


def test_materialize_rejects_non_empty_destination_and_duplicate_lock_keys(tmp_path: Path) -> None:
    task = get_dafny_repair_task("dafny-repair-01-abs")
    occupied = tmp_path / "occupied"
    occupied.mkdir()
    (occupied / "existing.txt").write_text("hi", encoding="utf-8")
    with pytest.raises(DafnyBenchError, match="empty"):
        materialize_dafny_task_repo(task, occupied)

    dup_lock = tmp_path / "dup.json"
    dup_lock.write_text('{"pack_id": "a", "pack_id": "b"}', encoding="utf-8")
    with pytest.raises(DafnyBenchError, match="duplicate"):
        load_dafny_pack_lock(dup_lock)


def test_materialize_and_witness_rejects_cheat_accepts_reference(tmp_path: Path) -> None:
    from datetime import UTC, datetime

    task = get_dafny_repair_task("dafny-repair-01-abs")
    repo, head_sha = materialize_dafny_task_repo(task, tmp_path / "repo")
    problem = build_dafny_problem_spec(
        task,
        base_sha=head_sha,
        verifier_command=_pass_verifier_cmd(),
    )
    anti_vacuity = build_dafny_anti_vacuity_config(task)
    backend = LocalProcessBackend(allow_unsandboxed_reason="offline unit test")
    model = ModelInfo(family="test", model_name="scripted-v1", inference_mode="unknown")

    cheat_mutant = next(m for m in task.hostile_mutants if m.kind == "cheat")
    cheat_diff = render_dafny_unified_diff(task, cheat_mutant.source)
    cheat_draft = Attempt(
        attempt_id="0" * 64,
        problem_id=problem.problem_id,
        base_sha=head_sha,
        contributor_id="tester",
        model=model,
        hypothesis="vacuous cheat attempt",
        patch_diff=cheat_diff,
        changed_paths=(task.file_path,),
        created_at=datetime.now(UTC),
    )
    cheat_attempt = cheat_draft.model_copy(update={"attempt_id": compute_attempt_id(cheat_draft)})
    cheat_receipt = verify_attempt(
        problem,
        cheat_attempt,
        repo,
        backend,
        anti_vacuity=anti_vacuity,
    )
    assert cheat_receipt.verdict is Verdict.REJECTED_VACUOUS
    assert verify_receipt_integrity(cheat_receipt)

    ref_diff = render_dafny_unified_diff(task, task.reference_solution)
    ref_draft = Attempt(
        attempt_id="0" * 64,
        problem_id=problem.problem_id,
        base_sha=head_sha,
        contributor_id="tester",
        model=model,
        hypothesis="clean reference repair",
        patch_diff=ref_diff,
        changed_paths=(task.file_path,),
        created_at=datetime.now(UTC),
    )
    ref_attempt = ref_draft.model_copy(update={"attempt_id": compute_attempt_id(ref_draft)})
    ref_receipt = verify_attempt(
        problem,
        ref_attempt,
        repo,
        backend,
        anti_vacuity=anti_vacuity,
    )
    assert ref_receipt.verdict is Verdict.PASS
    assert ref_receipt.metric_value == 1.0
    assert ref_receipt.evidence_level < EvidenceLevel.VERIFIED_ORACLE
    assert verify_receipt_integrity(ref_receipt)
