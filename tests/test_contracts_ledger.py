"""Unit and edge-case tests for contract hashing, the ledger, frontier math, and schemas."""

from __future__ import annotations

import hashlib
import inspect
import json
import math
from datetime import UTC, datetime, timedelta, timezone
from enum import StrEnum
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from swarmlab.contracts import (
    CORE_CONTRACT_MODELS,
    Attempt,
    CanonicalizationError,
    EvidenceLevel,
    FrontierDeterminismError,
    LedgerIntegrityError,
    LedgerStore,
    LineageCycleError,
    MetricDirection,
    ModelInfo,
    ProblemSpec,
    RecordNotFoundError,
    SandboxKind,
    ToolStep,
    TrajectoryRecord,
    UnsafeRecordIdError,
    Verdict,
    VerificationReceipt,
    VerifierSpec,
    attempt_id_matches_content,
    canonical_json,
    canonical_json_bytes,
    canonical_sha256,
    compute_attempt_id,
    compute_frontier,
    compute_marginal_delta,
    compute_receipt_id,
    compute_trajectory_id,
    export_json_schemas,
    is_strict_improvement,
    receipt_id_matches_content,
    sha256_text,
    trajectory_id_matches_content,
    validate_lineage,
    validate_record_id,
    verify_frontier_determinism,
)
from swarmlab.contracts import frontier as frontier_module
from swarmlab.contracts.hashing import RECEIPT_ID_DOMAIN, RECEIPT_ID_EXCLUDED_FIELDS
from swarmlab.contracts.models import HostTelemetry
from witness_signing import REJECT_CMD, seal, sign_receipt

T0 = datetime(2026, 1, 1, tzinfo=UTC)
BASE_SHA = "3439e485"
MODEL = ModelInfo(family="scripted", model_name="mock-solver", inference_mode="unknown")


# Frozen canonical bytes from before S4-A, independent of the current serializer.
_LEGACY_ID = "4642a86756510d2bda1dafc0ffa0d7435ff121c1ac6b2d37317475d17356f184"
_LEGACY = (
    b'{"allow_unsandboxed_reason":null,"attempt_id":"'
    b'b29c1f03f96d52133170ece8cbebc219be497015f7addc44a756b832faab3a6c",'
    b'"duration_seconds":1.0,"environment_digest":"'
    b'b77349bf1fa9b26d45d545d7d64dad96737e9cfbb3cbb5f5d10fb77b0fcc44ad",'
    b'"evidence_level":3,"failure_reason":null,"metric_value":1.5,"metrics":{},'
    b'"problem_id":"toy-problem","receipt_id":"'
    b'4642a86756510d2bda1dafc0ffa0d7435ff121c1ac6b2d37317475d17356f184",'
    b'"replayed_from_base_sha":"3439e485","sandbox_kind":"docker",'
    b'"security_acceptance":false,"stderr_sha256":"'
    b'7e6b710b765404cccbad9eedcff7615fc37b269d6db12cd81a58be541d93083c",'
    b'"stdout_sha256":"a91efde84fcd675f1c7c402ab139cb0f78e877ea0b6986c963dff494e464f06e",'
    b'"verdict":"pass","verified_at":"2026-01-01T00:00:01+00:00"}\n'
)


@pytest.mark.parametrize("extension", [b"", b'"host_telemetry":null,'])
def test_receipt_compatibility(tmp_path: Path, extension: bytes) -> None:
    store = LedgerStore(tmp_path, verify_content_ids=True)
    path = store.receipt_path(_LEGACY_ID)
    path.parent.mkdir()
    raw = _LEGACY.replace(b'"metric_value"', extension + b'"metric_value"')
    path.write_bytes(raw)
    receipt = store.load_receipt(_LEGACY_ID)
    assert receipt.host_telemetry is None
    assert store.list_receipts() == [receipt]
    store.save_receipt(receipt.model_copy(update={"host_telemetry": None}))
    observed = receipt.model_copy(update={"host_telemetry": HostTelemetry(cycles=12)})
    with pytest.raises(LedgerIntegrityError, match="overwrite"):
        store.save_receipt(observed)
    assert path.read_bytes() == raw
    fresh = LedgerStore(tmp_path / "fresh")
    fresh.save_receipt(observed)
    assert fresh.load_receipt(_LEGACY_ID) == observed


@pytest.mark.parametrize(
    ("before", "after"),
    [
        (b"{", b"{ "),
        (b'"metric_value":1.5,"metrics":{}', b'"metrics":{},"metric_value":1.5'),
        (b"1.5", b"1.6"),
        (b"1.5", b"1.50"),
        (b"+00:00", b"Z"),
        (b"\n", b"garbage\n"),
        (b'"failure_reason":null,', b""),
        (b'"metric_value"', b'"host_telemetry":"bad","metric_value"'),
        (b'"metric_value"', b'"invalid":null,"metric_value"'),
    ],
)
def test_invalid_legacy_receipt(tmp_path: Path, before: bytes, after: bytes) -> None:
    store = LedgerStore(tmp_path, verify_content_ids=True)
    path = store.receipt_path(_LEGACY_ID)
    path.parent.mkdir()
    path.write_bytes(_LEGACY.replace(before, after, 1))
    with pytest.raises(LedgerIntegrityError):
        store.load_receipt(_LEGACY_ID)


def _problem(
    *,
    problem_id: str = "toy-problem",
    direction: MetricDirection = MetricDirection.MINIMIZE,
    baseline: float | None = 10.0,
) -> ProblemSpec:
    return ProblemSpec(
        problem_id=problem_id,
        title="Toy problem",
        description="Deterministic toy problem for contract tests.",
        repo_url="https://example.com/toy.git",
        base_sha=BASE_SHA,
        verifier=VerifierSpec(
            command=("python3", "verify.py"), metric_key="m", direction=direction
        ),
        baseline_metric=baseline,
    )


def _attempt(
    contributor: str,
    hypothesis: str,
    *,
    problem_id: str = "toy-problem",
    parent: str | None = None,
    patch: str = "",
) -> Attempt:
    draft = Attempt(
        attempt_id="0" * 64,
        problem_id=problem_id,
        parent_attempt_id=parent,
        base_sha=BASE_SHA,
        contributor_id=contributor,
        model=MODEL,
        hypothesis=hypothesis,
        patch_diff=patch,
        created_at=T0,
    )
    return draft.model_copy(update={"attempt_id": compute_attempt_id(draft)})


def _raw_attempt(attempt_id: str, parent: str | None, problem_id: str = "toy-problem") -> Attempt:
    return Attempt(
        attempt_id=attempt_id,
        problem_id=problem_id,
        parent_attempt_id=parent,
        base_sha=BASE_SHA,
        contributor_id="alice",
        model=MODEL,
        hypothesis="h",
        patch_diff="",
        created_at=T0,
    )


def _receipt(
    attempt: Attempt,
    verdict: Verdict,
    metric: float | None,
    seconds: int,
    *,
    nonce: str = "",
) -> VerificationReceipt:
    stdout = sha256_text(f"stdout:{nonce}:{seconds}")
    stderr = sha256_text("stderr")
    env = sha256_text("env")
    draft = VerificationReceipt(
        receipt_id="0" * 64,
        attempt_id=attempt.attempt_id,
        problem_id=attempt.problem_id,
        verdict=verdict,
        metric_value=metric,
        evidence_level=EvidenceLevel.REPLICATED,
        sandbox_kind=SandboxKind.DOCKER,
        security_acceptance=False,
        stdout_sha256=stdout,
        stderr_sha256=stderr,
        duration_seconds=1.0,
        environment_digest=env,
        replayed_from_base_sha=BASE_SHA,
        verified_at=T0 + timedelta(seconds=seconds),
    )
    return draft.model_copy(update={"receipt_id": compute_receipt_id(draft)})


def _trajectory(attempt: Attempt, verdict: Verdict = Verdict.PASS) -> TrajectoryRecord:
    prompt_sha = sha256_text("prompt")
    draft = TrajectoryRecord(
        trajectory_id="0" * 64,
        attempt_id=attempt.attempt_id,
        problem_id=attempt.problem_id,
        base_sha=BASE_SHA,
        prompt_sha256=prompt_sha,
        model=MODEL,
        steps=(ToolStep(step_index=0, tool_name="edit", input_summary="i", output_summary="o"),),
        patch_diff=attempt.patch_diff,
        verdict=verdict,
        metric_value=1.0,
        recorded_at=T0,
    )
    return draft.model_copy(update={"trajectory_id": compute_trajectory_id(draft)})


# Hashing ---------------------------------------------------------------------


class _Color(StrEnum):
    RED = "red"


def test_canonical_json_is_sorted_compact_and_utf8() -> None:
    text = canonical_json({"b": 1, "a": [1.5, None, True], "c": "snow\u2603"})
    assert text == '{"a":[1.5,null,true],"b":1,"c":"snow\u2603"}'


def test_canonical_json_handles_enums_tuples_and_models() -> None:
    assert canonical_json({"k": _Color.RED, "t": (1, 2)}) == '{"k":"red","t":[1,2]}'
    assert json.loads(canonical_json(MODEL)) == MODEL.model_dump(mode="json")


def test_canonical_datetimes_normalize_to_utc() -> None:
    plus_two = timezone(timedelta(hours=2))
    local = datetime(2026, 1, 1, 2, 0, tzinfo=plus_two)
    assert canonical_json(local) == canonical_json(T0) == '"2026-01-01T00:00:00+00:00"'


@pytest.mark.parametrize(
    "bad",
    [
        float("nan"),
        float("inf"),
        datetime(2026, 1, 1),  # naive
        {1: "non-string key"},
        object(),
        b"bytes",
    ],
)
def test_canonical_json_rejects_ambiguous_values(bad: object) -> None:
    with pytest.raises(CanonicalizationError):
        canonical_json(bad)


def test_negative_zero_hashes_like_positive_zero() -> None:
    # Policy: -0.0 == 0.0 as a metric, so both share one canonical form and id.
    assert canonical_json(-0.0) == canonical_json(0.0) == "0.0"
    assert canonical_json({"m": [-0.0]}) == '{"m":[0.0]}'
    attempt = _attempt("alice", "h1")
    receipt = _receipt(attempt, Verdict.PASS, 0.0, 1)
    negative = receipt.model_copy(update={"metric_value": -0.0, "metrics": {"m": -0.0}})
    assert compute_receipt_id(negative) == compute_receipt_id(
        receipt.model_copy(update={"metrics": {"m": 0.0}})
    )
    assert receipt_id_matches_content(receipt.model_copy(update={"metric_value": -0.0}))


def test_canonical_sha256_is_key_order_independent() -> None:
    assert canonical_sha256({"a": 1, "b": 2}) == canonical_sha256({"b": 2, "a": 1})
    assert canonical_sha256({"a": 1}) != canonical_sha256({"a": 2})
    assert len(canonical_sha256({})) == 64


def test_sha256_text_known_vector() -> None:
    assert sha256_text("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"


def test_ids_are_deterministic_and_field_sensitive() -> None:
    attempt = _attempt("alice", "h", patch="diff")
    assert compute_attempt_id(attempt) == compute_attempt_id(_attempt("alice", "h", patch="diff"))
    for update in (
        {"contributor_id": "bob"},
        {"parent_attempt_id": "x" * 16},
        {"patch_diff": "diff2"},
        {"hypothesis": "other"},
        {"model": ModelInfo(family="other", model_name="m")},
        {"changed_paths": ("a.py",)},
        {"metadata": {"task_id": "t"}},
    ):
        assert compute_attempt_id(attempt.model_copy(update=update)) != compute_attempt_id(attempt)
    # Each submission is a distinct event, so creation time is hashed too.
    later = attempt.model_copy(update={"created_at": T0 + timedelta(days=1)})
    assert compute_attempt_id(later) != compute_attempt_id(attempt)

    trajectory = _trajectory(attempt)
    for update in (
        {"verdict": Verdict.FAIL},
        {"steps": ()},
        {"receipt_id": "r" * 64},
        {"marginal_delta": 0.5},
        {"reward_scalar": 1.5},
        {"metric_value": 2.0},
        {"scrubbed": False},
    ):
        changed = trajectory.model_copy(update=update)
        assert compute_trajectory_id(changed) != trajectory.trajectory_id
    later_t = trajectory.model_copy(update={"recorded_at": T0 + timedelta(days=1)})
    assert compute_trajectory_id(later_t) == trajectory.trajectory_id

    receipt = _receipt(attempt, Verdict.PASS, 1.0, 1)
    assert len({attempt.attempt_id, receipt.receipt_id, trajectory.trajectory_id}) == 3


@pytest.mark.parametrize(
    "update",
    [
        {"problem_id": "other-problem"},
        {"verdict": Verdict.FAIL},
        {"metric_value": 2.0},
        {"metrics": {"m": 1.0}},
        {"evidence_level": EvidenceLevel.VERIFIED_ORACLE},
        {"sandbox_kind": SandboxKind.OPENSWARM_FIRECRACKER},
        {"security_acceptance": True, "sandbox_kind": SandboxKind.OPENSWARM_FIRECRACKER},
        {"allow_unsandboxed_reason": "trusted fixture"},
        {"stdout_sha256": "f" * 64},
        {"stderr_sha256": "f" * 64},
        {"environment_digest": "f" * 64},
        {"replayed_from_base_sha": "deadbeef"},
        {"failure_reason": "forged"},
    ],
)
def test_receipt_id_covers_every_evidence_field(update: dict[str, object]) -> None:
    receipt = _receipt(_attempt("alice", "h"), Verdict.PASS, 1.0, 1)
    tampered = receipt.model_copy(update=update)
    assert compute_receipt_id(tampered) != receipt.receipt_id
    assert not receipt_id_matches_content(tampered)


def test_receipt_id_excludes_only_observational_metadata() -> None:
    receipt = _receipt(_attempt("alice", "h"), Verdict.PASS, 1.0, 1)
    replayed = receipt.model_copy(
        update={"verified_at": T0 + timedelta(days=3), "duration_seconds": 99.0}
    )
    assert compute_receipt_id(replayed) == receipt.receipt_id
    hashed = set(VerificationReceipt.model_fields) - RECEIPT_ID_EXCLUDED_FIELDS
    expected = {"receipt_id", "verified_at", "duration_seconds", "host_telemetry"}
    assert expected == RECEIPT_ID_EXCLUDED_FIELDS
    assert {"security_acceptance", "sandbox_kind", "evidence_level", "metrics"} <= hashed


def test_id_kinds_are_domain_separated() -> None:
    attempt = _attempt("alice", "h")
    content = attempt.model_dump(mode="python", exclude={"attempt_id"})
    undomained = hashlib.sha256(canonical_json_bytes(content)).hexdigest()
    assert attempt.attempt_id != undomained
    assert (
        attempt.attempt_id
        == hashlib.sha256(
            RECEIPT_ID_DOMAIN.replace("receipt", "attempt").encode()
            + b"\0"
            + canonical_json_bytes(content)
        ).hexdigest()
    )
    receipt = _receipt(attempt, Verdict.PASS, 1.0, 1)
    rcontent = receipt.model_dump(mode="python", exclude=set(RECEIPT_ID_EXCLUDED_FIELDS))
    assert (
        receipt.receipt_id
        == hashlib.sha256(b"swarmlab:receipt:v1\0" + canonical_json_bytes(rcontent)).hexdigest()
    )


def test_content_id_matchers() -> None:
    attempt = _attempt("alice", "h")
    receipt = _receipt(attempt, Verdict.PASS, 1.0, 1)
    trajectory = _trajectory(attempt)
    assert attempt_id_matches_content(attempt)
    assert receipt_id_matches_content(receipt)
    assert trajectory_id_matches_content(trajectory)
    assert not attempt_id_matches_content(attempt.model_copy(update={"hypothesis": "other"}))
    assert not receipt_id_matches_content(receipt.model_copy(update={"metric_value": 0.5}))
    assert not trajectory_id_matches_content(trajectory.model_copy(update={"patch_diff": "x"}))


# Ledger ----------------------------------------------------------------------


def test_ledger_layout_and_round_trip(tmp_path: Path) -> None:
    store = LedgerStore(tmp_path)
    problem = _problem()
    attempt = _attempt("alice", "h1")
    receipt = _receipt(attempt, Verdict.PASS, 5.0, 1)
    trajectory = _trajectory(attempt)

    assert store.save_problem(problem) == tmp_path / "problems" / "toy-problem.json"
    assert store.save_attempt(attempt) == tmp_path / "attempts" / f"{attempt.attempt_id}.json"
    assert store.save_receipt(receipt) == tmp_path / "receipts" / f"{receipt.receipt_id}.json"
    traj_path = store.save_trajectory(trajectory)
    assert traj_path == tmp_path / "trajectories" / f"{trajectory.trajectory_id}.jsonl"
    assert traj_path.read_text(encoding="utf-8").count("\n") == 1

    assert store.load_problem("toy-problem") == problem
    assert store.load_attempt(attempt.attempt_id) == attempt
    assert store.load_receipt(receipt.receipt_id) == receipt
    assert store.load_trajectory(trajectory.trajectory_id) == trajectory
    assert store.list_problems() == [problem]
    assert store.list_attempts() == [attempt]
    assert store.list_receipts() == [receipt]
    assert store.list_trajectories() == [trajectory]


def test_ledger_files_are_canonical_json(tmp_path: Path) -> None:
    store = LedgerStore(tmp_path)
    attempt = _attempt("alice", "h1")
    path = store.save_attempt(attempt)
    assert path.read_text(encoding="utf-8") == canonical_json(attempt) + "\n"


def test_ledger_saves_are_idempotent(tmp_path: Path) -> None:
    store = LedgerStore(tmp_path)
    attempt = _attempt("alice", "h1")
    first = store.save_attempt(attempt)
    before = first.read_bytes()
    assert store.save_attempt(attempt) == first
    assert store.save_attempt(Attempt.model_validate(attempt.model_dump())) == first
    assert first.read_bytes() == before
    assert [p.name for p in (tmp_path / "attempts").iterdir()] == [first.name]


def test_ledger_verifies_content_ids_by_default(tmp_path: Path) -> None:
    store = LedgerStore(tmp_path)
    attempt = _attempt("alice", "h1")
    store.save_attempt(attempt)
    with pytest.raises(LedgerIntegrityError, match="content hash"):
        store.save_attempt(attempt.model_copy(update={"hypothesis": "forged"}))
    receipt = _receipt(attempt, Verdict.PASS, 1.0, 1)
    with pytest.raises(LedgerIntegrityError, match="content hash"):
        store.save_receipt(receipt.model_copy(update={"evidence_level": EvidenceLevel.UNTESTED}))
    # Same content id, different observational timestamp: first record wins.
    store.save_receipt(receipt)
    with pytest.raises(LedgerIntegrityError, match="different payload"):
        store.save_receipt(receipt.model_copy(update={"verified_at": T0 + timedelta(days=1)}))


def test_ledger_rejects_conflicting_payload_under_existing_id(tmp_path: Path) -> None:
    # Exercise the no-clobber layer directly, beneath content-id verification.
    store = LedgerStore(tmp_path, verify_content_ids=False)
    attempt = _attempt("alice", "h1")
    path = store.save_attempt(attempt)
    original = path.read_bytes()
    forged = attempt.model_copy(update={"hypothesis": "forged"})
    with pytest.raises(LedgerIntegrityError, match="different payload"):
        store.save_attempt(forged)
    assert path.read_bytes() == original

    receipt = _receipt(attempt, Verdict.PASS, 5.0, 1)
    store.save_receipt(receipt)
    with pytest.raises(LedgerIntegrityError):
        store.save_receipt(receipt.model_copy(update={"metric_value": 0.0}))

    problem = _problem()
    store.save_problem(problem)
    with pytest.raises(LedgerIntegrityError):
        store.save_problem(problem.model_copy(update={"baseline_metric": 1.0}))


def test_ledger_detects_tampered_files_on_read(tmp_path: Path) -> None:
    store = LedgerStore(tmp_path)
    attempt = _attempt("alice", "h1")
    path = store.save_attempt(attempt)

    data = json.loads(path.read_text(encoding="utf-8"))
    data["hypothesis"] = "tampered"
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    with pytest.raises(LedgerIntegrityError, match="canonical"):
        store.load_attempt(attempt.attempt_id)

    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(LedgerIntegrityError, match="corrupt"):
        store.list_attempts()


def test_ledger_detects_record_stored_under_wrong_name(tmp_path: Path) -> None:
    store = LedgerStore(tmp_path)
    a1 = _attempt("alice", "h1")
    a2 = _attempt("alice", "h2")
    store.save_attempt(a1)
    (tmp_path / "attempts" / f"{a1.attempt_id}.json").rename(
        tmp_path / "attempts" / f"{a2.attempt_id}.json"
    )
    with pytest.raises(LedgerIntegrityError, match="declares id"):
        store.load_attempt(a2.attempt_id)
    with pytest.raises(LedgerIntegrityError, match="declares id"):
        store.list_attempts()


def test_ledger_verify_content_ids(tmp_path: Path) -> None:
    store = LedgerStore(tmp_path, verify_content_ids=True)
    attempt = _attempt("alice", "h1")
    store.save_attempt(attempt)
    with pytest.raises(LedgerIntegrityError, match="content hash"):
        store.save_attempt(_raw_attempt("f" * 64, None))
    receipt = _receipt(attempt, Verdict.PASS, 1.0, 1)
    store.save_receipt(receipt)
    with pytest.raises(LedgerIntegrityError, match="content hash"):
        store.save_receipt(receipt.model_copy(update={"receipt_id": "0" * 64}))
    trajectory = _trajectory(attempt)
    store.save_trajectory(trajectory)
    with pytest.raises(LedgerIntegrityError, match="content hash"):
        store.save_trajectory(trajectory.model_copy(update={"trajectory_id": "0" * 64}))


def _tamper(path: Path, field: str, value: object) -> None:
    """Rewrite a stored record canonically with one field changed and the id kept."""
    data = json.loads(path.read_text(encoding="utf-8"))
    assert field in data
    data[field] = value
    path.write_text(canonical_json(data) + "\n", encoding="utf-8")


def test_ledger_verify_content_ids_rejects_tampered_records_on_load_and_list(
    tmp_path: Path,
) -> None:
    store = LedgerStore(tmp_path, verify_content_ids=True)
    attempt = _attempt("alice", "h1")
    receipt = _receipt(attempt, Verdict.PASS, 1.0, 1)
    trajectory = _trajectory(attempt)
    attempt_path = store.save_attempt(attempt)
    receipt_path = store.save_receipt(receipt)
    trajectory_path = store.save_trajectory(trajectory)

    # Untampered records still load and list.
    assert store.load_attempt(attempt.attempt_id) == attempt
    assert store.load_receipt(receipt.receipt_id) == receipt
    assert store.load_trajectory(trajectory.trajectory_id) == trajectory
    assert store.list_attempts() == [attempt]
    assert store.list_receipts() == [receipt]
    assert store.list_trajectories() == [trajectory]

    # Canonical rewrites that keep the id but change hashed content.
    _tamper(receipt_path, "metric_value", 0.5)
    _tamper(attempt_path, "hypothesis", "tampered")
    _tamper(trajectory_path, "patch_diff", "tampered")

    # Without content verification the tampered records are canonical and pass.
    lenient = LedgerStore(tmp_path, verify_content_ids=False)
    assert lenient.load_receipt(receipt.receipt_id).metric_value == 0.5
    assert len(lenient.list_attempts()) == 1

    with pytest.raises(LedgerIntegrityError, match="content hash"):
        store.load_receipt(receipt.receipt_id)
    with pytest.raises(LedgerIntegrityError, match="content hash"):
        store.list_receipts()
    with pytest.raises(LedgerIntegrityError, match="content hash"):
        store.list_receipts(problem_id="other-problem")
    with pytest.raises(LedgerIntegrityError, match="content hash"):
        store.load_attempt(attempt.attempt_id)
    with pytest.raises(LedgerIntegrityError, match="content hash"):
        store.list_attempts()
    with pytest.raises(LedgerIntegrityError, match="content hash"):
        store.list_attempts("other-problem")
    with pytest.raises(LedgerIntegrityError, match="content hash"):
        store.load_trajectory(trajectory.trajectory_id)
    with pytest.raises(LedgerIntegrityError, match="content hash"):
        store.list_trajectories()
    with pytest.raises(LedgerIntegrityError, match="content hash"):
        store.list_trajectories("other-problem")


@pytest.mark.parametrize(
    "bad_id",
    [
        "",
        "../escape",
        "a/b",
        "a\\b",
        "..",
        "abc..def",
        ".hidden",
        "nul\x00byte",
        "sp ace",
        "x" * 129,
    ],
)
def test_unsafe_record_ids_are_rejected(tmp_path: Path, bad_id: str) -> None:
    with pytest.raises(UnsafeRecordIdError):
        validate_record_id(bad_id)
    store = LedgerStore(tmp_path)
    with pytest.raises(UnsafeRecordIdError):
        store.load_attempt(bad_id)
    with pytest.raises(UnsafeRecordIdError):
        store.attempt_path(bad_id)


def test_unsafe_ids_rejected_on_save(tmp_path: Path) -> None:
    store = LedgerStore(tmp_path)
    attempt = _raw_attempt("../../../../etc/passwd", None)
    with pytest.raises(UnsafeRecordIdError):
        store.save_attempt(attempt)
    assert not (tmp_path / "attempts").exists() or not any((tmp_path / "attempts").iterdir())


def test_ledger_missing_records_and_empty_listing(tmp_path: Path) -> None:
    store = LedgerStore(tmp_path / "fresh")
    assert store.list_attempts() == []
    assert store.list_receipts() == []
    assert store.list_trajectories() == []
    assert store.list_problems() == []
    with pytest.raises(RecordNotFoundError):
        store.load_attempt("a" * 64)
    with pytest.raises(RecordNotFoundError):
        store.load_problem("nope")


def test_ledger_list_filters_and_ignores_temp_files(tmp_path: Path) -> None:
    store = LedgerStore(tmp_path)
    a = _attempt("alice", "h1")
    b = _attempt("bob", "h1", problem_id="other-problem")
    ra1 = _receipt(a, Verdict.PASS, 5.0, 1)
    ra2 = _receipt(a, Verdict.FAIL, None, 2)
    rb = _receipt(b, Verdict.PASS, 4.0, 3)
    for attempt in (a, b):
        store.save_attempt(attempt)
        store.save_trajectory(_trajectory(attempt))
    for receipt in (ra1, ra2, rb):
        store.save_receipt(receipt)
    (tmp_path / "attempts" / ".tmp-leftover.part").write_text("junk", encoding="utf-8")

    assert store.list_attempts("toy-problem") == [a]
    assert store.list_attempts("other-problem") == [b]
    assert {r.receipt_id for r in store.list_receipts(problem_id="toy-problem")} == {
        ra1.receipt_id,
        ra2.receipt_id,
    }
    assert store.list_receipts(attempt_id=b.attempt_id) == [rb]
    assert store.list_receipts(problem_id="other-problem", attempt_id=a.attempt_id) == []
    assert [t.attempt_id for t in store.list_trajectories("other-problem")] == [b.attempt_id]
    listed = store.list_receipts()
    assert [r.receipt_id for r in listed] == sorted(r.receipt_id for r in listed)


def test_ledger_round_trip_feeds_frontier(tmp_path: Path) -> None:
    store = LedgerStore(tmp_path)
    problem = _problem()
    a = _attempt("alice", "h1")
    b = _attempt("bob", "h2")
    store.save_problem(problem)
    for attempt in (b, a):
        store.save_attempt(attempt)
    store.save_receipt(_receipt(a, Verdict.PASS, 8.0, 1))
    store.save_receipt(_receipt(b, Verdict.PASS, 6.0, 2))
    snap = compute_frontier(
        store.load_problem(problem.problem_id),
        store.list_attempts(problem.problem_id),
        store.list_receipts(problem_id=problem.problem_id),
    )
    assert snap.best_metric == 6.0
    assert snap.best_attempt_id == b.attempt_id


# Lineage ---------------------------------------------------------------------


def test_lineage_accepts_valid_tree(tmp_path: Path) -> None:
    root = _attempt("alice", "root")
    child = _attempt("bob", "child", parent=root.attempt_id)
    grandchild = _attempt("carol", "gc", parent=child.attempt_id)
    sibling = _attempt("dave", "sib", parent=root.attempt_id)
    validate_lineage([grandchild, sibling, child, root, root])
    validate_lineage([])

    store = LedgerStore(tmp_path)
    for attempt in (root, child, grandchild, sibling):
        store.save_attempt(attempt)
    store.validate_lineage()
    store.validate_lineage("toy-problem")


def test_lineage_self_loop() -> None:
    with pytest.raises(LineageCycleError, match="itself"):
        validate_lineage([_raw_attempt("a" * 16, "a" * 16)])


def test_lineage_two_and_three_cycles() -> None:
    with pytest.raises(LineageCycleError, match="cycle"):
        validate_lineage([_raw_attempt("a" * 16, "b" * 16), _raw_attempt("b" * 16, "a" * 16)])
    with pytest.raises(LineageCycleError, match="cycle"):
        validate_lineage(
            [
                _raw_attempt("r" * 16, None),
                _raw_attempt("t" * 16, "r" * 16),
                _raw_attempt("a" * 16, "c" * 16),
                _raw_attempt("b" * 16, "a" * 16),
                _raw_attempt("c" * 16, "b" * 16),
            ]
        )


def test_lineage_missing_parent() -> None:
    with pytest.raises(LedgerIntegrityError, match="missing parent"):
        validate_lineage([_raw_attempt("a" * 16, "z" * 16)])


def test_lineage_cross_problem_parent() -> None:
    parent = _raw_attempt("p" * 16, None, problem_id="other-problem")
    child = _raw_attempt("c" * 16, "p" * 16)
    with pytest.raises(LedgerIntegrityError, match="from problem"):
        validate_lineage([parent, child])


def test_lineage_conflicting_duplicate_ids() -> None:
    a = _raw_attempt("a" * 16, None)
    with pytest.raises(LedgerIntegrityError, match="conflicting"):
        validate_lineage([a, a.model_copy(update={"hypothesis": "other"})])


def test_cycle_errors_are_integrity_errors() -> None:
    assert issubclass(LineageCycleError, LedgerIntegrityError)


# Marginal delta --------------------------------------------------------------


def test_compute_marginal_delta_compares_before_subtracting() -> None:
    # Worse candidates whose difference would overflow must return 0.0, not raise.
    assert compute_marginal_delta(MetricDirection.MAXIMIZE, 1e308, -1e308) == 0.0
    assert compute_marginal_delta(MetricDirection.MINIMIZE, -1e308, 1e308) == 0.0
    assert not is_strict_improvement(MetricDirection.MAXIMIZE, 1e308, -1e308)
    assert not is_strict_improvement(MetricDirection.MINIMIZE, -1e308, 1e308)
    # Equal extremes are also a clean zero.
    assert compute_marginal_delta(MetricDirection.MAXIMIZE, 1e308, 1e308) == 0.0
    assert compute_marginal_delta(MetricDirection.MINIMIZE, -1e308, -1e308) == 0.0


@pytest.mark.parametrize(
    ("direction", "best", "candidate"),
    [
        (MetricDirection.MAXIMIZE, -1e308, 1e308),
        (MetricDirection.MINIMIZE, 1e308, -1e308),
        (MetricDirection.MAXIMIZE, -9e307, 9.5e307),
        (MetricDirection.MINIMIZE, 9.5e307, -9e307),
    ],
)
def test_compute_marginal_delta_fails_closed_on_overflowing_improvement(
    direction: MetricDirection, best: float, candidate: float
) -> None:
    # Improvements larger than ~1.8e308 overflow; fail closed instead of crediting inf.
    assert math.isinf(abs(candidate - best))
    with pytest.raises(ValueError, match="overflow"):
        compute_marginal_delta(direction, best, candidate)


def test_frontier_replay_survives_worse_extreme_metric() -> None:
    problem = _problem(direction=MetricDirection.MAXIMIZE, baseline=None)
    a = _attempt("alice", "a")
    b = _attempt("bob", "b")
    snap = compute_frontier(
        problem,
        [a, b],
        [_receipt(a, Verdict.PASS, 1e308, 1), _receipt(b, Verdict.PASS, -1e308, 2)],
    )
    assert snap.best_metric == 1e308
    assert snap.best_attempt_id == a.attempt_id
    assert snap.frontier_history == ()


def test_compute_marginal_delta_directions() -> None:
    mn, mx = MetricDirection.MINIMIZE, MetricDirection.MAXIMIZE
    assert compute_marginal_delta(mn, 10.0, 7.5) == 2.5
    assert compute_marginal_delta(mn, 10.0, 10.0) == 0.0
    assert compute_marginal_delta(mn, 10.0, 12.0) == 0.0
    assert compute_marginal_delta(mx, 10.0, 12.5) == 2.5
    assert compute_marginal_delta(mx, 10.0, 10.0) == 0.0
    assert compute_marginal_delta(mx, 10.0, 3.0) == 0.0
    assert compute_marginal_delta(mn, None, 1.0) == 0.0
    assert is_strict_improvement(mn, 2.0, 1.0)
    assert not is_strict_improvement(mx, 2.0, 2.0)


@pytest.mark.parametrize(
    ("best", "candidate"),
    [(1.0, math.nan), (math.inf, 1.0), (1.0, -math.inf), (-1e308, 1e308)],
)
def test_compute_marginal_delta_rejects_non_finite(best: float, candidate: float) -> None:
    with pytest.raises(ValueError):
        compute_marginal_delta(MetricDirection.MAXIMIZE, best, candidate)


# Frontier --------------------------------------------------------------------


def test_frontier_minimize_with_baseline() -> None:
    problem = _problem(baseline=10.0)
    a = _attempt("alice", "a")
    b = _attempt("bob", "b")
    c = _attempt("carol", "c")
    d = _attempt("dave", "d")
    receipts = [
        _receipt(a, Verdict.PASS, 8.0, 1),
        _receipt(b, Verdict.PASS, 9.0, 2),  # regression vs frontier 8.0
        _receipt(c, Verdict.PASS, 5.0, 3),
        _receipt(d, Verdict.FAIL, None, 4),
    ]
    snap = compute_frontier(problem, [a, b, c, d], receipts)
    assert snap.best_metric == 5.0
    assert snap.best_attempt_id == c.attempt_id
    assert [e.metric_value for e in snap.frontier_history] == [8.0, 5.0]
    assert [e.marginal_delta for e in snap.frontier_history] == [2.0, 3.0]
    assert snap.total_attempts == 4
    assert snap.passed_attempts == 3
    credits = {cr.contributor_id: cr for cr in snap.credits}
    assert [cr.contributor_id for cr in snap.credits] == ["alice", "bob", "carol", "dave"]
    assert credits["alice"].total_marginal_delta == 2.0
    assert credits["alice"].frontier_advances == 1
    assert credits["bob"].total_marginal_delta == 0.0
    assert credits["bob"].passed_attempts == 1
    assert credits["carol"].total_marginal_delta == 3.0
    assert credits["dave"].passed_attempts == 0
    assert credits["dave"].total_attempts == 1


def test_frontier_maximize_with_baseline() -> None:
    problem = _problem(direction=MetricDirection.MAXIMIZE, baseline=0.5)
    a = _attempt("alice", "a")
    b = _attempt("bob", "b")
    c = _attempt("carol", "c")
    receipts = [
        _receipt(a, Verdict.PASS, 0.25, 1),  # below baseline
        _receipt(b, Verdict.PASS, 0.75, 2),
        _receipt(c, Verdict.PASS, 1.0, 3),
    ]
    snap = compute_frontier(problem, [a, b, c], receipts)
    assert snap.direction is MetricDirection.MAXIMIZE
    assert snap.best_metric == 1.0
    assert [e.marginal_delta for e in snap.frontier_history] == [0.25, 0.25]
    credits = {cr.contributor_id: cr.total_marginal_delta for cr in snap.credits}
    assert credits == {"alice": 0.0, "bob": 0.25, "carol": 0.25}


def test_frontier_without_baseline_first_pass_establishes_without_credit() -> None:
    problem = _problem(baseline=None)
    a = _attempt("alice", "a")
    b = _attempt("bob", "b")
    receipts = [_receipt(a, Verdict.PASS, 7.0, 1), _receipt(b, Verdict.PASS, 4.0, 2)]
    snap = compute_frontier(problem, [a, b], receipts)
    assert snap.baseline_metric is None
    assert snap.best_metric == 4.0
    assert snap.best_attempt_id == b.attempt_id
    assert len(snap.frontier_history) == 1
    assert snap.frontier_history[0].marginal_delta == 3.0
    credits = {cr.contributor_id: cr for cr in snap.credits}
    assert credits["alice"].total_marginal_delta == 0.0
    assert credits["alice"].frontier_advances == 0
    assert credits["bob"].total_marginal_delta == 3.0

    only_first = compute_frontier(problem, [a], receipts[:1])
    assert only_first.best_metric == 7.0
    assert only_first.best_attempt_id == a.attempt_id
    assert only_first.frontier_history == ()


def test_frontier_with_no_passes_keeps_baseline() -> None:
    problem = _problem(baseline=3.0)
    a = _attempt("alice", "a")
    receipts = [
        _receipt(a, verdict, None, i)
        for i, verdict in enumerate(
            [Verdict.FAIL, Verdict.ERROR, Verdict.TIMEOUT, Verdict.REJECTED_HOSTILE]
        )
    ]
    snap = compute_frontier(problem, [a], receipts)
    assert snap.best_metric == 3.0
    assert snap.best_attempt_id is None
    assert snap.passed_attempts == 0
    assert snap.frontier_history == ()
    empty = compute_frontier(problem, [], [])
    assert empty.credits == ()
    assert empty.total_attempts == 0


def test_failed_receipts_with_better_metric_earn_nothing() -> None:
    problem = _problem(baseline=10.0)
    a = _attempt("mallory", "a")
    snap = compute_frontier(problem, [a], [_receipt(a, Verdict.FAIL, 0.0, 1)])
    assert snap.best_metric == 10.0
    assert snap.credits[0].total_marginal_delta == 0.0


def test_receipt_replay_counts_only_earliest_pass_per_attempt() -> None:
    problem = _problem(baseline=10.0)
    a = _attempt("alice", "a")
    b = _attempt("bob", "b")
    first = _receipt(a, Verdict.PASS, 8.0, 1)
    replays = [_receipt(a, Verdict.PASS, 1.0, 10 + i, nonce=f"r{i}") for i in range(5)]
    receipts = [*replays, _receipt(b, Verdict.PASS, 6.0, 5), first]
    snap = compute_frontier(problem, [a, b], receipts)
    assert [e.receipt_id for e in snap.frontier_history] == [
        first.receipt_id,
        receipts[5].receipt_id,
    ]
    assert snap.best_metric == 6.0
    credits = {cr.contributor_id: cr for cr in snap.credits}
    assert credits["alice"].total_marginal_delta == 2.0
    assert credits["alice"].passed_attempts == 1
    assert snap.passed_attempts == 2


def test_earlier_fail_does_not_block_later_pass() -> None:
    problem = _problem(baseline=10.0)
    a = _attempt("alice", "a")
    receipts = [_receipt(a, Verdict.ERROR, None, 1), _receipt(a, Verdict.PASS, 9.0, 2)]
    snap = compute_frontier(problem, [a], receipts)
    assert snap.best_metric == 9.0


def test_duplicate_metric_from_sybil_earns_zero() -> None:
    problem = _problem(baseline=10.0)
    honest = _attempt("alice", "a")
    sybils = [_attempt(f"sybil-{i}", "copy") for i in range(10)]
    receipts = [_receipt(honest, Verdict.PASS, 5.0, 1)]
    receipts += [_receipt(s, Verdict.PASS, 5.0, 2 + i) for i, s in enumerate(sybils)]
    snap = compute_frontier(problem, [honest, *sybils], receipts)
    assert len(snap.frontier_history) == 1
    for credit in snap.credits:
        expected = 5.0 if credit.contributor_id == "alice" else 0.0
        assert credit.total_marginal_delta == expected


def test_tie_on_verified_at_breaks_by_receipt_id() -> None:
    problem = _problem(baseline=10.0)
    a = _attempt("alice", "a")
    b = _attempt("bob", "b")
    ra = _receipt(a, Verdict.PASS, 5.0, 1)
    rb = _receipt(b, Verdict.PASS, 5.0, 1)
    winner = min((ra, rb), key=lambda r: r.receipt_id)
    snap = compute_frontier(problem, [a, b], [ra, rb])
    assert [e.receipt_id for e in snap.frontier_history] == [winner.receipt_id]
    assert compute_frontier(problem, [b, a], [rb, ra]) == snap


def test_replay_order_uses_utc_instant_across_dst_fold(tmp_path: Path) -> None:
    # 2026-11-01 01:30 happens twice in America/New_York: fold=0 is EDT
    # (05:30 UTC), fold=1 is EST (06:30 UTC). Same-zone comparison ignores fold
    # and sees a tie, so the receipt_id tie-break would pick the wrong winner.
    ny = ZoneInfo("America/New_York")
    early_wall = datetime(2026, 11, 1, 1, 30, tzinfo=ny, fold=0)
    late_wall = datetime(2026, 11, 1, 1, 30, tzinfo=ny, fold=1)
    assert early_wall == late_wall  # wall-time equality inside one ZoneInfo
    assert early_wall.astimezone(UTC) < late_wall.astimezone(UTC)

    problem = _problem(baseline=10.0)
    a = _attempt("alice", "a")
    b = _attempt("bob", "b")
    ra = _receipt(a, Verdict.PASS, 5.0, 0)
    rb = _receipt(b, Verdict.PASS, 5.0, 0)
    # Give the true-earlier instant to the receipt with the larger receipt_id.
    first, second = sorted((ra, rb), key=lambda r: r.receipt_id, reverse=True)
    first = first.model_copy(update={"verified_at": early_wall})
    second = second.model_copy(update={"verified_at": late_wall})
    assert first.receipt_id > second.receipt_id

    in_memory = compute_frontier(problem, [a, b], [first, second])
    assert [e.receipt_id for e in in_memory.frontier_history] == [first.receipt_id]
    assert compute_frontier(problem, [b, a], [second, first]) == in_memory

    store = LedgerStore(tmp_path, verify_content_ids=True)
    store.save_problem(problem)
    for attempt in (a, b):
        store.save_attempt(attempt)
    for receipt in (first, second):
        store.save_receipt(receipt)
    stored = store.list_receipts(problem_id=problem.problem_id)
    assert all(r.verified_at.utcoffset() == timedelta(0) for r in stored)
    round_tripped = compute_frontier(
        store.load_problem(problem.problem_id),
        store.list_attempts(problem.problem_id),
        stored,
    )
    assert round_tripped == in_memory
    assert round_tripped.frontier_history[0].verified_at == early_wall.astimezone(UTC)


def test_frontier_ignores_foreign_and_orphan_records() -> None:
    problem = _problem(baseline=10.0)
    a = _attempt("alice", "a")
    foreign = _attempt("bob", "b", problem_id="other-problem")
    orphan = _attempt("carol", "c")  # receipt exists but attempt is not supplied
    receipts = [
        _receipt(a, Verdict.PASS, 9.0, 1),
        _receipt(foreign, Verdict.PASS, 0.0, 2),
        _receipt(orphan, Verdict.PASS, 0.0, 3),
    ]
    snap = compute_frontier(problem, [a, foreign], receipts)
    assert snap.best_metric == 9.0
    assert snap.total_attempts == 1
    assert [c.contributor_id for c in snap.credits] == ["alice"]


def test_frontier_rejects_conflicting_duplicate_records() -> None:
    problem = _problem()
    a = _attempt("alice", "a")
    r = _receipt(a, Verdict.PASS, 9.0, 1)
    snap = compute_frontier(problem, [a, a], [r, r])
    assert snap.total_attempts == 1
    with pytest.raises(LedgerIntegrityError):
        compute_frontier(problem, [a, a.model_copy(update={"contributor_id": "mallory"})], [r])
    with pytest.raises(LedgerIntegrityError):
        compute_frontier(problem, [a], [r, r.model_copy(update={"metric_value": 0.0})])


def test_frontier_rejects_non_finite_baseline() -> None:
    problem = _problem(baseline=math.inf)
    with pytest.raises(ValueError, match="finite"):
        compute_frontier(problem, [], [])


def test_frontier_skips_non_finite_pass_metrics() -> None:
    problem = _problem(baseline=10.0)
    a = _attempt("alice", "a")
    b = _attempt("bob", "b")
    poisoned = _receipt(a, Verdict.PASS, 1.0, 1).model_copy(update={"metric_value": -math.inf})
    receipts = [poisoned, _receipt(b, Verdict.PASS, 9.0, 2)]
    snap = compute_frontier(problem, [a, b], receipts)
    assert snap.best_metric == 9.0
    assert snap.passed_attempts == 1


def test_frontier_trust_filters_precede_first_pass_selection() -> None:
    problem = _problem(baseline=10.0)
    alice, bob = _attempt("alice", "a"), _attempt("bob", "b")
    attempts = [alice, bob]
    accepted = {"sandbox_kind": SandboxKind.OPENSWARM_FIRECRACKER, "security_acceptance": True}
    limited = _receipt(alice, Verdict.PASS, 2.0, 1).model_copy(
        update={**accepted, "evidence_level": EvidenceLevel.LIMITED}
    )
    dev = _receipt(bob, Verdict.PASS, 1.0, 2)
    oracle = sign_receipt(
        _receipt(bob, Verdict.PASS, 6.0, 3).model_copy(
            update={**accepted, "evidence_level": EvidenceLevel.VERIFIED_ORACLE}
        ),
        problem,
        bob,
        hostile=(REJECT_CMD,),
    )
    receipts = [limited, dev, oracle]
    assert compute_frontier(problem, attempts, receipts).best_metric == 1.0
    secure = compute_frontier(problem, attempts, receipts, require_security_acceptance=True)
    assert secure.best_metric == 2.0 and secure.passed_attempts == 2
    evidence = compute_frontier(
        problem, attempts, receipts, min_evidence_level=EvidenceLevel.VERIFIED_ORACLE
    )
    assert evidence.total_attempts == 2 and evidence.passed_attempts == 1
    assert evidence.credits[0].total_marginal_delta == 0.0
    assert evidence.credits[1].total_marginal_delta == 4.0
    assert [e.receipt_id for e in evidence.frontier_history] == [oracle.receipt_id]
    assert (
        verify_frontier_determinism(
            problem,
            attempts,
            receipts,
            require_security_acceptance=True,
            min_evidence_level=EvidenceLevel.VERIFIED_ORACLE,
        )
        == evidence
    )

    # A filtered record cannot conceal a conflicting receipt ID.
    conflict = limited.model_copy(update={"receipt_id": oracle.receipt_id})
    with pytest.raises(LedgerIntegrityError):
        compute_frontier(
            problem, attempts, [conflict, oracle], min_evidence_level=EvidenceLevel.VERIFIED_ORACLE
        )


HIGH_LEVELS = [EvidenceLevel.REPLICATED, EvidenceLevel.VERIFIED_ORACLE]


@pytest.mark.parametrize("level", HIGH_LEVELS)
def test_frontier_counts_a_high_level_only_with_proof(level: EvidenceLevel) -> None:
    problem = _problem(baseline=10.0)
    alice = _attempt("alice", "a", patch="a")
    limited = EvidenceLevel.LIMITED
    draft = _receipt(alice, Verdict.PASS, 5.0, 1).model_copy(
        update={
            "sandbox_kind": SandboxKind.OPENSWARM_FIRECRACKER,
            "security_acceptance": True,
            "evidence_level": level,
        }
    )
    good = sign_receipt(draft, problem, alice, hostile=(REJECT_CMD,))
    low = sign_receipt(
        draft.model_copy(update={"evidence_level": limited}), problem, alice, hostile=()
    )
    # name: receipt, level it counts as, or None if its proof is broken
    cases: list[tuple[VerificationReceipt, EvidenceLevel | None]] = [
        (good, level),
        (seal(draft), limited),
        (seal(low.model_copy(update={"evidence_level": level})), limited),
        (sign_receipt(draft, problem, alice, hostile=(REJECT_CMD,), legacy=True), None),
        (seal(good.model_copy(update={"signature_hex": "1" * 128})), None),
        (seal(good.model_copy(update={"hostile_attestations": None})), None),
    ]
    for receipt, proven in cases:
        stored = receipt.model_dump_json()
        # Without a floor every PASS still counts. Only its published label is lowered.
        for snap in (
            compute_frontier(problem, [alice], [receipt]),
            verify_frontier_determinism(problem, [alice], [receipt]),
        ):
            assert snap.best_metric == 5.0 and snap.passed_attempts == 1
            assert [e.evidence_level for e in snap.frontier_history] == [proven or limited]
        for floor in (EvidenceLevel.EXPLORATORY, limited, *HIGH_LEVELS):
            snap = compute_frontier(problem, [alice], [receipt], min_evidence_level=floor)
            counted = proven is not None and proven >= floor
            assert snap.passed_attempts == counted
            assert snap.best_metric == (5.0 if counted else 10.0)
        assert receipt.model_dump_json() == stored


def test_unproven_pass_does_not_displace_a_later_proven_one() -> None:
    problem = _problem(baseline=10.0)
    alice = _attempt("alice", "a", patch="a")
    level = EvidenceLevel.VERIFIED_ORACLE
    jailed = {
        "sandbox_kind": SandboxKind.OPENSWARM_FIRECRACKER,
        "security_acceptance": True,
        "evidence_level": level,
    }
    early = seal(_receipt(alice, Verdict.PASS, 1.0, 1).model_copy(update=jailed))
    later = sign_receipt(
        _receipt(alice, Verdict.PASS, 6.0, 2).model_copy(update=jailed),
        problem,
        alice,
        hostile=(REJECT_CMD,),
    )
    snap = verify_frontier_determinism(problem, [alice], [early, later], min_evidence_level=level)
    assert snap.best_metric == 6.0
    assert [e.receipt_id for e in snap.frontier_history] == [later.receipt_id]


@pytest.mark.parametrize("level", [EvidenceLevel.LIMITED, *HIGH_LEVELS])
@pytest.mark.parametrize("moved", ["command", "patch", "receipt_base", "problem_base"])
def test_proof_for_something_else_meets_no_floor(level: EvidenceLevel, moved: str) -> None:
    problem = _problem(baseline=10.0)
    alice = _attempt("alice", "a", patch="a")
    signed_problem, signed_attempt = problem, alice
    update: dict[str, object] = {
        "sandbox_kind": SandboxKind.OPENSWARM_FIRECRACKER,
        "security_acceptance": True,
        "evidence_level": level,
    }
    if moved == "command":
        verifier = problem.verifier.model_copy(update={"command": ("python3", "old.py")})
        signed_problem = problem.model_copy(update={"verifier": verifier})
    elif moved == "patch":
        signed_attempt = alice.model_copy(update={"patch_diff": "b"})
    elif moved == "receipt_base":
        update["replayed_from_base_sha"] = "f" * 40
    else:
        problem = problem.model_copy(update={"base_sha": "f" * 40})
    draft = _receipt(alice, Verdict.PASS, 5.0, 1).model_copy(update=update)
    early = sign_receipt(draft, signed_problem, signed_attempt, hostile=(REJECT_CMD,))
    # Without a floor the winner stays. Only the label in the history is lowered.
    snap = verify_frontier_determinism(problem, [alice], [early])
    assert (snap.best_metric, snap.passed_attempts) == (5.0, 1)
    assert [e.evidence_level for e in snap.frontier_history] == [EvidenceLevel.LIMITED]
    for floor in (EvidenceLevel.LIMITED, level):
        snap = compute_frontier(problem, [alice], [early], min_evidence_level=floor)
        assert (snap.best_metric, snap.passed_attempts) == (10.0, 0)
    if moved == "problem_base":
        return  # The attempt itself is for the old revision, so no receipt for it can match.
    later = sign_receipt(
        _receipt(alice, Verdict.PASS, 6.0, 2).model_copy(
            update={**update, "replayed_from_base_sha": BASE_SHA}
        ),
        problem,
        alice,
        hostile=(REJECT_CMD,),
    )
    snap = verify_frontier_determinism(problem, [alice], [early, later], min_evidence_level=level)
    assert [(e.receipt_id, e.evidence_level) for e in snap.frontier_history] == [
        (later.receipt_id, level)
    ]


def _with_base[M: (ProblemSpec, Attempt, VerificationReceipt)](record: M, base: object) -> M:
    """``record`` on another base, past the checks of the model."""
    name = "replayed_from_base_sha" if isinstance(record, VerificationReceipt) else "base_sha"
    fields: dict[str, Any] = {**dict(record), name: base}
    return type(record).model_construct(None, **fields)


@pytest.mark.parametrize("level", [EvidenceLevel.LIMITED, *HIGH_LEVELS])
@pytest.mark.parametrize("base", [" " * 7, "", None])
def test_a_blank_base_proves_nothing(level: EvidenceLevel, base: str | None) -> None:
    problem = _with_base(_problem(baseline=10.0), base)
    alice = _with_base(_attempt("alice", "a", patch="a"), base)
    draft = _receipt(alice, Verdict.PASS, 5.0, 1).model_copy(
        update={
            "sandbox_kind": SandboxKind.OPENSWARM_FIRECRACKER,
            "security_acceptance": True,
            "evidence_level": level,
        }
    )
    draft = _with_base(draft, base)
    if base:  # Seven spaces are long enough for the models themselves.
        for record in (problem, alice, draft):
            assert type(record).model_validate(record.model_dump()) == record
    for receipt in (draft, sign_receipt(draft, problem, alice, hostile=(REJECT_CMD,))):
        snap = compute_frontier(problem, [alice], [receipt])
        assert (snap.best_metric, snap.passed_attempts) == (5.0, 1)
        assert [e.evidence_level for e in snap.frontier_history] == [EvidenceLevel.LIMITED]
        for floor in (EvidenceLevel.EXPLORATORY, level):
            snap = compute_frontier(problem, [alice], [receipt], min_evidence_level=floor)
            assert (snap.best_metric, snap.passed_attempts) == (10.0, 0)


@pytest.mark.parametrize("field", ["hostile_set_sha256", "hostile_attestations"])
def test_unsigned_receipt_with_a_hostile_field_is_not_a_plain_one(field: str) -> None:
    problem, alice = _problem(baseline=10.0), _attempt("alice", "a", patch="a")
    plain = _receipt(alice, Verdict.PASS, 5.0, 1).model_copy(
        update={"evidence_level": EvidenceLevel.LIMITED}
    )
    signed = sign_receipt(plain, problem, alice, hostile=(REJECT_CMD,))
    stray = plain.model_copy(update={field: getattr(signed, field)})
    assert (stray.patch_sha256, stray.command_sha256, stray.signature_hex) == (None, None, None)
    for receipt, passed in ((plain, 1), (stray, 0)):
        snap = compute_frontier(
            problem, [alice], [receipt], min_evidence_level=EvidenceLevel.LIMITED
        )
        assert snap.passed_attempts == passed


def test_level_decision_is_not_a_public_option() -> None:
    options = inspect.signature(compute_frontier).parameters
    assert not [name for name in options if name.startswith("_")]


def test_determinism_check_verifies_each_receipt_once(monkeypatch: pytest.MonkeyPatch) -> None:
    problem = _problem(baseline=10.0)
    attempts = [_attempt("alice", f"h{i}") for i in range(6)]
    receipts = [_receipt(a, Verdict.PASS, float(9 - i), i) for i, a in enumerate(attempts)]
    seen: list[str] = []

    def count(receipt: VerificationReceipt) -> bool:
        seen.append(receipt.receipt_id)
        return True

    monkeypatch.setattr(frontier_module, "receipt_evidence_supported", count)
    for floor in (None, EvidenceLevel.LIMITED):
        seen.clear()
        verify_frontier_determinism(problem, attempts, receipts, min_evidence_level=floor)
        assert sorted(seen) == sorted(r.receipt_id for r in receipts)


def test_verify_frontier_determinism() -> None:
    problem = _problem(baseline=10.0)
    attempts = [_attempt(f"c{i % 3}", f"h{i}") for i in range(12)]
    receipts = [
        _receipt(
            a, Verdict.PASS if i % 4 else Verdict.FAIL, float(10 - i) if i % 4 else None, i % 5
        )
        for i, a in enumerate(attempts)
    ]
    snap = verify_frontier_determinism(problem, attempts, receipts, permutations=16, seed=7)
    assert snap == compute_frontier(problem, attempts, receipts)
    with pytest.raises(ValueError):
        verify_frontier_determinism(problem, attempts, receipts, permutations=-1)


def test_verify_frontier_determinism_detects_order_dependence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    problem = _problem(baseline=10.0)
    a = _attempt("alice", "a")
    b = _attempt("bob", "b")
    receipts = [_receipt(a, Verdict.PASS, 8.0, 1), _receipt(b, Verdict.PASS, 6.0, 2)]
    real = frontier_module._replay

    def order_dependent(
        p: ProblemSpec, attempts: list[Attempt], rs: list[VerificationReceipt], *rest: Any, **f: Any
    ) -> object:
        snap = real(p, attempts, rs, *rest, **f)
        return snap.model_copy(update={"best_attempt_id": attempts[0].attempt_id})

    monkeypatch.setattr(frontier_module, "_replay", order_dependent)
    with pytest.raises(FrontierDeterminismError):
        frontier_module.verify_frontier_determinism(problem, [a, b], receipts)


# Schemas ---------------------------------------------------------------------


def test_export_json_schemas() -> None:
    schemas = export_json_schemas()
    assert list(schemas) == sorted(
        [
            "Attempt",
            "BoardTask",
            "FrontierSnapshot",
            "ProblemSpec",
            "TrajectoryRecord",
            "VerificationReceipt",
        ]
    )
    assert len(CORE_CONTRACT_MODELS) == len(schemas)
    for name, schema in schemas.items():
        assert schema["title"] == name
        assert schema["type"] == "object"
        assert schema.get("additionalProperties") is False
        json.dumps(schema)
    receipt_props = schemas["VerificationReceipt"]["properties"]
    assert isinstance(receipt_props, dict)
    assert "security_acceptance" in receipt_props
    assert export_json_schemas() == schemas
