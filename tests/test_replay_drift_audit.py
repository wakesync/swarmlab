"""Synthetic signed Witness evidence using the ledger writer and contract signer."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest

from swarmlab.cluster import ed25519
from swarmlab.cluster import replay_drift_audit as drift
from swarmlab.cluster.replay_drift_audit import MAX_BYTES, Limits, Report, audit
from swarmlab.contracts import (
    Attempt,
    EvidenceLevel,
    LedgerStore,
    MetricDirection,
    ModelInfo,
    ProblemSpec,
    SandboxKind,
    Verdict,
    VerificationReceipt,
    VerifierSpec,
)
from swarmlab.contracts.hashing import sha256_text
from witness_signing import REJECT_CMD, WITNESS_KEY, seal, sign_receipt

OTHER = ed25519.keypair_from_seed(bytes(range(32)))
PINS = {"one": WITNESS_KEY.public_key_hex, "two": OTHER.public_key_hex}
NOW = datetime(2026, 1, 1, tzinfo=UTC)
PACK = "private-label```\x1b[0m"


def _receipt(
    index: int = 1,
    *,
    daemon: str = "one",
    task: str = "private-task",
    patch: str = "private-patch",
    command: str = "verify",
    base: str = "a" * 40,
    env: str = "e" * 64,
    score: float | None = 1.0,
    secure: bool = True,
    run: str | None = None,
    verdict: Verdict = Verdict.PASS,
    wall: float | None = None,
    samples: tuple[float, ...] | None = None,
    nonce: str | None = None,
    hostile: tuple[str, ...] = (),
    level: EvidenceLevel = EvidenceLevel.UNTESTED,
    legacy: bool = False,
) -> VerificationReceipt:
    problem = ProblemSpec(
        problem_id=task,
        title="test",
        description="test",
        repo_url="test",
        base_sha=base,
        verifier=VerifierSpec(
            command=(command,), metric_key="score", direction=MetricDirection.MAXIMIZE
        ),
    )
    attempt = Attempt(
        attempt_id="a" * 64,
        problem_id=task,
        base_sha=base,
        contributor_id="test",
        model=ModelInfo(family="test", model_name="test"),
        hypothesis="test",
        patch_diff=patch,
        created_at=NOW,
    )
    draft = VerificationReceipt(
        receipt_id="0" * 64,
        attempt_id=attempt.attempt_id,
        problem_id=task,
        verdict=verdict,
        metric_value=score,
        evidence_level=level,
        metrics={} if wall is None else {"verify_wall_s": wall},
        sandbox_kind=SandboxKind.OPENSWARM_FIRECRACKER,
        security_acceptance=secure,
        stdout_sha256="1" * 64,
        stderr_sha256="2" * 64,
        duration_seconds=1.0,
        environment_digest=env,
        replayed_from_base_sha=base,
        verified_at=NOW,
        daemon_id=daemon,
        timing_samples_s=samples,
    )
    return sign_receipt(
        draft,
        problem,
        attempt,
        key=OTHER if daemon == "two" else WITNESS_KEY,
        nonce=nonce or f"{index:032d}",
        run_id=run or f"run-{index}",
        hostile=hostile,
        legacy=legacy,
    )


def _files(root: Path, *rows: VerificationReceipt) -> list[Path]:
    paths: list[Path] = []
    for index, row in enumerate(rows):
        path = root / f"{index}.json"
        path.write_bytes(LedgerStore.encode(row))
        paths.append(path)
    return paths


def _check(root: Path, *rows: VerificationReceipt, limits: Limits | None = None) -> Report:
    return audit(_files(root, *rows), pack_id=PACK, pins=PINS, limits=limits or Limits())


def test_multi_daemon_stability_and_canonical_output(tmp_path: Path) -> None:
    paths = _files(tmp_path, _receipt(samples=(1.0, 2.0, 3.0)), _receipt(2, daemon="two", wall=4.0))
    for name, ordered in [("first", paths), ("second", paths[::-1])]:
        out = tmp_path / name
        out.mkdir()
        report = audit(ordered, pack_id=PACK, pins=PINS)
        assert report.status == "PASS" and report.exit_code == 0
        assert report.groups[0].daemons == report.groups[0].signed_wall_count == 2
        assert "kernel version unavailable" in report.scope
        report.write(out)
        with pytest.raises(FileExistsError):
            report.write(out)
    for name in ("audit.md", "audit.json"):
        text = (tmp_path / "first" / name).read_text()
        assert text == (tmp_path / "second" / name).read_text()
        assert "private-" not in text and "\x1b" not in text and 'one"' not in text


@pytest.mark.parametrize("verdict", [Verdict.FAIL, Verdict.REJECTED_VACUOUS, Verdict.TIMEOUT])
def test_signed_outcome(tmp_path: Path, verdict: Verdict) -> None:
    report = _check(tmp_path, _receipt(), _receipt(2, verdict=verdict))
    assert report.exit_code == 1
    assert report.findings == (["TIMEOUT"] if verdict is Verdict.TIMEOUT else ["FLAKY_VERDICT"])


def test_unsigned_infrastructure_and_hostile_are_counted(tmp_path: Path) -> None:
    good = _receipt()
    rows = [
        seal(
            good.model_copy(
                update={
                    "verdict": v,
                    "signature_hex": None,
                    "signer_pubkey_hex": None,
                    "request_nonce": None,
                }
            )
        )
        for v in (Verdict.ERROR, Verdict.REJECTED_HOSTILE)
    ]
    report = _check(tmp_path, good, _receipt(2), *rows)
    assert report.unverified_verdicts == {"error": 1, "rejected_hostile": 1}
    assert report.findings == ["UNSIGNED_VERDICT"] and report.exit_code == 1
    assert report.groups[0].outcomes == {"pass": 2}


def test_signature_pinning_and_tampering(tmp_path: Path) -> None:
    good = _receipt()
    bad = seal(good.model_copy(update={"metric_value": 5.0}))
    unknown = _receipt(2, daemon="unknown")  # Known key under an unpinned identity.
    unsigned = seal(
        _receipt(3).model_copy(update={"signature_hex": None, "signer_pubkey_hex": None})
    )
    report = _check(tmp_path, bad, unknown, unsigned)
    assert report.findings == ["SIGNATURE_REFUSED"] and report.unverified_verdicts == {"pass": 3}
    assert not report.groups
    paths = _files(tmp_path, good)
    with pytest.raises(ValueError):
        audit(paths, pack_id=PACK, pins={})
    assert audit(paths, pack_id=PACK, pins={"one": OTHER.public_key_hex}).exit_code == 1


def test_signed_mutant_proof(tmp_path: Path) -> None:
    first = _receipt(hostile=("false",))
    second = _receipt(2, hostile=("false",))
    assert _check(tmp_path, first, second).exit_code == 0
    stripped = seal(second.model_copy(update={"hostile_attestations": None}))
    assert "SIGNATURE_REFUSED" in _check(tmp_path, first, stripped).findings
    assert "HOSTILE_SET_SKEW" in _check(tmp_path, first, _receipt(2)).findings


@pytest.mark.parametrize("level", [EvidenceLevel.REPLICATED, EvidenceLevel.VERIFIED_ORACLE])
def test_high_level_needs_current_pinned_proof(tmp_path: Path, level: EvidenceLevel) -> None:
    def proven(index: int, daemon: str = "one", legacy: bool = False) -> VerificationReceipt:
        return _receipt(index, daemon=daemon, hostile=(REJECT_CMD,), level=level, legacy=legacy)

    first, second = proven(1), proven(2)
    stable = _check(tmp_path, first, second)
    assert stable.exit_code == 0 and stable.groups[0].verified_rows == 2
    unsigned: dict[str, object] = {
        "signature_hex": None,
        "signer_pubkey_hex": None,
        "hostile_set_sha256": None,
        "hostile_attestations": None,
    }
    for bad in (
        seal(second.model_copy(update=unsigned)),
        proven(2, legacy=True),
        seal(_receipt(2).model_copy(update={"evidence_level": level})),
        seal(second.model_copy(update={"signature_hex": "1" * 128})),
        proven(2, daemon="unknown"),
    ):
        report = _check(tmp_path, first, bad)
        assert "SIGNATURE_REFUSED" in report.findings and report.exit_code == 1
        assert report.unverified_verdicts == {"pass": 1}
        assert [group.verified_rows for group in report.groups] == [1]


def test_grouping_and_replay_identity(tmp_path: Path) -> None:
    first = _receipt()
    report = _check(tmp_path, first, _receipt(2, task="different"), _receipt(3, patch="different"))
    assert len(report.groups) == 3 and report.exit_code == 3
    repeat = _check(tmp_path, first, first)
    assert repeat.groups[0].distinct_nonces == 1
    assert set(repeat.findings) == {
        "NOT_ENOUGH_REPLAYS",
        "DUPLICATE_DAEMON_RUN",
        "DUPLICATE_NONCE",
        "DUPLICATE_SIGNATURE",
        "DUPLICATE_UNSIGNED_RECEIPT_ID",
    }
    collision = _check(tmp_path, first, _receipt(2, nonce=first.request_nonce))
    assert "DUPLICATE_NONCE" in collision.findings
    forged = _receipt(2).model_copy(update={"receipt_id": first.receipt_id})
    assert "UNSIGNED_RECEIPT_ID_MISMATCH" in _check(tmp_path, first, forged).findings


def test_signed_bindings(tmp_path: Path) -> None:
    report = _check(
        tmp_path, _receipt(), _receipt(2, command="changed", base="b" * 40, env="d" * 64)
    )
    assert report.findings == ["BASE_MISMATCH", "COMMAND_MISMATCH", "ENVIRONMENT_SKEW"]


def test_variance_and_spread(tmp_path: Path) -> None:
    a, b = _receipt(score=-3.0), _receipt(2, score=-5.0)
    assert _check(tmp_path, a, b).findings == ["SCORE_SPREAD", "SCORE_VARIANCE"]
    assert _check(tmp_path, a, b, limits=Limits(0.5, 0.0625)).exit_code == 0
    assert _check(tmp_path, a, b, limits=Limits(0.5, 0.06)).findings == ["SCORE_VARIANCE"]
    assert _check(tmp_path, a, b, limits=Limits(0.49, 0.0625)).findings == ["SCORE_SPREAD"]
    assert _check(tmp_path, _receipt(score=0.0), _receipt(2, score=0.0)).exit_code == 0
    assert (
        _check(
            tmp_path, _receipt(score=-1e308), _receipt(2, score=1e308), limits=Limits(1e308, 1e308)
        ).exit_code
        == 1
    )


def test_unsigned_duration_never_clears_signed_drift(tmp_path: Path) -> None:
    a, b = _receipt(wall=1.0), _receipt(2, wall=3.0)
    assert _check(tmp_path, a, b).findings == ["SIGNED_WALL_OUTLIER"]
    late = b.model_copy(update={"duration_seconds": 10.0})
    assert _check(tmp_path, a, late).findings == [
        "SIGNED_WALL_OUTLIER",
        "UNSIGNED_DURATION_OUTLIER",
    ]
    assert _check(tmp_path, a, _receipt(2)).findings == ["WALL_COVERAGE_SKEW"]


@pytest.mark.parametrize(
    "bad",
    [
        b"NaN",
        b"Infinity",
        b"1e999",
        b"9" * 100,
        b"true",
        b'"1"',
        b"[" * 100000 + b"]" * 100000,
        b'1.0,"duration_seconds":1.0',
    ],
)
def test_strict_wire(tmp_path: Path, bad: bytes) -> None:
    (path,) = _files(tmp_path, _receipt())
    raw = path.read_bytes()
    path.write_bytes(raw.replace(b'"duration_seconds":1.0', b'"duration_seconds":' + bad))
    with pytest.raises(ValueError, match="invalid receipt"):
        audit([path], pack_id=PACK, pins=PINS)


def test_filesystem_boundaries(tmp_path: Path) -> None:
    (path,) = _files(tmp_path, _receipt())
    link = tmp_path / "link"
    link.symlink_to(path)
    parent = tmp_path / "parent"
    parent.symlink_to(tmp_path)
    fifo = tmp_path / "fifo"
    os.mkfifo(fifo)
    big = tmp_path / "big"
    big.write_bytes(path.read_bytes().ljust(MAX_BYTES + 1) + b"junk")
    for bad in (
        link,
        parent / path.name,
        fifo,
        big,
        tmp_path,
        tmp_path / ".." / tmp_path.name / path.name,
    ):
        with pytest.raises((OSError, ValueError)):
            audit([bad], pack_id=PACK, pins=PINS)
    report = audit([path], pack_id=PACK, pins=PINS)
    with pytest.raises(OSError):
        report.write(parent)
    (tmp_path / "audit.md").symlink_to(path)
    before = path.read_bytes()
    with pytest.raises(FileExistsError):
        report.write(tmp_path)
    assert path.read_bytes() == before
    assert not list(tmp_path.glob(".audit-*"))


def test_cli(tmp_path: Path) -> None:
    paths = _files(tmp_path, _receipt(), _receipt(2), _receipt(3, verdict=Verdict.FAIL))

    def run(name: str, *args: object) -> int:
        out = tmp_path / name
        out.mkdir()
        result = subprocess.run(
            [
                sys.executable,
                "scripts/audit_witness_drift.py",
                "--pack-id",
                PACK,
                "--pin",
                "one=" + PINS["one"],
                "--output-dir",
                str(out),
                *map(str, args),
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        assert (
            "private-" not in result.stderr + result.stdout and str(tmp_path) not in result.stderr
        )
        if result.returncode == 0:
            assert result.stdout == "PASS (stability only)\n"
        return result.returncode

    assert run("stable", *paths[:2]) == 0
    assert run("duplicate", "--pin", "one=" + PINS["one"], *paths[:2]) == 2
    assert run("flip", *paths) == 1
    assert json.loads((tmp_path / "flip" / "audit.json").read_text())["status"] == "DRIFT_DETECTED"
    assert run("single", paths[0]) == 3
    tampered = seal(_receipt(4).model_copy(update={"signature_hex": "0" * 128}))
    paths[2].write_bytes(LedgerStore.encode(tampered))
    assert run("tampered", *paths) == 1
    assert json.loads((tmp_path / "tampered" / "audit.json").read_text())["findings"] == [
        "SIGNATURE_REFUSED"
    ]
    assert run("empty") == 3
    assert run("absent", tmp_path / "private-missing") == 3
    assert run("limit", "--wall-ratio", "1e999") == 2
    assert run("invalid", "--private-\x1b") == 2


def test_report_binds_exact_evidence(tmp_path: Path) -> None:
    pairs = [
        [_receipt(i) for i in (1, 2)],
        [_receipt(i, command="true") for i in (1, 2)],
        [_receipt(i, base=PACK) for i in (1, 2)],
        [_receipt(i, env=PACK * 2) for i in (1, 2)],
        [_receipt(i, secure=False) for i in (1, 2)],
        [_receipt(i) for i in (7, 8)],
    ]
    outputs: set[str] = set()
    for index, pair in enumerate(pairs):
        report = _check(tmp_path, *pair)
        assert report.status == "PASS"
        group = report.groups[0]
        assert group.command_sha256 == [pair[0].command_sha256]
        assert group.replayed_from_base_sha_sha256 == [sha256_text(pair[0].replayed_from_base_sha)]
        assert group.environment_digest_sha256 == [sha256_text(pair[0].environment_digest)]
        assert group.security_acceptance == [pair[0].security_acceptance]
        assert group.signature_sha256 == sorted(
            hashlib.sha256(bytes.fromhex(r.signature_hex or "")).hexdigest() for r in pair
        )
        out = tmp_path / str(index)
        out.mkdir()
        report.write(out)
        data = (out / "audit.json").read_text()
        assert "private-label" not in data and data not in outputs
        outputs.add(data)
        assert sha256_text(data) in (out / "audit.md").read_text()


def test_stable_fail_and_score_coverage(tmp_path: Path) -> None:
    first = _receipt(verdict=Verdict.FAIL, score=None)
    report = _check(tmp_path, first, _receipt(2, verdict=Verdict.FAIL, score=None))
    assert report.status == "PASS" and report.groups[0].consistent_outcome == "fail"
    report.write(tmp_path)
    assert "PASS (stability only)" in (tmp_path / "audit.md").read_text()
    assert _check(tmp_path, first, _receipt(2, verdict=Verdict.FAIL)).findings == [
        "SCORE_COVERAGE_SKEW"
    ]
    assert _check(tmp_path, _receipt(), _receipt(2, secure=False)).findings == [
        "SECURITY_ACCEPTANCE_SKEW"
    ]
    for wall in (0.0, -1.0):
        assert _check(tmp_path, _receipt(wall=wall), _receipt(2, wall=wall)).findings == [
            "SIGNED_WALL_OUTLIER"
        ]


def test_run_identity_and_group_order(tmp_path: Path) -> None:
    first = _receipt()
    assert _check(tmp_path, first, _receipt(2, run=first.run_id)).findings == [
        "DUPLICATE_DAEMON_RUN"
    ]
    assert _check(tmp_path, first, _receipt(2, daemon="two", run=first.run_id)).exit_code == 0
    rows = [first, _receipt(2, patch="other"), _receipt(3, task="another")]
    assert _check(tmp_path, *rows) == _check(tmp_path, *reversed(rows))


def test_budgets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    paths = _files(tmp_path, _receipt(), _receipt(2))
    with pytest.raises(ValueError, match="configuration"):
        audit([paths[0]] * (drift.MAX_RECEIPTS + 1), pack_id=PACK, pins=PINS)
    monkeypatch.setattr(drift, "MAX_BATCH_BYTES", sum(p.stat().st_size for p in paths) - 1)
    with pytest.raises(ValueError, match="budget"):
        audit(paths, pack_id=PACK, pins=PINS)
    paths[0].write_bytes(paths[0].read_bytes().ljust(MAX_BYTES + 1))
    monkeypatch.undo()
    with pytest.raises(ValueError, match="budget"):
        audit(paths, pack_id=PACK, pins=PINS)


def test_json_failure_never_publishes_markdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    report = _check(tmp_path, _receipt(), _receipt(2))
    publish = drift._publish

    def fail_json(parent: int, name: str, data: bytes) -> None:
        if name == "audit.json":
            raise OSError("publication failed")
        publish(parent, name, data)

    monkeypatch.setattr(drift, "_publish", fail_json)
    with pytest.raises(OSError):
        report.write(tmp_path)
    assert not (tmp_path / "audit.md").exists()
