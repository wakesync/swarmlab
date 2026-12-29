"""Real core receipts and Ed25519 signatures; the v1 writer here is test-only."""

from __future__ import annotations

import hashlib
import json
import os
import runpy
import socket
import stat
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import patch
from uuid import UUID

import pytest

from swarmlab.adapters._flashprove_verifier import parse_verifier_stdout
from swarmlab.cluster.ed25519 import Ed25519KeyPair, keypair_from_seed
from swarmlab.contracts import (
    Attempt,
    EvidenceLevel,
    MetricDirection,
    ModelInfo,
    ProblemSpec,
    SandboxKind,
    Verdict,
    VerificationReceipt,
    VerifierSpec,
    canonical_json_bytes,
    compute_attempt_id,
)
from swarmlab.contracts.models import (
    HostileAttestation,
    HostTelemetry,
    hostile_set_digest,
    signed_outcome_for,
    witness_receipt_signing_payload,
)
from swarmlab.mcp.receipts import McpReceipt, seal_receipt, verify_receipt
from swarmlab.sandbox.witness import _metrics
from swarmlab.telemetry.arena_board_verifier import (
    MAX_BYTES,
    MAX_ENTRIES,
    Pin,
    Refused,
    verify_board,
)
from witness_signing import seal, sign_receipt

type Obj = dict[str, Any]
ROOT = Path(__file__).resolve().parents[1]
PACK = ROOT / "problems/yukon-commit-golf"
PIN = Pin(
    pack_id=PACK.name,
    problem_id="yukon-commit-golf",
    pack_sha256=hashlib.sha256((PACK / "manifest.json").read_bytes()).hexdigest(),
    lock_sha256=hashlib.sha256((PACK / "lock.json").read_bytes()).hexdigest(),
    direction=MetricDirection.MINIMIZE,
)
KEY = keypair_from_seed(bytes(range(32)))
NOW = 1800000000
MARK = "SecretCanary493"


def _sign_snapshot(obj: Obj) -> bytes:
    body = obj.copy()
    body.pop("signature_hex", None)
    body["entries"] = sorted(body["entries"], key=lambda item: item["receipt"]["receipt_id"])
    message = b"swarmlab:arena-snapshot:v1\0" + canonical_json_bytes(body)
    obj["signature_hex"] = KEY.sign(message).hex()
    return message


def _entry(
    i: int = 1,
    metric: float = 7.5,
    pin: Pin = PIN,
    metrics: dict[str, float] | None = None,
    *,
    key: Ed25519KeyPair = KEY,
    hostile: tuple[str, ...] = ("false",),
    level: EvidenceLevel = EvidenceLevel.VERIFIED_ORACLE,
    nonce: str | None = None,
    run_id: str | None = None,
    diff: str | None = None,
) -> Obj:
    problem = ProblemSpec(
        problem_id=pin.problem_id,
        title="fixture",
        description="fixture",
        repo_url="fixture",
        base_sha="4" * 40,
        verifier=VerifierSpec(
            command=("verify",), metric_key="verify_wall_s", direction=pin.direction
        ),
    )
    attempt = Attempt(
        attempt_id="0" * 64,
        problem_id=pin.problem_id,
        base_sha=problem.base_sha,
        contributor_id=f"Player-{i}",
        model=ModelInfo(family="fixture", model_name="test"),
        hypothesis=MARK,
        patch_diff=diff or f"test patch {i}",
        created_at=datetime.fromtimestamp(NOW - 10, UTC),
    )
    attempt = attempt.model_copy(update={"attempt_id": compute_attempt_id(attempt)})
    receipt = VerificationReceipt(
        receipt_id="0" * 64,
        attempt_id=attempt.attempt_id,
        problem_id=pin.problem_id,
        verdict=Verdict.PASS,
        metric_value=metric,
        metrics=metrics if metrics is not None else {MARK: 1.0},
        evidence_level=level,
        sandbox_kind=SandboxKind.OPENSWARM_FIRECRACKER,
        security_acceptance=True,
        stdout_sha256="1" * 64,
        stderr_sha256="2" * 64,
        duration_seconds=1.5,
        host_telemetry=HostTelemetry(anomalies=(MARK,)),
        environment_digest="3" * 64,
        replayed_from_base_sha="4" * 40,
        verified_at=datetime.fromtimestamp(NOW - 5, UTC),
    )
    # The shared signer chooses UUIDs for mutant nonces; keep fixtures reproducible.
    with patch("witness_signing.uuid.uuid4", return_value=UUID(int=10000 + i)):
        signed = sign_receipt(
            receipt,
            problem,
            attempt,
            key=key,
            nonce=nonce or f"{i:032x}",
            run_id=run_id or f"run-{i}",
            hostile=hostile,
        )
    core = signed.model_dump(mode="json")
    obj: Obj = dict(
        track="open_arena",
        pack_id=pin.pack_id,
        pack_sha256=pin.pack_sha256,
        lock_sha256=pin.lock_sha256,
        direction=pin.direction.value,
        contributor=f"Player-{i}",
        receipt=core,
    )
    return obj


def _reseal(entry: Obj) -> None:
    receipt = VerificationReceipt.model_validate(entry["receipt"])
    entry["receipt"] = seal(receipt).model_dump(mode="json")


def _snapshot(*entries: Obj) -> Obj:
    obj: Obj = dict(version="arena-snapshot-v1", snapshot_time=NOW, entries=list(entries))
    _sign_snapshot(obj)
    return obj


def _check(
    obj: Obj,
    keys: tuple[bytes, ...] = (KEY.public_key,),
    pins: tuple[Pin, ...] = (PIN,),
    minimum: int = 0,
    floor: EvidenceLevel = EvidenceLevel.VERIFIED_ORACLE,
) -> bytes:
    return verify_board(
        json.dumps(obj).encode(),
        trusted_keys=keys,
        pins=pins,
        evidence_floor=floor,
        minimum_time=minimum,
    )


def test_public_bytes_and_ranks() -> None:
    other = PIN.model_copy(update={"pack_id": "second", "direction": MetricDirection.MAXIMIZE})
    obj = _snapshot(
        _entry(1, 9), _entry(2, 5), _entry(3, 5), _entry(4, 1, other), _entry(5, 8, other)
    )
    digest = hashlib.sha256(_sign_snapshot(obj)).hexdigest()
    data = _check(obj, pins=(PIN, other), minimum=NOW)
    obj["entries"].reverse()
    assert data == _check(obj, pins=(PIN, other))
    assert MARK.encode() not in data
    result = json.loads(data)
    rows = result.pop("rows")
    assert result == dict(
        version="arena-board-v1", snapshot_time=NOW, snapshot_sha256=digest, count=5
    )
    assert [(r["metric"], r["rank"]) for r in rows] == [(8, 1), (1, 2), (5, 1), (5, 1), (9, 3)]
    assert rows[2]["receipt_id"] < rows[3]["receipt_id"]
    assert all(
        set(r)
        == {"pack_id", "problem_id", "metric", "direction", "contributor", "receipt_id", "rank"}
        for r in rows
    )
    assert rows[0]["contributor"] == "Player-5"


@pytest.mark.parametrize(
    "field",
    [
        "track",
        "pack_id",
        "pack_sha256",
        "lock_sha256",
        "direction",
        "contributor",
        *["receipt." + name for name in VerificationReceipt.model_fields],
    ],
)
def test_tamper_signed_snapshot(field: str) -> None:
    entry = _entry()
    obj = _snapshot(entry)
    target = entry["receipt"] if "." in field else entry
    name = field.split(".")[-1]
    replacements: Obj = dict(
        contributor="Other",
        direction="maximize",
        metric_value=8.0,
        duration_seconds=2.0,
        security_acceptance=False,
        verdict="fail",
        evidence_level=3,
        host_telemetry=None,
        metrics={},
        verified_at="2026-01-01T00:00:00Z",
        signature_hex="0" * 128,
        **{
            k: "a" * 64
            for k in (
                "pack_sha256",
                "lock_sha256",
                "receipt_id",
                "attempt_id",
                "stdout_sha256",
                "stderr_sha256",
                "environment_digest",
            )
        },
    )
    target[name] = replacements.get(name, MARK)
    with pytest.raises(Refused, match=r"entry [01]:") as exc:
        _check(obj)
    assert MARK not in str(exc.value)


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("pack_id", "other", "not pinned"),
        ("pack_sha256", "0" * 64, "not pinned"),
        ("lock_sha256", "0" * 64, "not pinned"),
        ("direction", "maximize", "not pinned"),
        ("problem_id", "other", "not pinned"),
        ("receipt_id", "0" * 64, "ID mismatch"),
        ("security_acceptance", False, "ineligible"),
        ("verdict", "fail", "ineligible"),
        ("evidence_level", 3, "ineligible"),
        ("metric_value", 8.5, "ID mismatch"),
        ("security_acceptance", "true", "invalid data"),
        ("metric_value", True, "invalid data"),
        ("contributor", "<img>", "invalid data"),
        ("contributor", "[x](url)", "invalid data"),
        ("contributor", "x" * 33, "invalid data"),
    ],
)
def test_signed_but_ineligible(field: str, value: object, reason: str) -> None:
    entry = _entry()
    target = entry if field in entry else entry["receipt"]
    target[field] = value
    with pytest.raises(Refused, match=reason):
        _check(_snapshot(entry))


@pytest.mark.parametrize(
    "marker",
    [
        "GyM",
        "HeLd-OuT",
        "held_out",
        "NEVER_train",
        "Closed_Model_Non_Gym",
        "Closed_Frontier_Quarantined",
        "quarantined",
        "myGym",
        "myHeldOut",
        "myHoldout",
        "myNeverTrain",
        "myClosedModelNonGym",
        "myClosedFrontierQuarantined",
        "my-closed-model-non-gym",
        "my-closed-frontier-quarantined",
        "\uff4d\uff59\uff27\uff59\uff4d",
        "\uff28\uff25\uff2c\uff24\uff3f\uff2f\uff35\uff34",
        "hold_out",
        "hold-out",
        "eval_only",
        "do_not_train",
    ],
)
@pytest.mark.parametrize("where", ["top", "nested", "key"])
def test_firewall(marker: str, where: str) -> None:
    entry = _entry()
    if where == "top":
        entry["contributor"] = marker + MARK
    elif where == "nested":
        entry["receipt"]["host_telemetry"]["anomalies"] = [marker + MARK]
    else:
        entry["receipt"]["metrics"][marker + MARK] = 1.0
    with pytest.raises(Refused, match="restricted marker") as exc:
        _check(_snapshot(entry))
    assert MARK not in str(exc.value)


def test_keys_replay_and_freshness() -> None:
    first = _entry()
    obj = _snapshot(first)
    wrong = keypair_from_seed(bytes(32)).public_key
    with pytest.raises(Refused, match="invalid policy"):
        _check(obj, ())
    with pytest.raises(Refused, match="invalid signature"):
        _check(obj, (wrong,))
    assert _check(obj, (wrong, KEY.public_key)) == _check(obj)
    with pytest.raises(Refused, match="duplicate pin"):
        _check(obj, pins=(PIN, PIN))
    with pytest.raises(Refused, match="stale"):
        _check(obj, minimum=NOW + 1)
    obj["snapshot_time"] += 1
    with pytest.raises(Refused, match="entry 0: invalid signature"):
        _check(obj)
    obj = _snapshot(first, _entry(2))
    obj["entries"].pop()
    with pytest.raises(Refused, match="entry 0: invalid signature"):
        _check(obj)
    for name in ("Player-1", "Other"):
        second = dict(first, contributor=name)
        with pytest.raises(Refused, match="entry 2: duplicate receipt"):
            _check(_snapshot(first, second))
    del first["receipt"]["signature_hex"]
    del first["receipt"]["signer_pubkey_hex"]
    _reseal(first)
    with pytest.raises(Refused, match="invalid Witness"):
        _check(_snapshot(first))
    first = _entry()
    first["public_key_hex"] = KEY.public_key.hex()
    with pytest.raises(Refused):
        _check(_snapshot(first), ())
    with pytest.raises(Refused):
        _check(_snapshot(first))


def _cli(src: Path, dst: Path, *extra: str) -> int:
    main = runpy.run_path(str(ROOT / "scripts/verify_arena_board_export.py"))["main"]
    return main(
        [
            "--snapshot",
            str(src),
            "--out",
            str(dst),
            "--key",
            KEY.public_key.hex(),
            "--allow",
            PIN.pack_id,
            PIN.problem_id,
            PIN.pack_sha256,
            PIN.lock_sha256,
            "minimize",
            "--evidence-floor",
            "4",
            *extra,
        ]
    )


def test_offline_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def blocked(*args: object, **kwargs: object) -> None:
        pytest.fail("network")

    monkeypatch.setattr(socket, "socket", blocked)
    src, dst = tmp_path / "input", tmp_path / "output"
    obj = _snapshot(_entry())
    src.write_bytes(canonical_json_bytes(obj))
    assert _cli(src, dst, "--key", MARK) == 2
    assert _cli(src, dst, "--minimum-time", str(NOW + 1)) == 3
    assert _cli(src, dst, "--maximum-time", str(NOW - 1)) == 3
    assert _cli(src, dst, "--minimum-time", str(NOW), "--maximum-time", str(NOW - 1)) == 2
    link = tmp_path / "link"
    link.symlink_to(src)
    assert _cli(link, dst) == 4
    assert _cli(src, link) == 4
    parent = tmp_path / "parent"
    parent.symlink_to(tmp_path, target_is_directory=True)
    assert _cli(parent / src.name, dst) == 4
    assert _cli(src, parent / dst.name) == 4
    assert not dst.exists()
    assert _cli(src, dst, "--maximum-time", str(NOW)) == 0
    assert stat.S_IMODE(dst.stat().st_mode) == 0o644
    assert dst.read_bytes() == _check(obj)
    src.write_bytes(canonical_json_bytes(_snapshot(_entry(2))))
    assert _cli(src, dst) == 4
    assert dst.read_bytes() == _check(obj)
    assert MARK not in capsys.readouterr().err
    assert not list(tmp_path.glob(".arena-*"))


def test_malformed_no_partial_output(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    src, dst = tmp_path / "input", tmp_path / "output"
    obj = _snapshot(_entry(), _entry(2))
    data = canonical_json_bytes(obj)
    bad = [
        data.replace(b'"metric_value":7.5', b'"metric_value":' + value)
        for value in (b"NaN", b"Infinity", b"1e999", b"1e-999", b'7.5,"metric_value":7.5')
    ]
    bad.extend(
        [
            b" " * (MAX_BYTES + 1),
            b"[" * 2000,
            b"\xff",
            canonical_json_bytes(dict(obj, entries=[None] * (MAX_ENTRIES + 1))),
        ]
    )
    for field in (
        "rank",
        "count",
        "logs",
        "patch",
        "prompt",
        "node",
        "path",
        "public_key_hex",
        "signature_extra",
    ):
        obj["entries"][1][field] = MARK + field
        bad.append(canonical_json_bytes(obj))
        del obj["entries"][1][field]
    for raw in bad:
        src.write_bytes(raw)
        assert _cli(src, dst) == 3
        captured = capsys.readouterr()
        assert not captured.out and MARK not in captured.err and captured.err.startswith("entry ")
        assert not dst.exists()
    assert list(tmp_path.iterdir()) == [src]


@pytest.mark.parametrize(
    "field", ["version", "signature_hex", "snapshot_sha256", "count", "rows", "public_key_hex"]
)
def test_snapshot_schema(field: str) -> None:
    obj = _snapshot(_entry())
    obj[field] = MARK
    with pytest.raises(Refused, match="entry 0:") as exc:
        _check(obj)
    assert MARK not in str(exc.value)


def test_signed_unknown_fields_and_wrong_key() -> None:
    obj = _snapshot(_entry())
    obj["signature_hex"] = "0" * 128
    with pytest.raises(Refused, match="entry 0: invalid signature"):
        _check(obj)
    entry = _entry()
    entry["receipt"]["host_telemetry"]["node_name"] = MARK
    with pytest.raises(Refused, match="entry 1: invalid data"):
        _check(_snapshot(entry))
    entry = _entry()
    entry["receipt"]["signature_hex"] = "0" * 128
    _reseal(entry)
    with pytest.raises(Refused, match="entry 1: invalid Witness"):
        _check(_snapshot(entry))


@pytest.mark.parametrize("pool", [0, 3])
def test_flashprove_lock_and_success_record(pool: int) -> None:
    pack = ROOT / "problems/flashprove"
    assert not (pack / "manifest.json").exists()
    lock = (pack / "lock.json").read_bytes()
    digest = hashlib.sha256(lock).hexdigest()
    pin = Pin(
        pack_id=pack.name,
        problem_id=json.loads(lock)["problem_id"],
        pack_sha256=digest,
        lock_sha256=digest,
        direction=MetricDirection.MINIMIZE,
    )
    raw = canonical_json_bytes(
        dict(
            altered_rejected=10,
            differential_identical=9,
            stored_proofs_verified=4,
            pinned=1,
            bench_reps=3,
            heldout_used=int(pool > 0),
            heldout_pool_size=pool,
            verify_wall_s=7.5,
            verify_wall_min_s=7.0,
            verify_wall_max_s=8.0,
            verify_cpu_s=6.0,
            build_wall_s=9.0,
        )
    )
    metrics = _metrics(json.dumps(parse_verifier_stdout(raw)))
    obj = _snapshot(_entry(pin=pin, metrics=metrics))
    if pool:
        with pytest.raises(Refused, match="restricted marker"):
            _check(obj, pins=(pin,))
    else:
        data = _check(obj, pins=(pin,))
        assert b"heldout" not in data
        assert json.loads(data)["rows"][0]["problem_id"] == "flashprove-cpu-verifier"


@pytest.mark.parametrize("key", ["heldout_used", "heldout_pool_size"])
@pytest.mark.parametrize(
    "variant", ["missing", "nonzero", "boolean", "case", "entry", "receipt", "anomaly"]
)
def test_only_exact_empty_counters_in_receipt_metrics(key: str, variant: str) -> None:
    counts: Obj = {"heldout_used": 0.0, "heldout_pool_size": 0.0}
    entry = _entry(metrics=counts)
    metrics = entry["receipt"]["metrics"]
    if variant == "missing":
        del metrics[key]
    elif variant == "nonzero":
        metrics[key] = 1
    elif variant == "boolean":
        metrics[key] = False
    elif variant == "case":
        metrics[key.upper()] = metrics.pop(key)
    elif variant == "entry":
        entry["metrics"] = counts
    elif variant == "receipt":
        entry["receipt"].update(counts)
    else:
        entry["receipt"]["host_telemetry"]["anomalies"] = [key]
    with pytest.raises(Refused, match="restricted marker"):
        _check(_snapshot(entry))


@pytest.mark.parametrize("name", ["buggy-merge", "topology-map", "strategy-min"])
def test_word_boundaries_and_problem_pattern(name: str) -> None:
    problem = "dafnybench-clover_abs.dfy".ljust(128, "z")
    pin = Pin.model_validate(dict(PIN.model_dump(), problem_id=problem))
    entry = _entry(pin=pin, metrics={"energy_mj": 5.0})
    entry["contributor"] = name
    assert json.loads(_check(_snapshot(entry), pins=(pin,)))["rows"][0]["contributor"] == name
    for bad in (problem + "z", "Dafny", ":foo", "foo:", "a::b", "a/b", "a..b"):
        with pytest.raises(ValueError):
            Pin.model_validate(dict(PIN.model_dump(), problem_id=bad))


@pytest.mark.parametrize("name", ["Player-1", "Other"])
def test_attempt_can_only_rank_once(name: str) -> None:
    second = _entry(metric=8.0)
    second["contributor"] = name
    with pytest.raises(Refused, match="entry 2: duplicate attempt"):
        _check(_snapshot(_entry(), second))


@pytest.mark.parametrize(
    "when", ["2026-01-01T00:00:00", datetime.fromtimestamp(NOW + 1, UTC).isoformat()]
)
def test_receipt_clock(when: str) -> None:
    entry = _entry()
    entry["receipt"]["verified_at"] = when
    with pytest.raises(Refused, match="ineligible receipt"):
        _check(_snapshot(entry))


def test_lossy_integer_metric() -> None:
    entry = _entry(metric=float(2**53))
    entry["receipt"]["metric_value"] = 2**53 + 1
    with pytest.raises(Refused, match="ineligible receipt"):
        _check(_snapshot(entry))


def test_fifo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fifo = tmp_path / "fifo"
    os.mkfifo(fifo)
    real_open = os.open

    def checked_open(path: str, flags: int, *, dir_fd: int | None = None) -> int:
        if path == fifo.name:
            assert flags & os.O_NONBLOCK
        return real_open(path, flags, dir_fd=dir_fd)

    monkeypatch.setattr(os, "open", checked_open)
    assert _cli(fifo, tmp_path / "out") == 4
    assert list(tmp_path.iterdir()) == [fifo]


def test_cleanup_error_after_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    src, dst = tmp_path / "input", tmp_path / "output"
    obj = _snapshot(_entry())
    src.write_bytes(canonical_json_bytes(obj))

    def cannot_unlink(*args: object, **kwargs: object) -> None:
        raise OSError(MARK)

    monkeypatch.setattr(os, "unlink", cannot_unlink)
    assert _cli(src, dst) == 0
    assert dst.read_bytes() == _check(obj)
    assert capsys.readouterr().err == "entry 0: published; temporary cleanup failed\n"


def test_snapshot_signer_does_not_replace_witness_trust() -> None:
    other = keypair_from_seed(bytes(range(32, 64)))
    obj = _snapshot(_entry(key=other))
    with pytest.raises(Refused, match="entry 1: invalid Witness"):
        _check(obj)
    with pytest.raises(Refused, match="entry 0: invalid signature"):
        _check(obj, (other.public_key,))
    assert json.loads(_check(obj, (KEY.public_key, other.public_key)))["count"] == 1


@pytest.mark.parametrize("level", [EvidenceLevel.REPLICATED, EvidenceLevel.VERIFIED_ORACLE])
def test_above_limited_requires_hostile_proof(level: EvidenceLevel) -> None:
    limited = _snapshot(_entry(hostile=(), level=EvidenceLevel.LIMITED))
    assert _check(limited, floor=EvidenceLevel.LIMITED)
    with pytest.raises(Refused, match="ineligible receipt"):
        _check(limited, floor=level)
    # An inflated coordinator evidence claim cannot satisfy the floor.
    with pytest.raises(Refused, match="invalid Witness"):
        _check(_snapshot(_entry(hostile=(), level=level)), floor=level)
    entry = _entry()
    entry["receipt"]["hostile_attestations"][0]["signature_hex"] = "0" * 128
    _reseal(entry)
    with pytest.raises(Refused, match="invalid Witness"):
        _check(_snapshot(entry), floor=level)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("metric_value", 8.0),
        ("metrics", {"score": 1.0}),
        ("timing_samples_s", [1.0]),
        ("warmup_samples_s", [1.0]),
        ("patch_sha256", "c" * 64),
        ("command_sha256", "a" * 64),
        ("daemon_id", "different"),
        ("run_id", "different"),
        ("request_nonce", "b" * 32),
        ("replayed_from_base_sha", "e" * 40),
        ("stdout_sha256", "5" * 64),
        ("stderr_sha256", "6" * 64),
        ("environment_digest", "7" * 64),
        ("hostile_set_sha256", "a" * 64),
        ("hostile_attestations", None),
    ],
)
def test_recomputed_id_and_new_snapshot_cannot_rewrite_execution(name: str, value: object) -> None:
    entry = _entry()
    entry["receipt"][name] = value
    _reseal(entry)
    with pytest.raises(Refused, match="entry 1: invalid Witness"):
        _check(_snapshot(entry))


def test_relabelled_run_is_not_a_second_result() -> None:
    first = _entry()
    second = _entry()
    second["receipt"]["attempt_id"] = "a" * 64
    second["contributor"] = "Other"
    _reseal(second)
    assert second["receipt"]["receipt_id"] != first["receipt"]["receipt_id"]
    with pytest.raises(Refused, match="entry 2: duplicate signature"):
        _check(_snapshot(first, second))
    with pytest.raises(Refused, match="entry 2: duplicate nonce"):
        _check(_snapshot(first, _entry(2, nonce=first["receipt"]["request_nonce"])))
    with pytest.raises(Refused, match="entry 2: duplicate run"):
        _check(_snapshot(first, _entry(2, run_id=first["receipt"]["run_id"])))
    mutant = first["receipt"]["hostile_attestations"][0]
    with pytest.raises(Refused, match="entry 2: duplicate nonce"):
        _check(_snapshot(first, _entry(2, nonce=mutant["request_nonce"])))


def test_duplicate_patch_is_scoped_to_pack_and_problem() -> None:
    first = _entry(diff="same")
    with pytest.raises(Refused, match="entry 2: duplicate patch"):
        _check(_snapshot(first, _entry(2, diff="same")))
    other = PIN.model_copy(update={"problem_id": "second-problem"})
    assert _check(_snapshot(first, _entry(2, pin=other, diff="same")), pins=(PIN, other))


def test_mcp_server_receipt_is_not_witness_execution() -> None:
    entry = _entry()
    draft = McpReceipt(
        receipt_version=1,
        track="open_arena",
        receipt_id="0" * 64,
        submission_id="sub",
        bounty_id="bounty",
        lease_id="lease",
        contributor_id=entry["contributor"],
        commit_hash="1" * 40,
        patch_sha256=entry["receipt"]["patch_sha256"],
        verdict=Verdict.PASS,
        baseline_metric=8.0,
        candidate_metric=7.5,
        marginal_delta=0.5,
        log_improvement_score=0.1,
        witness_receipt_id=entry["receipt"]["receipt_id"],
        sandbox_kind=SandboxKind.OPENSWARM_FIRECRACKER,
        security_acceptance=True,
        evidence_level=EvidenceLevel.VERIFIED_ORACLE,
        failure_reason=None,
        verified_at_utc=entry["receipt"]["verified_at"],
        public_key_hex=KEY.public_key_hex,
        signature_b64="",
    )
    mcp = seal_receipt(draft, KEY)
    assert verify_receipt(mcp, KEY.public_key_hex)
    entry["receipt"] = mcp.model_dump(mode="json")
    with pytest.raises(Refused, match="entry 1: invalid data"):
        _check(_snapshot(entry))


def _colon_entry(
    i: int,
    metric: float,
    pin: Pin,
    metrics: dict[str, float],
    *,
    key: Ed25519KeyPair = KEY,
) -> Obj:
    """Build a real signed VerificationReceipt for pack-scoped colon problem IDs."""
    base_sha = "4" * 40
    patch_diff = f"test patch {i}"
    patch_sha = hashlib.sha256(patch_diff.encode()).hexdigest()
    command_sha = hashlib.sha256(b"verify").hexdigest()
    hostile_cmd_sha = hashlib.sha256(b"false").hexdigest()
    hostile_set = hostile_set_digest([hostile_cmd_sha])
    nonce = f"{i:032x}"
    run_id = f"run-colon-{i}"
    daemon_id = "d" * 32
    env_digest = "3" * 64
    stdout_sha = "1" * 64
    stderr_sha = "2" * 64
    empty_sha = hashlib.sha256(b"").hexdigest()

    attempt = Attempt(
        attempt_id="0" * 64,
        problem_id=pin.problem_id,
        base_sha=base_sha,
        contributor_id=f"Player-{i}",
        model=ModelInfo(family="fixture", model_name="test"),
        hypothesis=MARK,
        patch_diff=patch_diff,
        created_at=datetime.fromtimestamp(NOW - 10, UTC),
    )
    attempt = attempt.model_copy(update={"attempt_id": compute_attempt_id(attempt)})

    outcome = signed_outcome_for(Verdict.PASS)
    assert outcome is not None
    shared: dict[str, Any] = {
        "daemon_id": daemon_id,
        "base_sha": base_sha,
        "patch_sha256": patch_sha,
        "environment_digest": env_digest,
        "security_acceptance": True,
        "problem_id": pin.problem_id,
        "hostile_set_sha256": hostile_set,
    }
    primary_sig = key.sign(
        witness_receipt_signing_payload(
            run_id=run_id,
            request_nonce=nonce,
            command_sha256=command_sha,
            stdout_sha256=stdout_sha,
            stderr_sha256=stderr_sha,
            witness_outcome=outcome,
            metric_value=metric,
            metrics=metrics,
            timing_samples_s=None,
            warmup_samples_s=None,
            **shared,
        )
    ).hex()
    mutant_nonce = f"{10000 + i:032x}"
    mutant_run_id = f"{run_id}-hostile-0"
    mutant_sig = key.sign(
        witness_receipt_signing_payload(
            run_id=mutant_run_id,
            request_nonce=mutant_nonce,
            command_sha256=hostile_cmd_sha,
            stdout_sha256=hashlib.sha256(b"SWARMLAB-HOSTILE-V1 REJECT\n").hexdigest(),
            stderr_sha256=empty_sha,
            witness_outcome="hostile_rejected_v1",
            hostile_parent_nonce=nonce,
            **shared,
        )
    ).hex()
    mutant = HostileAttestation(
        command_sha256=hostile_cmd_sha,
        run_id=mutant_run_id,
        request_nonce=mutant_nonce,
        stdout_sha256=hashlib.sha256(b"SWARMLAB-HOSTILE-V1 REJECT\n").hexdigest(),
        stderr_sha256=empty_sha,
        signature_hex=mutant_sig,
    )
    receipt = seal(
        VerificationReceipt(
            receipt_id="0" * 64,
            attempt_id=attempt.attempt_id,
            problem_id=pin.problem_id,
            verdict=Verdict.PASS,
            metric_value=metric,
            metrics=metrics,
            evidence_level=EvidenceLevel.VERIFIED_ORACLE,
            sandbox_kind=SandboxKind.OPENSWARM_FIRECRACKER,
            security_acceptance=True,
            stdout_sha256=stdout_sha,
            stderr_sha256=stderr_sha,
            duration_seconds=1.5,
            host_telemetry=HostTelemetry(anomalies=(MARK,)),
            environment_digest=env_digest,
            replayed_from_base_sha=base_sha,
            verified_at=datetime.fromtimestamp(NOW - 5, UTC),
            daemon_id=daemon_id,
            patch_sha256=patch_sha,
            command_sha256=command_sha,
            run_id=run_id,
            request_nonce=nonce,
            hostile_set_sha256=hostile_set,
            hostile_attestations=(mutant,),
            signature_hex=primary_sig,
            signer_pubkey_hex=key.public_key_hex,
        )
    )
    return {
        "track": "open_arena",
        "pack_id": pin.pack_id,
        "pack_sha256": pin.pack_sha256,
        "lock_sha256": pin.lock_sha256,
        "direction": pin.direction.value,
        "contributor": f"Player-{i}",
        "receipt": receipt.model_dump(mode="json"),
    }


@pytest.mark.parametrize(
    ("pack_name", "problem_id", "direction"),
    [
        ("algo-opt-pack-v1", "algo-opt-pack-v1:suffix_match", MetricDirection.MAXIMIZE),
        ("cpu-perf-regression-v1", "cpu-perf-regression-v1:postings", MetricDirection.MAXIMIZE),
        ("oss-ticket-pack-v1", "oss-ticket-pack-v1:query", MetricDirection.MAXIMIZE),
        ("rust-perf-pack-v1", "rust-perf-pack-v1:parents", MetricDirection.MAXIMIZE),
    ],
)
def test_colon_problem_ids_from_real_packs_verify_end_to_end(
    pack_name: str, problem_id: str, direction: MetricDirection
) -> None:
    pack_dir = ROOT / "problems" / pack_name
    lock_bytes = (pack_dir / "lock.json").read_bytes()
    manifest_path = pack_dir / "manifest.json"
    pack_bytes = manifest_path.read_bytes() if manifest_path.exists() else lock_bytes
    pin = Pin(
        pack_id=pack_name,
        problem_id=problem_id,
        pack_sha256=hashlib.sha256(pack_bytes).hexdigest(),
        lock_sha256=hashlib.sha256(lock_bytes).hexdigest(),
        direction=direction,
    )
    e1 = _colon_entry(1, metric=3.25, pin=pin, metrics={"speedup": 3.25})
    e2 = _colon_entry(2, metric=4.5, pin=pin, metrics={"speedup": 4.5})
    out = json.loads(_check(_snapshot(e1, e2), pins=(pin,)))
    assert out["version"] == "arena-board-v1"
    assert out["count"] == 2
    assert [row["problem_id"] for row in out["rows"]] == [problem_id, problem_id]
    assert [row["metric"] for row in out["rows"]] == [4.5, 3.25]
    assert [row["rank"] for row in out["rows"]] == [1, 2]


@pytest.mark.parametrize(
    "bad_problem_id",
    [
        "",
        ":",
        ":foo",
        "foo:",
        "a::b",
        "a:..:b",
        "..:a",
        "a:..",
        "a..b",
        ".foo",
        "foo.",
        "a:.b",
        "a.:b",
        "a/b",
        "/a",
        "a/",
        "a:b/c",
        "a\\b",
        "a:b\\c",
        "foo:\x1b[31m",
        "foo:\x00bar",
        "foo:bar\n",
        "foo: bar",
        "foo:\tbar",
        "foo:\u200bbar",
        "foo:\u202ebar",
        "Algo:Task",
        "algo-opt-pack-v1:held_out",
        "algo-opt-pack-v1:holdout_task",
        "algo-opt-pack-v1:gym_task",
        "gym:task",
        "algo-opt-pack-v1:never_train",
        "algo-opt-pack-v1:quarantined",
        "algo-opt-pack-v1:eval_only",
        "algo-opt-pack-v1:do_not_train",
        ("a:" + "x" * 127),
    ],
)
def test_pin_rejects_hostile_colon_path_control_and_restricted_problem_ids(
    bad_problem_id: str,
) -> None:
    with pytest.raises(ValueError):
        Pin.model_validate(dict(PIN.model_dump(), problem_id=bad_problem_id))


@pytest.mark.parametrize("bad_pack_id", ["gym-pack", "held-out-pack", "never-train-v1"])
def test_pin_rejects_restricted_pack_id(bad_pack_id: str) -> None:
    with pytest.raises(ValueError):
        Pin.model_validate(dict(PIN.model_dump(), pack_id=bad_pack_id))
