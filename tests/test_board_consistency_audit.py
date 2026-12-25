"""Offline Arena history using the public signer and test Witness."""

from __future__ import annotations

import hashlib
import json
import os
import stat
import subprocess
import sys
from datetime import UTC, datetime
from functools import cache
from pathlib import Path
from typing import Any

import pytest

from swarmlab.adapters.flashprove2 import build_fp2_problem
from swarmlab.contracts import (
    Attempt,
    EvidenceLevel,
    ModelInfo,
    SandboxKind,
    Verdict,
    VerificationReceipt,
    canonical_json_bytes,
    compute_attempt_id,
)
from swarmlab.contracts.ed25519 import keypair_from_seed
from swarmlab.contracts.ledger import LedgerStore
from swarmlab.contracts.models import HostTelemetry
from swarmlab.mcp import board_signer as signer
from swarmlab.telemetry import board_consistency_audit as audit
from swarmlab.telemetry.arena_board_verifier import MAX_BYTES, SNAPSHOT_DOMAIN, Pin
from witness_signing import WITNESS_KEY, seal, sign_receipt

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "audit_board_consistency.py"
KEY = keypair_from_seed(bytes(range(32)))
MIN = "fp2-proved-fast-cpu"
MAX = "fp2-gpu-prover-h100"
NOW = 1798200000
MANIFEST = b'{"held_out":[],"never_train":[]}'


@cache
def _row(
    pack: str = MIN,
    name: str = "a",
    metric: float = 1.5,
    *,
    problem_id: str | None = None,
    level: EvidenceLevel = EvidenceLevel.VERIFIED_ORACLE,
    empty_metrics: bool = False,
    hostile: tuple[str, ...] = ("false",),
) -> VerificationReceipt:
    problem = build_fp2_problem(pack).model_copy(update={"problem_id": problem_id or pack})
    when = datetime.fromtimestamp(NOW, UTC)
    draft = Attempt(
        attempt_id="0" * 64,
        problem_id=problem.problem_id,
        base_sha=problem.base_sha,
        contributor_id="tester",
        model=ModelInfo(family="test", model_name="test"),
        hypothesis="test",
        patch_diff=name,
        created_at=when,
    )
    attempt = draft.model_copy(update={"attempt_id": compute_attempt_id(draft)})
    receipt = VerificationReceipt(
        receipt_id="0" * 64,
        attempt_id=attempt.attempt_id,
        problem_id=problem.problem_id,
        verdict=Verdict.PASS,
        metric_value=metric,
        metrics={} if empty_metrics else {problem.verifier.metric_key: metric},
        evidence_level=level,
        sandbox_kind=SandboxKind.OPENSWARM_FIRECRACKER,
        security_acceptance=True,
        stdout_sha256="1" * 64,
        stderr_sha256="2" * 64,
        duration_seconds=1.0,
        environment_digest="e" * 64,
        replayed_from_base_sha=problem.base_sha,
        verified_at=when,
    )
    return sign_receipt(receipt, problem, attempt, hostile=hostile)


def _pin(pack: str) -> Pin:
    return Pin(
        **signer.load_pack_pins(ROOT / "problems" / pack).model_dump(),
        problem_id=pack,
        direction=build_fp2_problem(pack).verifier.direction,
    )


def _board(*rows: VerificationReceipt, at: int = NOW, contributor: str = "Player") -> bytes:
    rows = rows or (_row(),)
    pins = signer.load_pack_pins(ROOT / "problems" / rows[0].problem_id)
    snapshot = signer.sign_snapshot(
        [signer.ArenaRow(r, contributor) for r in rows],
        pins=pins,
        key=KEY,
        trusted_witness_pubkeys=[WITNESS_KEY.public_key_hex],
        snapshot_time=at,
    )
    return canonical_json_bytes(snapshot.model_dump(mode="json"))


def _audit(
    *boards: bytes | None, manifest: bytes | None = MANIFEST, **changes: Any
) -> audit.Record:
    options: audit.Record = dict(
        board_key=KEY.public_key,
        witness_keys=[WITNESS_KEY.public_key],
        pins=[_pin(MIN), _pin(MAX)],
        manifest=manifest,
        manifest_sha256=None if manifest is None else hashlib.sha256(manifest).hexdigest(),
    )
    options.update(changes)
    return audit.audit(boards or [_board()], **options)


def _codes(report: audit.Record) -> set[str]:
    return {f["code"] for f in report["findings"]}


def test_signed_control_and_missing_policy() -> None:
    report = _audit()
    assert report["verdict"] == "CONSISTENT" and report["frontier_comparisons"] == 0
    assert audit.render(report) == audit.render(_audit())
    assert _audit(manifest=None)["verdict"] == "INCOMPLETE"
    assert _audit(manifest_sha256="0" * 64)["verdict"] == "REFUSED"
    for n, verdict in [(4096, "CONSISTENT"), (4097, "REFUSED")]:
        manifest = canonical_json_bytes(
            {"held_out": [f"task{i}" for i in range(n)], "never_train": []}
        )
        assert _audit(manifest=manifest)["verdict"] == verdict
    assert (
        _audit(manifest=b'{"held_out":[],"held_out":[],"never_train":[]}')["verdict"] == "REFUSED"
    )
    assert _audit(manifest=b"{}")["verdict"] == "REFUSED"
    assert _audit(manifest=b'{"held_out":[],"never_train":false}')["verdict"] == "REFUSED"
    for field in ("held_out", "never_train"):
        obj = json.loads(MANIFEST)
        obj[field] = [MIN]
        blocked = _audit(manifest=canonical_json_bytes(obj), receipts=b"[]")
        assert blocked["verdict"] == "REFUSED"
        assert _codes(blocked) == {"restricted_task", "missing_receipts"}


def test_trust_roles_and_pins() -> None:
    assert _audit(board_key=WITNESS_KEY.public_key)["verdict"] == "REFUSED"
    assert _audit(witness_keys=[KEY.public_key])["verdict"] == "REFUSED"
    assert _audit(pins=[_pin(MAX)])["verdict"] == "REFUSED"
    # A Witness cannot sign the envelope even though verify_board knows both keys.
    raw = json.loads(_board())
    raw.pop("signature_hex")
    raw["signature_hex"] = WITNESS_KEY.sign(
        SNAPSHOT_DOMAIN + b"\0" + canonical_json_bytes(raw)
    ).hex()
    shared = canonical_json_bytes(raw)
    assert _audit(shared)["verdict"] == "REFUSED"
    assert _audit(shared, board_key=WITNESS_KEY.public_key)["verdict"] == "CONSISTENT"
    assert (
        _audit(shared, board_key=WITNESS_KEY.public_key, witness_keys=[KEY.public_key])["verdict"]
        == "REFUSED"
    )
    assert _audit(_board().replace(b"Player", b"Other"), manifest=None)["verdict"] == "REFUSED"


@pytest.mark.parametrize("fault", ["unsigned", "forged", "duplicate", "future"])
def test_bad_entries_even_with_board_signature(fault: str) -> None:
    raw = json.loads(_board())
    raw.pop("signature_hex")
    if fault == "duplicate":
        raw["entries"] *= 2
    elif fault == "future":
        raw["snapshot_time"] -= 1
    else:
        updates = (
            {"signature_hex": None, "signer_pubkey_hex": None}
            if fault == "unsigned"
            else {"signature_hex": "0" * 128}
        )
        raw["entries"][0]["receipt"] = seal(_row().model_copy(update=updates)).model_dump(
            mode="json"
        )
    raw["signature_hex"] = KEY.sign(SNAPSHOT_DOMAIN + b"\0" + canonical_json_bytes(raw)).hex()
    assert _audit(canonical_json_bytes(raw))["verdict"] == "REFUSED"


@pytest.mark.parametrize("pack,better,worse", [(MIN, 1.0, 2.0), (MAX, 2.0, 1.0)])
def test_only_rank_one_is_frontier(pack: str, better: float, worse: float) -> None:
    first = _row(pack)
    old = _board(first)
    low = _row(pack, "b", worse)
    equal = _row(pack, "tie")
    tie = _board(low, first, equal, at=NOW + 1)
    improved = _board(low, first, equal, _row(pack, "c", better), at=NOW + 2)
    good = _audit(old, tie, improved)
    assert good["verdict"] == "CONSISTENT" and good["frontier_comparisons"] == 2
    assert _codes(good) == {"late_receipt"}
    regression = _audit(old, _board(low, at=NOW + 1))
    assert regression["verdict"] == "REFUSED" and _codes(regression) == {
        "frontier_regression",
        "row_removed",
    }
    assert _codes(_audit(old, old)) == {"snapshot_order"}
    assert "snapshot_order" in _codes(_audit(improved, old))


def test_cross_snapshot_bindings_and_attribution() -> None:
    a = _row()
    changed = seal(_row(MIN, "b", 1.0).model_copy(update={"attempt_id": a.attempt_id}))
    assert _codes(_audit(_board(), _board(changed, at=NOW + 1))) == {
        "attempt_conflict",
        "row_removed",
    }
    report = _audit(_board(), _board(at=NOW + 1, contributor="Second"))
    assert report["verdict"] == "CONSISTENT"
    assert _codes(report) == {"attribution_changed"}
    assert _audit(_board(), _board(_row(MAX, "different"), at=NOW + 1))["frontier_comparisons"] == 0


def test_receipt_history_and_ledger_encoding() -> None:
    original = _row()
    ledger = b"[" + LedgerStore.encode(original) + b"]"
    assert _audit(receipts=ledger)["verdict"] == "CONSISTENT"
    later = original.model_copy(update={"verified_at": datetime.fromtimestamp(NOW + 1, UTC)})
    assert _codes(_audit(_board(), _board(later, at=NOW + 1))) == {"receipt_changed"}
    rebound = seal(original.model_copy(update={"attempt_id": "f" * 64}))
    assert _codes(_audit(_board(), _board(rebound, at=NOW + 1))) == {
        "execution_rebound",
        "row_removed",
    }


def test_optional_receipt_coverage() -> None:
    r = _row().model_dump(mode="json")
    bundle = canonical_json_bytes([r])
    assert _audit(_board(), _board(at=NOW + 1), receipts=bundle)["verdict"] == "CONSISTENT"
    assert _audit(receipts=b"[]")["verdict"] == "INCOMPLETE"
    assert _audit(_board(_row(), _row(MIN, "second")), receipts=bundle)["verdict"] == "INCOMPLETE"
    assert (
        _audit(receipts=canonical_json_bytes([r, _row(MIN, "extra").model_dump(mode="json")]))[
            "verdict"
        ]
        == "REFUSED"
    )
    for key, value in [
        ("attempt_id", "1" * 64),
        ("problem_id", MAX),
        ("patch_sha256", "2" * 64),
        ("metric_value", 1.5000000000000002),
        ("verdict", "fail"),
        ("security_acceptance", False),
        ("signature_hex", None),
    ]:
        assert (
            _audit(receipts=canonical_json_bytes([{**r, key: value}]), manifest=None)["verdict"]
            == "REFUSED"
        )
    assert _audit(receipts=canonical_json_bytes([r, r]))["verdict"] == "REFUSED"
    assert _audit(receipts=bundle.replace(b"1.5", b"1.500000000000000001"))["verdict"] == "REFUSED"


@pytest.mark.parametrize(
    "token",
    [b"1.500000000000000001", b"1e999", b"NaN", b"Infinity", b"1e-999", b"9007199254740993"],
)
def test_numeric_boundary(token: bytes) -> None:
    raw = _board().replace(b'"metric_value":1.5', b'"metric_value":' + token)
    assert _audit(raw)["verdict"] == "REFUSED"


def test_parse_limits() -> None:
    for data in (
        b"[" * 2000 + b"]" * 2000,
        b"\xff",
        b"{",
        b"null",
        b'{"version":1,' + _board()[1:],
    ):
        assert _audit(data)["verdict"] == "REFUSED"
    full = _board().ljust(MAX_BYTES)
    assert _audit(full)["verdict"] == "CONSISTENT"
    assert _audit(full + b" ")["verdict"] == "REFUSED"
    assert _audit(*(_board(at=NOW + i) for i in range(audit.MAX_BOARDS)))["verdict"] == "CONSISTENT"
    with pytest.raises(ValueError):
        _audit(*([_board()] * (audit.MAX_BOARDS + 1)))


def _file(path: Path, data: bytes) -> Path:
    path.write_bytes(data)
    path.chmod(0o644)
    return path


def _cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        cwd="/",
        env={**os.environ, "PYTHONPATH": ""},
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )


def test_help_names_series_pin_rule() -> None:
    text = " ".join(_cli("--help").stdout.split())
    assert "one pin per pack and problem ID for the whole series" in text
    assert "split only that pack's snapshots at the change. Keep other packs whole." in text
    assert "This advice applies to snapshots with one pack." in text
    assert (
        "A signed snapshot with several packs cannot be split by pack without a new signature."
        in text
    )
    assert (
        "Audit each part with its own pin and, if using --receipts, only its own receipts." in text
    )
    assert (
        "A refusal from using one pin across versions does not show that any board is invalid."
        in text
    )
    assert "This tool does not compare versions." in text
    assert "There are no checks for order, removals or regressions between separate runs." in text
    assert (
        "If a pack returns to an earlier pin, one run with that pin still compares the "
        "verified snapshots before and after the change." in text
    )
    assert "It skips the snapshots that fail the pin check and refuses the series." in text


def test_cli(tmp_path: Path) -> None:
    help_text = _cli("--help")
    assert help_text.returncode == 0 and "unsigned" in help_text.stdout
    pin = _pin(MIN)
    src = _file(tmp_path / "board", _board())
    args = [
        "--board-key",
        KEY.public_key_hex,
        "--witness-key",
        WITNESS_KEY.public_key_hex,
        "--allow",
        MIN,
        MIN,
        pin.pack_sha256,
        pin.lock_sha256,
        pin.direction.value,
        "--snapshot",
        str(src),
    ]
    assert _cli(*args, "--out-dir", str(tmp_path / "incomplete")).returncode == 2
    args += [
        "--manifest",
        str(_file(tmp_path / "split", MANIFEST)),
        "--manifest-sha256",
        hashlib.sha256(MANIFEST).hexdigest(),
        "--receipts",
        str(_file(tmp_path / "receipts", canonical_json_bytes([_row().model_dump(mode="json")]))),
    ]
    out = tmp_path / "result"
    ok = _cli(*args, "--out-dir", str(out))
    assert ok.returncode == 0 and ok.stdout == "CONSISTENT\n"
    assert stat.S_IMODE(out.stat().st_mode) == 0o700
    assert json.loads((out / "audit.json").read_bytes())["verdict"] == "CONSISTENT"
    assert "Unsigned" in (out / "AUDIT.md").read_text()
    _file(src, b"private\x1b[2J")
    assert _cli(*args, "--out-dir", str(out)).returncode == 4
    assert json.loads((out / "audit.json").read_bytes())["verdict"] == "CONSISTENT"
    bad = tmp_path / "refused"
    result = _cli(*args, "--out-dir", str(bad))
    assert result.returncode == 1
    assert (
        "private"
        not in result.stdout
        + result.stderr
        + (bad / "AUDIT.md").read_text()
        + (bad / "audit.json").read_text()
    )
    usage = _cli("--private\x1b[2J")
    assert usage.returncode == 4 and "private" not in usage.stderr


def test_descriptor_walk(tmp_path: Path) -> None:
    src = _file(tmp_path / "data", b"ok")
    link = tmp_path / "link"
    link.symlink_to(src)
    alias = tmp_path / "alias"
    alias.symlink_to(tmp_path)
    fifo = tmp_path / "fifo"
    os.mkfifo(fifo)
    for target in (link, alias / "data", fifo, tmp_path, tmp_path / ".." / tmp_path.name / "data"):
        with pytest.raises((OSError, ValueError)):
            audit.read_input(target)
        with pytest.raises((OSError, ValueError)):
            audit.publish(target, _audit())
    with pytest.raises(ValueError):
        audit.read_input(src, 1)
    assert audit.read_input(src, 2) == b"ok"


def test_publication_race_keeps_competing_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    place = audit.atomic_place_new
    target = tmp_path / "audit"

    def racing(stage: Path, output: Path) -> None:
        assert stat.S_IMODE(stage.stat().st_mode) == 0o700
        target.mkdir()
        place(stage, output)

    monkeypatch.setattr(audit, "atomic_place_new", racing)
    with pytest.raises(FileExistsError):
        audit.publish(target, _audit())
    assert target.is_dir() and not list(target.iterdir())


def test_duplicate_key_in_witness_bundle() -> None:
    bundle = canonical_json_bytes([_row().model_dump(mode="json")])
    duplicate = bundle.replace(b'"metric_value":', b'"metric_value":1.5,"metric_value":')
    assert _codes(_audit(receipts=duplicate)) == {"receipt_mismatch"}


@pytest.mark.parametrize("fail_at", [1, 2, 3])
def test_preplacement_failure_never_exposes_partial_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail_at: int
) -> None:
    target = tmp_path / "certificate"
    calls = 0
    sync = os.fsync

    def fail_sync(fd: int) -> None:
        nonlocal calls
        calls += 1
        assert not target.exists()
        assert stat.S_ISDIR(os.fstat(fd).st_mode) == (calls == 3)
        if calls == fail_at:
            raise OSError("simulated sync failure")
        sync(fd)

    monkeypatch.setattr(os, "fsync", fail_sync)
    with pytest.raises(OSError, match="simulated sync failure"):
        audit.publish(target, _audit())
    assert not target.exists()
    assert not list(tmp_path.glob("[!.]*"))


def _resign(data: bytes, receipt: audit.Record, **fields: str) -> bytes:
    """Resign edits the production writer deliberately refuses, using its envelope."""
    raw = json.loads(data)
    raw.pop("signature_hex")
    raw["entries"][0].update(receipt=receipt, **fields)
    raw["signature_hex"] = KEY.sign(SNAPSHOT_DOMAIN + b"\0" + canonical_json_bytes(raw)).hex()
    return canonical_json_bytes(raw)


def test_pack_clocks_and_receipt_arrival() -> None:
    other = _board(_row(MAX, "other"))
    first = _board(at=NOW + 1)
    for at in (NOW, NOW + 1, NOW + 2):
        report = _audit(first, _board(_row(MAX, "other"), at=at))
        assert report["verdict"] == "CONSISTENT" and not report["findings"]
    assert _codes(_audit(first, other, first)) == {"snapshot_order"}
    old = _row()
    new = _row(MIN, "new", 1.0)
    for offset in (-1, 0, 1):
        addition = new.model_copy(
            update={"verified_at": datetime.fromtimestamp(NOW + 1 + offset, UTC)}
        )
        report = _audit(first, other, _board(old, addition, at=NOW + 2))
        assert report["verdict"] == "CONSISTENT"
        assert _codes(report) == ({"late_receipt"} if offset < 0 else set())
    removal = _audit(_board(old, new), other, _board(new, at=NOW + 1))
    assert removal["verdict"] == "INCOMPLETE" and _codes(removal) == {"row_removed"}
    finding = removal["findings"][0]
    assert (finding["snapshot"], finding["prior_snapshot"]) == (3, 1)
    assert finding["row"] == 1 + int(new.receipt_id < old.receipt_id)


@pytest.mark.parametrize(
    "board_id",
    [
        "algo-opt-pack-v1:longest_lis",
        "longest_lis",
        "algo-opt-pack-v1:longest-lis",
        "alias:longest_lis",
    ],
)
def test_pack_manifest_spellings(board_id: str) -> None:
    pack = "algo-opt-pack-v1"
    manifest = json.loads((ROOT / "problems" / pack / "manifest.json").read_bytes())
    task = next(t for t in manifest["tasks"] if t["task_id"] == "longest_lis")
    assert task["never_train"] is True
    pins = signer.load_pack_pins(ROOT / "problems" / pack)
    pin = Pin(**pins.model_dump(), problem_id=board_id, direction=_pin(MAX).direction)
    row = _row(MAX, problem_id=board_id)
    data = _resign(_board(_row(MAX)), row.model_dump(mode="json"), **pins.model_dump())
    for name in (
        task["task_id"],
        task["canonical_id"],
        task["problem_family"],
        "longest-lis",
        "algo_opt_pack_v1:longest_lis",
        "other:longest_lis",
        "alias:longest_lis",
    ):
        report = _audit(
            data, pins=[pin], manifest=canonical_json_bytes(dict(held_out=[], never_train=[name]))
        )
        if name.startswith("other:") or (
            name.startswith("alias:") and not board_id.startswith("alias:")
        ):
            assert report["verdict"] == "CONSISTENT"
        else:
            assert _codes(report) == {"restricted_task"}
            assert report["findings"][0]["row"] == 1


def test_manifest_schema_and_pairing() -> None:
    assert _codes(_audit(manifest_sha256=None)) == {"unpaired_manifest_pin"}
    assert _codes(_audit(manifest=None, manifest_sha256="0" * 64)) == {"unpaired_manifest_pin"}
    for raw in (
        b'{"held_out":[],"never_train":[],"x":[]}',
        b'{"held_out":["Suffix_Match"],"never_train":[]}',
    ):
        assert _codes(_audit(manifest=raw)) == {"invalid_manifest"}


@pytest.mark.parametrize("hostile", [(), ("false",)])
def test_evidence_floor_and_firecracker(hostile: tuple[str, ...]) -> None:
    limited = _row(level=EvidenceLevel.LIMITED, hostile=hostile)
    board = _board(limited)
    refused = _audit(board)
    assert refused["verdict"] == "REFUSED" and _codes(refused) == {"below_evidence_floor"}
    assert refused["evidence_floor"] == "VERIFIED_ORACLE"
    accepted = _audit(board, evidence_floor=EvidenceLevel.LIMITED)
    assert accepted["verdict"] == "CONSISTENT" and accepted["evidence_floor"] == "LIMITED"
    assert b"Evidence floor: LIMITED" in audit.render(accepted)["AUDIT.md"]
    assert accepted["policy_sha256"] != refused["policy_sha256"]
    assert _codes(_audit(board, evidence_floor=EvidenceLevel.REPLICATED)) == {
        "below_evidence_floor"
    }
    docker = seal(limited.model_copy(update={"sandbox_kind": SandboxKind.DOCKER}))
    assert _codes(
        _audit(
            _resign(board, docker.model_dump(mode="json")), evidence_floor=EvidenceLevel.UNTESTED
        )
    ) == {"invalid_board"}


@pytest.mark.parametrize("field", ["failure_reason", "allow_unsandboxed_reason", "host_telemetry"])
def test_unpublishable_receipt_fields(field: str) -> None:
    value = HostTelemetry() if field == "host_telemetry" else "unexpected"
    changed = seal(_row().model_copy(update={field: value})).model_dump(mode="json")
    report = _audit(_resign(_board(), changed))
    assert _codes(report) == {"invalid_board"} and report["findings"][0]["row"] == 1
    if field == "host_telemetry":
        assert _audit(receipts=canonical_json_bytes([changed]))["verdict"] == "CONSISTENT"


def test_full_shape_and_receipt_count(monkeypatch: pytest.MonkeyPatch) -> None:
    r = _row(empty_metrics=True)
    data = _board(r)
    fields = r.model_dump(mode="json")
    assert _audit(data, receipts=canonical_json_bytes([fields]))["verdict"] == "CONSISTENT"
    fields.pop("metrics")
    assert _codes(_audit(_resign(data, fields))) == {"invalid_board"}
    assert _codes(_audit(data, receipts=canonical_json_bytes([fields]))) == {"receipt_mismatch"}
    # Scale just the sidecar bound, leaving the real snapshot verifier intact.
    monkeypatch.setattr(audit, "MAX_ENTRIES", 1)
    monkeypatch.setattr(audit, "MAX_BOARDS", 1)
    assert _audit(data, receipts=canonical_json_bytes([r]))["verdict"] == "CONSISTENT"
    assert _codes(
        _audit(_board(r, _row(MIN, "two")), receipts=canonical_json_bytes([r, _row(MIN, "two")]))
    ) == {"receipt_mismatch"}


def test_each_attempt_binding_and_contributor_burst() -> None:
    for changed in (_row(MIN, "different"), _row(MIN, "a", 1.0), _row(MAX)):
        rebound = seal(changed.model_copy(update={"attempt_id": _row().attempt_id}))
        assert "attempt_conflict" in _codes(_audit(_board(), _board(rebound, at=NOW + 1)))
    distinct = _audit(_board(), _board(_row(MAX), contributor="Other"))
    assert distinct["verdict"] == "CONSISTENT" and _codes(distinct) == {
        "patch_multiple_contributors"
    }


def test_frontier_scope_and_best_retained() -> None:
    first = _board(_row(MAX, "x", 2.0))
    second = _board(_row(MAX, "y", 1.0), at=NOW + 1)
    third = _board(_row(MAX, "z", 1.5), at=NOW + 2)
    report = _audit(first, second, third)
    assert [f["snapshot"] for f in report["findings"] if f["code"] == "frontier_regression"] == [
        2,
        3,
    ]
    for pack, problem in ((MAX, "another"), ("another", MAX)):
        pin = _pin(MAX).model_copy(update={"pack_id": pack, "problem_id": problem})
        receipt = _row(MAX, "y", 1.0, problem_id=problem)
        board = _resign(second, receipt.model_dump(mode="json"), pack_id=pack)
        independent = _audit(first, board, pins=[_pin(MAX), pin])
        assert independent["frontier_comparisons"] == 0
        assert (independent["verdict"], _codes(independent)) == (
            ("INCOMPLETE", {"row_removed"}) if pack == MAX else ("CONSISTENT", set())
        )


@pytest.mark.parametrize("pack,better,worse", [(MIN, 1.0, 2.0), (MAX, 2.0, 1.0)])
def test_removed_receipt_is_never_consistent(pack: str, better: float, worse: float) -> None:
    leader, low = _row(pack), _row(pack, "low", worse)
    first = _board(leader, low)
    unchanged = _board(leader, at=NOW + 1)
    improved = _board(leader, _row(pack, "best", better), at=NOW + 1)
    replaced = _board(low, _row(pack, "best", better), at=NOW + 1)
    # Listing the receipt again later does not explain the omission.
    restored = _board(leader, low, at=NOW + 2)
    for later in ([unchanged], [improved], [replaced], [unchanged, restored]):
        report = _audit(first, *later)
        assert report["verdict"] == "INCOMPLETE"
        (finding,) = [f for f in report["findings"] if f["code"] == "row_removed"]
        assert finding["level"] == "incomplete"
        assert (finding["snapshot"], finding["prior_snapshot"]) == (2, 1)
        assert b"- incomplete: row_removed (snapshot 2" in audit.render(report)["AUDIT.md"]
    # Any refusal still wins, whether in the same snapshot or elsewhere in the audit.
    regression = _audit(first, _board(low, at=NOW + 1))
    assert regression["verdict"] == "REFUSED"
    assert _codes(regression) == {"frontier_regression", "row_removed"}
    blocked = canonical_json_bytes({"held_out": [pack], "never_train": []})
    held_out = _audit(first, unchanged, manifest=blocked)
    assert held_out["verdict"] == "REFUSED"
    assert _codes(held_out) == {"restricted_task", "row_removed"}


def test_cli_removed_receipt_exit_codes(tmp_path: Path) -> None:
    pin = _pin(MIN)
    leader, low = _row(), _row(MIN, "low", 2.0)
    args = [
        "--board-key",
        KEY.public_key_hex,
        "--witness-key",
        WITNESS_KEY.public_key_hex,
        "--allow",
        MIN,
        MIN,
        pin.pack_sha256,
        pin.lock_sha256,
        pin.direction.value,
        "--manifest",
        str(_file(tmp_path / "split", MANIFEST)),
        "--manifest-sha256",
        hashlib.sha256(MANIFEST).hexdigest(),
        "--snapshot",
        str(_file(tmp_path / "first", _board(leader, low))),
    ]
    for kept, code, verdict in ((leader, 2, "INCOMPLETE"), (low, 1, "REFUSED")):
        later = _file(tmp_path / f"later{code}", _board(kept, at=NOW + 1))
        out = tmp_path / f"out{code}"
        result = _cli(*args, "--snapshot", str(later), "--out-dir", str(out))
        assert (result.returncode, result.stdout) == (code, verdict + "\n")
        report = json.loads((out / "audit.json").read_bytes())
        assert report["verdict"] == verdict and "row_removed" in _codes(report)


def test_cli_policy_and_io_precedence(tmp_path: Path) -> None:
    pin = _pin(MIN)
    allow = ["--allow", MIN, MIN, pin.pack_sha256, pin.lock_sha256, pin.direction.value]
    src = _file(tmp_path / "board", _board())
    raw = json.loads(src.read_bytes())
    raw.pop("signature_hex")
    raw["signature_hex"] = WITNESS_KEY.sign(
        SNAPSHOT_DOMAIN + b"\0" + canonical_json_bytes(raw)
    ).hex()
    _file(src, canonical_json_bytes(raw))
    args = ["--board-key", WITNESS_KEY.public_key_hex, *allow, "--snapshot", str(src)]
    manifest = [
        "--manifest",
        str(_file(tmp_path / "split", MANIFEST)),
        "--manifest-sha256",
        hashlib.sha256(MANIFEST).hexdigest(),
    ]
    assert _cli(*args, *manifest, "--out-dir", str(tmp_path / "shared")).returncode == 0
    for index, invalid in enumerate((allow, manifest[:2], manifest[2:], ["--evidence-floor", "5"])):
        assert _cli(*args, *invalid, "--out-dir", str(tmp_path / f"invalid{index}")).returncode == 4
    args = [
        "--board-key",
        KEY.public_key_hex,
        "--witness-key",
        WITNESS_KEY.public_key_hex,
        *allow,
        "--snapshot",
        str(src),
    ]
    _file(src, _board(_row(level=EvidenceLevel.LIMITED)))
    assert (
        _cli(
            *args, *manifest, "--evidence-floor", "2", "--out-dir", str(tmp_path / "limited")
        ).returncode
        == 0
    )
    _file(src, _board())
    missing = str(tmp_path / "absent")
    worse = _file(tmp_path / "regressed", _board(_row(MIN, "worse", 2.0), at=NOW + 1))
    for option in ("--snapshot", "--receipts", "--manifest"):
        extra = [option, missing] + (manifest[2:] if option == "--manifest" else manifest)
        dest = tmp_path / option
        assert _cli(*args, *extra, "--out-dir", str(dest)).returncode == 4
        assert not dest.exists()
        assert _cli(*args, *extra, "--snapshot", str(worse), "--out-dir", str(dest)).returncode == 1
        assert "frontier_regression" in _codes(json.loads((dest / "audit.json").read_bytes()))


def test_replaced_staging_name(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = tmp_path / "result"
    sync = os.fsync

    def replace_on_sync(fd: int) -> None:
        sync(fd)
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            (stage,) = tmp_path.glob(".audit-*")
            stage.rename(tmp_path / ".original")
            stage.mkdir(mode=0o700)

    monkeypatch.setattr(os, "fsync", replace_on_sync)
    with pytest.raises(ValueError):
        audit.publish(target, _audit())
    assert not target.exists()
    assert len(list(tmp_path.glob(".audit-*"))) == 1


def test_unreadable_inputs_and_cli_default_floor(tmp_path: Path) -> None:
    extra = canonical_json_bytes([_row(), _row(MIN, "elsewhere")])
    assert _codes(_audit(receipts=extra)) == {"receipt_mismatch"}
    partial = _audit(None, _board(), receipts=extra)
    assert partial["verdict"] == "INCOMPLETE" and _codes(partial) == {"unreadable_snapshot"}
    for report, code in (
        (_audit(manifest=None, unreadable_manifest=True), "unreadable_manifest"),
        (_audit(unreadable_receipts=True), "unreadable_receipts"),
    ):
        assert report["verdict"] == "INCOMPLETE" and _codes(report) == {code}
    pin = _pin(MIN)
    src = _file(tmp_path / "board", _board(_row(level=EvidenceLevel.LIMITED)))
    result = _cli(
        "--board-key",
        KEY.public_key_hex,
        "--witness-key",
        WITNESS_KEY.public_key_hex,
        "--allow",
        MIN,
        MIN,
        pin.pack_sha256,
        pin.lock_sha256,
        pin.direction.value,
        "--snapshot",
        str(src),
        "--manifest",
        str(_file(tmp_path / "split", MANIFEST)),
        "--manifest-sha256",
        hashlib.sha256(MANIFEST).hexdigest(),
        "--out-dir",
        str(tmp_path / "out"),
    )
    assert result.returncode == 1
    report = json.loads((tmp_path / "out" / "audit.json").read_bytes())
    assert _codes(report) == {"below_evidence_floor"}
