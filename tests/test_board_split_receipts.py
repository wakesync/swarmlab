"""A split is a new audit, not a continuation of the previous certificate."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from swarmlab.contracts import VerificationReceipt, canonical_json_bytes
from swarmlab.mcp import board_signer as signer
from swarmlab.telemetry.arena_board_verifier import SNAPSHOT_DOMAIN, Pin
from test_board_consistency_audit import (
    KEY,
    MANIFEST,
    MAX,
    MIN,
    NOW,
    _audit,
    _board,
    _cli,
    _file,
    _pin,
    _row,
)
from witness_signing import WITNESS_KEY


def _version(tag: str) -> Pin:
    return _pin(MIN).model_copy(update={"pack_sha256": tag * 64, "lock_sha256": tag * 64})


def _dated(pin: Pin, offset: int, *rows: VerificationReceipt) -> bytes:
    snapshot = signer.sign_snapshot(
        [signer.ArenaRow(r, "Player") for r in rows],
        pins=signer.PackPins(
            pack_id=pin.pack_id, pack_sha256=pin.pack_sha256, lock_sha256=pin.lock_sha256
        ),
        key=KEY,
        trusted_witness_pubkeys=[WITNESS_KEY.public_key_hex],
        snapshot_time=NOW + offset,
    )
    return canonical_json_bytes(snapshot.model_dump(mode="json"))


def _check(
    path: Path,
    boards: list[bytes],
    pins: list[Pin],
    rows: list[VerificationReceipt],
    verdict: str = "CONSISTENT",
    codes: tuple[str, ...] = (),
    comparisons: int = 0,
) -> None:
    receipts = canonical_json_bytes([r.model_dump(mode="json") for r in rows])
    report = _audit(*boards, pins=pins, receipts=receipts)
    assert report["verdict"] == verdict
    assert sorted(f["code"] for f in report["findings"]) == sorted(codes)
    assert report["frontier_comparisons"] == comparisons
    path.mkdir()
    out = path / "audit"
    args = [
        "--board-key",
        KEY.public_key_hex,
        "--witness-key",
        WITNESS_KEY.public_key_hex,
        "--manifest",
        str(_file(path / "manifest", MANIFEST)),
        "--manifest-sha256",
        hashlib.sha256(MANIFEST).hexdigest(),
        "--receipts",
        str(_file(path / "receipts", receipts)),
        "--out-dir",
        str(out),
    ]
    for p in pins:
        args += [
            "--allow",
            p.pack_id,
            p.problem_id,
            p.pack_sha256,
            p.lock_sha256,
            p.direction.value,
        ]
    for i, board in enumerate(boards):
        args += ["--snapshot", str(_file(path / str(i), board))]
    result = _cli(*args)
    assert result.returncode == {"CONSISTENT": 0, "REFUSED": 1, "INCOMPLETE": 2}[verdict]
    assert result.stdout == verdict + "\n"
    assert json.loads((out / "audit.json").read_bytes()) == json.loads(canonical_json_bytes(report))


def test_split_only_changed_pack(tmp_path: Path) -> None:
    old, new, steady = _version("a"), _pin(MIN), _pin(MAX)
    a, b, g = _row(), _row(MIN, "b"), _row(MAX, "g")
    left = [_dated(old, i, a) for i in (0, 1)]
    right = [_dated(new, i, a, b) for i in (2, 3)]
    other = [_board(g, at=NOW + i) for i in (0, 3)]
    # a occurs on both sides; include it once in each array, not once per board.
    _check(tmp_path / "left", left, [old], [a], comparisons=1)
    _check(tmp_path / "right", right, [new], [a, b], comparisons=1)
    _check(tmp_path / "whole", other, [steady], [g], comparisons=1)
    _check(tmp_path / "combined", left + other, [old, steady], [a, g], comparisons=2)
    _check(tmp_path / "full", left, [old], [a, b, g], "REFUSED", ("receipt_mismatch",), 1)


def test_sidecar_membership_is_local(tmp_path: Path) -> None:
    old, new = _version("a"), _pin(MIN)
    a, b = _row(), _row(MIN, "b")
    left, right = [_dated(old, 0, a)], [_dated(new, 1, a, b)]
    missing = ("missing_receipts",)
    mismatch = ("receipt_mismatch",)
    _check(tmp_path / "missing-old", left, [old], [], "INCOMPLETE", missing)
    _check(tmp_path / "missing-new", right, [new], [b], "INCOMPLETE", missing)
    _check(tmp_path / "extra", left, [old], [a, b], "REFUSED", mismatch)
    _check(tmp_path / "absent", right, [new], [a], "INCOMPLETE", missing)
    _check(tmp_path / "duplicate", left, [old], [a, a], "REFUSED", mismatch)
    _check(tmp_path / "replaced", left, [old], [b], "REFUSED", mismatch)


def test_unnecessary_cut_hides_regression(tmp_path: Path) -> None:
    g, h = _row(MAX, "g", 2.0), _row(MAX, "h", 1.0)
    before, after = _board(g), _board(h, at=NOW + 1)
    pins = [_pin(MAX)]
    _check(
        tmp_path / "whole",
        [before, after],
        pins,
        [g, h],
        "REFUSED",
        ("row_removed", "frontier_regression"),
        1,
    )
    _check(tmp_path / "before", [before], pins, [g])
    _check(tmp_path / "after", [after], pins, [h])
    _check(
        tmp_path / "reversed",
        [after, before],
        pins,
        [g, h],
        "REFUSED",
        ("snapshot_order", "row_removed", "late_receipt"),
        1,
    )


def _mixed(a: bytes, b: bytes) -> bytes:
    def receipt_id(entry: dict[str, Any]) -> str:
        return entry["receipt"]["receipt_id"]

    # sign_snapshot emits one pack. Build a two-pack envelope in verifier wire order.
    raw = json.loads(a)
    raw.pop("signature_hex")
    raw["entries"].extend(json.loads(b)["entries"])
    raw["entries"].sort(key=receipt_id)
    raw["signature_hex"] = KEY.sign(SNAPSHOT_DOMAIN + b"\0" + canonical_json_bytes(raw)).hex()
    return canonical_json_bytes(raw)


def test_mixed_envelopes_cannot_preserve_steady_history(tmp_path: Path) -> None:
    old, new, steady = _version("a"), _pin(MIN), _pin(MAX)
    a, g, h = _row(), _row(MAX, "g", 2.0), _row(MAX, "h", 1.0)
    before = _mixed(_dated(old, 0, a), _board(g))
    after = _mixed(_dated(new, 1, a), _board(h, at=NOW + 1))
    _check(tmp_path / "before", [before], [old, steady], [a, g])
    _check(tmp_path / "after", [after], [new, steady], [a, h])
    for label, pin in [("old", old), ("new", new)]:
        _check(
            tmp_path / label,
            [before, after],
            [pin, steady],
            [a, g, h],
            "REFUSED",
            ("invalid_board", "receipt_mismatch"),
        )
    # Dropping A does not preserve the original signature on B.
    cut = json.loads(before)
    cut["entries"] = [e for e in cut["entries"] if e["pack_id"] == MAX]
    _check(
        tmp_path / "cut",
        [canonical_json_bytes(cut)],
        [steady],
        [g],
        "REFUSED",
        ("invalid_board", "receipt_mismatch"),
    )
    same = _mixed(_dated(old, 1, a), _board(h, at=NOW + 1))
    _check(
        tmp_path / "control",
        [before, same],
        [old, steady],
        [a, g, h],
        "REFUSED",
        ("row_removed", "frontier_regression"),
        2,
    )


@pytest.mark.parametrize(
    "runs", [("bb",), ("a", "bb"), ("aa", "b"), ("a", "b", "c"), ("a", "b", "a")]
)
def test_pin_runs(tmp_path: Path, runs: tuple[str, ...]) -> None:
    # The earliest observable change is after board one. Never join disjoint runs.
    row = _row()
    series: list[bytes] = []
    for i, run in enumerate(runs):
        boards = [_dated(_version(tag), len(series) + j, row) for j, tag in enumerate(run)]
        _check(tmp_path / str(i), boards, [_version(run[0])], [row], comparisons=len(run) - 1)
        series.extend(boards)
    if len(runs) == 1:  # Already changed at the first snapshot: no old part.
        return
    tags = "".join(runs)
    for tag in sorted(set(tags)):
        count = tags.count(tag)
        _check(
            tmp_path / tag,
            series,
            [_version(tag)],
            [row],
            "REFUSED",
            ("invalid_board",) * (len(tags) - count),
            count - 1,
        )


def test_return_to_pin_skips_refused_middle_board(tmp_path: Path) -> None:
    # A refusal does not reset history. The two A endpoints still get compared.
    old, new = _version("a"), _version("b")
    fast, slow = _row(MIN, "fast", 1.0), _row(MIN, "slow", 2.0)
    series = [_dated(old, 0, fast), _dated(new, 1, fast), _dated(old, 2, slow)]
    _check(
        tmp_path / "return",
        series,
        [old],
        [fast, slow],
        "REFUSED",
        ("invalid_board", "row_removed", "frontier_regression"),
        1,
    )
