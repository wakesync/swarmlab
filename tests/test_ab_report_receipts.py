"""Signed Fleet score coverage for Phase 1 audits."""

import hashlib
from pathlib import Path

import pytest

from swarmlab.rsi.ab_report_verifier import ARMS, MAX_BYTES, emit
from test_ab_report_verifier import _events, _record_turns, _save, check, fixture, get, put
from test_p0_consumer_receipt_support import ATTEMPT, KEY, PROBLEM, unsigned
from witness_signing import seal, sign_receipt


def study(root: Path, tie: bool = False) -> tuple[list[Path], dict[tuple[str, str], str]]:
    roots = fixture(root, 6, (5, 5, 5) if tie else (8, 7, 5))
    pins: dict[tuple[str, str], str] = {}
    for folder in (block / arm for block in roots for arm in ARMS):
        status = get(folder / "status.json")
        run = status["run_id"]
        aid = hashlib.sha256(run.encode()).hexdigest()
        ledger = folder / "ledger.jsonl"
        first, last = _events(ledger)
        leg = last["payload"]
        score = leg["metric"]
        receipt = sign_receipt(
            unsigned(attempt_id=aid, metric_value=float(score)), PROBLEM, ATTEMPT
        )
        pins[run, aid] = receipt.receipt_id
        (folder / "receipts.jsonl").write_text(receipt.model_dump_json() + "\n")
        leg.update(stop_reason="submitted", attempt_id=aid, leg_best=score, replicates=1)
        status["summary"]["legs"][1].update(stop_reason="submitted", attempt_id=aid)
        put(folder / "status.json", status)
        oracle = dict(
            kind="oracle.verdict",
            ts_ms=last["ts_ms"],
            payload=dict(
                attempt_id=aid,
                receipt_id=receipt.receipt_id,
                verdict="pass",
                promoted=True,
                median=score,
                metric_value=score,
                evidence_level=4,
                security_acceptance=True,
                replicates=1,
            ),
        )
        _save(ledger, [first, oracle, last])
    _record_turns(roots)
    return roots, pins


@pytest.mark.parametrize("tie", [False, True])
def test_verified(tmp_path: Path, tie: bool) -> None:
    roots, pins = study(tmp_path, tie)
    assert check(roots)["verdict"] == "INCONCLUSIVE"
    result = check(roots, receipt_pins=pins, trusted_pubkeys={KEY})
    assert result["verdict"] == ("VERIFIED_TIE" if tie else "VERIFIED_WIN"), result.get("location")
    emit(tmp_path / "out", result)
    assert "signed Witness receipts" in (tmp_path / "out/audit.md").read_text()
    assert check(roots, receipt_pins=pins, trusted_pubkeys={"0" * 64})["verdict"] == "REFUSED"
    assert check(roots, receipt_pins=pins)["verdict"] == "REFUSED"


def test_bad_receipts(tmp_path: Path) -> None:
    roots, pins = study(tmp_path)
    folder = roots[0] / ARMS[0]
    path = folder / "receipts.jsonl"
    raw = path.read_bytes()
    from swarmlab.contracts import VerificationReceipt

    receipt = VerificationReceipt.model_validate_json(raw)

    def refused() -> None:
        result = check(roots, receipt_pins=pins, trusted_pubkeys={KEY})
        assert result["verdict"] == "REFUSED" and result["location"]["file"] == path.name

    path.unlink()
    refused()
    path.symlink_to(folder / "status.json")
    refused()
    path.unlink()
    with path.open("wb") as stream:
        stream.truncate(MAX_BYTES + 1)
    refused()
    for bad in (
        raw + raw,
        raw.replace(b'"pass"', b'"fail"'),
        raw.replace(b"true", b"false"),
        b"{}\n",
        raw.replace(receipt.attempt_id.encode(), b"x" * 64),
        raw.replace(b'"p"', b'"q"'),
        raw.replace(b"8.0", b"9.0"),
        raw.replace(receipt.receipt_id.encode(), b"0" * 64),
    ):
        assert raw != bad
        path.write_bytes(bad)
        refused()
    ledger = folder / "ledger.jsonl"
    rows = _events(ledger)
    for altered in (
        seal(receipt.model_copy(update={"signature_hex": "0" * 128})),
        sign_receipt(unsigned(attempt_id=receipt.attempt_id, metric_value=9.0), PROBLEM, ATTEMPT),
    ):
        pins[get(folder / "status.json")["run_id"], receipt.attempt_id] = altered.receipt_id
        rows[-2]["payload"]["receipt_id"] = altered.receipt_id
        _save(ledger, rows)
        path.write_text(altered.model_dump_json() + "\n")
        refused()
