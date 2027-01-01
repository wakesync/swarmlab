"""Signed Fleet score coverage for Phase 1 audits."""

import hashlib
from pathlib import Path

import pytest

from swarmlab.contracts import VerificationReceipt
from swarmlab.rsi.ab_report_verifier import ARMS, MAX_BYTES, emit
from test_ab_report_verifier import _events, _record_turns, _save, check, fixture, get, put
from test_p0_consumer_receipt_support import ATTEMPT, FAILED, KEY, PROBLEM, unsigned
from witness_signing import seal, sign_receipt


def study(
    root: Path, tie: bool = False, scores: tuple[int, ...] = (8, 7, 5)
) -> tuple[list[Path], dict[tuple[int, str, str, str], str]]:
    roots = fixture(root, 6, (5, 5, 5) if tie else scores)
    pins: dict[tuple[int, str, str, str], str] = {}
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
        pins[roots.index(folder.parent) + 1, folder.name, run, aid] = receipt.receipt_id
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
    assert "UNVERIFIED_" not in str(result)
    assert "signed Witness receipts" in (tmp_path / "out/audit.md").read_text()
    assert check(roots, receipt_pins=pins, trusted_pubkeys={"0" * 64})["verdict"] == "REFUSED"
    assert check(roots, receipt_pins=pins)["verdict"] == "REFUSED"


def test_bad_receipts(tmp_path: Path) -> None:
    roots, pins = study(tmp_path)
    folder = roots[0] / ARMS[0]
    path = folder / "receipts.jsonl"
    raw = path.read_bytes()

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
        b"{}\r" * 51000 + b"\n",
        raw.replace(b"\n", b"\r\n"),
        raw.replace(b"8.0", b"NaN"),
        raw.replace(b"8.0", b"Infinity"),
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
        pins[1, ARMS[0], get(folder / "status.json")["run_id"], receipt.attempt_id] = (
            altered.receipt_id
        )
        rows[-2]["payload"]["receipt_id"] = altered.receipt_id
        _save(ledger, rows)
        path.write_text(altered.model_dump_json() + "\n")
        refused()


def test_arm_and_block_binding(tmp_path: Path) -> None:
    roots, pins = study(tmp_path, scores=(5, 7, 8))
    assert check(roots[::-1], receipt_pins=pins, trusted_pubkeys={KEY})["verdict"] == "REFUSED"
    for root in roots:
        a, c = root / ARMS[0], root / ARMS[2]
        a.rename(root / "temp")
        c.rename(a)
        (root / "temp").rename(c)
        for folder in (a, c):
            path = folder / "meta.json"
            put(path, {**get(path), "arm": folder.name})
    assert check(roots, receipt_pins=pins, trusted_pubkeys={KEY})["verdict"] == "REFUSED"


def test_clear_controls(tmp_path: Path) -> None:
    roots, pins = study(tmp_path, scores=(5, 5, 8))
    for root in roots:
        for name in ARMS[:2]:
            folder = root / name
            ledger = folder / "ledger.jsonl"
            rows = _events(ledger)
            rows[-2]["payload"]["promoted"] = False
            rows[-1]["payload"].update(promoted=False, improved=False)
            _save(ledger, rows)
            path = folder / "status.json"
            status = get(path)
            status["summary"].update(promoted=0, best={"p": 10})
            status["summary"]["legs"][1].update(promoted=False, improved=False)
            put(path, status)
    assert check(roots, receipt_pins=pins, trusted_pubkeys={KEY})["verdict"] == "REFUSED"


@pytest.mark.parametrize(
    "case",
    [
        "replay",
        "missing_hostile",
        "altered_hostile",
        "median",
        "compact",
        "unsigned",
        "empty",
        "failure",
    ],
)
def test_submission(tmp_path: Path, case: str) -> None:
    roots, pins = study(tmp_path, True)
    folder = roots[0] / ARMS[1]
    ledger = folder / "ledger.jsonl"
    rows = _events(ledger)
    oracle, leg = rows[-2]["payload"], rows[-1]["payload"]
    status = get(folder / "status.json")
    summary = status["summary"]
    claim = summary["legs"][1]
    path = folder / "receipts.jsonl"
    receipt = VerificationReceipt.model_validate_json(path.read_bytes())
    aid = receipt.attempt_id
    key = (1, folder.name, status["run_id"], aid)
    if case == "replay":
        other = VerificationReceipt.model_validate_json(
            (roots[0] / ARMS[0] / path.name).read_bytes()
        )
        receipt = seal(other.model_copy(update={"attempt_id": aid}))
    elif case.endswith("hostile"):
        proofs = receipt.hostile_attestations
        assert proofs
        changed = proofs[0].model_copy(update={"signature_hex": "0" * 128})
        receipt = seal(
            receipt.model_copy(
                update={"hostile_attestations": None if case == "missing_hostile" else (changed,)}
            )
        )
    elif case == "median":
        leg["replicates"] = oracle["replicates"] = 2
    elif case in ("failure", "unsigned", "empty"):
        receipt = unsigned(attempt_id=aid, **FAILED)
        if case == "failure":
            receipt = sign_receipt(receipt, PROBLEM, ATTEMPT)
        summary.update(promoted=0, best={"p": 10})
        oracle.update(
            verdict="fail",
            median=None,
            metric_value=None,
            promoted=False,
            evidence_level=0,
            replicates=0,
        )
        leg.update(leg_best=None, metric=None, promoted=False, evidence_level=0, replicates=0)
        claim.update(metric=None, promoted=False)
    if case in ("empty", "compact"):
        del pins[key], rows[-2]
        for row in (leg, claim):
            del row["attempt_id"]
            row["stop_reason"] = "verified" if case == "compact" else "rejected"
        path.write_bytes(b"")
    else:
        pins[key] = oracle["receipt_id"] = receipt.receipt_id
        path.write_text(receipt.model_dump_json() + "\n")
    _save(ledger, rows)
    put(folder / "status.json", status)
    result = check(roots, receipt_pins=pins, trusted_pubkeys={KEY})
    if case in ("failure", "empty"):
        assert result["verdict"] == "INCONCLUSIVE", result.get("location", result.get("errors"))
        assert result["blocks"][0][1]["verified"] == 0
    else:
        assert result["verdict"] == "REFUSED"


def test_pins_and_refusal(tmp_path: Path) -> None:
    roots, pins = study(tmp_path)
    extra = {**pins, (1, ARMS[0], "extra", "extra"): "0" * 64}
    result = check(roots, receipt_pins=extra, trusted_pubkeys={KEY})
    assert result["verdict"] == "REFUSED" and result["location"] == {"file": "receipt_pins"}
    missing = pins.copy()
    missing.popitem()
    assert check(roots, receipt_pins=missing, trusted_pubkeys={KEY})["verdict"] == "REFUSED"
    path = roots[0] / ARMS[0] / "status.json"
    status = get(path)
    status["summary"]["promoted"] = 0
    put(path, status)
    result = check(roots, receipt_pins=pins, trusted_pubkeys={KEY})
    assert result["verdict"] == "REFUSED" and result["score_evidence"] != "verified_receipts"
    assert "best_verified_s" not in str(result)
