"""Signed Fleet score coverage for Phase 1 audits."""

import hashlib
from pathlib import Path

import pytest

from swarmlab.contracts import VerificationReceipt
from swarmlab.rsi.ab_report_verifier import ARMS, MAX_BYTES, audit, emit
from test_ab_report_verifier import Row, _events, _record_turns, _save, check, fixture, get, put
from test_p0_consumer_receipt_support import ATTEMPT, FAILED, KEY, PROBLEM, unsigned
from witness_signing import seal, sign_receipt


def study(
    root: Path,
    tie: bool = False,
    scores: tuple[int, ...] = (8, 7, 5),
    *,
    report: bool = False,
) -> tuple[list[Path], dict[tuple[int, str, str, str], str]]:
    roots = fixture(root, 6, (5, 5, 5) if tie else scores, report=report)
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
        if report:
            path = folder.parent / "report.json"
            body = get(path)
            claim = body["arms"][ARMS.index(folder.name)]
            claim["verdict_counts"] = {"rejected": 1, "submitted": 1}
            claim["curve"][1]["stop_reason"] = "submitted"
            put(path, body)
    _record_turns(roots)
    return roots, pins


@pytest.mark.parametrize("tie", [False, True])
def test_verified(tmp_path: Path, tie: bool) -> None:
    roots, pins = study(tmp_path, tie)
    assert check(roots)["verdict"] == "INCONCLUSIVE"
    result = check(roots, receipt_pins=pins, expected_baseline_metric=10, trusted_pubkeys={KEY})
    assert result["verdict"] == ("VERIFIED_TIE" if tie else "VERIFIED_WIN"), result.get("location")
    rejected, passed = result["blocks"][0][0]["curve"]
    assert rejected["metric"] is None
    assert passed["metric"] == ("5" if tie else "8")
    emit(tmp_path / "out", result)
    assert "UNVERIFIED_" not in str(result)
    assert "signed Witness receipts" in (tmp_path / "out/audit.md").read_text()
    assert (
        check(roots, receipt_pins=pins, expected_baseline_metric=10, trusted_pubkeys={"0" * 64})[
            "verdict"
        ]
        == "REFUSED"
    )
    assert check(roots, receipt_pins=pins)["verdict"] == "REFUSED"


def test_report_curve_checked_before_redaction(tmp_path: Path) -> None:
    roots, pins = study(tmp_path, report=True)
    options: Row = dict(receipt_pins=pins, expected_baseline_metric=10, trusted_pubkeys={KEY})
    path = roots[0] / "report.json"
    original = get(path)
    assert original["arms"][0]["curve"][0]["metric"] == 1

    telemetry = check(roots)
    assert telemetry["verdict"] == "INCONCLUSIVE"
    assert telemetry["telemetry_outcome"] == "UNVERIFIED_WIN"
    assert telemetry["blocks"][0][0]["curve"][0]["metric"] == 1
    verified = check(roots, **options)
    assert verified["verdict"] == "VERIFIED_WIN", verified.get("location", verified.get("errors"))
    assert verified["report_disagreements"] == []
    for block in verified["blocks"]:
        for arm, score in zip(block, ("8", "7", "5"), strict=True):
            assert [point["metric"] for point in arm["curve"]] == [None, score]

    # Both the unsigned and the signed point must still match the report exactly.
    for index, forged in ((0, 2), (0, None), (1, 6), (1, None)):
        body = get(path)
        body["arms"][0]["curve"][index]["metric"] = forged
        put(path, body)
        for mode in ({}, options):
            result = check(roots, **mode)
            assert result["verdict"] == "REFUSED"
            assert result["errors"] == [f"1.{ARMS[0]}.report.curve.{index}.metric"]
            if mode:
                assert result["blocks"][0][0]["curve"][0]["metric"] is None
        put(path, original)


def test_bad_receipts(tmp_path: Path) -> None:
    roots, pins = study(tmp_path)
    folder = roots[0] / ARMS[0]
    path = folder / "receipts.jsonl"
    raw = path.read_bytes()

    receipt = VerificationReceipt.model_validate_json(raw)

    def refused() -> None:
        result = check(roots, receipt_pins=pins, expected_baseline_metric=10, trusted_pubkeys={KEY})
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
        sign_receipt(
            unsigned(attempt_id=receipt.attempt_id, metric_value=8.0, problem_id="q"),
            PROBLEM.model_copy(update={"problem_id": "q"}),
            ATTEMPT.model_copy(update={"problem_id": "q"}),
        ),
        sign_receipt(
            unsigned(
                attempt_id=receipt.attempt_id, metric_value=8.0, replayed_from_base_sha="b" * 40
            ),
            PROBLEM.model_copy(update={"base_sha": "b" * 40}),
            ATTEMPT.model_copy(update={"base_sha": "b" * 40}),
        ),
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
    assert (
        check(roots[::-1], receipt_pins=pins, expected_baseline_metric=10, trusted_pubkeys={KEY})[
            "verdict"
        ]
        == "REFUSED"
    )
    for root in roots:
        a, c = root / ARMS[0], root / ARMS[2]
        a.rename(root / "temp")
        c.rename(a)
        (root / "temp").rename(c)
        for folder in (a, c):
            path = folder / "meta.json"
            put(path, {**get(path), "arm": folder.name})
    assert (
        check(roots, receipt_pins=pins, expected_baseline_metric=10, trusted_pubkeys={KEY})[
            "verdict"
        ]
        == "REFUSED"
    )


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
    assert (
        check(roots, receipt_pins=pins, expected_baseline_metric=10, trusted_pubkeys={KEY})[
            "verdict"
        ]
        == "REFUSED"
    )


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
    result = check(roots, receipt_pins=pins, expected_baseline_metric=10, trusted_pubkeys={KEY})
    if case in ("failure", "empty"):
        assert result["verdict"] == "INCONCLUSIVE", result.get("location", result.get("errors"))
        assert result["blocks"][0][1]["verified"] == 0
    else:
        assert result["verdict"] == "REFUSED"


def test_pins_and_refusal(tmp_path: Path) -> None:
    roots, pins = study(tmp_path)
    extra = {**pins, (1, ARMS[0], "extra", "extra"): "0" * 64}
    result = check(roots, receipt_pins=extra, expected_baseline_metric=10, trusted_pubkeys={KEY})
    assert result["verdict"] == "REFUSED" and result["location"] == {"file": "receipt_pins"}
    missing = pins.copy()
    missing.popitem()
    assert (
        check(roots, receipt_pins=missing, expected_baseline_metric=10, trusted_pubkeys={KEY})[
            "verdict"
        ]
        == "REFUSED"
    )
    path = roots[0] / ARMS[0] / "status.json"
    status = get(path)
    status["summary"]["promoted"] = 0
    put(path, status)
    result = check(roots, receipt_pins=pins, expected_baseline_metric=10, trusted_pubkeys={KEY})
    assert result["verdict"] == "REFUSED" and result["score_evidence"] != "verified_receipts"
    assert "best_verified_s" not in str(result)


def test_no_receipts_checked(tmp_path: Path) -> None:
    roots = fixture(tmp_path)
    for arm in ARMS:
        folder = roots[0] / arm
        first, _ = _events(folder / "ledger.jsonl")
        _save(folder / "ledger.jsonl", [first])
        (folder / "receipts.jsonl").touch()
        status = get(folder / "status.json")
        status["episodes_target"] = 1
        status["budget"].update(spent_usd=0.1, remaining_usd=0.9)
        summary = status["summary"]
        summary["legs"].pop()
        summary.update(episodes_finished=1, promoted=0, best={"p": 10}, cost_usd=0.1)
        put(folder / "status.json", status)
    _record_turns(roots)
    result = check(roots, receipt_pins={}, expected_baseline_metric=10, trusted_pubkeys=set())
    assert result["verdict"] == "INCONCLUSIVE", result.get("location")
    assert result["score_evidence"] == "no_receipts_checked"
    assert "best_verified_s" not in str(result)
    assert result["blocks"][0][0]["curve"][0]["metric"] is None
    emit(tmp_path / "out", result)
    text = (tmp_path / "out/audit.md").read_text()
    assert "No signed Witness receipts checked" in text
    assert "Scores backed" not in text and "verified receipts" not in text
    arm = result["blocks"][0][0]
    assert not {"verified", "verified_pass_rate", "best_verified_s"} & arm.keys()
    assert {"unverified_passes", "unverified_pass_rate", "best_unverified_s"} <= arm.keys()


def test_signed_maximize(tmp_path: Path) -> None:
    roots, pins = study(tmp_path, scores=(11, 12, 13))
    result = audit(
        roots,
        direction="maximize",
        receipt_pins=pins,
        expected_baseline_metric=10,
        trusted_pubkeys={KEY},
    )
    assert result["verdict"] == "VERIFIED_WIN"
    assert result["score_evidence"] == "verified_receipts"
    assert (
        check(roots, receipt_pins=pins, expected_baseline_metric=10, trusted_pubkeys={KEY})[
            "verdict"
        ]
        == "REFUSED"
    )


@pytest.mark.parametrize(
    "scores,flags", [((9, 8, 8.5, 7), (True, True, False, True)), ((8, 8), (True, False))]
)
def test_signed_progression(
    tmp_path: Path, scores: tuple[float, ...], flags: tuple[bool, ...]
) -> None:
    roots, pins = study(tmp_path)
    for block, root in enumerate(roots, 1):
        for arm in ARMS:
            folder = root / arm
            status = get(folder / "status.json")
            run = status["run_id"]
            ledger = folder / "ledger.jsonl"
            _, turn, _, oracle, leg = _events(ledger)
            del pins[block, folder.name, run, leg["payload"]["attempt_id"]]
            rows: list[Row] = []
            receipts: list[str] = []
            claims: list[Row] = []
            for i, (score, promoted) in enumerate(zip(scores, flags, strict=True)):
                aid = hashlib.sha256(f"{run}:{i}".encode()).hexdigest()
                receipt = sign_receipt(
                    unsigned(attempt_id=aid, metric_value=float(score)), PROBLEM, ATTEMPT
                )
                receipts.append(receipt.model_dump_json() + "\n")
                pins[block, folder.name, run, aid] = receipt.receipt_id
                ts = 1060000 + i * 10000
                common = dict(attempt_id=aid, promoted=promoted)
                claim = dict(**common, metric=score, spent_usd=0.2, stop_reason="submitted")
                claims.append(claim)
                rows.append(dict(turn, payload=dict(turn["payload"], rollout_id=str(i))))
                proof = dict(
                    oracle["payload"],
                    **common,
                    receipt_id=receipt.receipt_id,
                    median=score,
                    metric_value=score,
                )
                rows.append(dict(oracle, ts_ms=ts, payload=proof))
                rows.append(
                    dict(
                        leg,
                        ts_ms=ts,
                        payload=dict(leg["payload"], **claim, leg_id=str(i), leg_best=score),
                    )
                )
            _save(ledger, sorted(rows, key=lambda row: row["ts_ms"]))
            (folder / "receipts.jsonl").write_text("".join(receipts))
            cost = len(scores) / 5
            status["episodes_target"] = len(scores)
            status["budget"].update(spent_usd=cost, remaining_usd=1 - cost)
            status["summary"].update(
                legs=claims,
                episodes_finished=len(scores),
                cost_usd=cost,
                promoted=sum(flags),
                best={"p": min(scores)},
            )
            put(folder / "status.json", status)
    result = check(roots, receipt_pins=pins, expected_baseline_metric=10, trusted_pubkeys={KEY})
    assert result["verdict"] == "VERIFIED_TIE", result.get("location", result.get("errors"))
    assert result["score_evidence"] == "verified_receipts"
    curve = result["blocks"][0][0]["curve"]
    assert [point["best_so_far"] for point in curve] == [
        str(min(scores[: i + 1])) for i in range(len(scores))
    ]
    assert [point["promoted"] for point in curve] == list(flags)
    # Claiming promotion on a non-improving or tied leg must be refused.
    bad_idx = flags.index(False)
    folder = roots[0] / ARMS[0]
    ledger = folder / "ledger.jsonl"
    rows = _events(ledger)
    leg_seen = -1
    bad_aid = ""
    for row in rows:
        if row.get("kind", "leg.completed") == "leg.completed":
            leg_seen += 1
            if leg_seen == bad_idx:
                row["payload"]["promoted"] = True
                bad_aid = row["payload"]["attempt_id"]
    for row in rows:
        if row.get("kind") == "oracle.verdict" and row["payload"]["attempt_id"] == bad_aid:
            row["payload"]["promoted"] = True
    _save(ledger, rows)
    status = get(folder / "status.json")
    status["summary"]["legs"][bad_idx]["promoted"] = True
    status["summary"]["promoted"] = sum(flags) + 1
    put(folder / "status.json", status)
    assert (
        check(roots, receipt_pins=pins, expected_baseline_metric=10, trusted_pubkeys={KEY})[
            "verdict"
        ]
        == "REFUSED"
    )


def test_baseline_pin(tmp_path: Path) -> None:
    roots, pins = study(tmp_path, scores=(5, 7, 8))
    options: Row = dict(receipt_pins=pins, trusted_pubkeys={KEY})
    assert check(roots, **options)["verdict"] == "REFUSED"
    result = check(roots, expected_baseline_metric=11, **options)
    assert (
        result["verdict"] == "REFUSED" and result["location"]["file"] == "expected_baseline_metric"
    )
    for root in roots:
        for arm in ARMS:
            folder = root / arm
            status = get(folder / "status.json")
            status["baseline_metric"] = 4.0
            status["summary"].update(promoted=0, best={"p": 4})
            status["summary"]["legs"][-1]["promoted"] = False
            put(folder / "status.json", status)
            ledger = folder / "ledger.jsonl"
            rows = _events(ledger)
            for row in rows[-2:]:
                row["payload"]["promoted"] = False
            _save(ledger, rows)
    for pin in (None, 4.0, 10):
        assert check(roots, expected_baseline_metric=pin, **options)["verdict"] == "REFUSED"


@pytest.mark.parametrize(
    "baseline",
    [True, [], {}, b"10", float("nan"), float("inf"), "abc", "", "1e999999999"],
    ids=repr,
)
def test_invalid_baseline_pin(tmp_path: Path, baseline: object) -> None:
    roots, pins = study(tmp_path)
    result = check(
        roots, receipt_pins=pins, trusted_pubkeys={KEY}, expected_baseline_metric=baseline
    )
    assert result["verdict"] == "REFUSED"
    assert result["location"] == {"file": "expected_baseline_metric"}


@pytest.mark.parametrize("baseline", [10, 10.0, "10", "10.0"], ids=repr)
def test_valid_baseline_pin(tmp_path: Path, baseline: str | float) -> None:
    roots, pins = study(tmp_path)
    result = check(
        roots, receipt_pins=pins, trusted_pubkeys={KEY}, expected_baseline_metric=baseline
    )
    assert result["verdict"] == "VERIFIED_WIN", result.get("location", result.get("errors"))


@pytest.mark.parametrize("field", ["command_sha256", "environment_digest", "hostile_set_sha256"])
def test_study_bindings(tmp_path: Path, field: str) -> None:
    roots, pins = study(tmp_path)
    folder = roots[-1] / ARMS[2]
    path = folder / "receipts.jsonl"
    old = VerificationReceipt.model_validate_json(path.read_bytes())
    problem = PROBLEM
    if field == "command_sha256":
        verifier = PROBLEM.verifier.model_copy(update={"command": ("other",)})
        problem = PROBLEM.model_copy(update={"verifier": verifier})
    receipt = sign_receipt(
        unsigned(
            attempt_id=old.attempt_id,
            metric_value=5.0,
            environment_digest="d" * 64
            if field == "environment_digest"
            else old.environment_digest,
        ),
        problem,
        ATTEMPT,
        hostile=("other",) if field == "hostile_set_sha256" else ("false",),
    )
    assert getattr(receipt, field) != getattr(old, field)
    path.write_text(receipt.model_dump_json() + "\n")
    pins[len(roots), folder.name, get(folder / "status.json")["run_id"], old.attempt_id] = (
        receipt.receipt_id
    )
    ledger = folder / "ledger.jsonl"
    rows = _events(ledger)
    rows[-2]["payload"]["receipt_id"] = receipt.receipt_id
    _save(ledger, rows)
    result = check(roots, receipt_pins=pins, trusted_pubkeys={KEY}, expected_baseline_metric=10)
    assert result["verdict"] == "REFUSED" and result["location"]["file"] == path.name


@pytest.mark.parametrize("pins", [list[object](), set[object]()])
def test_non_mapping_pins(tmp_path: Path, pins: object) -> None:
    result = check(
        [tmp_path], receipt_pins=pins, trusted_pubkeys={KEY}, expected_baseline_metric=10
    )
    assert result["verdict"] == "REFUSED" and result["location"] == {"file": "receipt_pins"}
