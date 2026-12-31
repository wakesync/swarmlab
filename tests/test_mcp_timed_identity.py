"""A timed MCP quorum needs independent replicates and promises only what all of them support."""

from __future__ import annotations

import contextlib
import io
import json
import os
import sqlite3
import subprocess
import sys
import tarfile
from collections.abc import Callable, Sequence
from pathlib import Path

import pytest

from swarmlab.contracts import (
    Attempt,
    EvidenceLevel,
    ProblemSpec,
    SandboxKind,
    VerificationReceipt,
)
from swarmlab.mcp.demo import Json, obj
from swarmlab.mcp.models import BountySpec, GetReceiptArgs
from swarmlab.mcp.service import BountyService
from swarmlab.mcp.store import MAX_QUORUM_BYTES
from swarmlab.mcp.witness import WitnessBackend, sample_witness
from test_mcp_server import (
    GOLOMB,
    RULER_55,
    RULER_70,
    Clock,
    claim,
    commit,
    offline,
    ruler_patch,
    submit,
)
from witness_signing import REJECT_CMD, seal, sign_receipt

type Sample = Callable[[ProblemSpec, Attempt, float], VerificationReceipt]
SPEC = GOLOMB.model_copy(update={"timed": True, "min_replicates": 3, "noise_floor_ratio": 0.02})
E1, E2, E4 = EvidenceLevel.EXPLORATORY, EvidenceLevel.LIMITED, EvidenceLevel.VERIFIED_ORACLE
JAIL: Json = {
    "sandbox_kind": SandboxKind.OPENSWARM_FIRECRACKER,
    "security_acceptance": True,
    "allow_unsandboxed_reason": None,
}


def plain(**fields: object) -> Sample:
    """An unsigned replicate, by default anonymous and from the local process."""
    return lambda p, a, metric: seal(
        sample_witness()(p, a).model_copy(update={"metric_value": metric, **fields})
    )


def signed(
    level: EvidenceLevel = E4,
    run: str | None = None,
    nonce: str | None = None,
    hostile: tuple[str, ...] = (REJECT_CMD,),
    **fields: object,
) -> Sample:
    def sample(p: ProblemSpec, a: Attempt, metric: float) -> VerificationReceipt:
        draft = plain(**{**JAIL, "evidence_level": level, **fields})(p, a, metric)
        return seal(sign_receipt(draft, p, a, hostile=hostile, run_id=run, nonce=nonce))

    return sample


def backend(samples: Sequence[Sample], metrics: Sequence[float]) -> WitnessBackend:
    left = iter(zip(samples, metrics, strict=True))

    def witness(problem: ProblemSpec, attempt: Attempt, /) -> VerificationReceipt:
        sample, metric = next(left)
        return sample(problem, attempt, metric)

    return witness


def judge(
    tmp_path: Path,
    samples: Sequence[Sample],
    *,
    parked: bool = False,
    metrics: Sequence[float] = (54.0, 55.0, 56.0),
    spec: BountySpec = SPEC,
    between: Callable[[BountyService], None] | None = None,
) -> tuple[Json, float]:
    """The signed MCP receipt of one quorum and the best value after it."""
    clock = Clock()
    service = BountyService(
        tmp_path / "state", [spec], backend(samples, metrics), principal=None, clock=clock
    )
    if parked:  # An open earlier commitment holds the result back.
        commit(service, claim(service, "zed", spec), ruler_patch(RULER_70), "zed")
    result = submit(service, ruler_patch(RULER_55), "alice", spec)
    if between is not None:
        assert result["status"] == "pending"
        between(service)
    if parked:
        # A new process settles it, from the database alone.
        service.close()
        service = BountyService(tmp_path / "state", [spec], offline, principal=None, clock=clock)
        clock.now += 61
        service.expire()
        args = GetReceiptArgs(submission_id=str(result["submission_id"]))
        result = service.get_receipt(args)
    assert result["signature_valid"] is True
    best = service.store.current_best()[spec.bounty_id]
    service.close()
    return obj(result["receipt"]), best


def refused(receipt: Json, best: float, reason: str) -> None:
    assert (receipt["verdict"], receipt["evidence_level"]) == ("error", 0)
    assert receipt["security_acceptance"] is False and receipt["witness_receipt_id"] is None
    assert reason in str(receipt["failure_reason"])
    assert (receipt["marginal_delta"], best) == (0, 80)


@pytest.mark.parametrize(
    ("runs", "nonces", "reason"),
    [
        ("aba", "123", "duplicate"),
        ("abc", "121", "duplicate"),
        ("a-a", "---", "no run or nonce"),
        ("---", "1-1", "no run or nonce"),
        ("a--", "--1", "no run or nonce"),
        ("a--", "1--", "no run or nonce"),
        ("--a", "--1", "no run or nonce"),
        ("abc", "12-", "no run or nonce"),
        ("abc", "---", "no run or nonce"),
        ("ab ", "123", "no run or nonce"),
        ("abc", "12 ", "no run or nonce"),
        ("   ", "   ", "no run or nonce"),
        ("abc", "123", None),
        ("---", "---", None),
    ],
)
@pytest.mark.parametrize("parked", [False, True])
def test_timed_witness_identity(
    tmp_path: Path, runs: str, nonces: str, reason: str | None, parked: bool
) -> None:
    samples = [
        plain(
            run_id=None if run == "-" else run, request_nonce=None if nonce == "-" else nonce * 16
        )
        for run, nonce in zip(runs, nonces, strict=True)
    ]
    receipt, best = judge(tmp_path, samples, parked=parked)
    if reason is not None:
        refused(receipt, best, reason)
    else:
        assert (receipt["verdict"], receipt["evidence_level"], best) == ("pass", 2, 55)


@pytest.mark.parametrize(("first", "second"), [("a", " a"), ("a", "a\t"), ("a ", " a")])
def test_outer_whitespace_makes_no_other_run(tmp_path: Path, first: str, second: str) -> None:
    others = [signed(run=run) for run in (first, second, "b")]
    refused(*judge(tmp_path / "run", others), "duplicate")
    pad = "n" * 16
    others = [signed(nonce=nonce + pad if nonce == first else nonce) for nonce in (first, "b" * 16)]
    same = signed(nonce=f" {first}{pad} ")
    refused(*judge(tmp_path / "nonce", [others[0], same, others[1]]), "duplicate")


def test_equal_anonymous_replays_still_count_as_limited(tmp_path: Path) -> None:
    """Their content ID leaves out the time, so three equal replays have the same receipt ID."""
    receipt, best = judge(tmp_path, [plain()] * 3, metrics=(55.0, 55.0, 55.0))
    assert (receipt["verdict"], receipt["evidence_level"], best) == ("pass", 2, 55)


# Wherever the signed one is, also as the median, whose fields the MCP receipt once showed.
@pytest.mark.parametrize("position", [0, 1, 2])
@pytest.mark.parametrize("metrics", [(54.0, 55.0, 56.0), (55.0, 54.0, 56.0), (56.0, 54.0, 55.0)])
def test_anonymous_replicates_do_not_surround_a_signed_one(
    tmp_path: Path, position: int, metrics: tuple[float, ...]
) -> None:
    samples = [plain(**JAIL, evidence_level=E2)] * 3
    samples[position] = signed()
    refused(*judge(tmp_path, samples, metrics=metrics), "no run or nonce")


def test_local_replicates_do_not_borrow_the_jail_of_one(tmp_path: Path) -> None:
    assert not SPEC.executes_code
    local = [plain(evidence_level=E1, run_id=run, request_nonce=run * 16) for run in ("a", "b")]
    refused(*judge(tmp_path, [local[0], signed(), local[1]]), "different environments")


def test_replicates_ran_in_the_same_environment(tmp_path: Path) -> None:
    other = signed(environment_digest="e" * 64)
    refused(*judge(tmp_path / "a", [signed(), signed(), other]), "different environments")
    same = [signed(environment_digest="e" * 64)] * 3
    assert judge(tmp_path / "b", same)[0]["verdict"] == "pass"


@pytest.mark.parametrize("parked", [False, True])
def test_the_receipt_shows_the_weakest_replicate(tmp_path: Path, parked: bool) -> None:
    # The median is the signed E4 receipt with accepted jail. It stays unchanged.
    receipt, best = judge(tmp_path / "ok", [signed()] * 3, parked=parked)
    assert (receipt["verdict"], receipt["evidence_level"], best) == ("pass", 4, 55)
    assert receipt["security_acceptance"] is True
    receipt, best = judge(tmp_path / "low", [signed(E2), signed(), signed()], parked=parked)
    assert (receipt["verdict"], receipt["evidence_level"], best) == ("pass", 2, 55)
    assert receipt["security_acceptance"] is True and receipt["witness_receipt_id"]
    unaccepted = signed(E2, security_acceptance=False)
    receipt, best = judge(tmp_path / "jail", [signed(), signed(), unaccepted], parked=parked)
    assert (receipt["verdict"], receipt["evidence_level"], best) == ("pass", 2, 55)
    assert receipt["security_acceptance"] is False


def stored(service: BountyService) -> list[Json]:
    """The replicates of the one waiting result, as the database holds them."""
    ((_, _, raw),) = service.store.pending()
    return json.loads(raw)["replicates"]


def write(
    service: BountyService, replicates: object, quorum_version: object = 1, **more: object
) -> None:
    value = {"quorum_version": quorum_version, "replicates": replicates, **more}
    execute(
        service, "UPDATE leases SET pending_json = ? WHERE state = 'pending'", json.dumps(value)
    )


def execute(service: BountyService, statement: str, *values: object) -> None:
    with contextlib.closing(sqlite3.connect(service.store.path)) as conn, conn:
        assert conn.execute(statement, values).rowcount == 1


def edit(receipt: Json, **fields: object) -> Json:
    """An editor can always compute the content ID again. It needs no key."""
    return json.loads(
        seal(VerificationReceipt.model_validate({**receipt, **fields})).model_dump_json()
    )


LOW = signed(E2, hostile=(), security_acceptance=False)
type Change = Callable[[list[Json]], list[Json]]
EDITS: dict[str, tuple[Change, str]] = {
    "level": (lambda r: [edit(r[0], evidence_level=4), *r[1:]], "too much evidence"),
    "acceptance": (lambda r: [edit(r[0], security_acceptance=True), *r[1:]], "no valid proof"),
    "both": (
        lambda r: [edit(r[0], evidence_level=4, security_acceptance=True), *r[1:]],
        "no valid proof",
    ),
    "same content ID": (lambda r: [{**r[0], "evidence_level": 1}, *r[1:]], "does not match"),
    "median": (lambda r: [r[0], edit(r[1], metric_value=40.0), r[2]], "no valid proof"),
    "removed": (lambda r: r[1:], "wrong number of replicates"),
    "only the median": (lambda r: [r[1]], "wrong number of replicates"),
    "one more": (lambda r: [*r, r[1]], "wrong number of replicates"),
    "doubled": (lambda r: [r[2], *r[1:]], "duplicate"),
    "unsigned instead": (
        lambda r: [
            edit(
                r[1],
                **dict.fromkeys(
                    [
                        *("signature_hex", "signer_pubkey_hex", "run_id", "request_nonce"),
                        *("hostile_set_sha256", "hostile_attestations"),
                    ]
                ),
                evidence_level=2,
            ),
            *r[1:],
        ],
        "no run or nonce",
    ),
    "environment": (lambda r: [edit(r[0], environment_digest="e" * 64), *r[1:]], "no valid proof"),
}


@pytest.mark.parametrize("change", EDITS)
def test_an_edited_waiting_quorum_earns_nothing(tmp_path: Path, change: str) -> None:
    """The low replicate limits the result to E2 without an accepted sandbox."""
    alter, reason = EDITS[change]
    receipt, best = judge(
        tmp_path,
        [LOW, signed(), signed()],
        parked=True,
        between=lambda service: write(service, alter(stored(service))),
    )
    refused(receipt, best, reason)


def test_an_unchanged_waiting_quorum_survives_a_restart(tmp_path: Path) -> None:
    receipt, best = judge(tmp_path / "a", [LOW, signed(), signed()], parked=True)
    assert (receipt["verdict"], receipt["evidence_level"], best) == ("pass", 2, 55)
    assert receipt["security_acceptance"] is False
    # The order in the database does not choose the metric.
    receipt, best = judge(
        tmp_path / "b",
        [LOW, signed(), signed()],
        parked=True,
        between=lambda service: write(service, stored(service)[1:] + stored(service)[:1]),
    )
    assert (receipt["verdict"], receipt["evidence_level"], best) == ("pass", 2, 55)


@pytest.mark.parametrize("parked", [False, True])
@pytest.mark.parametrize("metrics", [(55.0, 56.0, 54.0), (54.0, 56.0, 55.0), (56.0, 55.0, 54.0)])
def test_the_metric_is_the_median_in_any_order(
    tmp_path: Path, metrics: tuple[float, ...], parked: bool
) -> None:
    receipt, best = judge(tmp_path, [signed()] * 3, metrics=metrics, parked=parked)
    assert (receipt["verdict"], receipt["candidate_metric"], best) == ("pass", 55, 55)


def test_a_replicate_that_did_not_pass_ends_a_waiting_quorum(tmp_path: Path) -> None:
    def fail(service: BountyService) -> None:
        replicates = stored(service)
        failed = edit(replicates[0], verdict="fail", evidence_level=0, failure_reason="slow")
        write(service, [failed, *replicates[1:]])

    samples = [plain(run_id=run, request_nonce=run * 16) for run in "abc"]
    receipt, best = judge(tmp_path, samples, parked=True, between=fail)
    assert (receipt["verdict"], receipt["failure_reason"], best) == ("fail", "slow", 80)
    assert receipt["marginal_delta"] == 0


def test_a_waiting_quorum_that_runs_code_needs_every_sandbox(tmp_path: Path) -> None:
    spec = SPEC.model_copy(update={"executes_code": True})
    receipt, best = judge(tmp_path / "ok", [signed()] * 3, parked=True, spec=spec)
    assert (receipt["verdict"], receipt["security_acceptance"], best) == ("pass", True, 55)

    def swap(service: BountyService) -> None:
        replicates = stored(service)
        ((_, sub, _),) = service.store.pending()
        attempt = Attempt.model_validate_json(sub.attempt_json or "")
        low = json.loads(LOW(spec.problem, attempt, 54.0).model_dump_json())
        write(service, [low, *replicates[1:]])

    receipt, best = judge(tmp_path / "low", [signed()] * 3, parked=True, spec=spec, between=swap)
    assert (receipt["failure_reason"], best) == ("sandbox not accepted", 80)


def test_a_quorum_of_another_submission_does_not_count(tmp_path: Path) -> None:
    clock = Clock()
    metrics = (54.0, 55.0, 56.0, 69.0, 70.0, 71.0)
    witness = backend([signed()] * 3 + [LOW, signed(), signed()], metrics)
    service = BountyService(tmp_path, [SPEC], witness, principal=None, clock=clock)
    commit(service, claim(service, "zed", SPEC), ruler_patch(RULER_70), "zed")
    good = submit(service, ruler_patch(RULER_55), "alice", SPEC)
    weak = submit(service, ruler_patch(RULER_70), "bob", SPEC)
    assert (good["status"], weak["status"]) == ("pending", "pending")
    first, second = (raw for _, _, raw in service.store.pending())
    for submission, raw in ((good, second), (weak, first)):
        execute(
            service,
            "UPDATE leases SET pending_json = ? WHERE lease_id ="
            " (SELECT lease_id FROM submissions WHERE submission_id = ?)",
            raw,
            submission["submission_id"],
        )
    clock.now += 61
    service.expire()
    for submission in (good, weak):
        args = GetReceiptArgs(submission_id=str(submission["submission_id"]))
        receipt = obj(service.get_receipt(args)["receipt"])
        refused(receipt, service.store.current_best()[SPEC.bounty_id], "does not match")
    service.close()


MALFORMED: list[Json] = [
    {"quorum_version": True},
    {"quorum_version": 1.0},
    {"quorum_version": 2},
    {"quorum_version": "1"},
    {"summary": {"evidence_level": 4}},
    {"replicates": []},
    {"replicates": {}},
    {"replicates": [{}]},
    {"replicates": None},
]


@pytest.mark.parametrize("value", MALFORMED)
def test_a_malformed_waiting_quorum_earns_nothing(tmp_path: Path, value: Json) -> None:
    receipt, best = judge(
        tmp_path,
        [signed()] * 3,
        parked=True,
        between=lambda service: write(service, **{"replicates": stored(service), **value}),
    )
    refused(receipt, best, "unreadable stored result")


def test_a_timed_result_of_an_older_server_must_be_submitted_again(tmp_path: Path) -> None:
    def older(service: BountyService) -> None:
        execute(
            service,
            "UPDATE leases SET pending_json = ? WHERE state = 'pending'",
            json.dumps(stored(service)[1]),
        )

    receipt, best = judge(tmp_path, [signed()] * 3, parked=True, between=older)
    refused(receipt, best, "submit it again")


def test_an_untimed_result_waits_as_one_receipt(tmp_path: Path) -> None:
    """The form that older servers write and read."""

    def check(service: BountyService) -> None:
        ((_, _, raw),) = service.store.pending()
        assert VerificationReceipt.model_validate_json(raw).metric_value == 55

    receipt, best = judge(
        tmp_path, [signed()], metrics=(55.0,), parked=True, spec=GOLOMB, between=check
    )
    assert (receipt["verdict"], receipt["evidence_level"], best) == ("pass", 4, 55)


def test_an_untimed_bounty_takes_one_anonymous_sample(tmp_path: Path) -> None:
    receipt, best = judge(tmp_path, [plain(run_id=" ")], metrics=(55.0,), spec=GOLOMB)
    assert (receipt["verdict"], receipt["evidence_level"], best) == ("pass", 2, 55)


# What an editor of the database can still do. No stored form prevents it without a key: these
# receipts prove no more and no less than the same ones from a Witness.


@pytest.mark.parametrize("timed", [True, False])
def test_edited_unsigned_receipts_support_at_most_limited(tmp_path: Path, timed: bool) -> None:
    spec, count = (SPEC, 3) if timed else (GOLOMB, 1)

    def forge(level: int) -> Callable[[BountyService], None]:
        def change(service: BountyService) -> None:
            ((_, _, raw),) = service.store.pending()
            receipts = json.loads(raw)["replicates"] if timed else [json.loads(raw)]
            forged = [
                edit(
                    receipt,
                    metric_value=40.0,
                    evidence_level=level,
                    sandbox_kind="openswarm_firecracker",
                    security_acceptance=True,
                )
                for receipt in receipts
            ]
            value = {"quorum_version": 1, "replicates": forged} if timed else forged[0]
            statement = "UPDATE leases SET pending_json = ? WHERE state = 'pending'"
            execute(service, statement, json.dumps(value))

        return change

    for level in (2, 3, 4):
        receipt, best = judge(
            tmp_path / str(level),
            [plain()] * count,
            metrics=(55.0,) * count,
            parked=True,
            spec=spec,
            between=forge(level),
        )
        if level > 2:
            refused(receipt, best, "no valid proof")
        else:
            assert (receipt["verdict"], receipt["evidence_level"], best) == ("pass", 2, 40)
            assert receipt["security_acceptance"] is True


def test_the_level_of_a_signed_receipt_is_what_its_proof_supports(tmp_path: Path) -> None:
    """The Witness does not sign ``evidence_level``, but it signs what a high level needs."""

    def raised(service: BountyService) -> None:
        low, *others = stored(service)
        write(service, [edit(low, evidence_level=4), *others])

    unproven = [signed(E2, hostile=()), signed(), signed()]
    refused(*judge(tmp_path / "a", unproven, parked=True, between=raised), "no valid proof")
    proven = [signed(E2), signed(), signed()]
    receipt, best = judge(tmp_path / "b", proven, parked=True, between=raised)
    assert (receipt["verdict"], receipt["evidence_level"], best) == ("pass", 4, 55)


@pytest.mark.parametrize("parked", [False, True])
def test_a_quorum_has_a_size_limit(tmp_path: Path, parked: bool) -> None:
    def text(size: int) -> list[Sample]:
        return [plain(allow_unsandboxed_reason="x" * (size // 3))] * 3

    receipt, best = judge(tmp_path / "a", text(MAX_QUORUM_BYTES - 6000), parked=parked)
    assert (receipt["verdict"], best) == ("pass", 55)
    refused(*judge(tmp_path / "b", text(MAX_QUORUM_BYTES), parked=parked), "too large")


def test_the_waiting_envelope_does_not_use_the_receipt_budget(tmp_path: Path) -> None:
    def fill_limit(service: BountyService) -> None:
        samples = [VerificationReceipt.model_validate(row) for row in stored(service)]
        room = MAX_QUORUM_BYTES - sum(len(r.model_dump_json().encode()) for r in samples)
        first = samples[0].model_copy(update={"allow_unsandboxed_reason": "x" * (room + 1)})
        samples[0] = seal(first)
        encoded = [r.model_dump_json() for r in samples]
        assert sum(len(row.encode()) for row in encoded) == MAX_QUORUM_BYTES
        raw = '{"quorum_version":1,"replicates":[' + ",".join(encoded) + "]}"
        execute(service, "UPDATE leases SET pending_json = ? WHERE state = 'pending'", raw)

    samples = [plain(allow_unsandboxed_reason="x")] * 3
    receipt, best = judge(tmp_path, samples, parked=True, between=fill_limit)
    assert (receipt["verdict"], best) == ("pass", 55)


@pytest.mark.parametrize("damage", ["bytes", "count"])
def test_waiting_limits_precede_receipt_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str
) -> None:
    def unexpected(*args: object, **kwargs: object) -> None:
        pytest.fail("checked a receipt from an over-limit quorum")

    def damage_waiting(service: BountyService) -> None:
        samples = stored(service)
        if damage == "bytes":
            # Multibyte text exceeds the byte limit but not the character limit.
            samples[0]["allow_unsandboxed_reason"] = "\u00e9" * (MAX_QUORUM_BYTES // 2)
            raw = json.dumps({"quorum_version": 1, "replicates": samples}, ensure_ascii=False)
            assert len(raw) < MAX_QUORUM_BYTES < len(raw.encode())
            execute(service, "UPDATE leases SET pending_json = ? WHERE state = 'pending'", raw)
            monkeypatch.setattr(
                "swarmlab.mcp.service._WaitingQuorum.model_validate_json", unexpected
            )
            monkeypatch.setattr(VerificationReceipt, "model_validate_json", unexpected)
        else:
            # Even an unreadable extra sample must hit the count check before model validation.
            write(service, [*samples, {}])
        monkeypatch.setattr(BountyService, "_refusal", unexpected)

    reason = "unreadable stored result" if damage == "bytes" else "wrong number of replicates"
    refused(*judge(tmp_path, [signed()] * 3, parked=True, between=damage_waiting), reason)


# An older server on the new database -------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
# A main commit from before waiting quorums. A rollback goes back to this code.
OLD_SHA = "f35cf7fb716764ca0f26d481096a189f5957c403"
type Settle = Callable[[Path, float], Json]


@pytest.fixture(scope="module")
def old(tmp_path_factory: pytest.TempPathFactory) -> Settle:
    """Start the real old server. Needs full git history (CI fetches it)."""
    src = tmp_path_factory.mktemp("old")
    archive = subprocess.run(
        ["git", "archive", OLD_SHA, "src"], cwd=ROOT, check=True, capture_output=True, timeout=60
    ).stdout
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(src, filter="data")

    def run(state: Path, now: float) -> Json:
        done = subprocess.run(
            [sys.executable, "-B", str(ROOT / "tests/mcp_compat_probe.py"), str(state), str(now)],
            env=dict(os.environ, PYTHONPATH=str(src / "src")),
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )
        out = json.loads(done.stdout)
        assert Path(out.pop("source")).is_relative_to(src)
        return out

    return run


def test_an_older_server_does_not_settle_a_waiting_quorum(tmp_path: Path, old: Settle) -> None:
    clock = Clock()
    witness = backend([LOW, signed(), signed()], (54.0, 55.0, 56.0))
    service = BountyService(tmp_path, [SPEC], witness, principal=None, clock=clock)
    commit(service, claim(service, "zed", SPEC), ruler_patch(RULER_70), "zed")
    result = submit(service, ruler_patch(RULER_55), "alice", SPEC)
    assert result["status"] == "pending"
    service.close()
    clock.now += 61
    # It opens the database, but stops at the row and signs nothing.
    assert old(tmp_path, clock.now) == {"error": "ValidationError", "best": 80.0}
    # Back on this version the same row settles with its real evidence.
    service = BountyService(tmp_path, [SPEC], offline, principal=None, clock=clock)
    service.recover()
    args = GetReceiptArgs(submission_id=str(result["submission_id"]))
    receipt = obj(service.get_receipt(args)["receipt"])
    assert (receipt["verdict"], receipt["evidence_level"]) == ("pass", 2)
    assert receipt["security_acceptance"] is False
    service.close()
    # Without waiting timed results the older server works.
    assert old(tmp_path, clock.now) == {"error": None, "best": 55.0}
