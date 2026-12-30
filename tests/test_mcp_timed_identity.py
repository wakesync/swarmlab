"""A timed MCP quorum needs independent replicates and promises only what all of them support."""

from __future__ import annotations

import contextlib
import sqlite3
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
from swarmlab.mcp.witness import WitnessBackend, sample_witness
from test_mcp_server import (
    GOLOMB,
    RULER_55,
    RULER_70,
    Clock,
    claim,
    commit,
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
    level: EvidenceLevel = E4, run: str | None = None, nonce: str | None = None, **fields: object
) -> Sample:
    def sample(p: ProblemSpec, a: Attempt, metric: float) -> VerificationReceipt:
        draft = plain(**{**JAIL, "evidence_level": level, **fields})(p, a, metric)
        return seal(sign_receipt(draft, p, a, hostile=(REJECT_CMD,), run_id=run, nonce=nonce))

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
    receipt, best = judge(tmp_path, samples, parked=parked and reason is None)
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


# The signed one is the median, so its fields were those of the MCP receipt.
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


@pytest.mark.parametrize("executes_code", [False, True])
def test_a_waiting_quorum_keeps_its_summary(tmp_path: Path, executes_code: bool) -> None:
    """A changed summary counts at settlement, also if the median alone would pass."""

    def lower(service: BountyService) -> None:
        with contextlib.closing(sqlite3.connect(service.store.path)) as conn, conn:
            assert conn.execute("SELECT * FROM pending_quorums").fetchall()[0][1:] == (4, 1)
            conn.execute("UPDATE pending_quorums SET evidence_level = 2, security_acceptance = 0")

    spec = SPEC.model_copy(update={"executes_code": executes_code})
    receipt, best = judge(tmp_path, [signed()] * 3, parked=True, spec=spec, between=lower)
    assert (receipt["security_acceptance"], receipt["evidence_level"]) == (False, 2)
    if executes_code:
        assert (receipt["failure_reason"], best) == ("sandbox not accepted", 80)
    else:
        assert (receipt["verdict"], best) == ("pass", 55)


@pytest.mark.parametrize(
    "statement",
    [
        "DROP TABLE pending_quorums",  # As an older server left it: the table comes back empty.
        "DELETE FROM pending_quorums",
        "UPDATE pending_quorums SET evidence_level = 4",
        "UPDATE pending_quorums SET security_acceptance = 1",
    ],
)
def test_a_waiting_quorum_without_a_summary_earns_nothing(tmp_path: Path, statement: str) -> None:
    def damage(service: BountyService) -> None:
        with contextlib.closing(sqlite3.connect(service.store.path)) as conn, conn:
            conn.execute(statement)
        again = BountyService(
            tmp_path / "state", [SPEC], sample_witness(), principal=None, clock=Clock()
        )
        again.close()

    samples = [plain(run_id=run, request_nonce=run * 16) for run in "abc"]
    receipt, best = judge(tmp_path, samples, parked=True, between=damage)
    refused(receipt, best, "submit it again")


def test_an_untimed_result_of_an_older_server_still_settles(tmp_path: Path) -> None:
    def forget(service: BountyService) -> None:
        with contextlib.closing(sqlite3.connect(service.store.path)) as conn, conn:
            conn.execute("DELETE FROM pending_quorums")

    receipt, best = judge(
        tmp_path, [signed()], metrics=(55.0,), parked=True, spec=GOLOMB, between=forget
    )
    assert (receipt["verdict"], receipt["evidence_level"], best) == ("pass", 4, 55)


def test_an_untimed_bounty_takes_one_anonymous_sample(tmp_path: Path) -> None:
    receipt, best = judge(tmp_path, [plain(run_id=" ")], metrics=(55.0,), spec=GOLOMB)
    assert (receipt["verdict"], receipt["evidence_level"], best) == ("pass", 2, 55)


def test_the_new_table_does_not_change_the_schema_version(tmp_path: Path) -> None:
    """An older server opens the database: it checks the version and names its own columns."""
    service = BountyService(tmp_path, [SPEC], sample_witness(), principal=None)
    with contextlib.closing(sqlite3.connect(service.store.path)) as conn:
        assert conn.execute("PRAGMA user_version").fetchone() == (2,)
        assert len(conn.execute("PRAGMA table_info(leases)").fetchall()) == 9
    service.close()
