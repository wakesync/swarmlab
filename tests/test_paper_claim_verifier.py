"""Real paired executions and negative controls."""

import json
import subprocess
import sys
from hashlib import sha256

import pytest
from pydantic import ValidationError

from swarmlab.contracts.pack_spec import parse_pack_spec
from swarmlab.science import paper_claim_verifier as verifier
from swarmlab.science.benchmark_papers import artifact, benchmark_papers
from swarmlab.science.paper_claim_verifier import (
    ClaimCheckSpec,
    PaperSpec,
    adversarial_checks,
    compile_claim_to_pack_spec,
    verify_paper,
)

PAPERS = benchmark_papers()


@pytest.mark.parametrize(
    ("paper", "expected"),
    zip(PAPERS, ((64,) * 3, (16383,) * 3, (29729, 29759, 29789)), strict=True),
)
def test_executable(paper: PaperSpec, expected: tuple[int, ...]) -> None:
    claim = paper.claims[0]
    plan = compile_claim_to_pack_spec(paper, claim)
    assert parse_pack_spec(plan.pack.model_dump_json()) == plan.pack
    run = subprocess.run(
        (sys.executable, *plan.pack.verify.command[1:]), capture_output=True, check=True
    )
    (receipt,) = verify_paper(paper)
    assert plan.pack.verify.validate_output_payload(json.loads(run.stdout)) == receipt.costs[1]
    assert receipt.verdict == "VERIFIED" and receipt.savings == expected
    assert len(receipt.raw_sha256) == 6
    assert receipt.raw_sha256[1] == sha256(run.stdout).hexdigest()
    assert receipt.receipt_id == verify_paper(paper)[0].receipt_id
    inflated, swapped = adversarial_checks(paper, claim)
    assert inflated.verdict == swapped.verdict == "CONTRADICTED"
    assert inflated.savings == expected and swapped.savings == tuple(-x for x in expected)
    assert inflated.receipt_id != receipt.receipt_id


@pytest.mark.parametrize(
    "fault",
    [
        "NaN",
        "Infinity",
        "-1",
        "true",
        "0",
        "1000000001",
        "511",
        '512,"cost":512',
        "missing",
        "crash",
    ],
)
def test_bad_worker(monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    paper = PAPERS[0]
    plan = compile_claim_to_pack_spec(paper, paper.claims[0])
    raw = artifact("products", "reference", 0).replace(b'"cost":512', b'"cost":' + fault.encode())
    script = {"missing": "pass", "crash": "raise SystemExit(2)"}.get(
        fault, f"import sys;sys.stdout.buffer.write({raw!r})"
    )
    bad = plan.model_copy(
        update={"commands": (("python3", "-I", "-c", script), *plan.commands[1:])}
    )

    def compile_bad(*args: object) -> verifier.ExecutionPlan:
        return bad

    monkeypatch.setattr(verifier, "compile_claim_to_pack_spec", compile_bad)
    assert verify_paper(paper)[0].verdict == "EXECUTION_ERROR"


def test_guest_only() -> None:
    paper = PAPERS[1]
    claim = paper.claims[0].model_copy(update={"backend": "firecracker_spec"})
    guest = paper.model_copy(update={"claims": (claim,)})
    plan = compile_claim_to_pack_spec(guest, claim)
    assert plan.pack.isolation.per_rep_tmp and plan.pack.isolation.network_mode == "none"
    assert len(plan.commands) == 6 and plan.commands[1] == plan.pack.verify.command
    assert verifier.ExecutionPlan.model_validate_json(plan.model_dump_json()) == plan
    (receipt,) = verify_paper(guest)
    assert receipt.verdict == "INCONCLUSIVE" and not receipt.raw_sha256


def test_consistency_and_tolerance() -> None:
    paper = PAPERS[2]
    for tolerance, expected in ((0, "INCONCLUSIVE"), (30, "VERIFIED")):
        check = ClaimCheckSpec(metric="comparisons", minimum_saving=29759, tolerance=tolerance)
        claim = paper.claims[0].model_copy(update={"check": check})
        assert verify_paper(paper.model_copy(update={"claims": (claim,)}))[0].verdict == expected


@pytest.mark.parametrize(
    "update",
    [
        {"minimum_saving": True},
        {"minimum_saving": 0},
        {"tolerance": 64},
        {"direction": "any"},
        {"extra": 1},
    ],
)
def test_invalid(update: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        ClaimCheckSpec.model_validate({"metric": "products", "minimum_saving": 64, **update})
    with pytest.raises(ValidationError):
        PaperSpec.model_validate(PAPERS[0].model_copy(update={"claims": PAPERS[0].claims * 2}))


def test_missing_pair(monkeypatch: pytest.MonkeyPatch) -> None:
    paper = PAPERS[0]
    plan = compile_claim_to_pack_spec(paper, paper.claims[0])

    def truncated(*args: object) -> verifier.ExecutionPlan:
        return plan.model_copy(update={"commands": plan.commands[:-2]})

    monkeypatch.setattr(verifier, "compile_claim_to_pack_spec", truncated)
    assert verify_paper(paper)[0].verdict == "EXECUTION_ERROR"
