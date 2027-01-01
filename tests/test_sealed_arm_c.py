from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import pytest

from swarmlab.rlvr import sealed_arm_c as s
from swarmlab.rlvr.distill import Row
from swarmlab.rlvr.gym_eval import digest

TASK = "cpu-perf-regression-v1:ledger"


def draw(i: int, task: str = TASK, model: str = "qwen") -> Row:
    name = f"sample-{i}"
    diff = f"--- a/main.py\n+++ b/main.py\n@@ -1 +1 @@\n-old\n+return {i}\n"
    return dict(
        problem_id=task,
        problem_family=task,
        repo_id=task,
        harness_id=task,
        attempt_id=name,
        root_attempt_id=name,
        attempt_index=i,
        request_id=f"req-{i}",
        served_model=model,
        provider_model=model,
        provider_model_verified=True,
        rights_class="open_weight_oss",
        token_count=100,
        diff=diff,
        patch_hash=digest(diff),
        raw_sha256=digest(name),
        messages=[
            dict(role="user", content=f"fix {task}"),
            dict(role="assistant", content=diff, reasoning_content=f"because {name}"),
        ],
    )


REPO = [draw(200, "oss-ticket-pack-v1:window")]
HARNESS = [draw(201, "oss-ticket-pack-v1:chunks")]


def events(rows: list[Row]) -> list[Row]:
    keys = ("request_id", "attempt_id", "served_model", "provider_model", "rights_class")
    return [dict(http=200, **{k: r[k] for k in keys}) for r in rows + REPO + HARNESS]


def seal(rows: list[Row]) -> s.SealedArmCManifest:
    return s.partition_and_seal_arm_c(
        42, [TASK], rows, REPO, HARNESS, events(rows), c_reserve_per_task=5, c_selected_per_task=5
    )


def grade(r: Row) -> Row:
    return dict(
        request_id=r["request_id"],
        patch_hash=r["patch_hash"],
        receipt_id="receipt-" + r["request_id"],
        status="scored",
        verdict="PASS",
        witness_verified=True,
        security_acceptance=True,
        evidence_level=2,
        session_host="one",
        witness_host="two",
        sandbox_kind="openswarm_firecracker",
    )


def inputs() -> tuple[s.SealedArmCManifest, list[Row], list[Row]]:
    m = seal([draw(i) for i in range(10)])
    b = [draw(i, model="deepseek-r1") for i in range(10, 15)]
    return m, b, [grade(r) for r in m.records["d_reserve"]]


def match(m: s.SealedArmCManifest, b: list[Row], d: list[Row]) -> s.MatchedArms:
    router = events(b + m.records["c_reserve"] + m.records["d_reserve"])
    return s.match_arms_against_sealed_c(m, m.manifest_digest, b, d, REPO, HARNESS, router)


def test_partition(tmp_path: Path) -> None:
    rows = [draw(i) for i in range(11)]
    m = seal(rows)
    assert m == seal(rows[::-1])
    order = sorted(range(11), key=lambda i: digest(f"42:{TASK}:{i}"))
    assert [r["attempt_index"] for r in m.arm_c] == order[:5]
    assert [r["attempt_index"] for r in m.records["d_reserve"]] == order[5:]
    path = tmp_path / "seal"
    m.write(path)
    assert s.SealedArmCManifest.load(path, m.manifest_digest) == m
    with pytest.raises(ValueError):
        seal(rows[:9])
    with pytest.raises(ValueError):
        replace(m, payload=m.payload + " ").verify(m.manifest_digest)


@pytest.mark.parametrize(
    "change",
    [
        dict(witness_verified=True),
        dict(witness_receipt_id=None),
        dict(attempt_index=1),
        dict(request_id="req-1"),
        dict(problem_id=REPO[0]["problem_id"]),
    ],
)
def test_bad_draw(change: Row) -> None:
    rows = [draw(i) for i in range(11)]
    rows[0].update(change)
    with pytest.raises(ValueError):
        seal(rows)


def test_fixed() -> None:
    m, b, d = inputs()
    before = m.arm_c_digest
    b.insert(0, dict(draw(20, model="deepseek-r1"), token_count=101))
    result = match(m, b, d)
    assert result.arms[s.C] == m.arm_c
    assert {sum(r["token_count"] for r in arm) for arm in result.arms.values()} == {500}
    b.pop()
    with pytest.raises(ValueError, match="infeasible"):
        match(m, b, d)
    assert before == m.arm_c_digest
    m.verify(m.manifest_digest)


@pytest.mark.parametrize("case", ["teacher", "id", "answer", "patch", "held"])
def test_bad_b(case: str) -> None:
    m, b, d = inputs()
    c = m.arm_c[0]
    if case == "teacher":
        for row in b:
            row.update(served_model="qwen", provider_model="qwen")
    elif case == "id":
        b[0]["request_id"] = c["request_id"]
    elif case == "answer":
        b[0]["messages"][-1]["content"] = c["diff"].upper().strip()
    elif case == "patch":
        patch = c["diff"] + "  "
        b[0].update(diff=patch, patch_hash=digest(patch))
    else:
        b[0] = REPO[0]
    with pytest.raises(ValueError):
        match(m, b, d)


@pytest.mark.parametrize(
    "change",
    [
        dict(witness_verified=False),
        dict(sandbox_kind="bwrap"),
        dict(evidence_level=1),
        dict(security_acceptance=False),
        dict(session_host="two"),
        dict(patch_hash="wrong"),
    ],
)
def test_bad_d(change: Row) -> None:
    m, b, d = inputs()
    d[0].update(change)
    with pytest.raises(ValueError):
        match(m, b, d)


def test_contrast() -> None:
    m, b, d = inputs()
    result = match(m, b, d)
    ledger = [grade(r) for r in m.arm_c]
    audit = s.audit_sealed_arm_c_contrast
    assert audit(m, result, ledger)["reason"] == "insufficient_contrast"
    assert s._gate(199, 801, 0, Fraction(1, 5))[1] == "insufficient_contrast"
    assert s._gate(1, 143, 0, Fraction(1, 5))[1] == "insufficient_contrast"
    ledger[0]["verdict"] = "FAIL"
    report = audit(m, result, ledger)
    assert report["contrast_gate_passed"] and report["failure_rate"] == Fraction(1, 5)
    assert report["per_task"][TASK]["failed"] == 1
    assert report["overlap"]["patch_hash"] == 0
    ledger[1]["verdict"] = "ERROR"
    assert audit(m, result, ledger)["reason"] == "unresolved_audit_grades"
    for key in ("patch_hash", "request_id"):
        with pytest.raises(ValueError):
            audit(m, result, [{**ledger[0], key: "bad"}, *ledger[1:]])
    assert m.arm_c == result.arms[s.C]
    assert all(not r["witness_verified"] for r in m.arm_c)
