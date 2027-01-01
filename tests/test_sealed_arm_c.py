from collections import deque
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import pytest

from swarmlab.contracts.models import EvidenceLevel, Verdict
from swarmlab.rlvr import distill, gym_eval, heldout_eval_packs
from swarmlab.rlvr import sealed_arm_c as s
from swarmlab.rlvr.distill import Row
from swarmlab.rlvr.gym_eval import canonical, digest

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


REPO = [draw(200 + i, f"repo:held-{i}") for i in range(4)]
HARNESS = [draw(210 + i, f"harness:held-{i}") for i in range(4)]


def events(rows: list[Row]) -> list[Row]:
    keys = ("request_id", "attempt_id", "served_model", "provider_model", "rights_class")
    return [dict(http=200, **{k: r[k] for k in keys}) for r in rows + REPO + HARNESS]


def seal(rows: list[Row], reserve: int = 5) -> s.SealedArmCManifest:
    return s.partition_and_seal_arm_c(
        42,
        [TASK],
        rows,
        REPO,
        HARNESS,
        events(rows),
        c_reserve_per_task=reserve,
        c_selected_per_task=5,
        min_families=1,
    )


def grade(r: Row) -> Row:
    return dict(
        request_id=r["request_id"],
        patch_hash=r["patch_hash"],
        receipt_id="receipt-" + r["request_id"],
        status="scored",
        verdict=Verdict.PASS.value,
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
    return s.match_arms_against_sealed_c(
        m, m.manifest_digest, b, d, REPO, HARNESS, router, min_families=1
    )


def test_partition(tmp_path: Path) -> None:
    rows = [draw(i) for i in range(11)]
    m = seal(rows)
    assert m == seal(rows[::-1])
    order = sorted(range(11), key=lambda i: digest(canonical([42, TASK, i])))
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
        dict(passed=True),
        dict(signature_hex="x"),
        dict(metadata={"seed": ({"receipt_id": "leak"},)}),
        dict(messages=({"role": "user", "passed": False},)),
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


@pytest.mark.parametrize("nested", [True, False])
@pytest.mark.parametrize("field", ["seed", "temperature", "max_tokens"])
def test_generation_types(field: str, nested: bool) -> None:
    rows = [draw(i) for i in range(11)]
    for value in ("passed", "verdict=fail", "receipt-123", True):
        fields = {field: value}
        rows[0].update({"metadata": fields} if nested else fields)
        with pytest.raises(ValueError, match="unexpected"):
            seal(rows)


@pytest.mark.parametrize("suffix", ["", "-v2"])
def test_pack_alias(suffix: str) -> None:
    for pack, caller in (("algo-opt-pack", []), ("custom", ["custom-v1:longest_lis"])):
        with pytest.raises(ValueError, match="held-out task"):
            s.partition_and_seal_arm_c(
                1, [f"{pack}{suffix}:longest_lis"], [], REPO, HARNESS, [], held_out_tasks=caller
            )


def test_reserve_eligibility() -> None:
    rows = [draw(i) for i in range(10)]
    m = seal(rows)
    del rows[m.arm_c[0]["attempt_index"]]["messages"][-1]["reasoning_content"]
    assert seal(rows).arm_c[0]["request_id"] == m.arm_c[0]["request_id"]
    bad = rows[int(m.records["d_reserve"][0]["attempt_index"])]
    bad["problem_family"] = "other"
    with pytest.raises(ValueError, match="problem_family"):
        seal(rows)
    data = m.records
    data["d_reserve"][0]["problem_family"] = "other"
    raw = canonical(data)
    with pytest.raises(ValueError, match="problem_family"):
        replace(m, payload=raw, manifest_digest=digest(raw)).verify(digest(raw))
    bad["problem_family"] = TASK
    del bad["messages"][-1]["reasoning_content"]
    with pytest.raises(ValueError, match="shortfall"):
        seal(rows)


def test_invalid_held(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(HARNESS[0], "rights_class", "unknown")
    with pytest.raises(ValueError, match="unusable held-out"):
        seal([draw(i) for i in range(10)])


@pytest.mark.parametrize("edit", [True, False])
def test_firewall_before_selection(edit: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    reply = "This is the held-out assistant response."
    monkeypatch.setitem(HARNESS[0]["messages"][-1], "content", reply)

    def link(row: Row) -> None:
        if edit:
            patch = "diff --git a/main.py b/main.py\n" + REPO[0]["diff"]
            row.update(diff=patch, patch_hash=digest(patch))
        else:
            row["messages"][-1]["content"] = reply

    rows = [draw(i) for i in range(12)]
    first = int(seal(rows).arm_c[0]["attempt_index"])
    link(rows[first])
    m = seal(rows)
    assert m.records["exclusions"] == [
        dict(problem_id=TASK, attempt_index=first, reason="held_out_firewall_link")
    ]
    reserve = m.records["d_reserve"]
    b = [draw(i, model="deepseek-r1") for i in range(30, 36)]
    link(b[0])
    b[0]["root_attempt_id"] = reserve[0]["root_attempt_id"]
    result = match(m, b, [grade(r) for r in reserve])
    assert b[0] not in result.arms[s.B]
    assert reserve[0]["request_id"] not in {r["request_id"] for r in result.arms[s.D]}


@pytest.mark.parametrize("failed_d", [False, True])
def test_reserve_bridge(failed_d: bool) -> None:
    m = seal([draw(i) for i in range(12)], reserve=6)
    d = [grade(r) for r in m.records["d_reserve"]]
    bridge = m.records["c_reserve"][-1]
    if failed_d:
        bridge = m.records["d_reserve"][-1]
        d[-1].update(verdict="fail", evidence_level=0, witness_verified=False)
    b = [draw(i, model="deepseek-r1") for i in range(30, 36)]
    b[0]["root_attempt_id"] = bridge["attempt_id"]
    spare = draw(40, model="deepseek-r1")
    spare.update(root_attempt_id=REPO[0]["attempt_id"], token_count=None)
    spare["messages"][-1]["content"] = bridge["diff"]
    assert match(m, [*b, spare], d).arms[s.B] == match(m, b[1:], d).arms[s.B]


def test_decode_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    from swarmlab.rlvr import arm_matcher

    monkeypatch.setattr(arm_matcher, "_MAX_DECODED_CHARS", 4096)
    rows = [draw(i) for i in range(12)]
    rows[0]["messages"][-1]["content"] = "x" * 8192
    rows[1]["root_attempt_id"] = rows[0]["attempt_id"]
    reasons = {r["attempt_index"]: r["reason"] for r in seal(rows).records["exclusions"]}
    assert reasons == {0: "decode_limit", 1: "decode_limit_link"}
    m, b, d = inputs()
    spare = draw(40, model="deepseek-r1")
    spare["messages"][-1]["content"] = "x" * 8192
    spare["root_attempt_id"] = b[0]["attempt_id"]
    with pytest.raises(ValueError, match="infeasible"):
        match(m, [*b, spare], d)
    spare["root_attempt_id"] = m.arm_c[0]["attempt_id"]
    with pytest.raises(ValueError, match="decode_limit_link"):
        match(m, [*b, spare], d)
    spare["root_attempt_id"] = REPO[0]["attempt_id"]
    with pytest.raises(ValueError, match="decode_limit: a row linked"):
        match(m, [*b, spare], d)


@pytest.mark.parametrize("number", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_bridge(number: float) -> None:
    m, b, d = inputs()
    spare = draw(40, model="deepseek-r1")
    spare["extra"] = {"bad": number}
    assert match(m, [*b, spare], d) == match(m, b, d)
    spare["root_attempt_id"] = b[0]["attempt_id"]
    spare["messages"][-1]["content"] = REPO[0]["diff"]
    with pytest.raises(ValueError, match="infeasible"):
        match(m, [*b, spare], d)


@pytest.mark.parametrize("metadata", [False, True])
@pytest.mark.parametrize("source", ["spare", "c_reserve", "d_reserve"])
def test_multiturn_claim(metadata: bool, source: str) -> None:
    m = seal([draw(i) for i in range(12)], reserve=6)
    d = [grade(r) for r in m.records["d_reserve"]]
    b = [draw(i, model="deepseek-r1") for i in range(30, 35)]
    if source == "spare":
        b.append(dict(draw(40, model="deepseek-r1"), token_count=None))
        other = b[-1]
    else:
        other = m.records[source][-1]
        if source == "d_reserve":
            d[-1].update(verdict="fail", evidence_level=0, witness_verified=False)
    part = b[0].setdefault("metadata", {}) if metadata else b[0]
    part["request_ids"] = [b[0]["request_id"], other["request_id"]]
    with pytest.raises(ValueError, match="infeasible"):
        match(m, b, d)


def test_missing_scalar_request() -> None:
    m, b, d = inputs()
    b[0].update(request_id=None, request_ids=[b[0]["request_id"]])
    with pytest.raises(ValueError, match="infeasible"):
        match(m, b, d)


@pytest.mark.parametrize(
    "extra",
    [
        {1: REPO[0]["diff"], "1": "safe"},
        {True: REPO[0]["diff"], "true": "safe"},
        {None: REPO[0]["diff"], "null": "safe"},
        {float("nan"): REPO[0]["diff"], float("nan"): "safe"},
        {1: REPO[0]["diff"]},
    ],
)
def test_non_string_bridge_keys(extra: object) -> None:
    m, b, d = inputs()
    spare = dict(draw(40, model="deepseek-r1"), extra=extra)
    with pytest.raises(ValueError, match=r"^unserializable b_rows entry$"):
        match(m, [*b, spare], d)


@pytest.mark.parametrize("field", ["messages", "lineage_attempt_ids", "request_ids"])
def test_tuple_bridge_fields(field: str) -> None:
    m, b, d = inputs()
    spare = draw(40, model="deepseek-r1")
    spare[field] = {
        "messages": tuple(REPO[0]["messages"]),
        "lineage_attempt_ids": (REPO[0]["attempt_id"],),
        "request_ids": (b[0]["request_id"],),
    }[field]
    with pytest.raises(ValueError, match=r"^unserializable b_rows entry$"):
        match(m, [*b, spare], d)


@pytest.mark.parametrize("kind", ["bytes", "deque", "tuple_key", "cycle"])
def test_unserializable_bridge(kind: str) -> None:
    m, b, d = inputs()
    spare = draw(40, model="deepseek-r1")
    spare["root_attempt_id"] = b[0]["attempt_id"]
    if kind == "bytes":
        spare["diff"] = REPO[0]["diff"].encode()
    elif kind == "deque":
        spare["messages"] = deque(REPO[0]["messages"])
    elif kind == "tuple_key":
        spare["extra"] = {("hidden",): REPO[0]["diff"]}
    else:
        spare["cycle"] = spare
    with pytest.raises(ValueError, match=r"^unserializable b_rows entry$"):
        match(m, [*b, spare], d)


@pytest.mark.parametrize("depth", [128, 991, 1500])
def test_deep_spare_stays_in_firewall(depth: int) -> None:
    m, b, d = inputs()
    spare = draw(40, model="deepseek-r1")
    nested: object = None
    for _ in range(depth):
        nested = [nested]
    spare["extra"] = nested
    assert s._sanitize_b_row(spare)[2] == depth + 1
    try:
        result = match(m, [*b, spare], d)
    except ValueError as exc:
        assert depth >= 991 and str(exc) == "unserializable b_rows entry"
        assert isinstance(exc.__cause__, RecursionError)
        return
    assert result == match(m, b, d)
    with pytest.raises(ValueError, match="infeasible"):
        match(m, [*b[1:], spare], d)
    spare.update(root_attempt_id=m.arm_c[0]["attempt_id"], parent_attempt_id=REPO[0]["attempt_id"])
    with pytest.raises(ValueError, match=r"held_out_firewall_link|decode_limit: a row linked"):
        match(m, [*b, spare], d)


def test_rejected_request_claim() -> None:
    m, b, d = inputs()
    spare = dict(draw(40, model="deepseek-r1"), token_count=None, request_id=b[0]["request_id"])
    router = events(b + m.records["c_reserve"] + m.records["d_reserve"])
    with pytest.raises(ValueError, match="infeasible"):
        s.match_arms_against_sealed_c(
            m, m.manifest_digest, [*b, spare], d, REPO, HARNESS, router, min_families=1
        )


def test_malformed_spares() -> None:
    m, b, d = inputs()
    d[0]["evidence_level"] = EvidenceLevel.LIMITED
    router = events(b + m.records["c_reserve"] + m.records["d_reserve"])
    spares = [draw(i, model="deepseek-r1") for i in range(30, 33)]
    router.extend(events(spares)[:3])
    spares[0]["metadata"] = False
    for row, key in zip(spares[1:], ("served_model", "token_count"), strict=True):
        row["metadata"] = {key: row.pop(key)}
    result = s.match_arms_against_sealed_c(
        m, m.manifest_digest, spares + b, d, REPO, HARNESS, router, min_families=1
    )
    assert result == match(m, b, d)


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
    ledger[0].update(verdict=Verdict.FAIL.value, evidence_level=0, witness_verified=False)
    report = audit(m, result, ledger)
    assert report["contrast_gate_passed"] and report["c_failure_rate_str"] == "1/5"
    canonical(report)
    assert report["per_task"][TASK]["failed"] == 1
    assert report["overlap"]["patch_hash"] == 0
    ledger[1]["verdict"] = "ERROR"
    assert audit(m, result, ledger)["reason"] == "unresolved_audit_grades"
    for key in ("patch_hash", "request_id"):
        with pytest.raises(ValueError):
            audit(m, result, [{**ledger[0], key: "bad"}, *ledger[1:]])
    assert m.arm_c == result.arms[s.C]
    assert all(not r["witness_verified"] for r in m.arm_c)


def test_audit_binding() -> None:
    m, b, d = inputs()
    result = match(m, b, d)
    ledger = [grade(r) for r in m.arm_c]
    audit = s.audit_sealed_arm_c_contrast
    for bad in (
        dict(sandbox_kind="bwrap"),
        dict(session_host="two"),
        dict(status="error"),
        dict(receipt_id=""),
        dict(verdict="FAIL"),
        dict(verdict=1),
        dict(verdict="pass", witness_verified=False),
    ):
        first = {**ledger[0], "verdict": "fail", **bad}
        assert audit(m, result, [first, *ledger[1:]])["reason"] == "unresolved_audit_grades"
    for threshold in (0, -1, 2):
        with pytest.raises(ValueError):
            audit(m, result, ledger, Fraction(threshold))
    with pytest.raises(ValueError):
        audit(m, result, ledger, expected_arm_c_digest="wrong")
    for receipt in (d[0]["receipt_id"], ledger[1]["receipt_id"]):
        with pytest.raises(ValueError):
            audit(m, result, [dict(ledger[0], receipt_id=receipt), *ledger[1:]])
    with pytest.raises(ValueError, match="receipt_id"):
        audit(m, result, ledger, d_receipt_ids=[" " + ledger[0]["receipt_id"].upper()])
    del ledger[0]["request_id"]
    with pytest.raises(ValueError):
        audit(m, result, ledger)


def test_spare_and_conflicts() -> None:
    m = seal([draw(i) for i in range(12)])
    d = [grade(r) for r in m.records["d_reserve"]]
    b = [draw(i, model="deepseek-r1") for i in range(30, 37)]
    for row, source in zip(b, [m.arm_c[0], m.records["d_reserve"][0]], strict=False):
        row.update(diff=source["diff"], patch_hash=source["patch_hash"])
    d[-1].update(verdict="fail", evidence_level=0, witness_verified=False)
    result = match(m, b, d)
    assert result == match(m, b[::-1], d[::-1])
    assert (result.d_passed_count, result.d_failed_count, result.d_unresolved_count) == (6, 1, 0)
    router = events(b + m.records["c_reserve"] + m.records["d_reserve"])
    for limit in (dict(max_token_budget=499), dict(max_task_combinations=1), dict(max_work=1)):
        with pytest.raises(ValueError, match="work_limit_reached"):
            s.match_arms_against_sealed_c(
                m, m.manifest_digest, b, d, REPO, HARNESS, router, min_families=1, **limit
            )
    d[-1]["status"] = "error"
    with pytest.raises(ValueError, match="unresolved_d_grades"):
        match(m, b, d)


def test_prefilter_and_duplicate_receipts() -> None:
    m, b, d = inputs()
    expected = match(m, b, d)
    extras = [draw(i, model="deepseek-r1") for i in range(50, 54)]
    extras[0]["rights_class"] = "unknown"
    extras[1]["messages"] = []
    extras[2]["raw_sha256"] = m.arm_c[0]["raw_sha256"]
    extras[3]["attempt_id"] = m.arm_c[0]["attempt_id"]
    router = events(b + m.records["c_reserve"] + m.records["d_reserve"] + extras[:3])
    assert expected == s.match_arms_against_sealed_c(
        m, m.manifest_digest, extras + b, d, REPO, HARNESS, router, min_families=1
    )
    d[0].update(receipt_id=d[1]["receipt_id"], verdict="fail")
    with pytest.raises(ValueError, match="duplicate"):
        match(m, b, d)
    del d[0]["request_id"]
    with pytest.raises(ValueError, match="request_id"):
        match(m, b, d)


def test_teacher_alias() -> None:
    m = seal([draw(i, model="qwen3-coder") for i in range(10)])
    b = [draw(i, model="qwen3-coder-fp8") for i in range(10, 15)]
    with pytest.raises(ValueError, match="distinct B"):
        match(m, b, [grade(r) for r in m.records["d_reserve"]])


def test_attrition_and_storage(tmp_path: Path) -> None:
    rows = [draw(i) for i in range(13)]
    del rows[0]["diff"]
    rows[1]["raw_sha256"] = 10**63
    rows[2]["root_attempt_id"] = rows[3]["root_attempt_id"]
    m = seal(rows)
    assert m.records["expected_draw_counts"] == {TASK: 13}
    assert len(m.records["exclusions"]) == 3
    assert any(r["reason"] == "no_patch" for r in m.records["exclusions"])
    path = tmp_path / "seal"
    m.write(path)
    with pytest.raises(FileExistsError):
        m.write(path)
    link = tmp_path / "link"
    link.symlink_to(path)
    with pytest.raises((ValueError, OSError)):
        m.write(link)
    with pytest.raises((ValueError, OSError)):
        m.load(link, m.manifest_digest)
    for raw in (
        "NaN",
        "{}",
        canonical(dict(m.records, extra=True)),
        canonical(dict(m.records, unverified_matched=m.records["d_reserve"])),
        canonical(dict(m.records, c_reserve=[{}])),
    ):
        path.write_text(raw)
        with pytest.raises(ValueError):
            m.load(path, digest(raw))
        with pytest.raises(ValueError):
            m.load(path, m.manifest_digest)


def test_family_and_registry() -> None:
    rows = [draw(i) for i in range(20)]
    for minimum in (0, 16):
        with pytest.raises(ValueError, match="families"):
            s.partition_and_seal_arm_c(
                1, [TASK], rows, REPO, HARNESS, events(rows), min_families=minimum
            )
    m, b, d = inputs()
    with pytest.raises(ValueError, match="families"):
        s.match_arms_against_sealed_c(m, m.manifest_digest, b, d, REPO, HARNESS, [])
    tasks = heldout_eval_packs.load_gym_tasks()
    held = next(t.problem_id for t in tasks if t.held_out)
    with pytest.raises(ValueError, match="locked"):
        s.partition_and_seal_arm_c(1, [held], [], REPO, HARNESS, [], held_out_tasks=[])
    with pytest.raises(ValueError, match="task list"):
        s.partition_and_seal_arm_c(1, ["bare"], [], REPO, HARNESS, [])
    names = [t.problem_id for t in tasks if not t.held_out][:3]
    rows = [draw(i, names[i // 3]) for i in range(9)]
    for r in rows[:6]:
        r["problem_family"] = "shared"
    with pytest.raises(ValueError, match="families"):
        s.partition_and_seal_arm_c(
            1,
            names,
            rows,
            REPO,
            HARNESS,
            events(rows),
            min_families=1,
            c_reserve_per_task=1,
            c_selected_per_task=1,
        )


def test_end_to_end(tmp_path: Path) -> None:
    tasks = [t.problem_id for t in heldout_eval_packs.load_gym_tasks() if not t.held_out][:16]
    rows = [draw(i * 2 + j, t) for i, t in enumerate(tasks) for j in range(2)]
    b = [draw(100 + i, t, "deepseek-r1") for i, t in enumerate(tasks)]
    router = events(rows + b)
    m = s.partition_and_seal_arm_c(
        42,
        tasks,
        rows,
        REPO,
        HARNESS,
        router,
        c_reserve_per_task=1,
        c_selected_per_task=1,
    )
    d = [grade(r) for r in m.records["d_reserve"]]
    result = s.match_arms_against_sealed_c(m, m.manifest_digest, b, d, REPO, HARNESS, router)
    arms = result.arms
    for group in arms.values():
        assert [r["problem_id"] for r in group] == tasks
    for name, group in (
        ("openfrontier", arms[s.B]),
        ("unverified", arms[s.C]),
        ("sft_train", arms[s.D]),
        ("held_out_repo", REPO),
        ("held_out_harness", HARNESS),
        ("router", router),
    ):
        (tmp_path / f"{name}.jsonl").write_text("".join(canonical(r) + "\n" for r in group))
    out = tmp_path / "built"
    distill.build_ablation(tmp_path, tmp_path / "router.jsonl", out, gym_eval.STUDENT)
    assert gym_eval.preflight(out / "manifest.json").budget == 1600
    ledger = [dict(grade(r), verdict="fail", evidence_level=0) for r in m.arm_c]
    assert s.audit_sealed_arm_c_contrast(m, result, ledger)["contrast_gate_passed"]
