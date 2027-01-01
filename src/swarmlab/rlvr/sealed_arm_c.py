"""Offline Gym selection. Pin manifest_digest externally before releasing D for replay.

Inputs are flat distill rows, trusted router events and independent validated score
projections (not raw RPCs). Signature checks, raw blob storage, tokenizer and final
build_ablation/preflight belong to the collector/exporter. No grader runs here.
"""

import json
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
from pathlib import Path
from typing import Any, cast

from swarmlab.rlvr import arm_matcher, distill
from swarmlab.rlvr._bounded import loads_strict_json, read_bounded_bytes
from swarmlab.rlvr.gym_eval import canonical, digest

Row = dict[str, Any]
B, C, D = "openfrontier", "unverified_matched", "swarmlab_verified"
_LIMIT = 64 << 20


@dataclass(frozen=True, slots=True)
class SealedArmCManifest:
    # Store only immutable bytes/text; every view is a detached copy.
    payload: str
    arm_c_digest: str
    manifest_digest: str

    @property
    def records(self) -> Row:
        return json.loads(self.payload)

    @property
    def arm_c(self) -> list[Row]:
        return self.records[C]

    def verify(self, expected_digest: str) -> None:
        if digest(self.payload) != self.manifest_digest or expected_digest != self.manifest_digest:
            raise ValueError("manifest digest mismatch")
        if digest(canonical(self.arm_c)) != self.arm_c_digest:
            raise ValueError("sealed C digest mismatch")

    def write(self, path: Path) -> None:
        self.verify(self.manifest_digest)
        with path.open("xb") as stream:
            stream.write(self.payload.encode())

    @classmethod
    def load(cls, path: Path, expected_digest: str) -> "SealedArmCManifest":
        raw = read_bounded_bytes(path, max_bytes=_LIMIT, refuse_ancestor_symlinks=True).decode()
        if digest(raw) != expected_digest or canonical(loads_strict_json(raw)) != raw:
            raise ValueError("invalid manifest")
        return cls(raw, digest(canonical(json.loads(raw)[C])), expected_digest)


def _clean(value: Any) -> None:
    if type(value) is dict:
        fields = cast(Row, value)
        for key, child in fields.items():
            name = key.casefold()
            if name == "witness_verified" and child is False:
                continue
            if re.search(
                "receipt|witness|verdict|reward|evidence_level|security_acceptance|sandbox_kind",
                name,
            ):
                raise ValueError("pre-existing Witness data")
            _clean(child)
    elif type(value) is list:
        items = cast(list[Any], value)
        for item in items:
            _clean(item)


def _validate(rows: list[Row], tasks: Sequence[str], held: Row, events: list[Row]) -> None:
    if not held["repo"] or not held["harness"]:
        raise ValueError("both held-out splits required")
    distill.validate_splits(rows, held["repo"], held["harness"])
    for row in rows:
        _clean(row)
        task = row.get("problem_id")
        if (
            "metadata" in row
            or task not in tasks
            or distill.canonical_problem_id(row) != task
            or distill.training_marker(row)
            or not isinstance(row.get("request_id"), str)
            or not row["request_id"].strip()
            or type(row.get("attempt_index")) is not int
            or row["attempt_index"] < 0
            or type(row.get("token_count")) is not int
            or not 0 < row["token_count"] <= arm_matcher.MAX_ROW_TOKENS
            or row.get("token_count_method", "student_tokenizer") != "student_tokenizer"
            or not re.fullmatch("[0-9a-f]{64}", str(row.get("raw_sha256")))
            or row.get("patch_hash") != distill.witness_binding(row)[2]
            or distill.classify_data_rights(row) != "green"
        ):
            raise ValueError("invalid draw or held-out task")
    if len({r["request_id"] for r in rows}) != len(rows):
        raise ValueError("duplicate request_id")
    enriched = distill.enrich_provenance_from_router_events(rows, events)
    if any(distill.classify_data_rights(r) != "green" for r in enriched):
        raise ValueError("router provenance missing or conflicting")


def partition_and_seal_arm_c(
    draw_seed: int,
    tasks: Sequence[str],
    draws: Sequence[Row],
    held_out_repo: list[Row],
    held_out_harness: list[Row],
    router_events: list[Row],
    *,
    c_reserve_per_task: int = 16,
    c_selected_per_task: int = 2,
) -> SealedArmCManifest:
    """Rank by SHA256(seed:canonical_problem_id:attempt_index), in frozen task order."""
    n, k = c_reserve_per_task, c_selected_per_task
    if (
        not tasks
        or len(set(tasks)) != len(tasks)
        or any(type(i) is not int for i in (draw_seed, n, k))
        or not 0 < k <= n
    ):
        raise ValueError("invalid task list or quota")
    held = dict(repo=held_out_repo, harness=held_out_harness)
    rows: list[Row] = [dict(r) for r in draws]
    _validate(rows, tasks, held, router_events)
    if len({(r["problem_id"], r["attempt_index"]) for r in rows}) != len(rows):
        raise ValueError("duplicate attempt index")
    if len({r["served_model"] for r in rows}) != 1:
        raise ValueError("expected one C/D teacher")
    reserves: list[Row] = []
    remaining: list[Row] = []
    selected: list[Row] = []
    exclusions: list[Row] = []
    seen: set[str] = set()
    for task in tasks:
        eligible: list[Row] = []
        for row in sorted(
            (r for r in rows if r["problem_id"] == task),
            key=lambda r: digest(f"{draw_seed}:{task}:{r['attempt_index']}"),
        ):
            row["witness_verified"] = False
            if row["patch_hash"] in seen:
                exclusions.append(dict(row, exclusion_reason="duplicate_patch"))
            else:
                eligible.append(row)
                seen.add(row["patch_hash"])
        if len(eligible) < n + k:
            raise ValueError(f"reserve shortfall: {task}")
        reserves.extend(eligible[:n])
        remaining.extend(eligible[n:])
        selected.extend(eligible[:k])
    payload = canonical(
        dict(
            seed=draw_seed,
            tasks=tasks,
            held_digest=digest(canonical(held)),
            quota=k,
            reserve_size=n,
            c_reserve=reserves,
            d_reserve=remaining,
            exclusions=exclusions,
            unverified_matched=selected,
        )
    )
    if len(payload.encode()) > _LIMIT:
        raise ValueError("manifest too large")
    return SealedArmCManifest(payload, digest(canonical(selected)), digest(payload))


def _select(pool: list[Row], tasks: list[str], quota: int, target: int) -> list[Row]:
    """Exact multiple-choice subset sum. Bit i means i tokens are reachable."""
    options: list[dict[int, tuple[Row, ...]]] = []
    reachable = [1]
    mask = (1 << (target + 1)) - 1
    for task in tasks:
        choices: dict[int, tuple[Row, ...]] = {}
        bits = 0
        for group in combinations((r for r in pool if r["problem_id"] == task), quota):
            cost = sum(r["token_count"] for r in group)
            if cost <= target and cost not in choices:
                choices[cost] = group
                bits |= reachable[-1] << cost
        options.append(choices)
        reachable.append(bits & mask)
    if not reachable[-1] >> target:
        raise ValueError("infeasible exact budget or quota")
    result: list[Row] = []
    for i in reversed(range(len(tasks))):
        for cost, group in options[i].items():
            if cost <= target and (reachable[i] >> (target - cost)) & 1:
                target -= cost
                result.extend(group)
                break
    return result


def _bound(rows: list[Row], ledger: Sequence[Row]) -> list[Row]:
    index = {r["request_id"]: r for r in ledger}
    if len(index) != len(ledger) or set(index) != {r["request_id"] for r in rows}:
        raise ValueError("missing, duplicate or foreign request_id")
    grades = [index[r["request_id"]] for r in rows]
    for row, grade in zip(rows, grades, strict=True):
        if grade.get("patch_hash") != row["patch_hash"]:
            raise ValueError("patch_hash mismatch")
    return grades


def _positive(g: Row) -> bool:
    hosts = [g.get(k) for k in ("session_host", "witness_host")]
    if not all(isinstance(h, str) and h.strip() for h in hosts):
        return False
    hosts = [str(h).strip().casefold() for h in hosts]
    level = g.get("evidence_level")
    return (
        g.get("status") == "scored"
        and g.get("verdict") == "PASS"
        and g.get("witness_verified") is True
        and g.get("security_acceptance") is True
        and g.get("sandbox_kind") == "openswarm_firecracker"
        and type(level) is int
        and 2 <= level <= 4
        and all(hosts)
        and hosts[0] != hosts[1]
        and isinstance(g.get("receipt_id"), str)
        and bool(g["receipt_id"].strip())
    )


@dataclass(frozen=True, slots=True)
class MatchedArms:
    manifest_digest: str
    export: str
    export_digest: str

    @property
    def arms(self) -> dict[str, list[Row]]:
        return json.loads(self.export)


def match_arms_against_sealed_c(
    seal: SealedArmCManifest,
    expected_digest: str,
    b_rows: list[Row],
    d_ledger: Sequence[Row],
    held_out_repo: list[Row],
    held_out_harness: list[Row],
    router_events: list[Row],
) -> MatchedArms:
    """Fail closed on conflicts, even if another equal-cost subset might work."""
    seal.verify(expected_digest)
    data = seal.records
    held = dict(repo=held_out_repo, harness=held_out_harness)
    if digest(canonical(held)) != data["held_digest"]:
        raise ValueError("held-out splits changed")
    raw = data["c_reserve"] + data["d_reserve"] + data["exclusions"]
    _validate(raw + b_rows, data["tasks"], held, router_events)
    c = seal.arm_c
    teachers = [r["served_model"] for r in [*b_rows, c[0]]]
    names = [re.sub(r"[:@][a-z0-9._-]+$", "", t.strip().lower().split("/")[-1]) for t in teachers]
    if len(set(teachers[:-1])) != 1 or names[-1] in names[:-1]:
        raise ValueError("expected distinct B teacher")
    reserve = data["d_reserve"]
    grades = _bound(reserve, d_ledger)
    passed = [
        dict(
            row,
            witness_verified=True,
            witness_receipt_id=g["receipt_id"],
            witness_patch_sha256=row["patch_hash"],
        )
        for row, g in zip(reserve, grades, strict=True)
        if _positive(g)
    ]
    if len({r["witness_receipt_id"] for r in passed}) != len(passed):
        raise ValueError("duplicate receipt")
    budget = sum(r["token_count"] for r in c)
    arms = {C: c}
    for arm, pool in ((B, b_rows), (D, passed)):
        arms[arm] = _select(pool, data["tasks"], data["quota"], budget)
    flat = [r for group in arms.values() for r in group]
    for key in ("patch_hash", "raw_sha256"):
        if len({r[key] for r in flat}) != len(flat):
            raise ValueError(f"duplicate {key}")
    patches: set[str] = set()
    for row in flat:
        diff = row.get("diff", row.get("patch", row.get("patch_diff")))
        normalized = " ".join(str(diff).casefold().split())
        if normalized in patches:
            raise ValueError("duplicate normalized patch")
        patches.add(normalized)
    checked = arm_matcher.match_arms(
        arms, held_out_repo, held_out_harness, router_events, tolerance=Fraction(0)
    )
    for arm, group in arms.items():
        if sorted(map(canonical, group)) != sorted(map(canonical, checked.arms[arm])):
            raise ValueError("matcher changed fixed rows")
    export = canonical(arms)
    seal.verify(expected_digest)
    if digest(canonical(c)) != seal.arm_c_digest:
        raise ValueError("C changed")
    return MatchedArms(expected_digest, export, digest(expected_digest + export))


def _gate(
    failed: int, passed: int, unresolved: int, threshold: Fraction
) -> tuple[Fraction, str | None]:
    rate = Fraction(failed, max(1, passed + failed))
    if unresolved:
        return rate, "unresolved_audit_grades"
    return rate, "insufficient_contrast" if rate < threshold else None


def audit_sealed_arm_c_contrast(
    seal: SealedArmCManifest,
    matched: MatchedArms,
    audit_ledger: Sequence[Row],
    min_c_failure_rate: Fraction = Fraction(1, 5),
) -> Row:
    """Grades are independent, already adjudicated ledger outcomes, never training labels."""
    seal.verify(matched.manifest_digest)
    arms = matched.arms
    if (
        digest(matched.manifest_digest + matched.export) != matched.export_digest
        or canonical(arms[C]) != canonical(seal.arm_c)
        or type(min_c_failure_rate) is not Fraction
        or not 0 <= min_c_failure_rate <= 1
    ):
        raise ValueError("invalid match or threshold")
    grades = _bound(arms[C], audit_ledger)
    totals = dict(passed=0, failed=0, unresolved=0)
    packs: dict[str, Counter[str]] = {}
    tasks: dict[str, Counter[str]] = {}
    for row, grade in zip(arms[C], grades, strict=True):
        key = {"PASS": "passed", "FAIL": "failed"}.get(str(grade.get("verdict")), "unresolved")
        task = row["problem_id"]
        totals[key] += 1
        tasks.setdefault(task, Counter())[key] += 1
        packs.setdefault(task.partition(":")[0], Counter())[key] += 1
    rate, reason = _gate(**totals, threshold=min_c_failure_rate)
    overlap = {
        k: len({r[k] for r in arms[C]} & {r[k] for r in arms[D]})
        for k in ("problem_id", "request_id", "patch_hash", "raw_sha256")
    }
    return dict(
        **totals,
        per_task=tasks,
        per_pack=packs,
        overlap=overlap,
        failure_rate=rate,
        contrast_gate_passed=reason is None,
        reason=reason,
    )
