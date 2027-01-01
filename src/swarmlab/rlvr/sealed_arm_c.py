"""Offline Gym selection. Pin manifest_digest externally before releasing D for replay.

Inputs are flat distill rows, trusted router events and independently validated score
projections. Signature checks, tokenization and final preflight belong to the exporter.
"""

# Reuse the frozen matcher's internal eligibility and equivalence rules verbatim.
# pyright: reportPrivateUsage=false

import json
import math
import os
import re
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
from pathlib import Path
from typing import Any, cast
from uuid import uuid4

from swarmlab.common.bounded_io import open_directory_nofollow
from swarmlab.contracts.models import Verdict
from swarmlab.contracts.open_weight import open_identity
from swarmlab.contracts.secret_guard import refuse_symlinks_in_path
from swarmlab.rlvr import arm_matcher as am
from swarmlab.rlvr import distill, gym_eval, heldout_eval_packs
from swarmlab.rlvr._bounded import (
    fsync_dir_nofollow,
    loads_strict_json,
    read_bounded_bytes,
    write_new_file_nofollow,
)
from swarmlab.rlvr.gym_eval import canonical, digest

Row = dict[str, Any]
Keys = set[tuple[str, str]]
B, C, D = "openfrontier", "unverified_matched", "swarmlab_verified"
_LIMIT = 64 << 20
_FIELDS = {
    "problem_id",
    "problem_family",
    "repo_id",
    "harness_id",
    "attempt_id",
    "root_attempt_id",
    "attempt_index",
    "request_id",
    "served_model",
    "provider_model",
    "provider_model_verified",
    "rights_class",
    "token_count",
    "token_count_method",
    "diff",
    "patch",
    "patch_diff",
    "patch_hash",
    "raw_sha256",
    "witness_verified",
    "episode_id",
    "record_id",
    "task_id",
    "pack_id",
    "split",
    "seed",
    "temperature",
    "max_tokens",
}
_SCHEMA = {
    "seed",
    "tasks",
    "held_digest",
    "quota",
    "reserve_size",
    "min_d_reserve_per_task",
    "expected_draw_counts",
    "c_reserve",
    "d_reserve",
    "exclusions",
    C,
}


def _text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _sha(value: object) -> bool:
    return isinstance(value, str) and bool(re.fullmatch("[0-9a-f]{64}", value))


def _scalar_map(value: Any, allowed: set[str]) -> bool:
    return isinstance(value, dict) and all(
        k in allowed
        and not isinstance(v, (list, dict))
        and (k not in {"seed", "max_tokens"} or type(v) is int)
        and (k != "temperature" or type(v) is int or (type(v) is float and math.isfinite(v)))
        for k, v in cast(Row, value).items()
    )


def _clean(source: Row) -> Row:
    parsed = loads_strict_json(canonical(source))
    if not isinstance(parsed, dict):
        raise ValueError("invalid draw")
    row = cast(Row, parsed)
    flat = {k: v for k, v in row.items() if k not in ("messages", "metadata")}
    messages = row.get("messages", [])
    if (
        not _scalar_map(flat, _FIELDS)
        or row.get("witness_verified", False) is not False
        or not _scalar_map(row.get("metadata", {}), {"seed", "temperature", "max_tokens"})
        or not isinstance(messages, list)
        or not all(
            _scalar_map(m, {"role", "content", "reasoning_content", "reasoning"})
            for m in cast(list[Any], messages)
        )
    ):
        raise ValueError("unexpected pre-replay draw field")
    row["witness_verified"] = False
    return row


def _alias(task: str) -> str:
    return re.sub(r"-v\d+(?=:)", "", task.strip().casefold())


def _tasks(tasks: Sequence[Any]) -> None:
    if (
        not tasks
        or len(tasks) > 256
        or any(not isinstance(t, str) or not re.fullmatch(r"[^:\s]+:[^:\s]+", t) for t in tasks)
        or len(set(tasks)) != len(tasks)
    ):
        raise ValueError("invalid task list")
    locked = {_alias(t.problem_id) for t in heldout_eval_packs.load_gym_tasks() if t.held_out}
    if locked.intersection(map(_alias, tasks)):
        raise ValueError("locked held-out task")


def _families(rows: list[Row], minimum: int) -> None:
    counts = Counter(r["problem_family"].strip().casefold() for r in rows)
    mapping = {(r["problem_id"], r["problem_family"]) for r in rows}
    if (
        len(mapping) != len({r["problem_id"] for r in rows})
        or type(minimum) is not int
        or minimum < 1
        or len(counts) < minimum
        or len(set(counts.values())) != 1
        or max(counts.values()) > am.MAX_ROWS_PER_FAMILY
    ):
        raise ValueError("insufficient or uneven families")


def _keys(row: Row) -> Keys:
    decoded = am._decoded(row)
    if not decoded.complete:
        raise ValueError("decoding limit")
    patch = row.get("diff", row.get("patch", row.get("patch_diff")))
    if not isinstance(patch, str) or not patch.strip():
        raise ValueError("missing patch")
    answers = am._speech(row).answers | am._unwrapped_answers(row, exact=True)
    return {
        *am._id_links(row),
        ("patch", " ".join(patch.casefold().split())),
        ("hash", row["patch_hash"]),
        ("raw", row["raw_sha256"]),
        *(("answer", a) for a in answers),
        *(("edit", e) for e in decoded.edits),
    }


def _reason(row: Row, arm: str, enriched: Row) -> str | None:
    if not any(row.get(k) for k in ("diff", "patch", "patch_diff")):
        return "no_patch"
    if not _sha(row.get("raw_sha256")) or not _text(row.get("attempt_id")):
        return "invalid_identity"
    if reason := am._rejection(row, arm):  # Includes secret detection and chat validation.
        return reason
    if distill.classify_data_rights(enriched) != "green":
        return "router_provenance"
    if distill.training_marker(row) or distill.canonical_problem_id(row) != row["problem_id"]:
        return "invalid_problem"
    if not isinstance(row.get("problem_family"), str) or len(am._families(row)) != 1:
        return "invalid_family"
    if row.get("patch_hash") != distill.witness_binding(row)[2]:
        return "invalid_patch"
    return None


def _rank(seed: int, task: str, row: Row) -> tuple[str, int]:
    index = row["attempt_index"]
    return digest(canonical([seed, task, index])), index


def _check_reserve(task: str, rows: list[Row], n: int, minimum: int) -> None:
    if sum(any(am._speech(r).thoughts) for r in rows[n:]) < minimum:
        raise ValueError(f"reserve shortfall: {task}")
    if len({r["problem_family"] for r in rows}) != 1:
        raise ValueError(f"inconsistent problem_family: {task}")


MAX_ROW_DEPTH = 128


def _sanitize_b_row(candidate: Row) -> tuple[Row, bool, int]:
    """Copy JSON trees without coercing keys or losing firewall links."""
    error = "unserializable b_rows entry"
    if type(candidate) is not dict:
        raise ValueError(error)
    result: Row = {}
    active = {id(candidate)}
    stack: list[tuple[int, Iterator[tuple[Any, object]], Row | list[Any]]] = [
        (id(candidate), iter(candidate.items()), result)
    ]
    had_nonfinite = False
    max_depth = nodes = 1
    while stack:
        ancestor, entries, target = stack[-1]
        entry = next(entries, None)
        if entry is None:
            active.remove(ancestor)
            stack.pop()
            continue
        key, value = entry
        nodes += 1
        if nodes > 1_000_000 or (isinstance(target, dict) and type(key) is not str):
            raise ValueError(error)
        copied: Any = value
        kind = type(value)
        if kind is dict or kind is list:
            if id(value) in active or len(stack) >= 10_000:
                raise ValueError(error)
            active.add(id(value))
            if kind is dict:
                copied = {}
                stack.append((id(value), iter(cast(Row, value).items()), copied))
            else:
                copied = []
                stack.append((id(value), enumerate(cast(list[Any], value)), copied))
            max_depth = max(max_depth, len(stack))
        elif kind is float:
            if not math.isfinite(cast(float, value)):
                copied = None
                had_nonfinite = True
        elif value is not None and kind is not bool and kind is not int and kind is not str:
            raise ValueError(error)
        if isinstance(target, dict):
            target[key] = copied
        else:
            target.append(copied)
    return result, had_nonfinite, max_depth


def _blocked(
    rows: list[Row],
    held: dict[str, list[Row]],
    events: list[Row],
) -> dict[str, str]:
    am._check_held_out(held, events)
    external = held["repo"] + held["harness"]
    links = am._firewall_groups(rows + external)
    if any(i >= len(rows) for i in links.unread):
        raise ValueError("unusable held-out rows: decoding limit")
    firewall, internal = am._external(external), am._marked(rows)
    sources = set(links.full[len(rows) :])
    for i, row in enumerate(rows):
        if am._mark(row) or firewall.overlap(row) or internal.overlap(row):
            sources.add(links.full[i])
    unread = links.unread
    unread_groups = {links.full[i] for i in unread}
    if unread_groups & sources:
        raise ValueError("decode_limit: a row linked to held-out data cannot be read in full")
    blocked: dict[str, str] = {}
    for i, row in enumerate(rows):
        request = row.get("request_id")
        if not isinstance(request, str):
            continue
        if links.full[i] in sources:
            blocked[request] = "held_out_firewall_link"
        elif links.full[i] in unread_groups:
            blocked[request] = "decode_limit" if i in unread else "decode_limit_link"
    return blocked


def _schema(raw: str) -> Row:
    parsed = loads_strict_json(raw)
    data = cast(Row, parsed)
    if not isinstance(parsed, dict) or set(data) != _SCHEMA or canonical(data) != raw:
        raise ValueError("invalid manifest schema")
    try:
        tasks: list[str] = data["tasks"]
        n, k, minimum = data["reserve_size"], data["quota"], data["min_d_reserve_per_task"]
        expected: Row = data["expected_draw_counts"]
        if (
            not isinstance(data["tasks"], list)
            or not isinstance(data["expected_draw_counts"], dict)
            or not _sha(data["held_digest"])
            or type(data["seed"]) is not int
            or any(type(x) is not int or x < 1 for x in (n, k, minimum, *expected.values()))
            or k > n
            or k > am.MAX_ROWS_PER_FAMILY
            or any(
                not isinstance(data[key], list)
                for key in (C, "c_reserve", "d_reserve", "exclusions")
            )
        ):
            raise ValueError("invalid manifest fields")
        _tasks(tasks)
        rows = data["c_reserve"] + data["d_reserve"]
        all_rows = rows + data["exclusions"]
        if Counter(r["problem_id"] for r in all_rows) != expected or set(expected) != set(tasks):
            raise ValueError("invalid counts")
        if len({(r["problem_id"], r["attempt_index"]) for r in all_rows}) != len(all_rows):
            raise ValueError("duplicate attempt")
        if any(type(r["attempt_index"]) is not int or r["attempt_index"] < 0 for r in all_rows):
            raise ValueError("invalid attempt")
        for r in data["exclusions"]:
            if set(r) != {"problem_id", "attempt_index", "reason"} or not _text(r["reason"]):
                raise ValueError("invalid exclusion")
        seen: Keys = set()
        for r in rows:
            if _clean(r) != r or _reason(r, C, r) or not _text(r["request_id"]):
                raise ValueError("invalid reserve")
            keys = _keys(r)
            if seen & keys:
                raise ValueError("reserve conflict")
            seen.update(keys)
        if len({r["served_model"] for r in rows}) != 1:
            raise ValueError("invalid teacher")
        for task in tasks:
            ranked = sorted(
                (r for r in rows if r["problem_id"] == task),
                key=lambda r: _rank(data["seed"], task, r),
            )
            _check_reserve(task, ranked, n, minimum)
            for key, group in (
                (C, ranked[:k]),
                ("c_reserve", ranked[:n]),
                ("d_reserve", ranked[n:]),
            ):
                if canonical([r for r in data[key] if r["problem_id"] == task]) != canonical(group):
                    raise ValueError("invalid reserve membership")
        if [r["problem_id"] for r in data[C]] != [t for t in tasks for _ in range(k)]:
            raise ValueError("invalid selection")
        _families(data[C], 1)
    except (KeyError, TypeError, AttributeError, IndexError) as exc:
        raise ValueError("invalid manifest") from exc
    return data


@dataclass(frozen=True, slots=True)
class SealedArmCManifest:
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
        if digest(canonical(_schema(self.payload)[C])) != self.arm_c_digest:
            raise ValueError("sealed C digest mismatch")

    def write(self, path: Path) -> None:
        self.verify(self.manifest_digest)
        refuse_symlinks_in_path(path)
        temp = f".seal-{uuid4().hex}"
        write_new_file_nofollow(path.parent, temp, self.payload.encode(), mode=0o600)
        with open_directory_nofollow(path.parent, readable=True) as fd:
            try:
                os.link(temp, path.name, src_dir_fd=fd, dst_dir_fd=fd, follow_symlinks=False)
            finally:
                os.unlink(temp, dir_fd=fd)
        fsync_dir_nofollow(path.parent)

    @classmethod
    def load(cls, path: Path, expected_digest: str) -> "SealedArmCManifest":
        raw = read_bounded_bytes(path, max_bytes=_LIMIT, refuse_ancestor_symlinks=True).decode()
        if digest(raw) != expected_digest:
            raise ValueError("invalid manifest digest")
        return cls(raw, digest(canonical(_schema(raw)[C])), expected_digest)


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
    min_d_reserve_per_task: int | None = None,
    min_families: int = gym_eval.MIN_FAMILIES,
    held_out_tasks: Sequence[str] = (),
) -> SealedArmCManifest:
    _tasks(tasks)
    if set(map(_alias, tasks)).intersection(map(_alias, held_out_tasks)):
        raise ValueError("caller held-out task")
    n, k = c_reserve_per_task, c_selected_per_task
    minimum = k if min_d_reserve_per_task is None else min_d_reserve_per_task
    if (
        any(type(i) is not int for i in (draw_seed, n, k, minimum))
        or not 0 < k <= n
        or k > am.MAX_ROWS_PER_FAMILY
        or minimum < 1
        or not held_out_repo
        or not held_out_harness
    ):
        raise ValueError("invalid quota or held-out splits")
    held = dict(repo=held_out_repo, harness=held_out_harness)
    rows = [_clean(r) for r in draws]
    for r in rows:
        if (
            r.get("problem_id") not in tasks
            or not _text(r.get("request_id"))
            or type(r.get("attempt_index")) is not int
            or r["attempt_index"] < 0
        ):
            raise ValueError("invalid draw identity")
    if len({r["request_id"] for r in rows}) != len(rows):
        raise ValueError("duplicate request_id")
    if len({(r["problem_id"], r["attempt_index"]) for r in rows}) != len(rows):
        raise ValueError("duplicate attempt index")
    enriched = distill.enrich_provenance_from_router_events(rows, router_events)
    attested = {r["request_id"]: r for r in enriched}
    reserves: list[Row] = []
    remaining: list[Row] = []
    selected: list[Row] = []
    exclusions: list[Row] = []
    seen: Keys = set()
    blocked = _blocked(rows, held, router_events)
    for task in tasks:
        eligible: list[Row] = []
        for row in sorted(
            (r for r in rows if r["problem_id"] == task),
            key=lambda r: _rank(draw_seed, task, r),
        ):
            keys: Keys = set()
            try:
                reason = blocked.get(row["request_id"]) or _reason(
                    row, C, attested[row["request_id"]]
                )
                if not reason:
                    keys = _keys(row)
                    if seen & keys:
                        reason = "conflict"
            except (ValueError, TypeError, KeyError):
                reason = "invalid_draw"
            if reason:
                exclusions.append(
                    dict(problem_id=task, attempt_index=row["attempt_index"], reason=reason)
                )
            else:
                eligible.append(row)
                seen.update(keys)
        _check_reserve(task, eligible, n, minimum)
        reserves.extend(eligible[:n])
        remaining.extend(eligible[n:])
        selected.extend(eligible[:k])
    if len({r["served_model"] for r in reserves + remaining}) != 1:
        raise ValueError("expected one C/D teacher")
    distill.validate_splits(reserves + remaining, held_out_repo, held_out_harness)
    _families(selected, min_families)
    payload = canonical(
        dict(
            seed=draw_seed,
            tasks=tasks,
            held_digest=digest(canonical(held)),
            quota=k,
            reserve_size=n,
            min_d_reserve_per_task=minimum,
            expected_draw_counts=Counter(r["problem_id"] for r in rows),
            c_reserve=reserves,
            d_reserve=remaining,
            exclusions=exclusions,
            unverified_matched=selected,
        )
    )
    if len(payload.encode()) > _LIMIT:
        raise ValueError("manifest too large")
    return SealedArmCManifest(payload, digest(canonical(selected)), digest(payload))


def _bound(rows: list[Row], ledger: Sequence[Row], used: Sequence[str] = ()) -> list[Row]:
    if any(not _text(r.get("request_id")) for r in (*rows, *ledger)):
        raise ValueError("missing request_id")
    index = {r["request_id"]: r for r in ledger}
    if len(index) != len(ledger) or set(index) != {r.get("request_id") for r in rows}:
        raise ValueError("missing, duplicate or foreign request_id")
    grades = [index[r["request_id"]] for r in rows]
    receipts = {r.strip().casefold() for r in used}
    for row, grade in zip(rows, grades, strict=True):
        if grade.get("patch_hash") != row["patch_hash"]:
            raise ValueError("patch_hash mismatch")
        receipt = grade.get("receipt_id")
        if isinstance(receipt, str) and receipt.strip():
            receipt = receipt.strip().casefold()
            if receipt in receipts:
                raise ValueError("duplicate or reused receipt_id")
            receipts.add(receipt)
    return grades


def _outcome(g: Row) -> str:
    hosts = [g.get(k) for k in ("session_host", "witness_host")]
    verdict = g.get("verdict")
    if (
        not all(map(_text, hosts))
        or len({str(h).strip().casefold() for h in hosts}) != 2
        or not _text(g.get("receipt_id"))
        or g.get("status") != "scored"
        or g.get("security_acceptance") is not True
        or g.get("sandbox_kind") != "openswarm_firecracker"
        or not isinstance(verdict, str)
    ):
        return "unresolved"
    if verdict == Verdict.FAIL.value:
        return "failed"
    level = g.get("evidence_level")
    if (
        verdict == Verdict.PASS.value
        and g.get("witness_verified") is True
        and isinstance(level, int)
        and not isinstance(level, bool)
        and level in (2, 3, 4)
    ):
        return "passed"
    return "unresolved"


@dataclass(frozen=True, slots=True)
class MatchedArms:
    manifest_digest: str
    export: str
    export_digest: str
    d_passed_count: int
    d_failed_count: int
    d_unresolved_count: int
    d_receipt_ids: tuple[str, ...]

    @property
    def arms(self) -> dict[str, list[Row]]:
        return json.loads(self.export)


def _select(
    pools: dict[str, list[Row]],
    tasks: list[str],
    quota: int,
    target: int,
    max_token_budget: int,
    max_task_combinations: int,
    max_work: int,
) -> dict[str, list[Row]]:
    """Suffix reachability prunes joint B/D DFS without discarding equal-cost alternatives."""
    if (
        any(
            type(x) is not int or x < 1 for x in (max_token_budget, max_task_combinations, max_work)
        )
        or target > max_token_budget
        or target > 8_000_000
        or len(tasks) > 256
    ):
        raise ValueError("work_limit_reached")
    mask = (1 << (target + 1)) - 1
    options: dict[tuple[str, int], list[tuple[int, tuple[Row, ...]]]] = {}
    links = {id(r): _keys(r) for pool in pools.values() for r in pool}
    suffix: dict[tuple[str, int], int] = {}
    work = 0
    for arm, pool in pools.items():
        pool.sort(key=lambda r: digest(canonical(r)))
        suffix[arm, len(tasks)] = 1
        for i in reversed(range(len(tasks))):
            candidates = [r for r in pool if r["problem_id"] == tasks[i]]
            choices = options[arm, i] = []
            bits = 0
            costs: set[int] = set()
            for number, group in enumerate(combinations(candidates, quota), 1):
                work += 1
                if number > max_task_combinations or work > max_work:
                    raise ValueError("work_limit_reached")
                cost = sum(r["token_count"] for r in group)
                if cost > target:
                    continue
                keys = Keys().union(*(links[id(r)] for r in group))
                if len(keys) != sum(len(links[id(r)]) for r in group):
                    continue
                choices.append((cost, group))
                if cost not in costs:
                    bits |= (suffix[arm, i + 1] << cost) & mask
                    costs.add(cost)
            suffix[arm, i] = bits
        if not suffix[arm, 0] >> target:
            raise ValueError("infeasible exact budget or quota")
    result: dict[str, list[Row]] = {B: [], D: []}
    remaining = {B: target, D: target}
    used: Keys = set()

    def search(depth: int) -> bool:
        nonlocal work
        i, side = divmod(depth, 2)
        if i == len(tasks):
            return True
        arm = (B, D)[side]
        for cost, group in options[arm, i]:
            work += 1
            if work > max_work:
                raise ValueError("work_limit_reached")
            left = remaining[arm] - cost
            if left < 0 or not (suffix[arm, i + 1] >> left) & 1:
                continue
            keys = Keys().union(*(links[id(r)] for r in group))
            if keys & used:
                continue
            remaining[arm] = left
            used.update(keys)
            result[arm].extend(group)
            if search(depth + 1):
                return True
            del result[arm][-quota:]
            used.difference_update(keys)
            remaining[arm] += cost
        return False

    if not search(0):
        raise ValueError("infeasible conflicts")
    return result


def match_arms_against_sealed_c(
    seal: SealedArmCManifest,
    expected_digest: str,
    b_rows: list[Row],
    d_ledger: Sequence[Row],
    held_out_repo: list[Row],
    held_out_harness: list[Row],
    router_events: list[Row],
    *,
    min_families: int = gym_eval.MIN_FAMILIES,
    max_token_budget: int = 2_000_000,
    max_task_combinations: int = 10_000,
    max_work: int = 200_000,
) -> MatchedArms:
    seal.verify(expected_digest)
    data = seal.records
    held = dict(repo=held_out_repo, harness=held_out_harness)
    if digest(canonical(held)) != data["held_digest"]:
        raise ValueError("held-out splits changed")
    c = seal.arm_c
    _families(c, min_families)
    reserve = data["d_reserve"]
    grades = _bound(reserve, d_ledger)
    outcomes = list(map(_outcome, grades))
    counts = Counter(outcomes)
    if counts["unresolved"]:
        raise ValueError(f"unresolved_d_grades: {counts['unresolved']}")
    passed = [
        dict(
            row,
            witness_verified=True,
            witness_receipt_id=g["receipt_id"],
            witness_patch_sha256=row["patch_hash"],
        )
        for row, g, outcome in zip(reserve, grades, outcomes, strict=True)
        if outcome == "passed"
    ]
    fixed = Keys().union(*map(_keys, c))
    families = {r["problem_id"]: r["problem_family"] for r in c}
    pools: dict[str, list[Row]] = {B: [], D: []}
    flat: list[Row] = []
    required = {
        "problem_id",
        "problem_family",
        "token_count",
        "served_model",
        "provider_model",
        "request_id",
        "attempt_id",
        "root_attempt_id",
        "repo_id",
        "harness_id",
        "rights_class",
    }
    # Excluded draws leave only audit reasons, not bridge payloads. Keep every
    # retained reserve in the graph, including failed D and unselected C.
    bridges: list[Row] = []
    eligible: list[Row] = []
    for source in b_rows:
        sanitized, had_nonfinite, max_depth = _sanitize_b_row(source)
        bridges.append(sanitized)
        if not had_nonfinite and max_depth <= MAX_ROW_DEPTH:
            eligible.append(sanitized)
    reserves = [*data["c_reserve"], *reserve]
    claims = Counter(
        key
        for row in (*bridges, *reserves, *held_out_repo, *held_out_harness)
        for kind, key in am._id_links(row)
        if kind == "request"
    )

    def unique_requests(row: Row) -> bool:
        request = row.get("request_id")
        return (
            isinstance(request, str)
            and bool(request.strip())
            and claims[am._key(request)] == 1
            and all(claims[key] == 1 for kind, key in am._id_links(row) if kind == "request")
        )

    for candidate in eligible:
        try:
            if (
                not isinstance(candidate.get("metadata", {}), dict)
                or not required <= candidate.keys()
            ):
                continue
            if not _reason(candidate, B, candidate):
                _keys(candidate)
                flat.append(candidate)
        except (AttributeError, KeyError, ValueError, TypeError, RecursionError):
            continue
    try:
        blocked = _blocked([*reserves, *bridges], held, router_events)
    except RecursionError as exc:
        raise ValueError("unserializable b_rows entry") from exc
    for row in c:
        if not unique_requests(row):
            raise ValueError("request_id_reused: sealed C")
        if reason := blocked.get(row["request_id"]):
            raise ValueError(f"sealed C blocked ({reason}): {row['request_id']}")
    for arm, pool in ((B, flat), (D, passed)):
        enriched = distill.enrich_provenance_from_router_events(pool, router_events)
        for row, attested in zip(pool, enriched, strict=True):
            try:
                if (
                    row.get("problem_id") in families
                    and row.get("problem_family") == families[row["problem_id"]]
                    and not _reason(row, arm, attested)
                    and unique_requests(row)
                    and row["request_id"] not in blocked
                    and not fixed.intersection(_keys(row))
                ):
                    pools[arm].append(row)
            except (KeyError, ValueError, TypeError, RecursionError):
                continue
    teachers = {r["served_model"] for r in pools[B]}
    teacher = c[0]["served_model"]
    if teachers:
        other = next(iter(teachers))
        names = {
            re.sub(r"[:@][a-z0-9._-]+$", "", t.strip().lower().split("/")[-1])
            for t in (teacher, other)
        }
        if len(teachers) != 1 or len(names) != 2 or open_identity(other) == open_identity(teacher):
            raise ValueError("expected distinct B teacher")
    arms = _select(
        pools,
        data["tasks"],
        data["quota"],
        sum(r["token_count"] for r in c),
        max_token_budget,
        max_task_combinations,
        max_work,
    )
    arms[C] = c
    checked = am.match_arms(
        arms, held_out_repo, held_out_harness, router_events, tolerance=Fraction(0)
    )
    for arm, group in arms.items():
        _families(group, min_families)
        if sorted(map(canonical, group)) != sorted(map(canonical, checked.arms[arm])):
            raise ValueError(f"matcher changed fixed rows: {arm}: {checked.report['rejected']}")
    export = canonical(arms)
    receipts = tuple(sorted(g["receipt_id"].strip() for g in grades))
    return MatchedArms(
        expected_digest,
        export,
        digest(expected_digest + export + canonical(receipts)),
        counts["passed"],
        counts["failed"],
        counts["unresolved"],
        receipts,
    )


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
    *,
    expected_arm_c_digest: str | None = None,
    d_receipt_ids: Sequence[str] = (),
) -> Row:
    seal.verify(matched.manifest_digest)
    arms = matched.arms
    binding = matched.manifest_digest + matched.export + canonical(matched.d_receipt_ids)
    if (
        digest(binding) != matched.export_digest
        or canonical(arms[C]) != canonical(seal.arm_c)
        or (expected_arm_c_digest is not None and expected_arm_c_digest != seal.arm_c_digest)
        or type(min_c_failure_rate) is not Fraction
        or not 0 < min_c_failure_rate <= 1
    ):
        raise ValueError("invalid match or threshold")
    grades = _bound(arms[C], audit_ledger, [*matched.d_receipt_ids, *d_receipt_ids])
    totals = dict(passed=0, failed=0, unresolved=0)
    packs: dict[str, Counter[str]] = {}
    tasks: dict[str, Counter[str]] = {}
    for row, grade in zip(arms[C], grades, strict=True):
        key = _outcome(grade)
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
        c_failure_rate_num=rate.numerator,
        c_failure_rate_den=rate.denominator,
        c_failure_rate_str=str(rate),
        contrast_gate_passed=reason is None,
        reason=reason,
    )
