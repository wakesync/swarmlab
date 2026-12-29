"""Frozen Loop 2 protocol. Inputs are trusted builder exports and Witness grades.

Hashes detect changes, not authorship. Receipt IDs are references, not signature checks.
One base checkpoint (seed 0), three adapters per arm (seeds 1..3).

The training arms may have any number of rows up to ``MAX_ARM_ROWS``, but it must be the same
in B, C and D, with the same families, and the same number of rows in every family. Student
chat-template token totals must be equal. Only the manifest can relax that, with
``token_tolerance``: the largest allowed ``(max - min) / max`` over the three arms,
where ``training_budget`` is the maximum.
No builder writes that field yet, and the exporter and the eval card still need equal totals.

Two held-out sets are accepted. ``preflight(manifest)`` takes the eight-task, two-pack set,
which ``evaluate`` scores as one group. ``preflight(manifest, bundle)`` takes the 24-task,
three-pack set of a ``heldout_eval_packs`` bundle, which ``evaluate_splits`` scores as two
separate groups of 12. The repo and harness splits of a bundle are never pooled.
"""

import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from itertools import product
from pathlib import Path
from typing import Any, cast

from swarmlab.rlvr import distill as d
from swarmlab.rlvr._bounded import (
    is_finite_number,
    loads_strict_json,
    read_bounded_bytes,
)

Row = dict[str, Any]
FILES = dict(
    A="arm_base.jsonl",
    B="arm_openfrontier.jsonl",
    C="arm_unverified_matched.jsonl",
    D="arm_swarmlab_verified.jsonl",
    repo="held_out_repo.jsonl",
    harness="held_out_harness.jsonl",
)
SEEDS = (1, 2, 3)
STUDENT = "Qwen/Qwen3.5-4B"
SAMPLES = 32
MIN_FAMILIES = 16
# 44 train tasks in the Gym packs, at the 64 rows per family that arm_matcher allows.
MAX_ARM_ROWS = 44 * 64
MAX_TOKEN_TOLERANCE = Fraction(1, 50)
MAX_SIGN_FLIP_TASKS = 24
MAX_RUST_MANIFEST_BYTES = 8 << 20
MAX_SPLIT_BYTES = 64 << 20


def canonical(value: object) -> str:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


@dataclass
class Gym:
    sha: str
    arms: dict[str, list[Row]]
    tasks: list[str]
    budget: int
    # Set only for a verified bundle: its manifest digest and the tasks of each split.
    heldout_sha: str | None = None
    splits: dict[str, list[str]] | None = None


def _refuse_train_tasks(tasks: list[str]) -> None:
    """Refuse any task of a real Gym pack that the pack does not hold out."""
    # Imported here because heldout_eval_packs imports this module.
    from swarmlab.rlvr import heldout_eval_packs as h

    # Rust is not part of the pinned evaluation bundle. Bind only its split registry;
    # checking membership needs neither the adapter nor the task sources.
    rust_pack = "rust-perf-pack-v1"
    rust_tasks = {t for t in tasks if t.partition(":")[0] == rust_pack}
    if rust_tasks:
        manifest = read_bounded_bytes(
            h.PROBLEMS / rust_pack / "manifest.json",
            max_bytes=MAX_RUST_MANIFEST_BYTES,
            refuse_ancestor_symlinks=False,
        )
        pin = "282c13b3a3d3ae3d29a2e9df3652aeb04e190930b28a73041fb3e14c2bed9fad"
        if hashlib.sha256(manifest).hexdigest() != pin:
            raise ValueError("Rust Gym pack manifest drift")
        parsed_manifest = loads_strict_json(manifest.decode("utf-8"))
        if not isinstance(parsed_manifest, dict):
            raise ValueError("Rust Gym pack manifest invalid")
        manifest_obj = cast(Row, parsed_manifest)
        if rust_tasks - {
            f"{rust_pack}:{t['task_id']}"
            for t in manifest_obj["tasks"]
            if t["split"] == "held_out" and t["never_train"] is True
        }:
            raise ValueError("train or unknown Gym task in a held-out split")
    ours = {t for t in tasks if t.partition(":")[0] in h.PACKS}
    if not ours:
        return
    try:
        held = {t.problem_id for t in h.load_gym_tasks() if t.held_out}
    except h.HeldoutError as exc:
        raise ValueError(f"Gym packs: {exc}") from None
    if ours - held:
        raise ValueError("train or unknown Gym task in a held-out split")


def _is_single_shot(messages: list[Row]) -> bool:
    """True if one plain assistant reply, with no tool call, follows the two prompt turns."""
    if len(messages) != 3:
        return False
    reply = messages[2]
    content: object = reply.get("content")
    return (
        reply.get("role") == "assistant"
        and isinstance(content, str)
        and bool(content.strip())
        and set(reply) <= {"role", "content", "reasoning_content"}
        and isinstance(reply.get("reasoning_content"), str | None)
    )


def _bind_bundle(bundle: Path, arms: dict[str, list[Row]]) -> tuple[str, dict[str, list[str]]]:
    """Verify a bundle and require one unedited held-out row for each of its rows."""
    from swarmlab.rlvr import heldout_eval_packs as h

    try:
        found = h.verify_heldout_bundle(bundle)
        if found.verdict != "VERIFIED":
            raise ValueError(f"held-out bundle {found.verdict}: {found.reason}")
        # Verified bytes equal this rendering, so the bundle need not be read again.
        files = h.render_bundle(h.load_gym_tasks())
    except h.HeldoutError as exc:
        raise ValueError(f"held-out bundle: {exc}") from None
    sha: str = json.loads(files[h.MANIFEST])["sha256"]
    if found.manifest_sha256 != sha:
        raise ValueError("held-out bundle: packs changed during verification")
    splits: dict[str, list[str]] = {}
    for role, split in (("repo", h.REPO), ("harness", h.HARNESS)):
        wanted: dict[str, Row] = {}
        for line in files[h.SPLIT_FILES[split]].splitlines():
            row: Row = json.loads(line)
            wanted[row["problem_id"]] = row
        rows = arms[role]
        if sorted(str(r.get("problem_id")) for r in rows) != sorted(wanted):
            raise ValueError(f"{split}: tasks differ from the held-out bundle")
        for row in rows:
            want = wanted[row["problem_id"]]
            if canonical({key: row.get(key) for key in want}) != canonical(want) or row["messages"][
                :2
            ] != h.evaluation_messages(want):
                raise ValueError(f"{split}: row differs from the held-out bundle")
            # Multi-turn rows may continue after the prompt. Single-shot rows may not.
            interaction = want["expected_verifier_contract"]["interaction"]
            if interaction == h.SINGLE_SHOT.interaction and not _is_single_shot(row["messages"]):
                raise ValueError(f"{split}: expected one assistant reply without tools")
        splits[split] = sorted(wanted)
    return sha, splits


def _check_families(arms: dict[str, list[Row]]) -> None:
    """Require one family set, with one row count for every family of every training arm."""
    families = [
        Counter(str(r["problem_family"]).strip().casefold() for r in arms[a]) for a in "BCD"
    ]
    if any(counts != families[0] for counts in families) or len(set(families[0].values())) != 1:
        raise ValueError("expected the same families and rows per family in every arm")
    if len(families[0]) < MIN_FAMILIES:
        raise ValueError(f"expected at least {MIN_FAMILIES} families")
    if len(arms["B"]) > MAX_ARM_ROWS:
        raise ValueError(f"more than {MAX_ARM_ROWS} rows per arm")


def _check_tokens(arms: dict[str, list[Row]], manifest: Row) -> int:
    """Require equal token totals, or totals within the tolerance that the manifest carries."""
    budget, tolerance = manifest["training_budget"], manifest.get("token_tolerance", 0)
    if not is_finite_number(budget) or budget <= 0:
        raise ValueError("invalid token budget")
    if not is_finite_number(tolerance) or not 0 <= tolerance <= 1:
        raise ValueError("invalid token tolerance")
    # The decimal text, because the float 0.02 is a little more than 1/50.
    allowed = Fraction(str(tolerance))
    if allowed > MAX_TOKEN_TOLERANCE:
        raise ValueError("invalid token tolerance")
    counts = {a: [r["token_count"] for r in arms[a]] for a in "BCD"}
    if any(type(n) is not int or n <= 0 for arm in counts.values() for n in arm):
        raise ValueError("invalid token budget")
    totals = [sum(arm) for arm in counts.values()]
    if max(totals) != budget or max(totals) - min(totals) > allowed * max(totals):
        raise ValueError("invalid token budget")
    return int(budget)


def preflight(path: Path, heldout_bundle: Path | None = None) -> Gym:
    """Check an ablation. The 24-task set is accepted only with its held-out bundle."""
    (manifest,) = d.read_rows(path)
    sha = manifest.pop("sha256")
    if digest(canonical(manifest)) != sha or manifest["student"] != STUDENT:
        raise ValueError("manifest hash or student mismatch")
    splits = manifest["splits"]
    if set(splits) != set(FILES.values()):
        raise ValueError("unexpected splits")
    arms: dict[str, list[Row]] = {}
    for arm, file in FILES.items():
        source = path.parent / file
        rows = d.read_rows(source)
        blob = "".join(canonical(row) + "\n" for row in rows)
        raw_split = read_bounded_bytes(
            source, max_bytes=MAX_SPLIT_BYTES, refuse_ancestor_symlinks=True
        )
        if (
            raw_split != blob.encode()
            or splits[file] != dict(rows=len(rows), sha256=digest(blob))
            or bool(rows) == (arm == "A")
        ):
            raise ValueError(f"{file}: split hash, count or emptiness mismatch")
        if any(d.classify_data_rights(row) != "green" for row in rows):
            raise ValueError("non-GREEN export")
        if arm in "BCD":
            for row in rows:
                if marker := d.training_marker(row):
                    raise ValueError(f"{marker} row in a training arm")
        arms[arm] = [{**r.get("metadata", {}), **r} for r in rows]
    d.validate_splits(arms["B"] + arms["C"] + arms["D"], arms["repo"], arms["harness"])
    teachers: dict[str, set[str]] = {}
    _check_families(arms)
    for a in "BCD":
        teachers[a] = {
            re.sub(r"[:@][a-z0-9._-]+$", "", str(r["served_model"]).strip().lower().split("/")[-1])
            for r in arms[a]
        }
    if (
        any(len(t) != 1 for t in teachers.values())
        or teachers["C"] != teachers["D"]
        or teachers["B"] == teachers["D"]
    ):
        raise ValueError("expected one shared C/D teacher and distinct B teacher")
    budget = _check_tokens(arms, manifest)
    for arm in "CD":
        if any(r["witness_verified"] is not (arm == "D") for r in arms[arm]):
            raise ValueError("incorrect Witness lane")
    tasks = sorted({d.canonical_problem_id(r) or "" for r in arms["repo"] + arms["harness"]})
    if heldout_bundle is not None:
        if any(":" not in t for t in tasks):
            raise ValueError("held-out task without a pack")
        _refuse_train_tasks(tasks)
        heldout_sha, held = _bind_bundle(heldout_bundle, arms)
        return Gym(sha, arms, tasks, budget, heldout_sha, held)
    if (
        len(tasks) != 8
        or any(":" not in t for t in tasks)
        or len({t.split(":")[0] for t in tasks}) != 2
    ):
        raise ValueError("expected eight pack-qualified tasks across two packs")
    _refuse_train_tasks(tasks)
    return Gym(sha, arms, tasks, budget)


def headroom(rate: float, scope: str = "base") -> None:
    if not is_finite_number(rate):
        raise ValueError(f"{scope} headroom stop: invalid rate")
    if not 0.05 <= rate <= 0.60:
        raise ValueError(f"{scope} headroom stop: {rate:.2%} outside 5% to 60%")


def sign_flip(delta: list[int]) -> Fraction:
    """Inclusive one-sided tail, integer units of 1/96 to avoid rounding ties."""
    if len(delta) > MAX_SIGN_FLIP_TASKS:
        raise ValueError(f"sign_flip supports at most {MAX_SIGN_FLIP_TASKS} tasks")
    if any(type(x) is not int for x in delta):
        raise ValueError("sign_flip deltas must be integers")
    observed = sum(delta)
    hits = sum(sum(draw) >= observed for draw in product(*[(x, -x) for x in delta]))
    return Fraction(hits, 2 ** len(delta))


def grades(
    gym: Gym, rows: list[Row], *, base_only: bool = False
) -> dict[tuple[str, int, str], int]:
    expected = {
        (a, s, t, i)
        for a in ("A" if base_only else "ABCD")
        for s in ((0,) if a == "A" else SEEDS)
        for t in gym.tasks
        for i in range(SAMPLES)
    }
    if len(rows) > len(expected):
        raise ValueError("invalid, duplicate or unbound grade")
    result: dict[tuple[str, int, str], int] = {}
    for r in rows:
        a, s, t, i = r["arm"], r["seed"], r["task_id"], r["sample"]
        key = (a, s, t, i)
        if (
            type(s) is not int
            or type(i) is not int
            or type(r["passed"]) is not bool
            or key not in expected
            or r["manifest_sha256"] != gym.sha
        ):
            raise ValueError("invalid, duplicate or unbound grade")
        expected.remove(key)
        result[a, s, t] = result.get((a, s, t), 0) + int(r["passed"])
    if expected:
        raise ValueError("incomplete grades")
    groups = {"base": gym.tasks}
    if gym.splits is not None:
        groups = {f"{split} base": tasks for split, tasks in gym.splits.items()}
    for scope, tasks in groups.items():
        headroom(sum(result["A", 0, t] for t in tasks) / (len(tasks) * SAMPLES), scope)
    return result


def _compare(scores: dict[tuple[str, int, str], int], tasks: list[str]) -> Row:
    """Compare the arms over one group of tasks."""
    runs = len(tasks) * SAMPLES * len(SEEDS)

    def score(a: str, s: int, t: str) -> int:
        return scores[a, 0 if a == "A" else s, t]

    totals = {a: [sum(score(a, s, t) for s in SEEDS) for t in tasks] for a in "ABCD"}
    comparisons: Row = {}
    for a in "ABC":
        delta = [x - y for x, y in zip(totals["D"], totals[a], strict=True)]
        comparisons[a] = dict(
            lift=sum(delta) / runs, p=float(sign_flip(delta)), task_delta_96=delta
        )
    base = comparisons["A"]
    control = comparisons["C"]
    seed_delta = [sum(score("D", s, t) - score("A", s, t) for t in tasks) for s in SEEDS]
    packs = {t.split(":")[0] for t in tasks}
    pack_delta = {
        p: sum(
            v for t, v in zip(tasks, base["task_delta_96"], strict=True) if t.startswith(p + ":")
        )
        for p in packs
    }
    passed = (
        base["lift"] >= 0.20
        and base["p"] <= 0.05
        and min(seed_delta) > 0
        and min(pack_delta.values()) >= 0
    )
    verified = passed and control["lift"] >= 0.10 and control["p"] <= 0.05
    return dict(
        tasks=tasks,
        pass_counts_96=totals,
        D_vs=comparisons,
        seed_delta_counts=seed_delta,
        pack_delta_counts=pack_delta,
        verdict="PASS" if passed else "FAIL",
        claim="verification" if verified else "distillation-lift-only" if passed else "none",
    )


def _binding(gym: Gym, rows: list[Row]) -> Row:
    return dict(
        manifest_sha256=gym.sha,
        grades_sha256=digest(canonical(sorted(map(canonical, rows)))),
        receipt_ids=sorted({r["receipt_id"] for r in rows if r.get("receipt_id")}),
    )


def evaluate(gym: Gym, rows: list[Row]) -> Row:
    """Score the eight-task set as one group."""
    if gym.splits is not None:
        raise ValueError("bundle splits are never pooled, use evaluate_splits")
    scores = grades(gym, rows)
    return {**_binding(gym, rows), **_compare(scores, gym.tasks)}


def evaluate_splits(gym: Gym, rows: list[Row]) -> Row:
    """Score each split of a bundle alone. The report holds no combined score or verdict."""
    if gym.splits is None or gym.heldout_sha is None:
        raise ValueError("expected a gym bound to a held-out bundle")
    scores = grades(gym, rows)
    return dict(
        **_binding(gym, rows),
        heldout_manifest_sha256=gym.heldout_sha,
        splits={split: _compare(scores, tasks) for split, tasks in gym.splits.items()},
    )
