"""Offline rights audit, matched SFT experiment and candidate sampling diagnostics."""

import hashlib
import json
import math
import re
from enum import StrEnum
from pathlib import Path
from typing import Any, cast

from swarmlab.harness._secret_guard import detect_in_object

Row = dict[str, Any]


class DataRightsLane(StrEnum):
    GREEN = "green"
    AMBER = "amber"
    RED = "red"


_CLOSED = re.compile(
    r"claude|anthropic/|gpt-(?!oss(?:[-./:]|$))|gpt[45_]|o[1345]|"
    r"openai/(?!gpt-oss(?:[-./:]|$))|gemini|google/|grok|x-?ai/|sonnet|opus|haiku|"
    r"fable|astra|codex-mini|text-davinci",
    re.I,
)


def _concrete(x: object) -> bool:
    return (
        isinstance(x, str)
        and x.strip().lower() not in ("", "unknown", "null", "none", "n/a")
        and not x.strip().lower().startswith("tier:")
    )


def _json(obj: object) -> str:
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=False
    )


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _fields(row: Row) -> Row:
    meta: Row = row.get("metadata", {})
    if any(k in row and _json(row[k]) != _json(v) for k, v in meta.items()):
        raise ValueError("conflicting metadata")
    return {**meta, **row}


def classify_data_rights(row: Row) -> DataRightsLane:
    parts: list[Row] = [row, row.get("metadata", {})]
    for part in parts:
        if part.get("rights_class") == "closed_frontier_quarantined" or any(
            _CLOSED.search(str(part.get(k, "")))
            for k in ("served_model", "provider_model", "model_id")
        ):
            return DataRightsLane.RED
    data = _fields(row)
    if (
        data.get("rights_class") == "open_weight_oss"
        and data.get("provider_model_verified") is True
        and all(_concrete(data.get(k)) for k in ("served_model", "provider_model"))
    ):
        return DataRightsLane.GREEN
    return DataRightsLane.AMBER


def _safe(path: Path) -> Path:
    if any(p.is_symlink() for p in (path, *path.parents)):
        raise ValueError("symlink refused")
    return path


def _unique(items: list[tuple[str, Any]]) -> Row:
    if len(dict(items)) != len(items):
        raise ValueError("duplicate JSON keys")
    return dict(items)


def read_rows(path: Path) -> list[Row]:
    rows: list[Row] = []
    with _safe(path).open(encoding="utf8") as stream:
        for line in stream:
            obj: object = json.loads(line, object_pairs_hook=_unique)
            if not isinstance(obj, dict):
                raise ValueError("expected JSON object")
            rows.append(cast(Row, obj))
    return rows


def _publish(out: Path, splits: dict[str, list[Row]], report: Row, name: str) -> Row:
    """Write only into a fresh directory; the report is the completion marker."""
    blobs: dict[str, str] = {}
    for filename, rows in splits.items():
        if detect_in_object(rows):
            raise ValueError("secret in output")
        blobs[filename] = "".join(_json(row) + "\n" for row in rows)
    report["splits"] = {k: {"rows": len(splits[k]), "sha256": _hash(v)} for k, v in blobs.items()}
    report["sha256"] = _hash(_json(report))
    if detect_in_object(report):
        raise ValueError("secret in report")
    blobs[name] = _json(report) + "\n"
    _safe(out).mkdir(parents=True)
    for filename, text in blobs.items():
        with (out / filename).open("x", encoding="utf8") as stream:
            stream.write(text)
    return report


def _assistants(row: Row) -> list[Row]:
    result: list[Row] = []
    for key in ("messages", "prompt", "chosen", "rejected"):
        messages: Any = row.get(key, [])
        if isinstance(messages, list):
            result.extend(m for m in cast(list[Row], messages) if m.get("role") == "assistant")
    return result


def _reasoning(m: Row) -> str:
    text = m.get("reasoning_content")
    return text.strip() if isinstance(text, str) else ""


def filter_distillation_corpus(source: Path, out: Path) -> Row:
    """Audit all input turns, preserving source splits for public_distill."""
    counts = {lane.value: 0 for lane in DataRightsLane}
    families: set[str] = set()
    turns = reasoned = 0
    splits: dict[str, list[Row]] = {}
    for path in sorted(_safe(source).glob("*.jsonl")):
        clean: list[Row] = []
        for row in read_rows(path):
            lane = classify_data_rights(row)
            counts[lane.value] += 1
            if lane == DataRightsLane.GREEN:
                clean.append(row)
            family = _fields(row).get("problem_family")
            if _concrete(family):
                families.add(str(family))
            for m in _assistants(row):
                turns += 1
                reasoned += bool(_reasoning(m))
        splits[path.name] = clean
    if not splits:
        raise ValueError("no JSONL inputs")
    return _publish(
        out,
        splits,
        dict(
            policy="public_distill",
            counts=counts,
            unique_problem_families=len(families),
            assistant_turns=turns,
            reasoning_pct=100 * reasoned / turns if turns else None,
        ),
        "audit.json",
    )


def validate_splits(
    train: list[Row], held_out_repo: list[Row], held_out_harness: list[Row]
) -> None:
    owners: dict[tuple[str, str], int] = {}
    for i, rows in enumerate((train, held_out_repo, held_out_harness)):
        for row in rows:
            data = _fields(row)
            for key in ("problem_family", "repo_id", "root_attempt_id", "harness_id"):
                if not _concrete(data.get(key)):
                    raise ValueError(f"missing {key}")
                group = 1 if key == "harness_id" and i == 0 else i
                if owners.setdefault((key, data[key].strip().casefold()), group) != group:
                    raise ValueError(f"{key} leakage")


def build_ablation(source: Path, out: Path, student: str, seed: int = 0) -> Row:
    """Require enriched, pre-matched SFT files with exact student token_count values."""
    if not _concrete(student) or _CLOSED.search(student):
        raise ValueError("invalid student")
    splits: dict[str, list[Row]] = {"arm_base.jsonl": []}
    train: list[Row] = []
    budgets: set[tuple[int, int]] = set()
    for arm, file in [
        ("openfrontier", "openfrontier"),
        ("swarmlab_verified", "sft_train"),
        ("unverified_matched", "unverified"),
    ]:
        rows = read_rows(source / f"{file}.jsonl")
        tokens = 0
        for row in rows:
            data = _fields(row)
            if (
                classify_data_rights(row) != DataRightsLane.GREEN
                or not row.get("messages")
                or not _assistants(row)
            ):
                raise ValueError("expected GREEN SFT")
            if arm == "swarmlab_verified" and (
                data.get("witness_verified") is not True
                or not any(map(_reasoning, _assistants(row)))
            ):
                raise ValueError("expected Witness verified CoT")
            if arm == "unverified_matched" and data.get("witness_verified") is not False:
                raise ValueError("expected unverified")
            n = data.get("token_count")
            if type(n) is not int or n <= 0:
                raise ValueError("invalid token_count")
            tokens += n
        budgets.add((len(rows), tokens))
        train.extend(rows)
        splits[f"arm_{arm}.jsonl"] = sorted(rows, key=lambda r: _hash(_json([seed, r])))
    if len(budgets) != 1 or not train:
        raise ValueError("unmatched or empty budgets")
    repo, harness = (read_rows(source / f"held_out_{kind}.jsonl") for kind in ("repo", "harness"))
    if (
        not repo
        or not harness
        or any(classify_data_rights(r) != DataRightsLane.GREEN for r in repo + harness)
    ):
        raise ValueError("expected GREEN holdouts")
    validate_splits(train, repo, harness)
    splits.update({"held_out_repo.jsonl": repo, "held_out_harness.jsonl": harness})
    return _publish(
        out,
        splits,
        dict(randomization=seed, student=student, training_budget=budgets.pop()[1]),
        "manifest.json",
    )


def triage_example(row: Row) -> Row:
    data = _fields(row)
    label = data.get("witness_passed")
    if type(label) is not bool or not _concrete(data.get("problem_id")):
        raise ValueError("missing Witness label or problem")
    messages = _assistants(row)
    chars = sum(len(_reasoning(m)) for m in messages)
    lines: list[str] = data.get("diff", "").splitlines()
    features = dict(
        diff_lines=sum(
            line.startswith(("+", "-")) and not line.startswith(("+++ ", "--- ")) for line in lines
        ),
        files_touched=sum(line.startswith("diff --git ") for line in lines)
        or sum(line.startswith("+++ ") for line in lines),
        has_reasoning=bool(chars),
        reasoning_chars=chars,
        tool_calls=sum(len(m.get("tool_calls") or []) for m in messages),
        local_screen_passed=data.get("local_screen_passed"),
        problem_id=data["problem_id"],
        turns=len(messages),
    )
    return dict(features=features, label=int(label))


def build_triage_dataset(source: Path, out: Path) -> Row:
    examples = [
        triage_example(r)
        for path in sorted(_safe(source).glob("*.jsonl"))
        for r in read_rows(path)
        if "witness_passed" in _fields(r)
    ]
    if not examples:
        raise ValueError("no explicit Witness outcomes")
    return _publish(
        out,
        {"triage.jsonl": examples},
        {"positives": sum(r["label"] for r in examples)},
        "triage.json",
    )


def should_audit_discard(candidate_id: str, audit_rate: float, seed: int) -> bool:
    if not _concrete(candidate_id) or not 0 <= audit_rate <= 1:
        raise ValueError("invalid sampling inputs")
    return int(_hash(_json([seed, candidate_id])), 16) < audit_rate * 2**256


def evaluate_triage(
    rows: list[Row], audit_rate: float, seed: int, *, total_positives: int | None = None
) -> Row:
    """HT totals. FNR is design-unbiased with known positive count, else a ratio estimate.

    Savings are net of audit cost. Supply every decision, with outcomes for all
    kept and hash-selected discards. Choose seed independently before scoring.
    """
    if not 0 < audit_rate <= 1:
        raise ValueError("positive audit rate required")
    seen: set[str] = set()
    kept = audits = 0
    missed = saved = 0.0
    for r in rows:
        cid = r["candidate_id"]
        selected = should_audit_discard(cid, audit_rate, seed)
        if cid in seen or type(r.get("discarded")) is not bool:
            raise ValueError("invalid decision")
        seen.add(cid)
        if r["discarded"] and not selected:
            continue
        if type(r.get("witness_passed")) is not bool:
            raise ValueError("missing Witness check")
        if not r["discarded"]:
            kept += r["witness_passed"]
            continue
        audits += 1
        seconds = float(r["pin_seconds"])
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError("invalid cost")
        missed += r["witness_passed"] / audit_rate
        saved += seconds * (1 / audit_rate - 1)
    denominator = total_positives if total_positives is not None else kept + missed
    return dict(
        audits=audits,
        estimated_false_negatives=missed,
        fnr=missed / denominator if denominator else None,
        fnr_method="ratio" if total_positives is None else "ht",
        pin_seconds_saved=saved,
    )
