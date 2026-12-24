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
    r"claude|anthropic|chatgpt|gpt[-_ ]?(?!oss(?:[-./:@]|$))[3-9]|gpt-(?!oss(?:[-./:@]|$))|(?<!olm)o[1-9]|"
    r"openai|gemini|google|grok|x-?ai|sonnet|opus|haiku|"
    r"fable|astra|codex-mini|davinci|neon|agy/|mistral[-_ ]?large|command[-_ ]?r|nova|bedrock|"
    r"(?<![a-z0-9])(?:max|plus|turbo|closed|proprietary|enterprise|commercial|api|ultra)(?![a-z0-9])",
    re.I,
)
_OPEN = re.compile(
    r"gpt-oss-\d+b|qwen|qwen(?:2\.5|3|3\.5|3\.6|4)"
    r"(?:-(?:coder|math|vl|instruct|thinking|a\d+b|\d+(?:\.\d+)?b|fp8|awq|abliterated|preview))*|"
    r"deepseek-(?:r1|v[34](?:\.\d+)?|coder)(?:-(?:flash|lite|distill|zero|instruct|abliterated|\d+b))*|"
    r"llama-(?:3(?:\.\d)?|4)(?:-(?:maverick|scout|instruct|chat|\d+b))*|"
    r"glm-[45](?:\.\d+)?(?:-(?:air|flash|abliterated|\d+b))*|"
    r"kimi-k[23](?:\.\d+)?(?:-(?:instruct|thinking|abliterated))?|"
    r"gemma-[23](?:-\d+b(?:-it)?)?|phi-[34](?:-(?:mini|medium|small|reasoning))?|"
    r"olmo-[23](?:-\d+b)?|starcoder2-\d+b|devstral(?:-\d+b)?|mixtral-8x(?:7|22)b|"
    r"mistral-7b(?:-instruct)?(?:-v0\.[123])?",
    re.ASCII,
)
_PREFIX = re.compile(r"^(?:together|fireworks|vllm|sglang|ollama|local)/")
_ORG = re.compile(
    r"^(?:(?:qwen|meta-llama|deepseek-ai|zai-org|moonshotai|mistralai|allenai|bigcode|microsoft)/"
    r"|openai/(?=gpt-oss-)|google/(?=gemma-))"
)


def _normalize(value: object) -> str:
    return _ORG.sub("", _PREFIX.sub("", str(value).strip().lower()))


def _open_identity(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    model = _normalize(value)
    if _CLOSED.search(model):
        return None
    # Deployment tags are not checkpoint names.
    model = re.sub(r"[:@][a-z0-9._-]+$", "", model)
    return model if _OPEN.fullmatch(model) else None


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


def _metadata(row: Row) -> Row:
    meta: object = row.get("metadata", {})
    if not isinstance(meta, dict):
        raise ValueError("metadata must be an object")
    return cast(Row, meta)


def _fields(row: Row) -> Row:
    meta = _metadata(row)
    if any(k in row and _json(row[k]) != _json(v) for k, v in meta.items()):
        raise ValueError("conflicting metadata")
    return {**meta, **row}


def classify_data_rights(row: Row) -> DataRightsLane:
    parts: list[Row] = [row, _metadata(row)]
    for part in parts:
        messages = part.get("messages")
        if isinstance(messages, list) and any(
            isinstance(msg, dict) and _CLOSED.search(_normalize(cast(Row, msg).get("model", "")))
            for msg in cast(list[object], messages)
        ):
            return DataRightsLane.RED
        if part.get("rights_class") == "closed_frontier_quarantined" or any(
            _CLOSED.search(_normalize(part.get(k, "")))
            for k in (
                "served_model",
                "provider_model",
                "model_id",
                "provider",
                "provenance",
                "teacher_model",
                "teacher",
                "model",
                "source_model",
                "base_model",
            )
        ):
            return DataRightsLane.RED
    data = _fields(row)
    if (
        data.get("rights_class") == "open_weight_oss"
        and data.get("provider_model_verified") is True
        and (served := _open_identity(data.get("served_model"))) is not None
        and served == _open_identity(data.get("provider_model"))
    ):
        return DataRightsLane.GREEN
    return DataRightsLane.AMBER


_IDS = ("attempt_id", "request_id", "episode_id")
_VERIFIED = "provider_model_verified"


def enrich_provenance_from_router_events(
    rows: list[Row], router_events_or_attestations: list[Row]
) -> list[Row]:
    """Recompute verification from independently trusted JSONL, never from corpus flags.

    Require a shared ID, no contradictory shared identifiers and exact checkpoint
    and rights strings. Ambiguous evidence fails closed.
    """
    index: dict[tuple[str, str], list[Row]] = {}
    for event in router_events_or_attestations:
        evidence = _fields(event)
        for key in _IDS:
            if _concrete(evidence.get(key)):
                index.setdefault((key, evidence[key]), []).append(evidence)
    result: list[Row] = []
    for row in rows:
        data = _fields(row)
        matches = [
            event
            for key in _IDS
            if _concrete(data.get(key))
            for event in index.get((key, data[key]), [])
        ]
        verified = bool(matches) and all(
            event.get(_VERIFIED, True) is True
            and classify_data_rights(event) != DataRightsLane.RED
            and all(data[k] == event[k] for k in _IDS if k in data and k in event)
            and all(
                _concrete(data.get(k)) and data[k] == event.get(k)
                for k in ("served_model", "provider_model", "rights_class")
            )
            for event in matches
        )
        enriched = row.copy()
        enriched.pop(_VERIFIED, None)
        if "metadata" in row:
            enriched["metadata"] = {**_metadata(row), _VERIFIED: verified}
        else:
            enriched[_VERIFIED] = verified
        result.append(enriched)
    return result


def enrich_corpus(source: Path, events: Path, out: Path) -> Row:
    trusted = read_rows(events)
    splits = {
        path.name: enrich_provenance_from_router_events(read_rows(path), trusted)
        for path in sorted(_safe(source).glob("*.jsonl"))
    }
    if not splits:
        raise ValueError("no JSONL inputs")
    return _publish(out, splits, {}, "enrichment.json")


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
            if not all(isinstance(m, dict) for m in cast(list[object], messages)):
                raise ValueError("expected message objects")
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


def _content_hash(row: Row) -> str:
    messages: object = row.get("messages")
    if (
        not isinstance(messages, list)
        or not messages
        or not all(isinstance(m, dict) for m in cast(list[object], messages))
    ):
        raise ValueError("expected messages")
    return _hash(_json([m.get("content") for m in cast(list[Row], messages)]))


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
            lineage = ("root_attempt_id", "attempt_id", "parent_attempt_id")
            for key in (
                "problem_family",
                "repo_id",
                "harness_id",
                *lineage,
                "split_key",
                "record_id",
                "problem_id",
            ):
                if data.get(key) is None:
                    continue
                if not _concrete(data[key]):
                    raise ValueError(f"invalid {key}")
                value = data[key].strip().casefold()
                if key == "repo_id":
                    value = (
                        re.sub(
                            r"^(?:git@github\.com:|(?:ssh://git@|https?://)?(?:www\.)?github\.com/)",
                            "",
                            value,
                        )
                        .rstrip("/")
                        .removesuffix(".git")
                    )
                    if not value:
                        raise ValueError("invalid repo_id")
                namespace = "attempt" if key in lineage else key
                if owners.setdefault((namespace, value), i) != i:
                    raise ValueError(f"{key} leakage")
            if owners.setdefault(("content", _content_hash(data)), i) != i:
                raise ValueError("message content leakage")


def build_ablation(source: Path, out: Path, student: str, seed: int = 0) -> Row:
    """Require enriched, pre-matched SFT files with exact student token_count values."""
    if not _open_identity(student):
        raise ValueError("invalid student")
    splits: dict[str, list[Row]] = {"arm_base.jsonl": []}
    train: list[Row] = []
    budgets: set[tuple[int, int]] = set()
    content_arms: dict[str, str] = {}
    families: set[str] | None = None
    for arm, file in [
        ("openfrontier", "openfrontier"),
        ("swarmlab_verified", "sft_train"),
        ("unverified_matched", "unverified"),
    ]:
        rows = read_rows(source / f"{file}.jsonl")
        arm_families: set[str] = set()
        tokens = 0
        for row in rows:
            data = _fields(row)
            digest = _content_hash(row)
            if content_arms.setdefault(digest, arm) != arm:
                raise ValueError("overlapping arm content")
            arm_families.add(str(data.get("problem_family")).strip().casefold())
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
        if families is not None and arm_families != families:
            raise ValueError("unmatched problem families")
        families = arm_families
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
    patches: list[str] = []
    for key in ("diff", "patch_diff"):
        patch = data.get(key, "")
        if not isinstance(patch, str):
            raise ValueError(f"invalid {key}")
        if patch and patch not in patches:
            patches.append(patch)
    lines = "\n".join(patches).splitlines()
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
    kept = audits = observed = discarded = 0
    missed = saved = 0.0
    for r in rows:
        cid = r["candidate_id"]
        selected = should_audit_discard(cid, audit_rate, seed)
        if cid in seen or type(r.get("discarded")) is not bool:
            raise ValueError("invalid decision")
        seen.add(cid)
        discarded += r["discarded"]
        observed += r.get("witness_passed") is True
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
    if total_positives is not None and (
        type(total_positives) is not int or total_positives < observed
    ):
        raise ValueError("invalid total_positives")
    evidence = not discarded or audits > 0
    ht = missed / total_positives if evidence and total_positives else None
    ratio = missed / (kept + missed) if evidence and kept + missed else None
    return dict(
        audits=audits,
        estimated_false_negatives=missed,
        fnr=ratio if total_positives is None else ht,
        ht_fnr=ht,
        ratio_fnr=ratio,
        fnr_method="ratio" if total_positives is None else "ht",
        pin_seconds_saved=saved,
    )
