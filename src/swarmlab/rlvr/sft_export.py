"""Lint a build_ablation directory and publish training-only ChatML JSONL.

Hashes establish consistency, not authorship. GREEN relies on each row's own
provider_model_verified: the trusted router events are not in this directory.
Arm overlap is checked by build_ablation, not rechecked here. Training messages
with any tool_calls key, even null or an empty list, are refused.

Think blocks preserve input newlines in addition to the framing newlines.
Answers without reasoning are emitted alone; a downstream Qwen3 chat template
may add an empty think block. Check the training template before use.
Character counts cover emitted content and reasoning, not JSON framing. Input
counts cover the student chat template, not a retokenization of this export. The published
output directory retains the private staging permissions (0700).
"""

import hashlib
import json
import random
import re
from collections.abc import Sequence
from contextlib import nullcontext, suppress
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, cast

from swarmlab.contracts.atomic import atomic_place_new
from swarmlab.harness._secret_guard import detect_in_object
from swarmlab.rlvr._bounded import (
    fsync_dir_nofollow,
    loads_strict_json,
    read_bounded_bytes,
    scandir_bounded_paths,
    write_new_file_nofollow,
)
from swarmlab.rlvr.distill import Row, canonical_problem_id, classify_data_rights, validate_splits

_BASE = "arm_base.jsonl"
_B = "arm_openfrontier.jsonl"
_C = "arm_unverified_matched.jsonl"
_D = "arm_swarmlab_verified.jsonl"
_TRAIN = (_B, _C, _D)
_REPO = "held_out_repo.jsonl"
_HARNESS = "held_out_harness.jsonl"
_FILES = (_BASE, *_TRAIN, _REPO, _HARNESS)
_MAX_BYTES = 64 << 20
_MAX_ROWS = 50_000
_MAX_DIR_ENTRIES = 1_024
_MAX_SEEDS = 64


class _Invalid(ValueError):
    """Only fixed rules, known file names and row numbers may reach callers."""


def _encode(value: object) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _unique(pairs: list[tuple[str, Any]]) -> Row:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise _Invalid("duplicate JSON key")
    return result


def _object(value: object) -> Row:
    if not isinstance(value, dict):
        raise _Invalid("expected object")
    return cast(Row, value)


def _parse(data: bytes, where: str) -> Row:
    try:
        row = _object(loads_strict_json(data.decode(), object_pairs_hook=_unique))
        _encode(row)  # Reject non-finite numbers (including overflow) and lone surrogates.
        return row
    except _Invalid as exc:
        raise _Invalid(f"{where}: {exc}") from None
    except (ValueError, RecursionError):
        raise _Invalid(f"{where}: invalid JSON") from None


def _read(path: Path) -> bytes:
    if path.is_symlink():
        raise _Invalid("symlink refused")
    try:
        return read_bounded_bytes(path, max_bytes=_MAX_BYTES, refuse_ancestor_symlinks=False)
    except ValueError as exc:
        msg = str(exc)
        if "symlink" in msg:
            raise _Invalid("symlink refused") from None
        if "exceeds maximum read size" in msg:
            raise _Invalid(f"{path.name}: file too large") from None
        raise _Invalid(f"{path.name}: not a bounded regular file") from None


def _load(source: Path) -> tuple[dict[str, list[Row]], int]:
    try:
        jsonl_paths = scandir_bounded_paths(
            source,
            max_entries=_MAX_DIR_ENTRIES,
            suffix=".jsonl",
            refuse_dir_symlinks=False,
            refuse_entry_symlinks=False,
        )
    except ValueError as exc:
        raise _Invalid(str(exc)) from None
    if {p.name for p in jsonl_paths} != set(_FILES):
        raise _Invalid("missing or unexpected JSONL files")
    manifest = _parse(_read(source / "manifest.json"), "manifest.json")
    if manifest.pop("sha256", None) != _digest(_encode(manifest)):
        raise _Invalid("manifest SHA-256 mismatch")
    specs = _object(manifest.get("splits"))
    if set(specs) != set(_FILES):
        raise _Invalid("invalid manifest splits")
    budget = manifest.get("training_budget")
    if type(budget) is not int or budget <= 0:
        raise _Invalid("invalid training_budget")
    splits: dict[str, list[Row]] = {}
    for name in _FILES:
        spec = _object(specs[name])
        data = _read(source / name)
        if spec.get("sha256") != _digest(data):
            raise _Invalid(f"{name}: SHA-256 mismatch")
        count = data.count(b"\n") + int(bool(data) and not data.endswith(b"\n"))
        if (
            type(spec.get("rows")) is not int
            or count != spec["rows"]
            or count > _MAX_ROWS
            or (count == 0) != (name == _BASE)
        ):
            raise _Invalid(f"{name}: invalid row count")
        splits[name] = [_parse(line, f"{name}:{i}") for i, line in enumerate(BytesIO(data), 1)]
    return splits, budget


def _text(value: object) -> str:
    if isinstance(value, list):
        parts: list[str] = []
        for item in cast(list[object], value):
            part = _object(item)
            if part.get("type") != "text" or not isinstance(part.get("text"), str):
                raise _Invalid("expected text parts")
            parts.append(part["text"])
        value = "".join(parts)
    if not isinstance(value, str):
        raise _Invalid("expected text")
    if re.search(r"</?(?:think|tool_call|tool_response)>|<\|\w+\|>", value, re.I):
        raise _Invalid("reserved control token")
    return value


def _messages(data: Row, name: str, mode: str) -> tuple[list[Row], bool]:
    raw: object = data.get("messages")
    if not isinstance(raw, list) or any(k in data for k in ("chosen", "rejected", "prompt")):
        raise _Invalid("expected messages only")
    turns = [_object(m) for m in cast(list[object], raw)]
    if any(
        "tool_calls" in m or "function_call" in m or m.get("role") == "tool" for m in [data, *turns]
    ):
        raise _Invalid("tool use")
    if (
        sum(m.get("role") == "assistant" for m in turns) != 1
        or turns[-1].get("role") != "assistant"
    ):
        raise _Invalid("expected one final assistant")
    if any(k in m for m in turns for k in ("reasoning", "reasoning_details", "thinking")):
        raise _Invalid("unsupported reasoning field")
    messages: list[Row] = []
    for turn in turns[:-1]:
        if turn.get("role") not in ("system", "user") or "reasoning_content" in turn:
            raise _Invalid("invalid prompt turn")
        messages.append(dict(role=turn["role"], content=_text(turn.get("content"))))
    final = turns[-1]
    answer = _text(final.get("content"))
    if not answer.strip():
        raise _Invalid("empty answer")
    reasoning = final.get("reasoning_content")
    thought = "" if reasoning is None else _text(reasoning)
    missing = not thought.strip()
    if name == _D and missing:
        raise _Invalid("missing reasoning_content")
    assistant: Row = dict(role="assistant", content=answer)
    if mode == "field" and reasoning is not None:
        assistant["reasoning_content"] = thought
    elif not missing:
        assistant["content"] = f"<think>\n{thought}\n</think>\n\n{answer}"
    messages.append(assistant)
    if detect_in_object(messages):
        raise _Invalid("secret in output")
    return messages, missing


def _check(
    splits: dict[str, list[Row]], budget: int, mode: str
) -> dict[str, tuple[list[bytes], Row]]:
    errors: list[str] = []
    invalid = 0
    arms: dict[str, tuple[list[bytes], Row]] = {}
    for name, rows in splits.items():
        lines: list[bytes] = []
        tokens = chars = absent = 0
        for i, row in enumerate(rows, 1):
            try:
                if classify_data_rights(row) != "green":
                    raise _Invalid("not GREEN")
                if not canonical_problem_id(row):
                    raise _Invalid("missing problem_id")
                if name not in _TRAIN:
                    continue
                data = {**row.get("metadata", {}), **row}
                if name in (_C, _D) and data.get("witness_verified") is not (name == _D):
                    raise _Invalid("invalid witness_verified")
                count = data.get("token_count")
                if (
                    type(count) is not int
                    or count <= 0
                    or data.get("token_count_method", "student_tokenizer") != "student_tokenizer"
                ):
                    raise _Invalid("invalid token_count")
                messages, missing = _messages(data, name, mode)
                lines.append(_encode(dict(messages=messages)) + b"\n")
                tokens += count
                chars += sum(
                    len(m["content"]) + len(m.get("reasoning_content", "")) for m in messages
                )
                absent += missing
            except (ValueError, TypeError, RecursionError) as exc:
                invalid += 1
                if len(errors) < 20:
                    rule = str(exc) if isinstance(exc, _Invalid) else "invalid metadata"
                    errors.append(f"{name}:{i}: {rule}")
        if name in _TRAIN:
            arms[name] = (
                sorted(lines),
                dict(
                    rows=len(lines), chars=chars, input_token_count=tokens, without_reasoning=absent
                ),
            )
    if errors:
        if invalid > len(errors):
            errors.append(f"and {invalid - len(errors)} more")
        raise _Invalid("; ".join(errors))
    if any(
        len(lines) != len(splits[_B]) or stats["input_token_count"] != budget
        for lines, stats in arms.values()
    ):
        raise _Invalid("unmatched training budgets")
    try:
        validate_splits(
            [row for name in _TRAIN for row in splits[name]], splits[_REPO], splits[_HARNESS]
        )
    except (ValueError, TypeError, RecursionError):
        raise _Invalid("invalid split identity or leakage") from None
    return arms


def export_gym_sft(
    ablation_dir: Path,
    out_dir: Path,
    seeds: Sequence[int],
    reasoning_mode: str = "think_tags",
    *,
    dry_run: bool = False,
) -> Row:
    """Return the same report for validation and publication. Require a fresh sibling staging location."""
    if reasoning_mode not in ("think_tags", "field"):
        raise _Invalid("invalid reasoning mode")
    if (
        not seeds
        or len(seeds) > _MAX_SEEDS
        or any(type(s) is not int or s < 0 for s in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        raise _Invalid("expected distinct non-negative seeds")
    for path in (ablation_dir, out_dir):
        if any(p.is_symlink() for p in (path, *path.parents)):
            raise _Invalid("symlink refused")
    if out_dir.resolve().is_relative_to(ablation_dir.resolve()):
        raise _Invalid("output inside ablation directory")
    if out_dir.exists() or not out_dir.parent.is_dir():
        raise _Invalid("expected new output in existing parent")
    splits, budget = _load(ablation_dir)
    arms = _check(splits, budget, reasoning_mode)
    shards: dict[str, Row] = {}
    report: Row = dict(
        reasoning_mode=reasoning_mode,
        base="no training data; no shard",
        counting="Input chat-template counts, not retokenized. Totals sum all arms across all seeds.",
        arms={k: v for k, (_, v) in arms.items()},
        shards=shards,
    )
    with nullcontext() if dry_run else TemporaryDirectory(dir=out_dir.parent) as staging:
        for name, (lines, stats) in arms.items():
            for seed in sorted(seeds):
                filename = f"{Path(name).stem}.seed-{seed}.jsonl"
                order = lines.copy()
                random.Random(seed).shuffle(order)
                blob = b"".join(order)
                digest = _digest(blob)
                shards[filename] = dict(**stats, sha256=digest, seed=seed)
                if staging is not None:
                    write_new_file_nofollow(Path(staging), filename, blob, mode=0o644)
        report["totals"] = {
            k: sum(s[k] for s in shards.values()) for k in ("rows", "chars", "input_token_count")
        }
        report["sha256"] = _digest(_encode(report))
        if detect_in_object(report):
            raise _Invalid("secret in report")
        if staging is not None:
            write_new_file_nofollow(
                Path(staging), "export_manifest.json", _encode(report) + b"\n", mode=0o644
            )
            fsync_dir_nofollow(Path(staging))
            atomic_place_new(Path(staging), out_dir)
            with suppress(OSError):
                fsync_dir_nofollow(out_dir.parent)
    return report
