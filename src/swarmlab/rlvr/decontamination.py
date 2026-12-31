"""Offline content audit, complementary to distill.validate_splits, not a replacement.

Supply each JSONL, whole pack (one directory per task), or individual CPU/OSS
task directory on its intended side. Never route by filenames or split fields.
Each task file is compared separately, including frozen tests: a copied source
must not be diluted by unrelated tests. Root manifests/locks and shared bench
infrastructure are not tasks. Ticket text is title + description.

Scores are set Jaccard and symmetric containment (intersection / smaller set).
Either containment >= threshold flags a candidate for review, not proof of a
leak. No frequency filtering: even boilerplate may be evidence. Exclusions are
fixed and counted; tiny signals require exact normalized sequence equality.
Score user/system task text separately on tokens; pool Python structure per row.
System prompts are scored once per distinct text per side after removing the
known harness boilerplate. Identical residuals still count as matches.
Numbered listings, quoted/doctest code and removed diff lines are weak forms:
only post-image hunks are reconstructed, not the original source tree.

Between chat rows, a task in assistant/tool content or a copied function beside
other code can be missed. Also supply the held-out pack where available; only
CPU perf and OSS ticket layouts are supported. Shared verifier commands and
short live harness user turns can trigger matches on unrelated tasks. Keep
verifier text because removing it can also hide genuine copies.
"""

import ast
import hashlib
import json
import re
import textwrap
import tokenize
import warnings
from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import cast

from swarmlab.contracts.models import ProblemSpec
from swarmlab.harness.live_agent import build_live_system_prompt, openai_tool_schemas
from swarmlab.harness.reference_bench import bench_guidance
from swarmlab.rlvr._bounded import (
    is_finite_number,
    loads_strict_json,
    read_bounded_bytes,
    scandir_bounded_paths,
)
from swarmlab.rlvr.distill import canonical_problem_id

# 476 mechanical edits: 89% recall, 83% renamed. False positives: 0/552
# other solution pairs, 4/23616 fixed repo function/class pairs. At 5/20/60
# unrelated functions per row, 2/10/62 solution hits per 2880 comparisons.
DEFAULT_THRESHOLD = 0.80
MAX_JSON_ATTEMPTS = 256
MAX_ROW_JSON_ATTEMPTS = 2048
MAX_JSON_DEPTH = 4
_MAX_HEADER_LINES = 256
# At 960 synthetic rows versus both packs and 100 extra held-out rows:
# 8k chars/row: 3.37M features, 699 MiB peak; 16k: 6.68M, 1276 MiB.
# Work counts posting visits, not the sizes of full candidate intersections.
MAX_FILE = 32 << 20
MAX_BYTES = 128 << 20
MAX_WORK = 500_000_000
MAX_ITEM = 256 << 10
MAX_ITEMS = 10_000
MAX_PAIRS = 2_000_000
MAX_FEATURES = 8_000_000
MAX_HITS = 50_000
_TOKEN = re.compile(r"\w+|[^\w\s]")
_JSON_START = re.compile(r'\{(?=\s*")|\[(?=\s*(?:["{\[\]-]|[0-9]|true\b|false\b|null\b))')
_CODE_HINT = re.compile(r"(?m)^[ \t]*(?:async def |def |class |import |from |@|\w+\s*=)")
_MSG_NAME = re.compile(r"[\w.:/@-]{1,128}")
_SHA256_HEX = re.compile(r"[0-9a-f]{64}")
_GOAL = (
    "Goal: Produce a verified unified git diff patch that improves the target metric "
    "without weakening tests, security constraints, or verifier invariants."
)
_ROW_CONTENT_KEYS = frozenset(
    {"messages", "prompt", "completion", "patch_diff", "patch", "diff", "tools"}
)
_ROW_METADATA_KEYS = frozenset(
    {
        "metadata",
        "problem_id",
        "task_id",
        "pack_id",
        "pack",
        "problem_family",
        "repo_id",
        "harness_id",
        "record_id",
        "attempt_id",
        "parent_attempt_id",
        "root_attempt_id",
        "episode_id",
        "request_id",
        "request_ids",
        "split_key",
        "split",
        "receipt_id",
        "run_id",
        "base_sha",
        "schema_version",
        "rights_class",
        "served_model",
        "provider_model",
        "provider_model_verified",
        "model_id",
        "provider",
        "provenance",
        "teacher_model",
        "teacher",
        "model",
        "source_model",
        "base_model",
        "witness_verified",
        "witness_passed",
        "local_screen_passed",
        "token_count",
        "token_count_method",
        "metric",
        "baseline_metric",
        "improvement_ratio",
        "delta_pct",
        "evidence_level",
        "witness_key_check",
        "replicates",
        "direction",
        "verdict",
        "reward",
        "candidate_id",
        "discarded",
        "pin_seconds",
        "http",
        "timestamp",
        "created_at",
    }
)
_MSG_METADATA_KEYS = frozenset(
    {"role", "tool_call_id", "name", "model", "id", "index", "finish_reason", "request_id"}
)
_ASSISTANT_CONTENT_KEYS = frozenset(
    {"content", "reasoning", "reasoning_content", "tool_calls", "function_call"}
)
_NON_ASSISTANT_CONTENT_KEYS = frozenset({"content"})
_CONTENT_BLOCK_KEYS = frozenset({"type", "text"})
_TOOL_CALL_KEYS = frozenset({"id", "type", "index", "function", "name", "arguments"})
_FUNCTION_CALL_KEYS = frozenset({"name", "arguments"})
_TOOL_WRAPPER_KEYS = frozenset({"type", "function"})
_TOOL_FN_KEYS = frozenset({"name", "description", "parameters", "strict"})
_TOOL_FLAT_KEYS = _TOOL_FN_KEYS | frozenset({"type"})
type Row = dict[str, object]
type Features = frozenset[tuple[str, ...]]


def _object(value: object) -> Row:
    if not isinstance(value, dict):
        raise ValueError("expected object")
    return cast(Row, value)


def _array(value: object) -> list[object]:
    if not isinstance(value, list) or not value:
        raise ValueError("expected nonempty array")
    return cast(list[object], value)


def _string(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("expected nonempty text")
    return value


def _sha256_digest(value: object) -> str:
    digest = _string(value)
    if not _SHA256_HEX.fullmatch(digest):
        raise ValueError("invalid sha256 digest")
    return digest


def _unique(pairs: list[tuple[str, object]]) -> Row:
    if len(dict(pairs)) != len(pairs):
        raise ValueError("duplicate key")
    return dict(pairs)


def _json(text: str) -> object:
    value: object = loads_strict_json(text, object_pairs_hook=_unique)
    # Also reject exponent overflow, lone surrogates and nonfinite metadata.
    json.dumps(value, allow_nan=False, ensure_ascii=False).encode()
    return value


def _arguments(value: object, depth: int = 0) -> Iterator[str]:
    if depth > 32:
        raise ValueError("argument depth exceeded")
    if isinstance(value, str):
        if value.strip():
            yield value
    elif isinstance(value, dict):
        for child in cast(Row, value).values():
            yield from _arguments(child, depth + 1)
    elif isinstance(value, list):
        for child in cast(list[object], value):
            yield from _arguments(child, depth + 1)
    else:
        yield json.dumps(value)


@cache
def _prompt_fragments() -> re.Pattern[str]:
    """Derive the exact emitted templates, wildcarding only the base SHA."""
    sha = "a" * 40
    problem = ProblemSpec.model_construct(base_sha=sha)
    lines = {
        re.escape(line).replace(sha, r"[0-9a-fA-F]{7,64}")
        for mode in ("native", "json")
        for board in (False, True)
        for line in build_live_system_prompt(
            problem, tool_mode=mode, allow_board_read=board
        ).splitlines()
        if line
    }
    lines.update(
        re.escape(line)
        for indexer in (False, True)
        for seeded in (False, True)
        for line in bench_guidance(indexer=indexer, seeded=seeded).splitlines()
        if line
    )
    # Inline fallback in corpus_bridge._build_sft_messages, not an exported constant.
    lines.add(re.escape("Use the available tools and call finish when done."))
    # The seeded guidance extends the unseeded line. Match longer variants first.
    return re.compile("|".join(sorted(lines, key=lambda line: (-len(line), line))))


def _strip_prompt(text: str) -> str:
    # Subtract fragments, never whole lines: a task can share a line with the prompt.
    residual = _prompt_fragments().sub("", text).strip()
    if re.fullmatch(r"be (brief|concise|succinct)[.!]?", residual, re.I):
        return ""
    return residual


def _reject_unknown_content_fields(obj: Row, allowed: frozenset[str], label: str) -> None:
    for key, value in obj.items():
        if key not in allowed and isinstance(value, str | list | dict):
            raise ValueError(f"unsupported {label} field: {key}")


@cache
def _canonical_tool_schemas() -> frozenset[str]:
    return frozenset(
        json.dumps(schema, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        for schema in openai_tool_schemas(include_board_read=True, bench=True)
    )


def _tool_strings(value: object, depth: int = 0) -> Iterator[str]:
    if depth > 32:
        raise ValueError("tool depth exceeded")
    if isinstance(value, str):
        if value.strip():
            yield value
    elif isinstance(value, dict):
        for key, child in cast(Row, value).items():
            if key.strip():
                yield key
            yield from _tool_strings(child, depth + 1)
    elif isinstance(value, list):
        for child in cast(list[object], value):
            yield from _tool_strings(child, depth + 1)


def _extract_tools(raw_tools: object, parts: list[str]) -> None:
    if not isinstance(raw_tools, list):
        raise ValueError("expected array")
    canonical = _canonical_tool_schemas()
    for entry in cast(list[object], raw_tools):
        tool = _object(entry)
        if "type" in tool and tool["type"] is not None and _string(tool["type"]) != "function":
            raise ValueError("unsupported tool type")
        if "function" in tool:
            _reject_unknown_content_fields(tool, _TOOL_WRAPPER_KEYS, "tool")
            fn = _object(tool["function"])
            _reject_unknown_content_fields(fn, _TOOL_FN_KEYS, "tool function")
        else:
            _reject_unknown_content_fields(tool, _TOOL_FLAT_KEYS, "tool")
            fn = tool
        _string(fn.get("name"))
        if (
            "description" in fn
            and fn["description"] is not None
            and not isinstance(fn["description"], str)
        ):
            raise ValueError("invalid tool description")
        if "parameters" in fn and fn["parameters"] is not None:
            _object(fn["parameters"])
        if "strict" in fn and fn["strict"] is not None and type(fn["strict"]) is not bool:
            raise ValueError("invalid tool strict")
        serialized = json.dumps(tool, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        if serialized not in canonical:
            parts.extend(_tool_strings(tool))


def _extract_call_parts(fn: Row, parts: list[str]) -> None:
    _reject_unknown_content_fields(fn, _FUNCTION_CALL_KEYS, "function_call")
    parts.append(_string(fn.get("name")))
    args = fn.get("arguments", {})
    if isinstance(args, str):
        args = _json(args)
    payload = _object(args)
    parts.extend(_arguments(payload))


def _extract_message_list(
    raw_messages: object, parts: list[str], systems: list[str], users: list[str]
) -> bool:
    assistant = False
    for raw in _array(raw_messages):
        msg = _object(raw)
        role = _string(msg.get("role"))
        if role not in ("system", "user", "assistant", "tool"):
            raise ValueError("unknown role")
        allowed = _MSG_METADATA_KEYS | (
            _ASSISTANT_CONTENT_KEYS if role == "assistant" else _NON_ASSISTANT_CONTENT_KEYS
        )
        _reject_unknown_content_fields(msg, allowed, "message")
        if "name" in msg and msg["name"] is not None:
            msg_name = _string(msg["name"])
            if not _MSG_NAME.fullmatch(msg_name):
                raise ValueError("invalid message name")
        content = msg.get("content")
        if isinstance(content, list):
            blocks: list[str] = []
            for raw_part in _array(msg["content"]):
                block = _object(raw_part)
                _reject_unknown_content_fields(block, _CONTENT_BLOCK_KEYS, "content block")
                block_type = block.get("type")
                if block_type is not None and block_type != "text":
                    raise ValueError("unsupported content block type")
                blocks.append(_string(block.get("text")))
            content = "\n".join(blocks)
        if role == "system":
            systems.append(_string(content))
            continue
        if content is not None and not isinstance(content, str):
            raise ValueError("invalid content")
        has_call = bool(msg.get("tool_calls") or msg.get("function_call"))
        if content and content.strip():
            if role == "user" and content.strip() != _GOAL:
                users.append(content)
            parts.append(content)
        elif role != "assistant" or not has_call:
            raise ValueError("missing content")
        if role == "assistant":
            assistant = True
            for key in ("reasoning", "reasoning_content"):
                if msg.get(key) not in (None, ""):
                    parts.append(_string(msg[key]))
            if msg.get("function_call") not in (None, {}):
                _extract_call_parts(_object(msg["function_call"]), parts)
            if msg.get("tool_calls") not in (None, []):
                for entry in _array(msg["tool_calls"]):
                    call = _object(entry)
                    _reject_unknown_content_fields(call, _TOOL_CALL_KEYS, "tool_call")
                    if "function" in call:
                        fn = _object(call["function"])
                    else:
                        fn = {k: call[k] for k in ("name", "arguments") if k in call}
                    _extract_call_parts(fn, parts)
    return assistant


def _messages(row: Row) -> tuple[list[str], list[str], list[str]]:
    meta = _object(row.get("metadata", {}))
    allowed_row = _ROW_CONTENT_KEYS | _ROW_METADATA_KEYS
    _reject_unknown_content_fields(row, allowed_row, "row")
    _reject_unknown_content_fields(meta, allowed_row, "metadata")
    for key, value in meta.items():
        if key in row and row[key] != value:
            raise ValueError("conflicting metadata")
    data = {**meta, **row}
    parts: list[str] = []
    users: list[str] = []
    systems: list[str] = []
    assistant = False
    if data.get("messages") is not None:
        assistant = _extract_message_list(data["messages"], parts, systems, users) or assistant
    elif "messages" in data:
        raise ValueError("expected nonempty array")
    if data.get("prompt") is not None:
        prompt_val: object = data["prompt"]
        if isinstance(prompt_val, list):
            assistant = (
                _extract_message_list(cast(object, prompt_val), parts, systems, users) or assistant
            )
        else:
            prompt_text = _string(prompt_val)
            if prompt_text.strip() != _GOAL:
                users.append(prompt_text)
            parts.append(prompt_text)
    elif "prompt" in data:
        raise ValueError("expected nonempty text")
    if data.get("completion") is not None:
        parts.append(_string(data["completion"]))
        assistant = True
    elif "completion" in data:
        raise ValueError("expected nonempty text")
    if not assistant:
        raise ValueError("missing assistant")
    if data.get("tools") is not None:
        _extract_tools(data["tools"], parts)
    for key in ("patch_diff", "patch", "diff"):
        if key in data:
            parts.append(_string(data[key]))
    return parts, systems, users


def _python(text: str, source: bool) -> Iterator[tuple[str, str]]:
    if source:
        yield text, "source"
        return
    # Parse each fenced block, unified diff hunk, and unfenced segment independently.
    # Keep context and additions (post-image); all original lines also enter token scoring.
    block: list[str] = []
    outside: list[str] = []
    fence = False
    hunk = False

    def flush_block() -> Iterator[tuple[str, str]]:
        if any(block):
            yield textwrap.dedent("\n".join(block)), "patch" if hunk else "fence"
        block.clear()

    def flush_outside() -> Iterator[tuple[str, str]]:
        if outside:
            segment = "\n".join(outside)
            outside.clear()
            if _CODE_HINT.search(segment):
                yield textwrap.dedent(segment), "guess"

    for line in text.splitlines():
        if line.lstrip().startswith(("```", "~~~")):
            yield from flush_block()
            yield from flush_outside()
            fence = not fence
            hunk = False
        elif line.startswith(("@@", "diff --git ", "--- ", "+++ ")):
            yield from flush_block()
            yield from flush_outside()
            hunk = line.startswith(("@@", "+++ "))
        elif hunk:
            if line.startswith(("+", " ")):
                block.append(line[1:])
            elif line.startswith(("-", "\\")):
                continue
            elif not line:
                block.append("")
            else:
                yield from flush_block()
                hunk = False
                if fence:
                    block.append(line)
                else:
                    outside.append(line)
        elif fence:
            block.append(line)
        else:
            outside.append(line)
    yield from flush_block()
    yield from flush_outside()


def _shape(node: ast.AST, depth: int = 0) -> Iterator[str]:
    if depth > 96:
        raise ValueError("AST depth exceeded")
    # Only node types and boundaries: names, literal values and positions
    # never enter the signature. Drop docstrings before emitting boundaries.
    doc = None
    if (
        isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef)
        and node.body
    ):
        head = node.body[0]
        if (
            isinstance(head, ast.Expr)
            and isinstance(head.value, ast.Constant)
            and isinstance(head.value.value, str)
        ):
            doc = head
    yield type(node).__name__
    for child in ast.iter_child_nodes(node):
        if child is not doc:
            yield from _shape(child, depth + 1)
    yield ")"


def _grams(sequence: list[str], width: int) -> Features:
    if not sequence:
        return frozenset()
    if len(sequence) < width + 3:
        return frozenset({("", *sequence)})
    return frozenset(tuple(sequence[i : i + width]) for i in range(len(sequence) - width + 1))


@dataclass(frozen=True)
class Item:
    info: Row
    tokens: Features
    syntax: Features
    systems: tuple[str, ...] = ()


def _header_end(lines: list[str], start: int) -> int:
    """Return the first line index after the logical header starting at ``start``."""
    window = iter(f"{line}\n" for line in lines[start : start + _MAX_HEADER_LINES])
    try:
        for token in tokenize.generate_tokens(window.__next__):
            if token.type == tokenize.NEWLINE:
                return start + token.end[0]
    except (tokenize.TokenError, IndentationError):
        pass
    return start + 1


def _recover(code: str, shapes: list[str]) -> None:
    """Recover complete definitions from partial hunk context or surrounding prose."""
    lines = code.splitlines()
    i = 0
    while i < len(lines):
        match = re.match(
            r"([ \t]*)(?:async def |def |class |from [\w.]+ import |import )", lines[i]
        )
        if not match:
            i += 1
            continue
        indent = len(match[1])
        start = i
        i = _header_end(lines, start)
        while i < len(lines):
            line = lines[i]
            if line.strip() and len(line) - len(line.lstrip()) <= indent:
                break
            i += 1
        if not _parse(textwrap.dedent("\n".join(lines[start:i])), shapes):
            # A cut-off outer class/function may contain intact definitions.
            i = start + 1


def _parse(code: str, shapes: list[str]) -> bool:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return False
    # Statement order inside a function matters, definition order does not.
    functions: list[list[str]] = []
    for statement in tree.body:
        if statement is tree.body[0] and ast.get_docstring(tree, clean=False) is not None:
            continue
        if isinstance(statement, ast.FunctionDef | ast.AsyncFunctionDef):
            functions.append(list(_shape(statement)))
        else:
            shapes.extend(_shape(statement))
    for function in sorted(functions):
        shapes.extend(function)
    return True


_DECODER = json.JSONDecoder(object_pairs_hook=_unique)


@dataclass
class _Signals:
    tokens: list[str] = field(default_factory=list[str])
    shapes: list[str] = field(default_factory=list[str])
    fallback: int = 0
    guesses: int = 0
    licences: int = 0
    excluded: int = 0

    json_attempts: int = 0
    json_fallbacks: int = 0
    json_limit_reached: bool = False

    def embedded(self, text: str, depth: int, part_attempts: list[int]) -> Iterator[str]:
        # Message text is not the record envelope: malformed tool output stays
        # searchable as plain text. Bound failed starts per message and per row.
        end = 0
        for match in _JSON_START.finditer(text):
            if match.start() < end:
                continue
            if (
                depth >= MAX_JSON_DEPTH
                or part_attempts[0] >= MAX_JSON_ATTEMPTS
                or self.json_attempts >= MAX_ROW_JSON_ATTEMPTS
            ):
                self.json_limit_reached = True
                self.json_fallbacks += 1
                return
            part_attempts[0] += 1
            self.json_attempts += 1
            try:
                value, end = _DECODER.raw_decode(text, match.start())
                json.dumps(value, allow_nan=False, ensure_ascii=False).encode()
                strings = list(_arguments(value))
            except (ValueError, RecursionError, OverflowError):
                self.json_fallbacks += 1
                continue
            yield from strings

    def tokenize(self, text: str) -> None:
        for line in text.splitlines():
            if line.strip() == _GOAL:
                self.excluded += 1
            elif self.licences < 2 and re.match(
                r"^\s*(?:#|//)\s*(?:SPDX-|Copyright\b)", line, re.I
            ):
                self.licences += 1
                self.excluded += 1
            else:
                self.tokens.extend(_TOKEN.findall(line.casefold()))

    def add(
        self,
        text: str,
        source: bool = False,
        depth: int = 0,
        part_attempts: list[int] | None = None,
    ) -> None:
        self.tokenize(text)
        if not source:
            attempts = [0] if part_attempts is None else part_attempts
            for child in self.embedded(text, depth, attempts):
                self.add(child, depth=depth + 1, part_attempts=attempts)
        for code, kind in _python(text, source):
            if kind == "patch":
                # Retain raw patch evidence too, including removed lines.
                self.tokenize(code)
            if not _parse(code, self.shapes):
                self.fallback += 1
                self.guesses += int(kind == "guess")
                _recover(code, self.shapes)


def fingerprint(
    identity: str,
    parts: list[str],
    *,
    source: bool = False,
    systems: Sequence[str] = (),
    kind: str = "pack",
) -> Item:
    if not re.fullmatch(r"[\w.:/@+-]{1,512}", identity):
        raise ValueError("invalid item identifier")
    raw = json.dumps(parts, ensure_ascii=False).encode()
    if len(raw) > MAX_ITEM:
        raise ValueError("item too large")
    signals = _Signals()
    for text in parts:
        if kind == "task":
            signals.tokenize(_string(text))
        else:
            signals.add(_string(text), source)
    # System prose belongs to the standalone task comparison, not to the
    # row token denominator. Keep its code in the same AST as all other turns.
    for system in systems:
        residual = _strip_prompt(system)
        if residual:
            start = len(signals.tokens)
            signals.add(residual)
            del signals.tokens[start:]
    if not signals.tokens:
        raise ValueError("no non-template content")
    tokens = _grams(signals.tokens, 5)
    syntax = _grams(signals.shapes, 12)
    info: Row = dict(
        id=identity,
        kind=kind,
        sha256=hashlib.sha256(raw).hexdigest(),
        python_fallbacks=signals.fallback,
        embedded_json_fallbacks=signals.json_fallbacks,
        embedded_json_limit_reached=signals.json_limit_reached,
        prose_guess_fallbacks=signals.guesses,
        system_messages_excluded=0,
        template_lines_excluded=signals.excluded,
        exact_tokens=len(signals.tokens) < 8,
        exact_ast=0 < len(signals.shapes) < 15,
        token_shingles=len(tokens),
        ast_shingles=len(syntax),
    )
    return Item(info, tokens, syntax, tuple(dict.fromkeys(systems)))


@dataclass
class _Budget:
    remaining: int = field(default_factory=lambda: MAX_BYTES)


def _read(path: Path, budget: _Budget) -> str:
    try:
        raw = read_bounded_bytes(path, max_bytes=MAX_FILE, refuse_ancestor_symlinks=False)
    except ValueError as exc:
        if "exceeds maximum read size" in str(exc):
            raise ValueError("empty or oversized file") from None
        raise ValueError("unsupported file") from None
    if not raw or len(raw) > MAX_FILE:
        raise ValueError("empty or oversized file")
    budget.remaining -= len(raw)
    if budget.remaining < 0:
        raise ValueError("input budget exceeded")
    return raw.decode()


def _entries(path: Path) -> list[Path]:
    try:
        result = scandir_bounded_paths(
            path,
            max_entries=MAX_ITEMS,
            refuse_dir_symlinks=False,
            refuse_entry_symlinks=True,
        )
    except ValueError:
        raise ValueError("unsafe directory") from None
    if not result:
        raise ValueError("empty directory")
    return result


def _lock_inventory(meta: Row) -> dict[str, str]:
    if not meta:
        raise ValueError("empty lock file")
    if set(meta) == {"sha256"} and isinstance(meta["sha256"], dict):
        raw_map = cast(Row, meta["sha256"])
    else:
        raw_map = meta
    if not raw_map:
        raise ValueError("empty lock file")
    inventory: dict[str, str] = {}
    for rel, digest in raw_map.items():
        if not rel.strip():
            raise ValueError("invalid lock entry")
        rel_path = Path(rel)
        parts = rel_path.parts
        if (
            rel_path.is_absolute()
            or "\\" in rel
            or rel == "lock.json"
            or len(parts) not in (1, 2)
            or any(part in ("", ".", "..") for part in parts)
        ):
            raise ValueError("invalid lock path")
        inventory[rel] = _sha256_digest(digest)
    return inventory


def _task(
    path: Path, budget: _Budget, *, expected_hashes: dict[str, str] | None = None
) -> Iterator[Item]:
    entries = _entries(path)
    names = {entry.name for entry in entries}
    if "target.py" in names:
        expected = {"target.py", "hidden_tests.py", "test_public.py"}
    elif "ticket.json" in names:
        expected = {
            "ticket.json",
            "cases.json",
            f"{path.name}.py.txt",
            "regression.py.txt",
            "public.py.txt",
        }
    else:
        raise ValueError("unknown task layout")
    if not expected <= names:
        raise ValueError("incomplete task")
    for entry in entries:
        text = _read(entry, budget)
        if expected_hashes is not None:
            rel = f"{path.name}/{entry.name}"
            if hashlib.sha256(text.encode()).hexdigest() != expected_hashes.get(rel):
                raise ValueError("incomplete pack")
        if entry.suffix == ".json":
            obj = _object(_json(text))
            if entry.name == "ticket.json":
                text = _string(obj["title"]) + "\n" + _string(obj["description"])
            else:
                text = json.dumps(obj, sort_keys=True, ensure_ascii=False)
        yield fingerprint(
            f"{path.parent.name}:{path.name}/{entry.name}",
            [text],
            source=entry.name.endswith((".py", ".py.txt")),
        )


def _load(path: Path, number: int, budget: _Budget) -> Iterator[Item]:
    if any(p.is_symlink() for p in (path, *path.parents)):
        raise ValueError("symlink")
    path = path.resolve(strict=True)
    if not path.is_dir():
        for line_no, line in enumerate(_read(path, budget).removesuffix("\n").split("\n"), 1):
            if len(line) > MAX_ITEM:
                raise ValueError("row too large")
            row = _object(_json(line))
            name = _string(canonical_problem_id(row))
            parts, systems, users = _messages(row)
            key = f"{name}@{number}:{line_no}"
            yield fingerprint(key, parts, systems=systems, kind="row")
            for i, text in enumerate(users):
                yield fingerprint(f"{key}/user{i}", [text], kind="task")
        return
    entries = _entries(path)
    if any(p.name in ("target.py", "ticket.json") for p in entries):
        yield from _task(path, budget)
        return
    tasks = {p for p in entries if p.is_dir()}
    if not tasks:
        raise ValueError("no task directories")
    names = {t.name for t in tasks}
    task_file_names = {t.name: {e.name for e in _entries(t)} for t in sorted(tasks)}
    root_hashes: dict[str, str] = {}
    lock_hashes: dict[str, str] | None = None
    manifest_root_hashes: dict[str, str] = {}
    manifest_task_hashes: dict[str, str] = {}
    for p in entries:
        if p in tasks:
            continue
        if p.name not in ("manifest.json", "bases.json", "lock.json", "README.md", "bench.py"):
            raise ValueError("unexpected pack file")
        text = _read(p, budget)
        if p.name != "lock.json":
            root_hashes[p.name] = hashlib.sha256(text.encode()).hexdigest()
        if p.suffix == ".json":
            meta = _object(_json(text))
            if p.name == "bases.json":
                if set(meta) != names:
                    raise ValueError("incomplete pack")
                for digest in meta.values():
                    _string(digest)
            elif p.name == "manifest.json":
                raw_tasks = _array(meta.get("tasks"))
                if "bench_sha256" in meta:
                    bench_digest = _sha256_digest(meta["bench_sha256"])
                    manifest_root_hashes["bench.py"] = bench_digest
                if "sha256" in meta:
                    for rel, digest in _lock_inventory({"sha256": meta["sha256"]}).items():
                        target = (
                            manifest_root_hashes
                            if len(Path(rel).parts) == 1
                            else manifest_task_hashes
                        )
                        if rel in target and target[rel] != digest:
                            raise ValueError("incomplete pack")
                        target[rel] = digest
                manifest_names: set[str] = set()
                for raw_task in raw_tasks:
                    task_obj = _object(raw_task)
                    task_id = _string(task_obj.get("task_id"))
                    if task_id in manifest_names:
                        raise ValueError("duplicate task_id in manifest")
                    manifest_names.add(task_id)
                    if "sha256" in task_obj:
                        task_sha = _object(task_obj["sha256"])
                        if not task_sha:
                            raise ValueError("incomplete pack")
                        if task_id not in task_file_names or (
                            set(task_sha) != task_file_names[task_id]
                        ):
                            raise ValueError("incomplete pack")
                        for fname, digest in task_sha.items():
                            _string(fname)
                            rel = f"{task_id}/{fname}"
                            validated = _sha256_digest(digest)
                            if (
                                rel in manifest_task_hashes
                                and manifest_task_hashes[rel] != validated
                            ):
                                raise ValueError("incomplete pack")
                            manifest_task_hashes[rel] = validated
                if manifest_names != names:
                    raise ValueError("incomplete pack")
            elif p.name == "lock.json":
                lock_hashes = _lock_inventory(meta)
    disk_task_files = {
        f"{task_name}/{fname}" for task_name, fnames in task_file_names.items() for fname in fnames
    }
    for root_name, root_digest in manifest_root_hashes.items():
        if root_hashes.get(root_name) != root_digest:
            raise ValueError("incomplete pack")
    if not set(manifest_task_hashes) <= disk_task_files:
        raise ValueError("incomplete pack")
    if lock_hashes is not None:
        disk_files = set(root_hashes) | disk_task_files
        lock_tasks = {Path(rel).parts[0] for rel in lock_hashes if len(Path(rel).parts) == 2}
        if set(lock_hashes) != disk_files or lock_tasks != names:
            raise ValueError("incomplete pack")
        for root_name, root_digest in root_hashes.items():
            if lock_hashes.get(root_name) != root_digest:
                raise ValueError("incomplete pack")
        for rel, digest in manifest_task_hashes.items():
            if lock_hashes.get(rel) != digest:
                raise ValueError("incomplete pack")
    for task in sorted(tasks):
        if lock_hashes is not None:
            expected_hashes: dict[str, str] | None = lock_hashes
        elif any(
            f"{task.name}/{fname}" in manifest_task_hashes for fname in task_file_names[task.name]
        ):
            expected_hashes = manifest_task_hashes
        else:
            expected_hashes = None
        yield from _task(task, budget, expected_hashes=expected_hashes)


def score(left: Features, right: Features) -> dict[str, float]:
    return _scores(len(left), len(right), len(left & right))


def _scores(left: int, right: int, overlap: int) -> dict[str, float]:
    return {
        "containment": overlap / min(left, right) if overlap else 0.0,
        "jaccard": overlap / (left + right - overlap) if overlap else 0.0,
    }


def _pair_count(train: Sequence[Item], held: Sequence[Item]) -> int:
    left, right = (Counter(item.info["kind"] for item in side) for side in (train, held))
    cross_kind = left["row"] * right["task"] + left["task"] * right["row"]
    return len(train) * len(held) - cross_kind


def matches(train: Sequence[Item], held: Sequence[Item], threshold: float) -> Iterator[Row]:
    """Exact index: every positive intersection shares at least one posting."""
    if (
        not is_finite_number(threshold)
        or not 0 < float(threshold) <= 1
        or not train
        or not held
        or _pair_count(train, held) > MAX_PAIRS
    ):
        raise ValueError("invalid threshold or corpus size")
    # Index the smaller side to keep the large training corpus out of postings.
    if len(train) > len(held):
        for hit in matches(held, train, threshold):
            hit["train"], hit["held_out"] = hit["held_out"], hit["train"]
            yield hit
        return
    # A set contributes each shingle once. Counting its postings therefore
    # yields exact intersection sizes without rescanning candidate sets.
    tokens: dict[tuple[str, ...], list[int]] = defaultdict(list)
    syntax: dict[tuple[str, ...], list[int]] = defaultdict(list)
    for i, item in enumerate(train):
        for key in item.tokens:
            tokens[key].append(i)
        for key in item.syntax:
            syntax[key].append(i)
    work = 0
    for j, item in enumerate(held):
        words: Counter[int] = Counter()
        nodes: Counter[int] = Counter()
        for features, index, counts in ((item.tokens, tokens, words), (item.syntax, syntax, nodes)):
            for key in features:
                if posting := index.get(key):
                    work += len(posting)
                    if work > MAX_WORK:
                        raise ValueError("comparison budget exceeded")
                    counts.update(posting)
        for i in sorted(words.keys() | nodes.keys()):
            other = train[i]
            # Pack files participate in both comparisons; a short task is not
            # compared to an entire chat row or an individual tool response.
            if {item.info["kind"], other.info["kind"]} == {"row", "task"}:
                continue
            scores = {
                "tokens": _scores(len(item.tokens), len(other.tokens), words[i]),
                "ast": _scores(len(item.syntax), len(other.syntax), nodes[i]),
            }
            signals = [k for k, v in scores.items() if v["containment"] >= threshold]
            if signals:
                yield dict(train=i, held_out=j, signals=signals, **scores)


def _fallbacks(side: list[Item]) -> dict[str, int]:
    total = sum(cast(int, x.info["python_fallbacks"]) for x in side)
    guesses = sum(cast(int, x.info["prose_guess_fallbacks"]) for x in side)
    return dict(total=total, prose_guesses=guesses, code=total - guesses)


def check(
    train: Sequence[Path], held_out: Sequence[Path], threshold: float = DEFAULT_THRESHOLD
) -> Row:
    sides: list[list[Item]] = [[], []]
    budget = _Budget()
    features = 0
    for side, paths in zip(sides, (train, held_out), strict=True):
        for number, path in enumerate(paths, 1):
            for item in _load(path, number, budget):
                features += len(item.tokens) + len(item.syntax)
                if features > MAX_FEATURES or len(side) >= MAX_ITEMS:
                    raise ValueError("corpus too large")
                side.append(item)
    # Score every distinct system text against the opposite side independently.
    # Coalesce repeats, but never hide a held-out task inside a common prompt.
    counts = Counter(text for side in sides for item in side for text in item.systems)
    repeated: list[Row] = []
    for text, count in counts.items():
        if count > 1:
            repeated.append(dict(sha256=hashlib.sha256(text.encode()).hexdigest(), rows=count))
    for side in sides:
        refs: dict[str, list[int]] = defaultdict(list)
        for i, item in enumerate(side):
            for text in item.systems:
                refs[text].append(i)
        for text, rows in refs.items():
            digest = hashlib.sha256(text.encode()).hexdigest()
            residual = _strip_prompt(text)
            if not residual:
                for index in rows:
                    info = side[index].info
                    info["system_messages_excluded"] = (
                        cast(int, info["system_messages_excluded"]) + 1
                    )
                continue
            item = fingerprint(f"system:{digest}", [residual], kind="task")
            item.info["system_rows"] = rows
            features += len(item.tokens) + len(item.syntax)
            if features > MAX_FEATURES or len(side) >= MAX_ITEMS:
                raise ValueError("corpus too large")
            side.append(item)
    hits: list[Row] = []
    for hit in matches(sides[0], sides[1], threshold):
        if len(hits) >= MAX_HITS:
            raise ValueError("report too large")
        hits.append(hit)
    embedded_json = {
        label: dict(
            fallbacks=sum(cast(int, x.info["embedded_json_fallbacks"]) for x in side),
            limit_reached=sum(bool(x.info["embedded_json_limit_reached"]) for x in side),
        )
        for label, side in zip(("train", "held_out"), sides, strict=True)
    }
    incomplete = any(side["limit_reached"] > 0 for side in embedded_json.values())
    status = "contaminated" if hits else ("incomplete" if incomplete else "clean")
    return dict(
        status=status,
        incomplete=incomplete,
        threshold=threshold,
        repeated_systems=repeated,
        embedded_json=embedded_json,
        fallbacks={
            label: _fallbacks(side)
            for label, side in zip(("train", "held_out"), sides, strict=True)
        },
        metric="max(token, AST) containment",
        pairs=_pair_count(sides[0], sides[1]),
        token_width=5,
        ast_width=12,
        train=[x.info for x in sides[0]],
        held_out=[x.info for x in sides[1]],
        matches=hits,
        policy=(
            "Compare rows on both signals and individual user/system tasks on tokens. "
            "Pack files participate in both. Remove live harness, bench and bridge prompt "
            "fragments and standalone brevity directives from systems. Exclude fixed bridge "
            "goal and at most two SPDX/copyright comment lines. Exact normalized match "
            "below 8 tokens or 15 AST events. Match indices are zero-based. Between chat "
            "rows, tasks in assistant/tool content and functions beside other code can be "
            "missed. Also supply the held-out pack (only CPU perf and OSS ticket layouts "
            "supported). Shared verifier commands or short live user turns can match "
            "unrelated tasks."
        ),
    )
