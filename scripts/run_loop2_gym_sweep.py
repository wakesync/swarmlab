#!/usr/bin/env python3
"""Collect Loop 2 attempts from one open-weight teacher over the Gym task packs.

    python3 -B scripts/run_loop2_gym_sweep.py --teacher deepseek-v4.1-flash \\
        --out-dir .runs/loop2 --max-budget-usd 2 --max-episodes 64 --dry-run-plan

Without --pack this sweeps 16 train families. For all 32 Python families, add::

    --pack cpu-perf-regression-v1 --pack oss-ticket-pack-v1 --pack algo-opt-pack-v1

Leave out rust-perf-pack-v1: it is not ready for training data. No guest image has a Rust
toolchain, the near-duplicate checker cannot read the pack, and the held-out evaluation sets
have no Rust task.

Each episode is one router call: one user prompt, one answer holding a unified diff. The
script never runs model-written code and never grades it, so every row says
``witness_verified: false``. Only a jailed Witness receipt may change that.

For training counts, pass ``--student-tokenizer DIR`` with the local student tokenizer
and chat template (not just tokenizer.json). Counts include the template around the
stored prompt, reasoning and canonical answer. Start a new directory for old raw counts.

Output under ``--out-dir``:

- ``corpus/attempts.jsonl``: rows for swarmlab.rlvr.distill
- ``rejected.jsonl``: answers without a usable diff, reasoning or requested count, kept as evidence
- ``journal.jsonl``: every reserved and settled call and the hash of every stored row, used to
  resume and to enforce the caps
- ``manifest.json``: run identity and totals

Run the same command again to resume. The caps cover the whole output directory, not one
process. A live run reads the router credential from SWARMLAB_ROUTER_TOKEN.

Exit codes: 0 done, 1 incomplete, 2 refused input or stored state, 3 stopped by the budget cap.
"""

import argparse
import difflib
import fcntl
import hashlib
import http.client
import importlib
import json
import math
import os
import re
import shlex
import stat
import sys
import threading
import time
import uuid
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from swarmlab.adapters import algo_opt_pack as algo
from swarmlab.adapters import cpu_perf_regression as cpu
from swarmlab.adapters import oss_ticket_pack as oss
from swarmlab.adapters import rust_perf_pack as rust
from swarmlab.harness._secret_guard import REDACTED, detect_in_object, refuse_symlinks_in_path
from swarmlab.harness.live_agent import wire_prompt_token_upper_bound
from swarmlab.harness.reasoning import parse_message
from swarmlab.rlvr.distill import DataRightsLane, classify_data_rights
from swarmlab.rlvr.gym_chat import ChatTemplateError, encode_chat
from swarmlab.rlvr.gym_eval import STUDENT, canonical, digest

ROOT = Path(__file__).resolve().parents[1]
Row = dict[str, Any]
Split = Literal["train", "held_out"]
# Every header as received. Folding them into a dict would hide conflicting duplicates.
Headers = Sequence[tuple[str, str]]
# Status, headers, body.
Reply = tuple[int, Headers, bytes]
Transport = Callable[[str, dict[str, str], bytes, float], Reply]
CountTokens = Callable[[Row], int]

KIND = "swarmlab.loop2_gym_sweep.v1"
# Names the prompt and answer format in this file. Change it when either changes.
HARNESS_ID = "loop2-gym-sweep-v1"
TOKEN_ENV = "SWARMLAB_ROUTER_TOKEN"
NANO = 10**9
MAX_RESPONSE_BYTES = 8 * 1024 * 1024
MAX_FAILED_EPISODES = 5
_IDENTIFIER = re.compile(r"[A-Za-z0-9_./:@+-]{1,256}")
# The router mints these and logs them. Other IDs can never be attested by enrich-provenance.
_REQUEST_ID = re.compile(r"swr-[A-Za-z0-9_.:-]{1,240}")
_FENCE = re.compile(r"^```(?:diff|patch)[ \t]*\n(.*?)^```[ \t]*$", re.M | re.S)
_HUNK = re.compile(r"@@ -(\d+)(?:,\d+)? \+\d+(?:,\d+)? @@.*")


class ProvenanceError(ValueError):
    """The reply is not proven to come from the requested open-weight teacher."""


class AnswerError(ValueError):
    """The teacher's answer cannot become a training row."""


# ---------------------------------------------------------------------------
# Task packs
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GymTask:
    pack: str
    task_id: str
    split: Split
    filename: str
    base: str
    prompt: str

    @property
    def problem_id(self) -> str:
        return f"{self.pack}:{self.task_id}"


_ANSWER_FORMAT = (
    "Reply with exactly one ```diff block and no other text. It must be a unified diff with the "
    "headers `--- a/{name}` and `+++ b/{name}`, and it may only change `{name}`."
)


def _pinned(path: Path, sha256: object) -> str:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"missing or linked pack file: {path.name}")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError(f"pack drift: {path.name}")
    return data.decode()


def _python_task(
    pack: str, split: Split, root: Path, task: cpu.Task | algo.Task, may: str
) -> GymTask:
    if task.split != split or task.never_train is not (split == "held_out"):
        raise ValueError("split drift")
    base = _pinned(root / "target.py", task.sha256["target.py"])
    public = _pinned(root / "test_public.py", task.sha256["test_public.py"])
    prompt = (
        f"Optimize `solve` in `target.py` to run at least {task.expected_speedup}x faster.\n"
        "Keep its signature, exact ordered output and behavior on every edge case. Inputs are "
        f"immutable. You may import only from {may}.\n\n"
        f"target.py:\n```python\n{base}```\n\n"
        f"test_public.py:\n```python\n{public}```\n\n" + _ANSWER_FORMAT.format(name="target.py")
    )
    return GymTask(pack, task.task_id, split, "target.py", base, prompt)


def _cpu_tasks(pack: str, split: Split) -> list[GymTask]:
    may = "collections, bisect, heapq, itertools, math, statistics and array"
    return [
        _python_task(pack, split, cpu.PACK / task.task_id, task, may)
        for task in cpu.list_tasks(split)
    ]


def _algo_tasks(pack: str, split: Split) -> list[GymTask]:
    may = (
        "collections, bisect, heapq, itertools, math, statistics, array and functools. "
        "Do not set attributes or use names that start with an underscore"
    )
    return [
        _python_task(pack, split, algo.PACK / task.task_id, task, may)
        for task in algo.load_tasks(split, allow_held_out=split == "held_out")
    ]


def _rust_tasks(pack: str, split: Split) -> list[GymTask]:
    # This checks the pinned lock and every file it names.
    found = rust.list_tasks(split, allow_held_out=split == "held_out")
    root = ROOT / "problems" / pack
    hashes = cast(Row, json.loads((root / "lock.json").read_text()))
    tasks: list[GymTask] = []
    for task in found:
        if task.split != split or task.never_train is not (split == "held_out"):
            raise ValueError("split drift")
        name = f"{task.task_id}/target.rs"
        base = _pinned(root / name, hashes[name])
        # The pack's own instructions ask for a whole file. This sweep asks for a diff, which
        # witness_verify_pack.py applies.
        prompt = (
            "Optimize `solve` in `target.rs` to run at least 1.15x faster.\n"
            "Keep its signature and the exact semantics in its leading comment for every input "
            "slice of length 0 through 65535. It is compiled as optimized, stable Rust 2021 "
            "without std. Use only core and the preimported Vec and vec!. Write safe ASCII code "
            "with // comments. Imports, modules, attributes, strings, characters, block "
            "comments, other macros, FFI, static items, impls and traits are refused.\n\n"
            f"target.rs:\n```rust\n{base}```\n\n" + _ANSWER_FORMAT.format(name="target.rs")
        )
        tasks.append(GymTask(pack, task.task_id, split, "target.rs", base, prompt))
    return tasks


def _oss_tasks(pack: str, split: Split) -> list[GymTask]:
    lock = cast(Row, json.loads((oss.PACK / "lock.json").read_text()))
    hashes = cast(Row, lock["sha256"])
    tasks: list[GymTask] = []
    for task_id in oss.TRAIN if split == "train" else oss.HELD_OUT:

        def load(name: str, ticket: str = task_id) -> str:
            return _pinned(oss.PACK / ticket / name, hashes.get(f"{ticket}/{name}"))

        ticket = cast(Row, json.loads(load("ticket.json")))
        if ticket["split"] != split or ticket["never_train"] is not (split == "held_out"):
            raise ValueError("split drift")
        name = f"{task_id}.py"
        base = load(f"{name}.txt")
        prompt = (
            f"Fix this ticket in `{name}`. Fix the root cause, not only the shown examples.\n\n"
            f"{ticket['title']}\n{ticket['description']}\n\n"
            f"{name}:\n```python\n{base}```\n\n"
            f"public.py (passes today):\n```python\n{load('public.py.txt')}```\n\n"
            f"regression.py (fails today):\n```python\n{load('regression.py.txt')}```\n\n"
            + _ANSWER_FORMAT.format(name=name)
        )
        tasks.append(GymTask(pack, task_id, split, name, base, prompt))
    return tasks


# To add a pack, write a loader that returns its public files and register it here.
# Loaders must check digests and splits, and must never read hidden tests into a prompt.
PACKS: dict[str, Callable[[str, Split], list[GymTask]]] = {
    "cpu-perf-regression-v1": _cpu_tasks,
    "oss-ticket-pack-v1": _oss_tasks,
    "algo-opt-pack-v1": _algo_tasks,
    "rust-perf-pack-v1": _rust_tasks,
}
# Sweeps started before the other packs were added resume only with the same tasks. Their
# held-out tasks are also the eight that gym_eval scores without a bundle.
DEFAULT_PACKS = ("cpu-perf-regression-v1", "oss-ticket-pack-v1")


def load_tasks(
    packs: Sequence[str], split: Split = "train", *, allow_held_out: bool = False
) -> list[GymTask]:
    if split != "train" and allow_held_out is not True:
        raise ValueError("held-out tasks require allow_held_out=True")
    tasks = [task for pack in packs for task in PACKS[pack](pack, split)]
    if any(task.split != split for task in tasks):
        raise ValueError("split drift")
    return tasks


# ---------------------------------------------------------------------------
# Rights and answers
# ---------------------------------------------------------------------------


def _open_pair(served: str, provider: str) -> DataRightsLane:
    """GREEN only if both names are the same known open-weight checkpoint."""
    return classify_data_rights(
        dict(
            served_model=served,
            provider_model=provider,
            rights_class="open_weight_oss",
            provider_model_verified=True,
        )
    )


def check_teacher(teacher: str, route: str) -> None:
    lane = _open_pair(teacher, teacher)
    if lane is not DataRightsLane.GREEN:
        kind = "closed or frontier" if lane is DataRightsLane.RED else "unknown"
        raise ValueError(f"refusing {kind} teacher model {teacher!r}: open weights only")
    # A tier can fail over to a closed model, so only a direct OSS backend is allowed.
    if not re.fullmatch(r"oss:[A-Za-z0-9._-]{1,64}", route):
        raise ValueError("--route must name one open-weight backend as oss:<name>")
    if _open_pair(route[4:], route[4:]) is DataRightsLane.RED:
        raise ValueError(f"refusing closed or frontier route {route!r}")


def _router_headers(headers: Headers) -> dict[str, str]:
    """Return the router's own headers by lower-case name, refusing conflicting duplicates."""
    found: dict[str, str] = {}
    for raw_name, value in headers:
        name = raw_name.lower()
        if name.startswith("x-swarmlab-") and found.setdefault(name, value) != value:
            raise ProvenanceError("conflicting duplicate x-swarmlab header")
    return found


def checked_provenance(obj: Row, raw_headers: Headers, teacher: str) -> Row:
    """Return router provenance, or refuse a reply that is not the requested open teacher."""
    headers = _router_headers(raw_headers)
    raw: object = obj.get("swarmlab_meta")
    if not isinstance(raw, dict):
        raise ProvenanceError("reply has no swarmlab_meta")
    meta = cast(Row, raw)
    fields: Row = {}
    for key in ("served_model", "provider_model", "rights_class"):
        value: object = meta.get(key)
        if not isinstance(value, str) or not _IDENTIFIER.fullmatch(value):
            raise ProvenanceError(f"missing or malformed {key}")
        if headers.get("x-swarmlab-" + key.replace("_", "-"), value) != value:
            raise ProvenanceError(f"{key} differs between header and body")
        fields[key] = value
    if meta.get("provider_model_verified") is not True:
        raise ProvenanceError("router did not verify provider_model")
    fields["provider_model_verified"] = True
    served = fields["served_model"]
    if classify_data_rights({**fields, "model": obj.get("model", "")}) != DataRightsLane.GREEN:
        raise ProvenanceError(f"served_model {served!r} is not verified open_weight_oss")
    if _open_pair(served, teacher) is not DataRightsLane.GREEN:
        raise ProvenanceError(f"served_model {served!r} is not the requested teacher")
    body_id: object = obj.get("id")
    request_id: object = headers.get("x-swarmlab-request-id", body_id)
    if body_id is not None and body_id != request_id:
        raise ProvenanceError("request ID differs between header and body")
    if not isinstance(request_id, str) or not _REQUEST_ID.fullmatch(request_id):
        raise ProvenanceError("no router-minted request ID, so the row could never be attested")
    fields["request_id"] = request_id
    return fields


def canonical_diff(answer: str, filename: str, base: str) -> str:
    """Apply the single diff in ``answer`` to ``base`` and return it in canonical form.

    Models often miscount hunk headers. Lines are matched exactly and only the header
    numbers are recomputed. A hunk that fits nowhere, or in several places without a
    correct line number, is refused.
    """
    blocks = _FENCE.findall(answer.replace("\r\n", "\n"))
    if len(blocks) != 1:
        raise AnswerError(f"expected one diff block, got {len(blocks)}")
    lines = cast(str, blocks[0]).rstrip("\n").splitlines()
    start = next((i for i, line in enumerate(lines) if line.startswith("--- ")), len(lines))
    paths = [line[4:].split("\t")[0].strip() for line in lines[start : start + 2]]
    if paths not in ([f"a/{filename}", f"b/{filename}"], [filename, filename]):
        raise AnswerError("diff headers do not name the target file")
    if not lines[start + 1].startswith("+++ "):
        raise AnswerError("diff headers do not name the target file")
    hunks: list[tuple[int, list[str]]] = []
    for line in lines[start + 2 :]:
        if match := _HUNK.fullmatch(line):
            hunks.append((int(match[1]), []))
        elif line.startswith("\\"):
            continue
        elif not hunks or line[:1] not in ("", " ", "+", "-"):
            raise AnswerError("malformed hunk")
        else:
            hunks[-1][1].append(line or " ")
    old = base.splitlines()
    new: list[str] = []
    position = 0
    for number, body in hunks:
        before = [line[1:] for line in body if line[0] != "+"]
        after = [line[1:] for line in body if line[0] != "-"]
        # A hunk with no old lines says "insert after line N".
        hint = number - 1 if before else number
        spots = [
            i
            for i in range(position, len(old) - len(before) + 1)
            if old[i : i + len(before)] == before
        ]
        if hint in spots:
            spot = hint
        elif len(spots) == 1:
            spot = spots[0]
        else:
            raise AnswerError("hunk does not match the target file")
        new += old[position:spot] + after
        position = spot + len(before)
    new += old[position:]
    if new == old:
        raise AnswerError("diff changes nothing")
    return "".join(
        difflib.unified_diff(
            [line + "\n" for line in old],
            [line + "\n" for line in new],
            f"a/{filename}",
            f"b/{filename}",
        )
    )


def _harness_id(task: GymTask) -> str:
    # distill.validate_splits refuses a harness ID shared by any two splits.
    return HARNESS_ID if task.split == "train" else f"{HARNESS_ID}-held-out-{task.pack}"


def build_row(
    task: GymTask,
    sample: int,
    root_attempt_id: str,
    attempt_id: str,
    obj: Row,
    provenance: Row,
    count_tokens: CountTokens | None,
) -> tuple[Row, str | None]:
    """Return the row and, when it is not usable for training, the reason.

    ``root_attempt_id`` names the task and sample. ``attempt_id`` names the one HTTP call
    that produced the text, so events of earlier lost calls never match this row.
    """
    usage = _usage(obj)
    row: Row = {
        **provenance,
        "pack_id": task.pack,
        "problem_id": task.problem_id,
        "problem_family": task.problem_id,
        "repo_id": task.problem_id,
        "harness_id": _harness_id(task),
        "root_attempt_id": root_attempt_id,
        "attempt_id": attempt_id,
        # Witness receipts bind attempt_id and require episode_id to be the same.
        "episode_id": attempt_id,
        "sample": sample,
        "split": task.split,
        "never_train": task.split != "train",
        "witness_verified": False,
        # Only the student's tokenizer may fill this. distill refuses null.
        "token_count": None,
        # The export guard reads a key named completion_tokens as a credential.
        "teacher_usage": dict(prompt_token_count=usage[0], completion_token_count=usage[1]),
    }
    user = dict(role="user", content=task.prompt)
    try:
        choices = cast(list[Row], obj["choices"])
        message = cast(Row, choices[0]["message"])
        content, reasoning = parse_message(message, ())
        finish = choices[0].get("finish_reason")
        called_tool = bool(message.get("tool_calls"))
    except (KeyError, IndexError, TypeError, AttributeError):
        return row, "malformed completion"
    assistant = dict(role="assistant", content=content or "", reasoning_content=reasoning or "")
    row["messages"] = [user, assistant]
    reason: str | None = None
    diagnose_empty = False
    if finish == "length":
        reason = "answer was cut at max_tokens"
    elif called_tool:
        reason = "unexpected tool call"
    elif not reasoning or reasoning == REDACTED:
        reason = "missing or redacted reasoning"
        # parse_message normalizes whitespace to missing. Diagnose the template on the
        # stored empty field, but never admit this row even if the prefix matches.
        diagnose_empty = task.split == "train" and not reasoning
    else:
        try:
            diff = canonical_diff(content or "", task.filename, task.base)
        except AnswerError as exc:
            reason = str(exc)
        else:
            # Witness attestation needs the answer to be exactly the replayed patch.
            answer = f"```diff\n{diff}```"
            row["diff"] = diff
            row["answer_canonicalized"] = answer != content
            if answer != content:
                row["raw_answer"] = content
            assistant["content"] = answer
    if count_tokens is not None and (reason is None or diagnose_empty):
        try:
            count = count_tokens(row)
            if reason is None:
                row["token_count"] = count
        except ChatTemplateError as exc:
            reason = str(exc)
        except Exception:
            # Template engines can raise arbitrary exceptions containing private text.
            reason = reason or "student chat template failed"
    try:
        canonical(row).encode()
        secret = detect_in_object(row)
    except (ValueError, RecursionError):
        secret = "invalid text"
    if secret:
        for key in ("messages", "diff", "raw_answer"):
            row.pop(key, None)
        reason = f"unsafe text: {secret}"
    return row, reason


# ---------------------------------------------------------------------------
# Money
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Rates:
    """Price ceilings in USD per million tokens."""

    prompt: float
    completion: float

    def nano(self, prompt_tokens: int, completion_tokens: int) -> int:
        usd = (prompt_tokens * self.prompt + completion_tokens * self.completion) / 1e6
        return math.ceil(usd * NANO)


def _usage(obj: Row) -> tuple[int | None, int | None]:
    raw: object = obj.get("usage")
    usage = cast(Row, raw) if isinstance(raw, dict) else {}
    counts = [usage.get(key) for key in ("prompt_tokens", "completion_tokens")]
    prompt, completion = (n if type(n) is int and n >= 0 else None for n in counts)
    return prompt, completion


def call_cost(obj: Row, rates: Rates, reserved: int) -> int:
    """Price reported tokens at the ceiling. Unusable usage costs the full reservation."""
    prompt, completion = _usage(obj)
    if not prompt or completion is None:
        return reserved
    cost = rates.nano(prompt, completion)
    reported: object = cast(Row, obj["usage"]).get("cost")
    if isinstance(reported, (int, float)) and math.isfinite(reported):
        cost = max(cost, math.ceil(reported * NANO))
    return cost


# ---------------------------------------------------------------------------
# Durable state
# ---------------------------------------------------------------------------


# Everything a sweep reads or writes in one output directory.
_STATE_FILES = (
    ".lock",
    "manifest.json",
    "manifest.json.tmp",
    "journal.jsonl",
    "rejected.jsonl",
    "corpus/attempts.jsonl",
)


def _open(path: Path, flags: int) -> int:
    """Open a state file. Links could redirect writes or join the train and held-out trees."""
    refuse_symlinks_in_path(path.absolute())
    fd = os.open(path, flags | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    info = os.fstat(fd)
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        os.close(fd)
        raise ValueError(f"refusing linked or special file: {path}")
    return fd


def _real_directory(path: Path) -> None:
    refuse_symlinks_in_path(path.absolute())
    os.close(os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW))


def _append(path: Path, row: Row) -> bytes:
    """Append one line durably and return it. A failed write leaves no partial line behind."""
    data = (canonical(row) + "\n").encode()
    fd = _open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT)
    try:
        size = os.fstat(fd).st_size
        if os.write(fd, data) != len(data):
            os.ftruncate(fd, size)
            raise OSError(f"short write to {path.name}")
        os.fsync(fd)
    finally:
        os.close(fd)
    return data


def _unique(pairs: list[tuple[str, Any]]) -> Row:
    if len(dict(pairs)) != len(pairs):
        raise ValueError("duplicate JSON key")
    return dict(pairs)


def _object(data: bytes, path: Path) -> Row:
    value: object = json.loads(data, object_pairs_hook=_unique)
    if not isinstance(value, dict):
        raise ValueError(f"{path} does not hold a JSON object")
    return cast(Row, value)


def _load(path: Path, committed: tuple[int, str] | None = None) -> tuple[list[Row], bytes]:
    """Read JSONL rows and their bytes, dropping a final line that a crash cut short.

    ``committed`` is the row count and SHA-256 from the last manifest. A crash may leave newer
    rows after those, but the committed bytes must be unchanged. Nothing is written otherwise.
    """
    try:
        fd = _open(path, os.O_RDWR)
    except FileNotFoundError:
        fd = None
    try:
        data = b""
        if fd is not None:
            with os.fdopen(fd, "rb", closefd=False) as stream:
                data = stream.read()
        whole = data[: data.rfind(b"\n") + 1]
        lines = whole.splitlines(keepends=True)
        if committed is not None:
            count, sha256 = committed
            if len(lines) < count:
                raise ValueError(f"{path} is missing rows its manifest counts")
            if hashlib.sha256(b"".join(lines[:count])).hexdigest() != sha256:
                raise ValueError(f"{path} does not match its manifest digest")
        rows = [_object(line, path) for line in lines]
        if fd is not None and len(whole) != len(data):
            os.ftruncate(fd, len(whole))
            os.fsync(fd)
    finally:
        if fd is not None:
            os.close(fd)
    return rows, whole


def _replace(path: Path, row: Row) -> None:
    refuse_symlinks_in_path(path.absolute())
    temporary = path.with_name(path.name + ".tmp")
    refuse_symlinks_in_path(temporary.absolute())
    temporary.unlink(missing_ok=True)
    fd = _open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
    with os.fdopen(fd, "w", encoding="utf8") as stream:
        stream.write(json.dumps(row, indent=2, sort_keys=True, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


class Lane:
    """Rows of one split. Train and held-out rows never share a directory."""

    def __init__(self, root: Path, split: Split, config: Row) -> None:
        self.root, self.split, self.config = root, split, config
        self.attempts_path = root / "corpus" / "attempts.jsonl"
        self.rejected_path = root / "rejected.jsonl"
        self.run_id: str | None = None
        self.attempts: list[Row] = []
        self.rejected: list[Row] = []
        # Digest of the attempts this process loaded or wrote, never of whatever is on disk.
        self.attempts_hash = hashlib.sha256()

    def open(self, stack: ExitStack) -> None:
        for name in _STATE_FILES:
            refuse_symlinks_in_path((self.root / name).absolute())
        self.root.mkdir(parents=True, exist_ok=True)
        lock = _open(self.root / ".lock", os.O_RDWR | os.O_CREAT)
        stack.callback(os.close, lock)
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise ValueError(f"another sweep is using {self.root}") from None
        path = self.root / "manifest.json"
        if not path.exists():
            if any(p.name not in (".lock", "manifest.json.tmp") for p in self.root.iterdir()):
                raise ValueError(f"{self.root} has files but no manifest")
            return
        with os.fdopen(_open(path, os.O_RDONLY), "rb") as stream:
            manifest = _object(stream.read(), path)
        if manifest.get("kind") != KIND or manifest.get("split") != self.split:
            raise ValueError(f"{path} belongs to another split or tool")
        if manifest.get("config") != self.config:
            raise ValueError(f"{self.root} was started with other settings, use a new directory")
        self.run_id = cast(str, manifest["run_id"])
        count, sha256 = manifest["attempts"], manifest["attempts_sha256"]
        if type(count) is not int or count < 0 or not isinstance(sha256, str):
            raise ValueError(f"{path} is corrupt")
        self.attempts, data = _load(self.attempts_path, (count, sha256))
        self.attempts_hash.update(data)
        self.rejected, _ = _load(self.rejected_path)
        for source, rows in (
            (self.attempts_path, self.attempts),
            (self.rejected_path, self.rejected),
        ):
            if not all(map(self._could_have_written, rows)):
                raise ValueError(f"{source} holds a row this sweep cannot have written")

    def _could_have_written(self, row: Row) -> bool:
        served, request_id = row.get("served_model"), row.get("request_id")
        return (
            classify_data_rights(row) is DataRightsLane.GREEN
            and isinstance(served, str)
            and _open_pair(served, self.config["teacher"]) is DataRightsLane.GREEN
            and isinstance(request_id, str)
            and _REQUEST_ID.fullmatch(request_id) is not None
            and isinstance(row.get("root_attempt_id"), str)
            and isinstance(row.get("attempt_id"), str)
            and row.get("episode_id") == row["attempt_id"]
            and row.get("split") == self.split
            and row.get("never_train") is (self.split != "train")
            and row.get("witness_verified") is False
        )

    def done(self) -> set[str]:
        ids = [cast(str, row["root_attempt_id"]) for row in self.attempts + self.rejected]
        if len(set(ids)) != len(ids):
            raise ValueError(f"duplicate episode in {self.root}")
        return set(ids)

    def add(self, row: Row, outcome: str) -> None:
        if outcome == "attempt":
            self.attempts_hash.update(_append(self.attempts_path, row))
            self.attempts.append(row)
        else:
            _append(self.rejected_path, row)
            self.rejected.append(row)

    def write_manifest(self, status: str, totals: Row) -> None:
        _replace(
            self.root / "manifest.json",
            dict(
                kind=KIND,
                run_id=self.run_id,
                split=self.split,
                never_train=self.split != "train",
                config=self.config,
                status=status,
                attempts=len(self.attempts),
                attempts_sha256=self.attempts_hash.hexdigest(),
                rejected=len(self.rejected),
                witness_verified=0,
                **totals,
            ),
        )
        # After the manifest, because a directory with files but no manifest is refused.
        corpus = self.attempts_path.parent
        refuse_symlinks_in_path(corpus.absolute())
        corpus.mkdir(exist_ok=True)
        _real_directory(corpus)


# ---------------------------------------------------------------------------
# Sweep
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Settings:
    teacher: str
    route: str
    packs: tuple[str, ...]
    samples: int
    max_tokens: int
    temperature: float
    rates: Rates
    budget: int
    max_episodes: int
    concurrency: int
    retries: int
    timeout_s: float
    out_dir: Path
    held_out_dir: Path | None
    tokenizer: Path | None
    # Train problem IDs to sweep. Empty means every task of the packs.
    only: tuple[str, ...] = ()

    def body(self, task: GymTask) -> bytes:
        return json.dumps(
            dict(
                model=self.route,
                messages=[dict(role="user", content=task.prompt)],
                max_tokens=self.max_tokens,
                temperature=self.temperature,
            )
        ).encode()

    def reservation(self, task: GymTask) -> int:
        return self.rates.nano(wire_prompt_token_upper_bound(self.body(task), 1), self.max_tokens)

    def tasks(self) -> dict[Split, list[GymTask]]:
        train = load_tasks(self.packs)
        if unknown := set(self.only) - {task.problem_id for task in train}:
            raise ValueError(f"--task names no train task: {', '.join(sorted(unknown))}")
        if self.only:
            train = [task for task in train if task.problem_id in self.only]
        lanes: dict[Split, list[GymTask]] = {"train": train}
        if self.held_out_dir is not None:
            lanes["held_out"] = load_tasks(self.packs, "held_out", allow_held_out=True)
        return lanes

    def config(self, tasks: list[GymTask]) -> Row:
        """Everything that must not change on resume. Caps and sample counts may grow."""
        tokenizer = self.tokenizer
        return dict(
            teacher=self.teacher,
            route=self.route,
            harness_id=HARNESS_ID,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            # Stored spend was priced at these rates, so changing them would bend the cap.
            prompt_usd_per_mtok=self.rates.prompt,
            completion_usd_per_mtok=self.rates.completion,
            student_tokenizer_sha256=_tokenizer_digest(tokenizer) if tokenizer else None,
            **({"token_contract": "gym_chat_v1"} if tokenizer else {}),
            prompts={task.problem_id: digest(task.prompt) for task in tasks},
        )


@dataclass(frozen=True)
class Episode:
    task: GymTask
    sample: int

    def id(self, run_id: str) -> str:
        """Stable across retries and resumes. Stored as root_attempt_id."""
        return "l2-" + digest(canonical([run_id, self.task.problem_id, self.sample]))[:32]


def episodes(settings: Settings, lanes: dict[Split, list[GymTask]]) -> list[Episode]:
    """Every task once, then every task again, so a cap still leaves balanced families."""
    return [
        Episode(task, sample)
        for tasks in lanes.values()
        for sample in range(settings.samples)
        for task in tasks
    ]


@dataclass(frozen=True)
class Call:
    """One reserved HTTP call. The router logs ``attempt_id``, so no two calls share one."""

    number: int
    attempt_id: str
    reserved: int


class Sweep:
    def __init__(
        self,
        settings: Settings,
        url: str,
        token: str,
        transport: Transport,
        count_tokens: CountTokens | None = None,
    ) -> None:
        self.settings, self.url, self.token = settings, url, token
        self.transport, self.count_tokens = transport, count_tokens
        self.lock = threading.Condition()
        self.journal = settings.out_dir / "journal.jsonl"
        self.lanes: dict[Split, Lane] = {}
        self.run_id = ""
        self.stop: str | None = None
        self.spent = self.held = self.calls = self.failed = self.failed_in_a_row = 0
        self.started: set[str] = set()
        self.request_ids: set[str] = set()

    def halt(self, reason: str) -> None:
        with self.lock:
            self.stop = self.stop or reason
            self.lock.notify_all()

    def _reserve(self, episode: str, split: Split, amount: int) -> Call | None:
        """Journal the worst-case cost before the call. Return the call, or None to stop."""
        with self.lock:
            while self.stop is None:
                if self.spent + self.held + amount <= self.settings.budget:
                    call = Call(self.calls, "l2-" + uuid.uuid4().hex, amount)
                    _append(
                        self.journal,
                        dict(
                            event="reserve",
                            call=call.number,
                            root_attempt_id=episode,
                            attempt_id=call.attempt_id,
                            split=split,
                            nano_usd=amount,
                        ),
                    )
                    self.calls += 1
                    self.held += amount
                    self.started.add(episode)
                    return call
                if not self.held:
                    self.halt("budget")
                    break
                # Calls in flight usually settle far below their reservation.
                self.lock.wait()
            return None

    def _store(self, call: Call, split: Split, row: Row, outcome: str) -> None:
        """Journal the row's hash, then store the row, so a crash never leaves an unhashed row."""
        sha256 = digest(canonical(row))
        with self.lock:
            _append(
                self.journal,
                dict(event="commit", call=call.number, outcome=outcome, row_sha256=sha256),
            )
            self.lanes[split].add(row, outcome)

    def _settle(self, call: Call, cost: int, outcome: str) -> None:
        entry: Row = dict(event="settle", call=call.number, nano_usd=cost, outcome=outcome)
        with self.lock:
            self.held -= call.reserved
            self.spent += cost
            self.lock.notify_all()
            _append(self.journal, entry)

    def _read_journal(self) -> tuple[dict[int, Row], dict[int, Row], dict[int, Row]]:
        """Return reservations, commits and settlements by call number, or refuse the journal."""
        reserved: dict[int, Row] = {}
        committed: dict[int, Row] = {}
        settled: dict[int, Row] = {}
        attempt_ids: set[str] = set()
        for entry in _load(self.journal)[0]:
            event, call, amount = (entry.get(key) for key in ("event", "call", "nano_usd"))
            outcome = entry.get("outcome")
            if event not in ("reserve", "commit", "settle"):
                raise ValueError("corrupt journal: unknown event")
            if type(call) is not int or call < 0:
                raise ValueError("corrupt journal: invalid call or amount")
            if event != "commit" and (type(amount) is not int or amount < 0):
                raise ValueError("corrupt journal: invalid call or amount")
            if event == "reserve":
                root, attempt = entry.get("root_attempt_id"), entry.get("attempt_id")
                if not isinstance(root, str) or not isinstance(attempt, str):
                    raise ValueError("corrupt journal: invalid attempt")
                if call in reserved or attempt in attempt_ids:
                    raise ValueError("corrupt journal: duplicate reservation")
                reserved[call] = entry
                attempt_ids.add(attempt)
            elif event == "commit":
                sha256 = entry.get("row_sha256")
                if call not in reserved:
                    raise ValueError("corrupt journal: commit without reservation")
                if call in committed:
                    raise ValueError("corrupt journal: duplicate commit")
                if call in settled:
                    raise ValueError("corrupt journal: commit after settlement")
                if outcome not in ("attempt", "rejected"):
                    raise ValueError("corrupt journal: invalid commit")
                if not isinstance(sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", sha256):
                    raise ValueError("corrupt journal: invalid commit")
                committed[call] = entry
            elif call not in reserved:
                raise ValueError("corrupt journal: settlement without reservation")
            elif call in settled:
                raise ValueError("corrupt journal: duplicate settlement")
            elif not isinstance(outcome, str):
                raise ValueError("corrupt journal: invalid settlement")
            else:
                # Only a stored row settles as one of these, and always under its commit's outcome.
                stored = outcome if outcome in ("attempt", "rejected") else None
                if committed.get(call, {}).get("outcome") != stored:
                    raise ValueError("corrupt journal: settlement does not match its commit")
                settled[call] = entry
        return reserved, committed, settled

    def _restore(self) -> set[str]:
        """Rebuild spend and progress. A call that never settled counts at its full reservation."""
        reserved, committed, settled = self._read_journal()
        by_attempt = {cast(str, entry["attempt_id"]): entry for entry in reserved.values()}
        done: set[str] = set()
        stored: set[int] = set()
        for split, lane in self.lanes.items():
            done |= lane.done()
            rows = [("attempt", row) for row in lane.attempts]
            rows += [("rejected", row) for row in lane.rejected]
            for outcome, row in rows:
                request_id = cast(str, row["request_id"])
                if request_id in self.request_ids:
                    raise ValueError("stored rows share a request ID")
                self.request_ids.add(request_id)
                start = by_attempt.get(cast(str, row["attempt_id"]))
                if start is None or (start["root_attempt_id"], start.get("split")) != (
                    row["root_attempt_id"],
                    split,
                ):
                    raise ValueError("journal does not cover every stored row")
                # Settled or not, a stored row must match the hash journaled before it.
                commit = committed.get(start["call"])
                if commit is None:
                    raise ValueError("stored row has no hash in the journal")
                if (commit["outcome"], commit["row_sha256"]) != (outcome, digest(canonical(row))):
                    raise ValueError("stored row does not match the journal")
                stored.add(start["call"])
        for call, end in settled.items():
            finished = end.get("outcome") in ("attempt", "rejected")
            if finished and reserved[call].get("split") in self.lanes and call not in stored:
                raise ValueError("journal names finished episodes whose rows are missing")
        self.spent = sum(settled.get(call, start)["nano_usd"] for call, start in reserved.items())
        self.started = {cast(str, start["root_attempt_id"]) for start in reserved.values()}
        self.calls = max(reserved, default=-1) + 1
        return done

    def _pending(self, planned: list[Episode], done: set[str]) -> list[Episode]:
        room = self.settings.max_episodes - len(self.started)
        pending: list[Episode] = []
        for episode in planned:
            key = episode.id(self.run_id)
            if key in done:
                continue
            if key not in self.started:
                if room <= 0:
                    continue
                room -= 1
            pending.append(episode)
        return pending

    def _finish(self, episode: Episode, key: str, call: Call, reply: Reply) -> bool:
        """Store a 200 reply. Return False if it was not a usable response at all."""
        try:
            parsed: object = json.loads(reply[2])
        except (ValueError, RecursionError):
            parsed = None
        if not isinstance(parsed, dict):
            self._settle(call, call.reserved, "invalid response")
            return False
        obj = cast(Row, parsed)
        cost = call_cost(obj, self.settings.rates, call.reserved)
        try:
            provenance = checked_provenance(obj, reply[1], self.settings.teacher)
            with self.lock:
                if provenance["request_id"] in self.request_ids:
                    raise ProvenanceError("router reused a request ID")
                self.request_ids.add(provenance["request_id"])
        except ProvenanceError as exc:
            # Never store the text. A misrouted reply means every later call is suspect.
            self._settle(call, cost, f"refused: {exc}")
            self.halt(f"refused reply: {exc}")
            return True
        row, reason = build_row(
            episode.task,
            episode.sample,
            key,
            call.attempt_id,
            obj,
            provenance,
            self.count_tokens,
        )
        if classify_data_rights(row) is not DataRightsLane.GREEN:
            self._settle(call, cost, "refused: row is not GREEN")
            self.halt("refused reply: row is not GREEN")
            return True
        outcome = "attempt"
        if reason is not None:
            outcome = "rejected"
            row["rejection_reason"] = reason
        self._store(call, episode.task.split, row, outcome)
        self._settle(call, cost, outcome)
        return True

    def _run(self, episode: Episode) -> None:
        key = episode.id(self.run_id)
        body = self.settings.body(episode.task)
        reserved = self.settings.reservation(episode.task)
        for attempt in range(self.settings.retries + 1):
            if attempt:
                time.sleep(min(20.0, 2.0**attempt))
            call = self._reserve(key, episode.task.split, reserved)
            if call is None:
                return
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.token}",
                "X-Swarmlab-Attempt-Id": call.attempt_id,
                "X-Swarmlab-Episode-Id": call.attempt_id,
            }
            try:
                reply = self.transport(self.url, headers, body, self.settings.timeout_s)
            except ConnectionRefusedError:
                self._settle(call, 0, "connection refused")
                continue
            except (OSError, http.client.HTTPException) as exc:
                # The upstream may have billed a reply that was lost.
                self._settle(call, reserved, type(exc).__name__)
                continue
            status = reply[0]
            if status == 200:
                if self._finish(episode, key, call, reply):
                    self.failed_in_a_row = 0
                    return
                continue
            unbilled = 400 <= status < 500 and status != 408
            self._settle(call, 0 if unbilled else reserved, f"HTTP {status}")
            if unbilled and status != 429:
                self.halt(f"router refused the request: HTTP {status}")
                return
        with self.lock:
            self.failed += 1
            self.failed_in_a_row += 1
            if self.failed_in_a_row >= MAX_FAILED_EPISODES:
                self.halt(f"{MAX_FAILED_EPISODES} episodes in a row failed")

    def _guarded(self, episode: Episode) -> None:
        try:
            self._run(episode)
        except BaseException as exc:
            self.halt(f"internal error: {type(exc).__name__}")
            raise

    def _totals(self) -> Row:
        return dict(
            stop_reason=self.stop,
            run_spent_usd=self.spent / NANO,
            run_episodes_started=len(self.started),
            max_budget_usd=self.settings.budget / NANO,
            max_episodes=self.settings.max_episodes,
        )

    def run(self) -> Row:
        tasks = self.settings.tasks()
        with ExitStack() as stack:
            for split, found in tasks.items():
                root = self.settings.out_dir if split == "train" else self.settings.held_out_dir
                lane = Lane(cast(Path, root), split, self.settings.config(found))
                lane.open(stack)
                self.lanes[split] = lane
            train = self.lanes["train"]
            self.run_id = train.run_id or uuid.uuid4().hex
            for lane in self.lanes.values():
                if lane.run_id not in (None, self.run_id):
                    raise ValueError("held-out directory belongs to another run")
                lane.run_id = self.run_id
            done = self._restore()
            earlier_calls = self.calls
            planned = episodes(self.settings, tasks)
            pending = self._pending(planned, done)
            for lane in self.lanes.values():
                lane.write_manifest("running", self._totals())
            try:
                with ThreadPoolExecutor(self.settings.concurrency) as pool:
                    futures = [pool.submit(self._guarded, episode) for episode in pending]
                    try:
                        for future in as_completed(futures):
                            future.result()
                    except BaseException:
                        self.halt("interrupted")
                        raise
            finally:
                finished = self.stop is None and not self.failed
                for lane in self.lanes.values():
                    lane.write_manifest("done" if finished else "stopped", self._totals())
        return dict(
            run_id=self.run_id,
            planned=len(planned),
            # HTTP calls made by this invocation, retries included.
            attempted_now=self.calls - earlier_calls,
            failed=self.failed,
            attempts={split: len(lane.attempts) for split, lane in self.lanes.items()},
            rejected={split: len(lane.rejected) for split, lane in self.lanes.items()},
            witness_verified=0,
            **self._totals(),
        )


def http_transport(url: str, headers: dict[str, str], body: bytes, timeout_s: float) -> Reply:
    """POST once. No proxies and no redirects, so the credential stays on the given host."""
    parts = urlsplit(url)
    kind = http.client.HTTPSConnection if parts.scheme == "https" else http.client.HTTPConnection
    connection = kind(cast(str, parts.hostname), parts.port, timeout=timeout_s)
    try:
        connection.request("POST", parts.path, body, headers)
        response = connection.getresponse()
        data = response.read(MAX_RESPONSE_BYTES + 1)
        if len(data) > MAX_RESPONSE_BYTES:
            raise http.client.HTTPException("response too large")
        return response.status, response.getheaders(), data
    finally:
        connection.close()


def completions_url(raw: str) -> str:
    # urlsplit silently drops some control characters, so check the text as given.
    if not raw.isascii() or not raw.isprintable() or " " in raw or "\\" in raw:
        raise ValueError("--router-url must not hold spaces, control characters or backslashes")
    try:
        parts = urlsplit(raw.rstrip("/"))
        port = parts.port
    except ValueError:
        raise ValueError("--router-url is malformed or has an invalid port") from None
    if port == 0:
        raise ValueError("--router-url must not use port 0")
    local = parts.scheme == "http" and parts.hostname in ("127.0.0.1", "::1", "localhost")
    if not parts.hostname or not (local or parts.scheme == "https"):
        raise ValueError("--router-url must use HTTPS or loopback HTTP")
    if parts.username is not None or parts.password is not None or parts.query or parts.fragment:
        raise ValueError("--router-url must not hold credentials, a query or a fragment")
    path = parts.path.removesuffix("/chat/completions").removesuffix("/v1")
    return parts._replace(path=path + "/v1/chat/completions").geturl()


def _tokenizer_digest(path: Path) -> str:
    """Bind local tokenizer assets and templates, not model weight shards."""
    files = [
        *path.iterdir(),
        *(path / "chat_templates").glob("*.jinja"),
        *(path / "additional_chat_templates").glob("*.jinja"),
    ]
    return digest(
        canonical(
            {
                str(p.relative_to(path)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in files
                if p.suffix in {".json", ".jinja", ".model", ".txt", ".tiktoken"} and p.is_file()
            }
        )
    )


def load_token_counter(path: Path) -> CountTokens:
    if not path.is_dir():
        raise ValueError("--student-tokenizer needs a local directory, not tokenizer.json alone")
    try:
        library = importlib.import_module("transformers")
    except ImportError:
        raise ValueError("--student-tokenizer needs the transformers package") from None
    try:
        tokenizer = library.AutoTokenizer.from_pretrained(path, local_files_only=True)
    except Exception:
        raise ValueError("--student-tokenizer could not load the local tokenizer") from None
    template: Any = getattr(tokenizer, "chat_template", None)
    if not template or (isinstance(template, dict) and not cast(Row, template).get("default")):
        raise ValueError("--student-tokenizer needs a tokenizer with a chat template")

    lock = threading.Lock()

    def count(row: Row) -> int:
        # A fast tokenizer can refuse a call while another thread changes its settings.
        with lock:
            return encode_chat(tokenizer, row).token_count

    # A template that fails on every row must not be found out by paying for every row.
    probe = [
        dict(role="user", content="Fix the bug."),
        dict(role="assistant", content="Done.", reasoning_content="Check the loop bound."),
    ]
    try:
        count(dict(messages=probe))
    except Exception as exc:
        cause = str(exc) if isinstance(exc, ChatTemplateError) else type(exc).__name__
        raise ValueError(
            f"--student-tokenizer cannot encode a sample row ({cause}): check that "
            "jinja2 is installed, the template keeps reasoning, and the generation prompt "
            "does not close the think block"
        ) from None
    return count


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def next_commands(out: Path) -> list[Row]:
    """The steps after a sweep. Upper-case names in angle brackets are operator inputs."""
    events = "<ROUTER_EVENTS_JSONL>"
    ablation = "scripts/run_distill_ablation.py"
    receipts = str(out / "receipts.jsonl")
    witness = "scripts/witness_verify_pack.py"
    has_witness = (ROOT / witness).is_file()
    steps: list[tuple[bool, list[str]]] = [
        (has_witness, [witness, str(out / "corpus/attempts.jsonl"), "--out", receipts]),
        (
            has_witness,
            [
                ablation,
                "attest-witness",
                str(out / "corpus"),
                "--receipts",
                receipts,
                "--out",
                str(out / "attested"),
            ],
        ),
        (
            True,
            [
                ablation,
                "enrich-provenance",
                str(out / "attested"),
                "--events",
                events,
                "--out",
                str(out / "enriched"),
            ],
        ),
        (
            has_witness,
            [
                ablation,
                "build-ablation",
                "<MATCHED_ARMS_DIR>",
                "--events",
                events,
                "--receipts",
                receipts,
                "--student",
                STUDENT,
                "--out",
                str(out / "ablation"),
            ],
        ),
        (
            True,
            [
                "scripts/eval_gym_student.py",
                "--manifest",
                str(out / "ablation/manifest.json"),
                "--predictions",
                "<WITNESS_GRADES_JSONL>",
                "--out",
                str(out / "eval"),
            ],
        ),
    ]
    return [
        dict(available=available, command=shlex.join(["python3", "-B", *argv]))
        for available, argv in steps
    ]


def build_plan(settings: Settings) -> Row:
    """Describe a fresh run. Reads pack files only: no network and no writes."""
    lanes = settings.tasks()
    planned = episodes(settings, lanes)[: settings.max_episodes]
    ceiling = sum(settings.reservation(episode.task) for episode in planned)
    counts: dict[str, int] = {}
    for episode in planned:
        name = episode.task.problem_id
        counts[name] = counts.get(name, 0) + 1
    return dict(
        kind=KIND,
        dry_run=True,
        teacher=dict(
            model=settings.teacher,
            route=settings.route,
            required_rights_class="open_weight_oss",
            rights_lane=_open_pair(settings.teacher, settings.teacher).value,
        ),
        tasks=[
            dict(
                problem_id=task.problem_id,
                split=task.split,
                never_train=task.split != "train",
                harness_id=_harness_id(task),
                episodes=counts.get(task.problem_id, 0),
                prompt_sha256=digest(task.prompt),
            )
            for tasks in lanes.values()
            for task in tasks
        ],
        episodes=len(planned),
        max_episodes=settings.max_episodes,
        max_tokens=settings.max_tokens,
        budget=dict(
            max_budget_usd=settings.budget / NANO,
            ceiling_without_retries_usd=ceiling / NANO,
            fits_without_retries=ceiling <= settings.budget,
            price_ceiling_usd_per_mtok=dict(
                prompt=settings.rates.prompt, completion=settings.rates.completion
            ),
        ),
        out_dir=str(settings.out_dir),
        held_out_dir=str(settings.held_out_dir) if settings.held_out_dir else None,
        token_count="student" if settings.tokenizer else "null, build-ablation will refuse rows",
        witness_verified=False,
        next_commands=next_commands(settings.out_dir),
    )


def _positive_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("must be finite and positive")
    return value


def _positive_int(text: str) -> int:
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    add = parser.add_argument
    add("--teacher", required=True, help="Exact open-weight checkpoint the router must report")
    add("--route", help="Router model name, oss:<backend>. Default: oss:<teacher>")
    add(
        "--pack",
        action="append",
        choices=sorted(PACKS),
        help=f"Repeatable. Default: {', '.join(DEFAULT_PACKS)}",
    )
    add("--task", action="append", help="Repeatable train task as pack:task. Default: all tasks")
    add("--out-dir", required=True, type=Path)
    add("--max-budget-usd", required=True, type=_positive_float)
    add("--max-episodes", required=True, type=_positive_int)
    add("--samples-per-task", type=_positive_int, default=1)
    add("--max-tokens", type=_positive_int, default=8192)
    add("--temperature", type=float, default=0.7)
    price = "Ceiling per million tokens. Must be at least the real price, or the cap is wrong"
    add("--prompt-usd-per-mtok", type=_positive_float, default=1.0, help=price)
    add("--completion-usd-per-mtok", type=_positive_float, default=4.0, help=price)
    add("--concurrency", type=_positive_int, default=4)
    add("--retries", type=int, default=2, help="Extra calls after a transient failure")
    add("--timeout-s", type=_positive_float, default=180.0)
    add(
        "--student-tokenizer",
        type=Path,
        help="Local student tokenizer directory with chat template, needed for token_count",
    )
    add("--include-held-out", action="store_true", help="Also sweep never_train tasks")
    add("--held-out-out-dir", type=Path, help="Separate directory for held-out rows")
    add("--router-url", help="Router base URL. Required for a live run")
    add("--dry-run-plan", action="store_true", help="Print the plan as JSON and exit")
    return parser


def parse_settings(args: argparse.Namespace) -> Settings:
    teacher = cast(str, args.teacher)
    route = cast(str, args.route or "oss:" + teacher.strip().lower().rsplit("/", 1)[-1])
    check_teacher(teacher, route)
    if not math.isfinite(args.temperature) or not 0 <= args.temperature <= 2:
        raise ValueError("--temperature must be between 0 and 2")
    if not 0 <= args.retries <= 10 or args.concurrency > 64:
        raise ValueError("--retries must be 0 to 10 and --concurrency at most 64")
    budget = math.floor(args.max_budget_usd * NANO)
    if budget <= 0:
        raise ValueError("--max-budget-usd is too small")
    out = cast(Path, args.out_dir)
    held = cast(Path | None, args.held_out_out_dir)
    if args.include_held_out != (held is not None):
        raise ValueError("--include-held-out and --held-out-out-dir must be used together")
    if held is not None:
        one, two = out.resolve(), held.resolve()
        if one.is_relative_to(two) or two.is_relative_to(one):
            raise ValueError("--held-out-out-dir must be separate from --out-dir")
    return Settings(
        teacher=teacher,
        route=route,
        packs=tuple(dict.fromkeys(args.pack or DEFAULT_PACKS)),
        samples=args.samples_per_task,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        rates=Rates(args.prompt_usd_per_mtok, args.completion_usd_per_mtok),
        budget=budget,
        max_episodes=args.max_episodes,
        concurrency=args.concurrency,
        retries=args.retries,
        timeout_s=args.timeout_s,
        out_dir=out,
        held_out_dir=held,
        tokenizer=args.student_tokenizer,
        only=tuple(dict.fromkeys(args.task or ())),
    )


def main(argv: Sequence[str] | None = None, transport: Transport = http_transport) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        settings = parse_settings(args)
        if args.dry_run_plan:
            print(json.dumps(build_plan(settings), indent=2))
            return 0
        if not args.router_url:
            raise ValueError("a live run needs --router-url")
        url = completions_url(args.router_url)
        token = os.environ.get(TOKEN_ENV, "").strip()
        if not token or not token.isascii() or not token.isprintable():
            raise ValueError(f"a live run needs a valid {TOKEN_ENV}")
        counter = load_token_counter(settings.tokenizer) if settings.tokenizer else None
        sweep = Sweep(settings, url, token, transport, count_tokens=counter)
        report = sweep.run()
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, sort_keys=True))
    if report["stop_reason"] == "budget":
        return 3
    return int(report["stop_reason"] is not None or report["failed"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
