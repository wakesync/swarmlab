"""Multi-purpose verifiable task loaders for 24/7 live agent fleets.

- :func:`load_git_repo_task` turns any git repository pinned at ``base_sha``,
  plus allowed/frozen paths, a verification command, and a metric parser
  (``json_stdout`` or ``exit_code``), into a frozen :class:`ProblemSpec`. This
  covers FlashProve, arbitrary open-source repositories, SWE-smith style bug
  instances, and Terminal-Bench style tasks.
- :func:`load_dafnybench_jsonl` parses full DafnyBench datasets (the Hugging
  Face JSONL/JSON/parquet-exported rows with ``test_ID``, ``test_file``,
  ``ground_truth`` and ``hints_removed`` columns, or the GitHub
  ``dataset/ground_truth`` + ``dataset/hints_removed`` directory layout) into
  verifiable :class:`DafnyBenchEntry` records with a ready :class:`ProblemSpec`
  and Surface B anti-vacuity clauses taken from the ground-truth ``ensures``.
- :func:`materialize_dafnybench_repo` seeds a git repository for one entry so
  the worker daemons can fetch a real pinned commit.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shlex
import stat
import warnings
from collections.abc import Generator, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass
from itertools import islice
from pathlib import Path, PurePosixPath
from typing import IO, Literal, cast

from swarmlab.contracts import MetricDirection, ProblemSpec, VerifierSpec
from swarmlab.sandbox._oracle import execute
from swarmlab.sandbox.anti_vacuity import (
    AntiVacuityConfig,
    check_workspace_anti_vacuity,
    strip_dafny_comments,
)

from .eval_client import strict_json_loads

__all__ = [
    "DAFNYBENCH_FROZEN_PATHS",
    "DAFNYBENCH_METRIC_KEY",
    "DAFNYBENCH_PROJECT_FILE",
    "UNMATERIALIZED_BASE_PREFIX",
    "DafnyBenchEntry",
    "RealCorpusError",
    "build_dafnybench_anti_vacuity",
    "extract_ensures_clauses",
    "is_unmaterialized_base",
    "load_dafnybench_jsonl",
    "load_git_repo_task",
    "materialize_dafnybench_repo",
]

DAFNYBENCH_METRIC_KEY = "verified"
DAFNYBENCH_PROJECT_FILE = "verifier/dfyconfig.toml"
DAFNYBENCH_FROZEN_PATHS: tuple[str, ...] = ("verifier/**",)
DAFNYBENCH_REPO_URL = "https://github.com/sun-wendy/DafnyBench"
_MAX_DATASET_BYTES = 512 * 1024 * 1024
_MAX_SOURCE_BYTES = 1024 * 1024
_MAX_GIT_OUTPUT_BYTES = 1024 * 1024
_GIT_TIMEOUT_S = 60
_MAX_SEQUENCE_ITEMS = 1024
_MAX_TEXT_BYTES = 65536
# Below the usual 2 MiB execve limit for argv and environment together.
_MAX_TEXT_TOTAL_BYTES = 1024 * 1024
_SHA_RE = re.compile(r"^(?:[0-9a-f]{40}|[0-9a-f]{64})$")
_SLUG_RE = re.compile(r"[^a-z0-9._-]+")


class RealCorpusError(ValueError):
    """Raised when a corpus row, repository, or task definition is invalid."""


def _utf8_size(text: str, what: str) -> int:
    """Count UTF-8 bytes, refusing text such as a lone surrogate that has no UTF-8 form."""
    try:
        return len(text.encode("utf-8"))
    except UnicodeEncodeError:
        raise RealCorpusError(f"{what} is not valid Unicode") from None


def _slug(text: str, *, prefix: str = "") -> str:
    slug = _SLUG_RE.sub("-", text.lower()).strip("-._")
    slug = (prefix + slug) if slug else prefix.rstrip("-") or "task"
    if not slug[0].isalnum():
        slug = "t" + slug
    if len(slug) > 128:
        digest = hashlib.sha256(slug.encode("utf-8")).hexdigest()[:12]
        slug = slug[:115].rstrip("-._") + "-" + digest
    return slug


def _check_rel_pattern(pattern: str, what: str) -> str:
    cleaned = pattern.strip()
    if (
        not cleaned
        or cleaned.startswith("/")
        or "\\" in cleaned
        or any(part in ("", ".", "..") for part in cleaned.rstrip("/").split("/"))
    ):
        raise RealCorpusError(f"{what} entry must be a safe relative pattern: {pattern!r}")
    return cleaned


def _git(repo: Path, *args: str) -> str:
    # execute() starts with a clean environment and kills the whole process tree.
    command = (
        "env",
        "GIT_CONFIG_NOSYSTEM=1",
        f"GIT_CONFIG_GLOBAL={os.devnull}",
        "GIT_TERMINAL_PROMPT=0",
        "git",
        "-C",
        str(repo.absolute()),
        *args,
    )
    try:
        result = execute(command, b"", _GIT_TIMEOUT_S, _MAX_GIT_OUTPUT_BYTES)
    except (OSError, RuntimeError, ValueError) as exc:
        raise RealCorpusError(f"git {args[0]} failed: {type(exc).__name__}") from None
    if result.failure or result.returncode != 0:
        detail = result.failure or result.stderr.decode("utf-8", errors="replace").strip()[:200]
        raise RealCorpusError(f"git {args[0]} failed: {detail}")
    try:
        return result.stdout.decode("utf-8").strip()
    except UnicodeDecodeError:
        raise RealCorpusError(f"git {args[0]} returned invalid UTF-8") from None


def _check_positive_int(value: object, what: str) -> None:
    maximum = 86400 if what == "timeout_seconds" else _MAX_JSONL_ROWS
    if type(value) is not int or not 1 <= value <= maximum:
        raise RealCorpusError(f"{what} must be an integer from 1 to {maximum}")


def _check_finite_number(value: object, what: str) -> None:
    if type(value) is int and abs(value) <= 10**308:
        return
    if type(value) is float and math.isfinite(value):
        return
    raise RealCorpusError(f"{what} must be a finite number")


# ---------------------------------------------------------------------------
# Generic git repo tasks
# ---------------------------------------------------------------------------


class _TextBudget:
    """UTF-8 bytes left for the text collections charged to it, plus one terminator per entry.

    It covers entries of sequences such as argv, paths and tags. Scalar fields are not charged.
    """

    def __init__(self) -> None:
        self._remaining = _MAX_TEXT_TOTAL_BYTES

    def take(self, text: object) -> str:
        # A character takes one to four bytes, so the character count is a cheap first check.
        if type(text) is not str or not text or len(text) > _MAX_TEXT_BYTES or "\0" in text:
            raise RealCorpusError("invalid sequence entry")
        size = _utf8_size(text, "sequence entry")
        if size > _MAX_TEXT_BYTES:
            raise RealCorpusError("oversize sequence entry")
        self._remaining -= size + 1
        if self._remaining < 0:
            raise RealCorpusError(f"sequences exceed {_MAX_TEXT_TOTAL_BYTES} bytes in total")
        return text


def _items[T](values: Sequence[T]) -> Generator[T]:
    """Yield one item at a time, so the consumer can stop a hostile sequence early."""
    if isinstance(values, (str, bytes)):
        raise RealCorpusError("invalid sequence size")
    size = len(values)
    if size > _MAX_SEQUENCE_ITEMS:
        raise RealCorpusError("invalid sequence size")
    count = 0
    for item in islice(values, size + 1):
        count += 1
        if count > size:
            break
        yield item
    if count != size:
        raise RealCorpusError("inconsistent sequence size")


def _strings(values: Sequence[str], budget: _TextBudget) -> tuple[str, ...]:
    return tuple(budget.take(value) for value in _items(values))


def load_git_repo_task(
    *,
    problem_id: str,
    repo: str | Path,
    base_sha: str | None,
    verify_command: str | Sequence[str],
    allowed_paths: Sequence[str],
    frozen_paths: Sequence[str] = (),
    metric_key: str = "score",
    parse_mode: Literal["json_stdout", "exit_code"] = "json_stdout",
    direction: MetricDirection | str = MetricDirection.MAXIMIZE,
    title: str | None = None,
    description: str | None = None,
    timeout_seconds: int = 600,
    baseline_metric: float | None = None,
    tags: Sequence[str] = (),
) -> ProblemSpec:
    """Build a :class:`ProblemSpec` for any git repo pinned at ``base_sha``.

    ``repo`` is either an ``https://`` URL (the worker must allowlist it) or a
    worker-side mirror path. When ``repo`` is a local git checkout and
    ``base_sha`` is None or a short/symbolic ref, the full commit id is resolved
    with ``git rev-parse``. Remote repos need a full 40 or 64 hex ``base_sha``.

    ``verify_command`` may be an argv sequence or a shell string (split with
    :func:`shlex.split`). With ``parse_mode="json_stdout"`` the command must
    print one JSON object containing ``metric_key``; with ``"exit_code"`` exit
    0 means metric ``1.0``.
    """
    _check_positive_int(timeout_seconds, "timeout_seconds")
    if baseline_metric is not None:
        _check_finite_number(baseline_metric, "baseline_metric")
    repo_text = str(repo).strip()
    if not repo_text:
        raise RealCorpusError("repo must be non-empty")
    is_remote = repo_text.startswith(("https://", "http://"))
    sha = (base_sha or "").strip().lower()
    if not is_remote and Path(repo_text).is_dir() and not _SHA_RE.fullmatch(sha):
        sha = _git(Path(repo_text), "rev-parse", "--verify", (base_sha or "HEAD") + "^{commit}")
    if not _SHA_RE.fullmatch(sha):
        raise RealCorpusError("base_sha must resolve to a full 40 or 64 hex commit id")
    if isinstance(verify_command, str):
        if len(verify_command) > _MAX_TEXT_BYTES:
            raise RealCorpusError("oversize verify_command")
        try:
            verify_command = shlex.split(verify_command)
        except ValueError as exc:
            raise RealCorpusError("invalid verify_command") from exc
    budget = _TextBudget()
    command = _strings(verify_command, budget)
    if not command:
        raise RealCorpusError("verify_command must be a non-empty command")
    allowed = tuple(_check_rel_pattern(p, "allowed_paths") for p in _strings(allowed_paths, budget))
    if not allowed:
        raise RealCorpusError("allowed_paths must list at least one editable path")
    frozen = tuple(_check_rel_pattern(p, "frozen_paths") for p in _strings(frozen_paths, budget))
    try:
        resolved_direction = MetricDirection(direction)
    except ValueError:
        raise RealCorpusError(f"unknown metric direction: {direction!r}") from None
    pid = _slug(problem_id)
    try:
        return ProblemSpec(
            problem_id=pid,
            title=title or f"{pid} @ {sha[:12]}",
            description=description
            or (
                f"Improve {metric_key} ({resolved_direction.value}) of the repository at "
                f"{sha} by editing only {', '.join(allowed)}. The frozen verifier is "
                f"`{shlex.join(command)}`."
            ),
            repo_url=repo_text,
            base_sha=sha,
            allowed_paths=allowed,
            frozen_paths=frozen,
            verifier=VerifierSpec(
                command=command,
                timeout_seconds=timeout_seconds,
                metric_key=metric_key,
                direction=resolved_direction,
                parse_mode=parse_mode,
            ),
            baseline_metric=baseline_metric,
            tags=tuple(sorted({"git-repo-task", *_strings(tags, budget)})),
        )
    except ValueError as exc:
        raise RealCorpusError(f"invalid task definition: {exc}") from None


# ---------------------------------------------------------------------------
# DafnyBench
# ---------------------------------------------------------------------------


_ENSURES_RE = re.compile(
    r"\bensures\b[\s\S]*?(?=\bensures\b|\brequires\b|\bmodifies\b|\breads\b|\bdecreases\b|\{|$)"
)


def extract_ensures_clauses(source: str, *, limit: int = 64) -> tuple[str, ...]:
    """Normalized ``ensures`` clauses from Dafny ``source`` (comments stripped)."""
    if type(limit) is not int or not 1 <= limit <= 4096:
        raise RealCorpusError("invalid clause limit")
    if len(source) > _MAX_SOURCE_BYTES or _utf8_size(source, "source") > _MAX_SOURCE_BYTES:
        raise RealCorpusError("oversize source")
    if len(source.splitlines()) > 65536:
        raise RealCorpusError("too many source lines")
    code = strip_dafny_comments(source)
    clauses: list[str] = []
    for match in _ENSURES_RE.finditer(code):
        clause = " ".join(match.group(0).split()).rstrip(";").strip()
        if clause != "ensures" and clause not in clauses:
            clauses.append(clause)
        if len(clauses) >= limit:
            break
    return tuple(clauses)


@dataclass(frozen=True)
class DafnyBenchEntry:
    """One DafnyBench task: hints-removed program to repair and its ground truth."""

    task_id: str
    file_name: str
    file_path: str
    hints_removed: str
    ground_truth: str | None
    required_ensures: tuple[str, ...]
    content_sha256: str
    problem: ProblemSpec

    def with_base_sha(self, repo: str, base_sha: str) -> DafnyBenchEntry:
        """Re-pin the problem to a materialized repository commit."""
        problem = self.problem.model_copy(update={"repo_url": repo, "base_sha": base_sha})
        return DafnyBenchEntry(
            task_id=self.task_id,
            file_name=self.file_name,
            file_path=self.file_path,
            hints_removed=self.hints_removed,
            ground_truth=self.ground_truth,
            required_ensures=self.required_ensures,
            content_sha256=self.content_sha256,
            problem=ProblemSpec.model_validate(problem.model_dump()),
        )


def _row_text(row: Mapping[str, object], *keys: str) -> str | None:
    for key in keys:
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return None


def _make_entry(
    *,
    raw_id: str,
    file_name: str,
    hints_removed: str,
    ground_truth: str | None,
    repo_url: str,
    verifier_command: tuple[str, ...] | None,
    timeout_seconds: int,
) -> DafnyBenchEntry:
    for source in (hints_removed, ground_truth or ""):
        if _utf8_size(source, f"task {raw_id!r} source") > _MAX_SOURCE_BYTES:
            raise RealCorpusError(f"task {raw_id!r} source exceeds {_MAX_SOURCE_BYTES} bytes")
    base = PurePosixPath(file_name).name
    stem = base[:-4] if base.lower().endswith(".dfy") else base
    stem = re.sub(r"_no_hints$", "", stem)
    safe_stem = re.sub(r"[^A-Za-z0-9_+.@-]+", "_", stem).strip("._") or "task"
    file_path = f"src/{safe_stem[:120]}.dfy"
    task_id = _slug(raw_id, prefix="dafnybench-")
    content = json.dumps(
        {"id": raw_id, "file": file_path, "hints_removed": hints_removed},
        sort_keys=True,
        separators=(",", ":"),
    )
    digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
    ensures = extract_ensures_clauses(ground_truth or hints_removed)
    command = verifier_command or ("dafny", "verify", DAFNYBENCH_PROJECT_FILE)
    problem = ProblemSpec(
        problem_id=task_id,
        title=f"DafnyBench: {stem}",
        description=(
            f"Add the loop invariants, assertions, and decreases clauses that let `{file_path}` "
            "verify with Dafny. Do not change or weaken any requires/ensures clause, and do "
            "not use assume, {:axiom}, {:verify false}, or decreases *."
        ),
        repo_url=repo_url,
        base_sha=UNMATERIALIZED_BASE_PREFIX + digest[:40],
        allowed_paths=(file_path,),
        frozen_paths=DAFNYBENCH_FROZEN_PATHS,
        verifier=VerifierSpec(
            command=command,
            timeout_seconds=timeout_seconds,
            metric_key=DAFNYBENCH_METRIC_KEY,
            direction=MetricDirection.MAXIMIZE,
            parse_mode="exit_code" if verifier_command is None else "json_stdout",
        ),
        baseline_metric=0.0,
        tags=("dafnybench", "formal-verification"),
    )
    return DafnyBenchEntry(
        task_id=task_id,
        file_name=base,
        file_path=file_path,
        hints_removed=hints_removed,
        ground_truth=ground_truth,
        required_ensures=ensures,
        content_sha256=digest,
        problem=problem,
    )


UNMATERIALIZED_BASE_PREFIX = "unmaterialized-"
_MAX_JSONL_ROWS = 1_000_000
_MAX_JSONL_LINE_BYTES = 8 * 1024 * 1024
_MAX_JSON_ARRAY_BYTES = 64 * 1024 * 1024
_MAX_DIRECTORY_FILES = 100_000
_READ_CHUNK = 65536
_DFY_NAME_RE = re.compile(r"^[A-Za-z0-9_+.@-]{1,200}\.dfy$")


def is_unmaterialized_base(base_sha: str) -> bool:
    """True for the placeholder pin of an entry that has no real commit yet."""
    return base_sha.startswith(UNMATERIALIZED_BASE_PREFIX)


def _open_dir_nofollow(parent_fd: int, name: str) -> int:
    try:
        fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent_fd)
    except OSError as exc:
        raise RealCorpusError(f"dataset directory {name!r} is not a plain directory") from exc
    return fd


def _read_regular_at(dir_fd: int, name: str, limit: int) -> bytes:
    """Read a regular, non-symlink file under ``dir_fd`` with a streaming byte cap."""
    try:
        before = os.lstat(name, dir_fd=dir_fd)
        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
            raise RealCorpusError("dataset file is not a regular file or is linked")
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=dir_fd)
    except OSError as exc:
        raise RealCorpusError(f"dataset file {name!r} is not a readable regular file") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1 or not os.path.samestat(before, st):
            raise RealCorpusError(f"dataset file {name!r} is not a regular file")
        if st.st_size > limit:
            raise RealCorpusError(f"dataset file {name!r} exceeds {limit} bytes")
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, _READ_CHUNK)
            if not chunk:
                break
            total += len(chunk)
            if total > limit:
                raise RealCorpusError(f"dataset file {name!r} exceeds {limit} bytes")
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        os.close(fd)


def _read_text_at(dir_fd: int, name: str, limit: int = _MAX_SOURCE_BYTES) -> str:
    try:
        return _read_regular_at(dir_fd, name, limit).decode("utf-8")
    except UnicodeDecodeError:
        raise RealCorpusError(f"dataset file {name!r} is not valid UTF-8") from None


def _list_dfy(dir_fd: int) -> list[str]:
    names: list[str] = []
    unsafe = 0
    with os.scandir(dir_fd) as entries:
        for count, entry in enumerate(entries, 1):
            if count > _MAX_DIRECTORY_FILES:
                raise RealCorpusError("dataset directory has too many files")
            if _DFY_NAME_RE.fullmatch(entry.name):
                names.append(entry.name)
            elif entry.name.lower().endswith(".dfy"):
                unsafe += 1
    if unsafe:
        warnings.warn(f"Skipped {unsafe} Dafny file(s) with unsupported names", stacklevel=2)
    return sorted(names)


def _open_dataset_root(root: Path) -> int:
    try:
        fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except OSError as exc:
        raise RealCorpusError("DafnyBench directory must be a plain directory") from exc
    return fd


def _try_subdir(parent_fd: int, *parts: str) -> int | None:
    fd = parent_fd
    opened: list[int] = []
    try:
        for part in parts:
            try:
                st = os.stat(part, dir_fd=fd, follow_symlinks=False)
            except FileNotFoundError:
                return None
            if stat.S_ISLNK(st.st_mode):
                raise RealCorpusError(f"dataset directory {part!r} must not be a symlink")
            if not stat.S_ISDIR(st.st_mode):
                return None
            fd = _open_dir_nofollow(fd, part)
            opened.append(fd)
        result = opened.pop() if opened else None
        return result
    finally:
        for extra in opened:
            os.close(extra)


def _iter_json_rows(path: Path) -> Generator[dict[str, object]]:
    """Stream JSON array or JSONL rows with byte, line, row and nesting bounds."""
    try:
        before = path.lstat()
        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
            raise RealCorpusError("dataset path is not a regular file or is linked")
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError as exc:
        raise RealCorpusError(f"dataset file is not a readable regular file: {path.name}") from exc
    try:
        # fdopen() on a directory raises without closing the descriptor.
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1 or not os.path.samestat(before, st):
            raise RealCorpusError(f"dataset path is not a regular file: {path.name}")
        if st.st_size > _MAX_DATASET_BYTES:
            raise RealCorpusError(f"dataset file exceeds {_MAX_DATASET_BYTES} bytes: {path.name}")
        handle = os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise
    with handle:
        head = handle.read(_READ_CHUNK)
        if head.lstrip().startswith(b"["):
            yield from _iter_json_array(handle, head, path.name)
            return
        yield from _iter_jsonl(handle, head, path.name)


def _json_reason(exc: ValueError) -> str:
    # Decoder errors carry dataset text; the strict loader's own messages do not.
    return str(exc) if type(exc) is ValueError else type(exc).__name__


def _decode_row(raw: bytes, where: str) -> dict[str, object]:
    try:
        obj = strict_json_loads(raw, max_bytes=_MAX_JSONL_LINE_BYTES)
    except ValueError as exc:
        raise RealCorpusError(f"invalid JSON at {where}: {_json_reason(exc)}") from None
    if not isinstance(obj, dict):
        raise RealCorpusError(f"{where} is not an object")
    return cast(dict[str, object], obj)


def _iter_json_array(handle: IO[bytes], head: bytes, name: str) -> Generator[dict[str, object]]:
    data = bytearray(head)
    while True:
        chunk = handle.read(_READ_CHUNK)
        if not chunk:
            break
        data.extend(chunk)
        if len(data) > _MAX_JSON_ARRAY_BYTES:
            raise RealCorpusError(
                f"JSON array dataset exceeds {_MAX_JSON_ARRAY_BYTES} bytes; use JSONL: {name}"
            )
    try:
        parsed = strict_json_loads(data, max_bytes=_MAX_JSON_ARRAY_BYTES)
    except ValueError as exc:
        raise RealCorpusError(f"invalid JSON in {name}: {_json_reason(exc)}") from None
    if not isinstance(parsed, list):
        raise RealCorpusError(f"expected a JSON array in {name}")
    rows = cast(list[object], parsed)
    if len(rows) > _MAX_JSONL_ROWS:
        raise RealCorpusError(f"{name} exceeds {_MAX_JSONL_ROWS} rows")
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise RealCorpusError(f"{name} row {index} is not an object")
        yield cast(dict[str, object], row)


def _iter_jsonl(handle: IO[bytes], head: bytes, name: str) -> Generator[dict[str, object]]:
    buffer = bytearray(head)
    total = len(head)
    line_no = 0
    rows = 0
    eof = False
    while True:
        newline = buffer.find(b"\n")
        if newline < 0 and not eof:
            if len(buffer) > _MAX_JSONL_LINE_BYTES:
                raise RealCorpusError(f"{name} line {line_no + 1} exceeds the line size limit")
            chunk = handle.read(_READ_CHUNK)
            if chunk:
                # The file can grow after fstat.
                total += len(chunk)
                if total > _MAX_DATASET_BYTES:
                    raise RealCorpusError(f"{name} exceeds {_MAX_DATASET_BYTES} bytes")
                buffer.extend(chunk)
            else:
                eof = True
            continue
        if newline < 0:
            line, buffer = bytes(buffer), bytearray()
        else:
            line = bytes(buffer[:newline])
            del buffer[: newline + 1]
        if eof and not line:
            return
        line_no += 1
        if line_no > _MAX_JSONL_ROWS:
            raise RealCorpusError(f"{name} exceeds {_MAX_JSONL_ROWS} lines")
        if len(line) > _MAX_JSONL_LINE_BYTES:
            raise RealCorpusError(f"{name} line {line_no} exceeds the line size limit")
        if line.strip():
            rows += 1
            if rows > _MAX_JSONL_ROWS:
                raise RealCorpusError(f"{name} exceeds {_MAX_JSONL_ROWS} rows")
            yield _decode_row(line, f"{name} line {line_no}")
        if eof and not buffer:
            return


def _iter_directory(root: Path) -> Generator[tuple[str, str, str, str | None]]:
    """Yield ``(raw_id, file_name, hints_removed, ground_truth)`` from a directory dataset.

    Every directory component and leaf file is opened with ``O_NOFOLLOW`` relative
    to the dataset root, so symlinks at any level are rejected, and every read is
    bounded while streaming.
    """
    root_fd = _open_dataset_root(root)
    fds: list[int] = [root_fd]
    try:
        hints_fd = _try_subdir(root_fd, "hints_removed")
        if hints_fd is None:
            hints_fd = _try_subdir(root_fd, "dataset", "hints_removed")
        if hints_fd is not None:
            fds.append(hints_fd)
        truth_fd = _try_subdir(root_fd, "ground_truth")
        if truth_fd is None:
            truth_fd = _try_subdir(root_fd, "dataset", "ground_truth")
        if truth_fd is not None:
            fds.append(truth_fd)
        if hints_fd is None and truth_fd is None:
            for name in _list_dfy(root_fd):
                yield name[:-4], name, _read_text_at(root_fd, name), None
            return
        truths: dict[str, str] = {}
        if truth_fd is not None:
            for name in _list_dfy(truth_fd):
                truths[name[:-4]] = name
        if hints_fd is None:
            # Never hand the solved program to the agent as the problem.
            raise RealCorpusError(
                "DafnyBench directory has ground_truth/ but no hints_removed/; refusing to "
                "use solved programs as tasks"
            )
        for name in _list_dfy(hints_fd):
            stem = re.sub(r"_no_hints$", "", name[:-4])
            truth_name = truths.get(stem)
            truth = (
                _read_text_at(truth_fd, truth_name)
                if truth_name is not None and truth_fd is not None
                else None
            )
            yield stem, name, _read_text_at(hints_fd, name), truth
    finally:
        for fd in fds:
            os.close(fd)


def load_dafnybench_jsonl(
    path: str | Path,
    *,
    repo_url: str = DAFNYBENCH_REPO_URL,
    verifier_command: Sequence[str] | None = None,
    timeout_seconds: int = 300,
    limit: int | None = None,
) -> tuple[DafnyBenchEntry, ...]:
    """Parse a DafnyBench JSONL/JSON file or directory into verifiable entries.

    Row keys: ``test_ID`` (or ``id``/``task_id``), ``test_file`` (or
    ``file``/``filename``), ``hints_removed`` (or ``program``/``input``), and
    optional ``ground_truth`` (or ``solution``/``output``). Rows or directories
    without a hints-removed program are refused (``RealCorpusError``): the ground
    truth is never used as the task, since it already verifies. Duplicate task ids are
    rejected. Until :func:`materialize_dafnybench_repo` re-pins an entry to a real
    commit, ``base_sha`` is ``unmaterialized-<content digest>``, which is never a
    valid commit id, so live runners refuse it (:func:`is_unmaterialized_base`).
    Directory datasets reject symlinks at every level; JSONL is streamed with
    line, row and byte bounds, and excessive nesting is an input error.
    """
    source = Path(path)
    if limit is not None:
        _check_positive_int(limit, "limit")
    _check_positive_int(timeout_seconds, "timeout_seconds")
    skipped = 0
    entries: list[DafnyBenchEntry] = []
    seen: set[str] = set()
    command = None if verifier_command is None else _strings(verifier_command, _TextBudget())
    if command == ():
        raise RealCorpusError("empty verifier command")
    total = 0

    def add(raw_id: str, file_name: str, hints: str, truth: str | None) -> bool:
        nonlocal skipped, total
        what = f"task {raw_id!r} source"
        total += _utf8_size(hints, what) + _utf8_size(truth or "", what)
        if total > _MAX_DATASET_BYTES:
            raise RealCorpusError("dataset exceeds byte limit")
        entry = _make_entry(
            raw_id=raw_id,
            file_name=file_name,
            hints_removed=hints,
            ground_truth=truth,
            repo_url=repo_url,
            verifier_command=command,
            timeout_seconds=timeout_seconds,
        )
        if entry.task_id in seen:
            raise RealCorpusError(f"duplicate DafnyBench task id {entry.task_id!r}")
        seen.add(entry.task_id)
        if not check_workspace_anti_vacuity(
            {entry.file_path: entry.hints_removed}, build_dafnybench_anti_vacuity(entry)
        ).ok:
            skipped += 1
            return False
        entries.append(entry)
        return limit is not None and len(entries) >= limit

    if source.is_symlink():
        raise RealCorpusError("DafnyBench path must not be a symlink")
    if source.is_dir():
        with closing(_iter_directory(source)) as files:
            for raw_id, file_name, hints, truth in files:
                if add(raw_id, file_name, hints, truth):
                    break
    elif source.is_file():
        with closing(_iter_json_rows(source)) as rows:
            for index, row in enumerate(rows):
                hints = _row_text(row, "hints_removed", "program", "input", "body")
                truth = _row_text(row, "ground_truth", "solution", "output")
                if hints is None:
                    # Falling back to ground truth would hand the agent a solved task.
                    reason = "only a ground truth" if truth is not None else "no Dafny program"
                    raise RealCorpusError(
                        f"row {index} has {reason}; a hints_removed program is required"
                    )
                file_name = _row_text(row, "test_file", "file", "filename", "file_name")
                raw_id = _row_text(row, "test_ID", "test_id", "id", "task_id") or str(index)
                name = file_name or f"{raw_id}.dfy"
                label = PurePosixPath(name).stem if file_name else raw_id
                if add(f"{raw_id}-{label}" if file_name else raw_id, name, hints, truth):
                    break
    else:
        raise RealCorpusError(f"DafnyBench path not found: {source.name}")
    if skipped:
        reason = f"Skipped {skipped} DafnyBench input(s) failing base anti-vacuity checks"
        if not entries:
            raise RealCorpusError(reason)
        warnings.warn(reason, stacklevel=2)
    if not entries:
        raise RealCorpusError("DafnyBench dataset is empty")
    return tuple(entries)


def build_dafnybench_anti_vacuity(
    entry: DafnyBenchEntry,
    *,
    hostile_commands: Sequence[Sequence[str]] = (),
    expected_targets: Sequence[str] = (),
) -> AntiVacuityConfig:
    """Surface B policy: forbid Dafny cheats and keep ground-truth ``ensures`` intact."""
    budget = _TextBudget()
    return AntiVacuityConfig(
        forbid_dafny_cheats=True,
        required_ensures=entry.required_ensures,
        hostile_commands=tuple(_strings(c, budget) for c in _items(hostile_commands)),
        expected_targets=_strings(expected_targets, budget),
    )


def _validated_entry_path(file_path: str) -> PurePosixPath:
    rel = PurePosixPath(file_path)
    if (
        rel.is_absolute()
        or len(rel.parts) != 2
        or rel.parts[0] != "src"
        or not _DFY_NAME_RE.fullmatch(rel.parts[1])
        or rel.parts[1] in (".", "..")
    ):
        raise RealCorpusError(f"entry file path is not a safe src/<name>.dfy path: {file_path!r}")
    return rel


def materialize_dafnybench_repo(entry: DafnyBenchEntry, dest_dir: Path) -> DafnyBenchEntry:
    """Seed a fresh git repo for ``entry`` and return the entry re-pinned to its commit.

    Writes ``entry.file_path`` (hints removed) plus the frozen Dafny project file
    ``verifier/dfyconfig.toml``. ``dest_dir`` must be absent or empty; place it
    under the worker repo root so ``RepoSource(repo_path=...)`` is permitted.
    """
    rel = _validated_entry_path(entry.file_path)
    if _utf8_size(entry.hints_removed, "entry source") > _MAX_SOURCE_BYTES:
        raise RealCorpusError(f"entry source exceeds {_MAX_SOURCE_BYTES} bytes")
    if dest_dir.is_symlink():
        raise RealCorpusError("destination must not be a symlink")
    repo = dest_dir.resolve()
    if repo.exists():
        if not repo.is_dir():
            raise RealCorpusError("destination must be absent or an empty directory")
        with os.scandir(repo) as existing:
            if next(existing, None) is not None:
                raise RealCorpusError("destination must be absent or an empty directory")
    repo.mkdir(parents=True, exist_ok=True)
    target = repo.joinpath(*rel.parts)
    if not target.resolve().is_relative_to(repo):
        raise RealCorpusError("entry path escapes the destination repository")
    target.parent.mkdir()
    fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(entry.hints_removed)
    project = repo / DAFNYBENCH_PROJECT_FILE
    project.parent.mkdir()
    include = os.path.relpath(target, project.parent).replace(os.sep, "/")
    with project.open("x", encoding="utf-8") as handle:
        handle.write(f"includes = [{json.dumps(include)}]\n")
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "add", "--", rel.as_posix(), DAFNYBENCH_PROJECT_FILE)
    _git(
        repo,
        "-c",
        "user.name=swarmlab",
        "-c",
        "user.email=swarmlab@users.noreply.github.com",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "-q",
        "-m",
        f"seed {entry.task_id}",
    )
    sha = _git(repo, "rev-parse", "HEAD")
    return entry.with_base_sha(str(repo), sha)
