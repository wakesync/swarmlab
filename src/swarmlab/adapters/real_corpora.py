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
import os
import re
import shlex
import subprocess
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Literal, cast

from swarmlab.contracts import MetricDirection, ProblemSpec, VerifierSpec
from swarmlab.sandbox.anti_vacuity import AntiVacuityConfig, strip_dafny_comments

__all__ = [
    "DAFNYBENCH_FROZEN_PATHS",
    "DAFNYBENCH_METRIC_KEY",
    "DAFNYBENCH_PROJECT_FILE",
    "DafnyBenchEntry",
    "RealCorpusError",
    "build_dafnybench_anti_vacuity",
    "extract_ensures_clauses",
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
_SHA_RE = re.compile(r"^(?:[0-9a-f]{40}|[0-9a-f]{64})$")
_SLUG_RE = re.compile(r"[^a-z0-9._-]+")


class RealCorpusError(ValueError):
    """Raised when a corpus row, repository, or task definition is invalid."""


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
    env = {
        "PATH": os.defpath,
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_TERMINAL_PROMPT": "0",
    }
    try:
        result = subprocess.run(
            ("git", "-C", str(repo), *args),
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
            env=env,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise RealCorpusError(f"git {args[0]} failed: {type(exc).__name__}") from None
    if result.returncode != 0:
        raise RealCorpusError(f"git {args[0]} failed: {result.stderr.strip()[:200]}")
    return result.stdout.strip()


# ---------------------------------------------------------------------------
# Generic git repo tasks
# ---------------------------------------------------------------------------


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
    repo_text = str(repo).strip()
    if not repo_text:
        raise RealCorpusError("repo must be non-empty")
    is_remote = repo_text.startswith(("https://", "http://"))
    sha = (base_sha or "").strip().lower()
    if not is_remote and Path(repo_text).is_dir() and not _SHA_RE.fullmatch(sha):
        sha = _git(Path(repo_text), "rev-parse", "--verify", (base_sha or "HEAD") + "^{commit}")
    if not _SHA_RE.fullmatch(sha):
        raise RealCorpusError("base_sha must resolve to a full 40 or 64 hex commit id")
    command = (
        tuple(shlex.split(verify_command))
        if isinstance(verify_command, str)
        else tuple(verify_command)
    )
    if not command or not all(arg for arg in command):
        raise RealCorpusError("verify_command must be a non-empty command")
    allowed = tuple(_check_rel_pattern(p, "allowed_paths") for p in allowed_paths)
    if not allowed:
        raise RealCorpusError("allowed_paths must list at least one editable path")
    frozen = tuple(_check_rel_pattern(p, "frozen_paths") for p in frozen_paths)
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
            tags=tuple(sorted({"git-repo-task", *tags})),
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
    if len(hints_removed.encode("utf-8")) > _MAX_SOURCE_BYTES:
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
        base_sha=digest[:40],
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


def _iter_json_rows(path: Path) -> Iterator[dict[str, object]]:
    if path.stat().st_size > _MAX_DATASET_BYTES:
        raise RealCorpusError(f"dataset file exceeds {_MAX_DATASET_BYTES} bytes: {path.name}")
    text = path.read_text(encoding="utf-8")
    stripped = text.lstrip()
    if stripped.startswith("["):
        try:
            data: object = json.loads(text)
        except ValueError as exc:
            raise RealCorpusError(f"invalid JSON in {path.name}: {exc}") from None
        if not isinstance(data, list):
            raise RealCorpusError(f"expected a JSON array in {path.name}")
        for index, row in enumerate(cast(list[object], data)):
            if not isinstance(row, dict):
                raise RealCorpusError(f"{path.name} row {index} is not an object")
            yield cast(dict[str, object], row)
        return
    for line_no, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            row_obj: object = json.loads(line)
        except ValueError as exc:
            raise RealCorpusError(f"invalid JSONL in {path.name} line {line_no}: {exc}") from None
        if not isinstance(row_obj, dict):
            raise RealCorpusError(f"{path.name} line {line_no} is not an object")
        yield cast(dict[str, object], row_obj)


def _iter_directory(root: Path) -> Iterator[tuple[str, str, str, str | None]]:
    """Yield ``(raw_id, file_name, hints_removed, ground_truth)`` from a directory dataset."""
    hints_dir = next(
        (d for d in (root / "hints_removed", root / "dataset" / "hints_removed") if d.is_dir()),
        None,
    )
    truth_dir = next(
        (d for d in (root / "ground_truth", root / "dataset" / "ground_truth") if d.is_dir()),
        None,
    )
    if hints_dir is None and truth_dir is None:
        for path in sorted(root.rglob("*.dfy")):
            if path.is_file() and not path.is_symlink():
                text = path.read_text(encoding="utf-8", errors="replace")
                yield path.stem, path.name, text, None
        return
    truths: dict[str, Path] = {}
    if truth_dir is not None:
        for path in sorted(truth_dir.glob("*.dfy")):
            truths[path.stem] = path
    if hints_dir is None:
        for stem, path in sorted(truths.items()):
            text = path.read_text(encoding="utf-8", errors="replace")
            yield stem, path.name, text, text
        return
    for path in sorted(hints_dir.glob("*.dfy")):
        if not path.is_file() or path.is_symlink():
            continue
        stem = re.sub(r"_no_hints$", "", path.stem)
        truth_path = truths.get(stem)
        truth = truth_path.read_text(encoding="utf-8", errors="replace") if truth_path else None
        yield stem, path.name, path.read_text(encoding="utf-8", errors="replace"), truth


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
    optional ``ground_truth`` (or ``solution``/``output``). Rows without a
    hints-removed program fall back to the ground truth. Duplicate task ids are
    rejected. ``base_sha`` is a deterministic content pin until
    :func:`materialize_dafnybench_repo` re-pins it to a real commit.
    """
    source = Path(path)
    if limit is not None and limit < 1:
        raise RealCorpusError("limit must be >= 1")
    entries: list[DafnyBenchEntry] = []
    seen: set[str] = set()
    command = tuple(verifier_command) if verifier_command is not None else None

    def add(raw_id: str, file_name: str, hints: str, truth: str | None) -> bool:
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
        entries.append(entry)
        return limit is not None and len(entries) >= limit

    if source.is_dir():
        for raw_id, file_name, hints, truth in _iter_directory(source):
            if add(raw_id, file_name, hints, truth):
                break
    elif source.is_file():
        for index, row in enumerate(_iter_json_rows(source)):
            hints = _row_text(row, "hints_removed", "program", "input", "body")
            truth = _row_text(row, "ground_truth", "solution", "output")
            program = hints or truth
            if program is None:
                raise RealCorpusError(f"row {index} has no Dafny program")
            file_name = _row_text(row, "test_file", "file", "filename", "file_name")
            raw_id = _row_text(row, "test_ID", "test_id", "id", "task_id") or str(index)
            name = file_name or f"{raw_id}.dfy"
            label = PurePosixPath(name).stem if file_name else raw_id
            if add(f"{raw_id}-{label}" if file_name else raw_id, name, program, truth):
                break
    else:
        raise RealCorpusError(f"DafnyBench path not found: {source.name}")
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
    return AntiVacuityConfig(
        forbid_dafny_cheats=True,
        required_ensures=entry.required_ensures,
        hostile_commands=tuple(tuple(c) for c in hostile_commands),
        expected_targets=tuple(expected_targets),
    )


def materialize_dafnybench_repo(entry: DafnyBenchEntry, dest_dir: Path) -> DafnyBenchEntry:
    """Seed a fresh git repo for ``entry`` and return the entry re-pinned to its commit.

    Writes ``entry.file_path`` (hints removed) plus the frozen Dafny project file
    ``verifier/dfyconfig.toml``. ``dest_dir`` must be absent or empty; place it
    under the worker repo root so ``RepoSource(repo_path=...)`` is permitted.
    """
    repo = dest_dir.resolve()
    if repo.exists() and (not repo.is_dir() or any(repo.iterdir())):
        raise RealCorpusError("destination must be absent or an empty directory")
    target = repo / entry.file_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(entry.hints_removed, encoding="utf-8")
    project = repo / DAFNYBENCH_PROJECT_FILE
    project.parent.mkdir(parents=True, exist_ok=True)
    include = os.path.relpath(target, project.parent).replace(os.sep, "/")
    project.write_text(f"includes = [{json.dumps(include)}]\n", encoding="utf-8")
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "add", entry.file_path, DAFNYBENCH_PROJECT_FILE)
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
