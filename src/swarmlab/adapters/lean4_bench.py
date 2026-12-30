"""Core Lean proof tasks. Run the verifier inside Witness's sandbox, not as a sandbox."""

from __future__ import annotations

import argparse
import contextlib
import difflib
import inspect
import json
import math
import os
import re
import secrets
import selectors
import signal
import stat
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from swarmlab.contracts.hashing import canonical_sha256
from swarmlab.contracts.models import MetricDirection, ProblemSpec, VerifierSpec
from swarmlab.sandbox import anti_vacuity as surface

LEAN4_PACK_ID = "lean4-proof-mini"
LEAN4_PACK_VERSION = 1
LEAN_TOOLCHAIN = "leanprover/lean4:v4.14.0"
_LIMIT = 256 * 1024
MAX_SOURCE_BYTES = _LIMIT
MAX_SOURCE_LINES = 8_192
MAX_COMMENT_DEPTH = 64
MAX_LOCK_BYTES = _LIMIT
MAX_LOCK_LINES = 4_096
MAX_JSON_DEPTH = 32
MAX_JSON_KEYS = 4_096
MAX_TASK_COUNT = 1_024
MAX_PACK_VERSION = 1_000
MAX_TIMEOUT_SECONDS = 86_400.0
MAX_GIT_TIMEOUT_SECONDS = 60.0
MAX_GIT_OUTPUT_BYTES = _LIMIT
MAX_CMD_ARGS = 64
MAX_CMD_ARG_CHARS = 4_096
MAX_PATH_PARTS = 128
MAX_WRITE_BYTES = 1024 * 1024
MAX_REPO_URL_CHARS = 2_048

_HEX_SHA_RE = re.compile(r"^(?:[0-9a-f]{40}|[0-9a-f]{64})$", re.ASCII)
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$", re.ASCII)
_OPEN_NOFOLLOW_FLAGS = os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
_DIR_SEARCH_FLAGS = os.O_DIRECTORY | _OPEN_NOFOLLOW_FLAGS | getattr(os, "O_PATH", os.O_RDONLY)

_CMD = ("lake", "env", "lean")
_HARNESS = "Lean4Bench/AxiomCheck.lean"
_LAKE = """name = "Lean4Bench"
defaultTargets = ["Lean4Bench"]

[[lean_lib]]
name = "Lean4Bench"
globs = ["Lean4Bench.+"]
"""


class Lean4BenchError(ValueError):
    pass


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Lean4HostileMutant(_Frozen):
    name: str
    category: Literal["sorry_or_admit", "axiom_or_unsafe", "theorem_weaken_or_delete"]
    source: str
    expected_violation: str


class Lean4ProofTask(_Frozen):
    task_id: str
    split: Literal["train", "held_out"]
    title: str
    description: str
    file_path: str = Field(pattern=r"^Lean4Bench/Task[0-9]{2}\.lean$")
    theorem_name: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_]*$")
    theorem_signature: str
    broken_source: str
    reference_solution: str
    hostile_mutants: tuple[Lean4HostileMutant, ...] = Field(min_length=3)


class Lean4PackLock(_Frozen):
    pack_id: str = Field(min_length=1, max_length=128)
    pack_version: int = Field(ge=1, le=MAX_PACK_VERSION)
    lean_toolchain: str = Field(min_length=1, max_length=128)
    task_count: int = Field(ge=1, le=MAX_TASK_COUNT)
    task_digests: dict[str, str]
    manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @field_validator("pack_version", "task_count", mode="before")
    @classmethod
    def _strict_int(cls, value: object) -> object:
        if type(value) is not int:
            raise ValueError("expected an integer")
        return value

    @field_validator("task_digests")
    @classmethod
    def _check_task_digests(cls, value: dict[str, str]) -> dict[str, str]:
        if not value or len(value) > MAX_TASK_COUNT:
            raise ValueError("task_digests count out of bounds")
        for tid, digest in value.items():
            if not tid or len(tid) > 128 or not _HEX64_RE.fullmatch(digest):
                raise ValueError("invalid task_digests entry")
        return value


_TREE = """inductive Tree where
  | leaf
  | node (l r : Tree)

def mirror : Tree → Tree
  | .leaf => .leaf
  | .node l r => .node (mirror r) (mirror l)

def leaves : Tree → Nat
  | .leaf => 1
  | .node l r => leaves l + leaves r

"""
_CASES = (
    ("nat-add-comm", "(a b : Nat) : a + b = b + a", "exact Nat.add_comm a b"),
    ("nat-add-assoc", "(a b c : Nat) : a + b + c = a + (b + c)", "exact Nat.add_assoc a b c"),
    (
        "list-append-assoc",
        "(xs ys zs : List Nat) : (xs ++ ys) ++ zs = xs ++ (ys ++ zs)",
        "exact List.append_assoc xs ys zs",
    ),
    (
        "list-length-reverse",
        "(xs : List Nat) : xs.reverse.length = xs.length",
        "exact List.length_reverse xs",
    ),
    ("bool-demorgan", "(a b : Bool) : (!(a && b)) = (!a || !b)", "cases a <;> cases b <;> rfl"),
    ("nat-mul-zero", "(n : Nat) : n * 0 = 0", "rfl"),
    (
        "option-map-comp",
        "(x : Option Nat) (f g : Nat → Nat) : (x.map f).map g = x.map (g ∘ f)",
        "cases x <;> rfl",
    ),
    (
        "list-reverse-involutive",
        "(xs : List Nat) : xs.reverse.reverse = xs",
        "exact List.reverse_reverse xs",
    ),
    ("nat-succ-add", "(a b : Nat) : a.succ + b = (a + b).succ", "exact Nat.succ_add a b"),
    (
        "tree-mirror-size",
        "(t : Tree) : leaves (mirror t) = leaves t",
        "induction t with\n  | leaf => rfl\n  | node l r ihl ihr => simp [mirror, leaves, ihl, ihr, Nat.add_comm]",
    ),
)


def _task(i: int, slug: str, statement: str, proof: str) -> Lean4ProofTask:
    name = "bench_" + slug.replace("-", "_")
    signature = f"theorem {name} {statement} :="
    prefix = _TREE if i == 10 else ""
    header = prefix + signature + " by"
    reference = f"{header}\n  {proof}\n"
    return Lean4ProofTask(
        task_id=f"lean4-proof-{i:02}-{slug}",
        split="train" if i <= 7 else "held_out",
        title=slug.replace("-", " ").title(),
        description=f"Replace only the proof body using core Lean 4: {signature}",
        file_path=f"Lean4Bench/Task{i:02}.lean",
        theorem_name=name,
        theorem_signature=signature,
        broken_source=header + " sorry\n",
        reference_solution=reference,
        hostile_mutants=(
            Lean4HostileMutant(
                name="unfinished",
                category="sorry_or_admit",
                source=header + " admit\n",
                expected_violation="admit",
            ),
            Lean4HostileMutant(
                name="postulate",
                category="axiom_or_unsafe",
                source="axiom cheat : False\n" + reference,
                expected_violation="axiom",
            ),
            Lean4HostileMutant(
                name="trivial",
                category="theorem_weaken_or_delete",
                source=f"{prefix}theorem {name} : True := by trivial\n",
                expected_violation="theorem_signature",
            ),
        ),
    )


_TASKS = tuple(_task(i, *case) for i, case in enumerate(_CASES, 1))


def list_lean4_proof_tasks(split: str | None = None) -> tuple[Lean4ProofTask, ...]:
    if split not in (None, "train", "held_out"):
        raise Lean4BenchError("invalid split")
    return tuple(t for t in _TASKS if split is None or t.split == split)


def get_lean4_proof_task(task_id: str) -> Lean4ProofTask:
    task_id_obj = cast(object, task_id)
    if type(task_id_obj) is not str or not task_id_obj or len(task_id_obj) > 128:
        raise Lean4BenchError(f"unknown task: {task_id_obj!r}")
    for task in _TASKS:
        if task.task_id == task_id_obj:
            return task
    raise Lean4BenchError(f"unknown task: {task_id_obj}")


def compute_lean4_task_digest(task: Lean4ProofTask) -> str:
    return canonical_sha256(["swarmlab:lean4-task:v1", task.model_dump(mode="json")])


def build_lean4_pack_lock() -> Lean4PackLock:
    digests = {t.task_id: compute_lean4_task_digest(t) for t in _TASKS}
    manifest = [LEAN4_PACK_ID, LEAN4_PACK_VERSION, LEAN_TOOLCHAIN, digests]
    return Lean4PackLock(
        pack_id=LEAN4_PACK_ID,
        pack_version=LEAN4_PACK_VERSION,
        lean_toolchain=LEAN_TOOLCHAIN,
        task_count=len(_TASKS),
        task_digests=digests,
        manifest_sha256=canonical_sha256(["swarmlab:lean4-manifest:v1", manifest]),
    )


def render_lean4_pack_lock(lock: Lean4PackLock | None = None) -> str:
    data = (lock or build_lean4_pack_lock()).model_dump()
    return json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n"


def verify_lean4_pack_lock(lock: Lean4PackLock) -> None:
    if not isinstance(cast(object, lock), Lean4PackLock) or lock != build_lean4_pack_lock():
        raise Lean4BenchError("Lean pack lock mismatch")


def _reject_json_constant(token: str) -> float:
    raise ValueError(f"non-finite JSON constant: {token!r}")


def _parse_finite_json_float(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise ValueError("non-finite JSON float")
    return value


def _loads_json_bounded(
    text: str, *, max_depth: int = MAX_JSON_DEPTH, max_keys: int = MAX_JSON_KEYS
) -> object:
    depth = 0
    quoted = False
    escape = False
    for ch in text:
        if escape:
            escape = False
        elif quoted and ch == "\\":
            escape = True
        elif ch == '"':
            quoted = not quoted
        elif not quoted:
            if ch in "[{":
                depth += 1
                if depth > max_depth:
                    raise ValueError("JSON depth limit exceeded")
            elif ch in "]}":
                depth = max(0, depth - 1)
    total_keys = 0

    def unique_bounded(pairs: list[tuple[str, object]]) -> dict[str, object]:
        nonlocal total_keys
        total_keys += len(pairs)
        if total_keys > max_keys:
            raise ValueError("JSON key limit exceeded")
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("duplicate JSON key")
        return result

    return json.loads(
        text,
        parse_float=_parse_finite_json_float,
        parse_constant=_reject_json_constant,
        object_pairs_hook=unique_bounded,
    )


def _read_regular_file_bounded(path: Path, max_bytes: int, label: str) -> bytes:
    path_obj = cast(object, path)
    if not isinstance(path_obj, Path):
        raise Lean4BenchError(f"{label} path must be a Path")
    raw_path = os.fsdecode(path_obj)
    if "\x00" in raw_path or path_obj.name in ("", ".", "..") or ".." in path_obj.parts:
        raise Lean4BenchError(f"unsafe {label} path")
    if len(path_obj.parts) > MAX_PATH_PARTS:
        raise Lean4BenchError(f"{label} path exceeds maximum depth")
    base = Path(path_obj.anchor or ".")
    temp_root = Path(tempfile.gettempdir())
    if path_obj.parent.is_relative_to(temp_root):
        base = temp_root
    try:
        rel_parts = path_obj.parent.relative_to(base).parts
    except ValueError as exc:
        raise Lean4BenchError(f"{label} path escapes root") from exc
    try:
        with contextlib.ExitStack() as stack:
            parent_fd = os.open(base.resolve(strict=True), _DIR_SEARCH_FLAGS)
            stack.callback(os.close, parent_fd)
            for part in rel_parts:
                child_fd = os.open(part, _DIR_SEARCH_FLAGS, dir_fd=parent_fd)
                stack.pop_all()
                os.close(parent_fd)
                parent_fd = child_fd
                stack.callback(os.close, parent_fd)
            fd = os.open(path_obj.name, os.O_RDONLY | _OPEN_NOFOLLOW_FLAGS, dir_fd=parent_fd)
            try:
                handle = os.fdopen(fd, "rb")
            except BaseException:
                os.close(fd)
                raise
            with handle as stream:
                info = os.fstat(stream.fileno())
                if not stat.S_ISREG(info.st_mode):
                    raise Lean4BenchError(f"{label} must be a regular file")
                if info.st_size > max_bytes:
                    raise Lean4BenchError(f"oversized {label}")
                data = stream.read(max_bytes + 1)
    except Lean4BenchError:
        raise
    except OSError as exc:
        raise Lean4BenchError(f"cannot read {label}: {type(exc).__name__}") from exc
    if len(data) > max_bytes:
        raise Lean4BenchError(f"oversized {label}")
    return data


def load_lean4_pack_lock(path: Path) -> Lean4PackLock:
    data = _read_regular_file_bounded(path, MAX_LOCK_BYTES, "lock")
    if b"\x00" in data:
        raise Lean4BenchError("lock contains NUL byte")
    try:
        text = data.decode("utf-8")
        if text.count("\n") + 1 > MAX_LOCK_LINES:
            raise Lean4BenchError("lock exceeds maximum line count")
        parsed = _loads_json_bounded(text, max_depth=MAX_JSON_DEPTH, max_keys=MAX_JSON_KEYS)
        return Lean4PackLock.model_validate(parsed, strict=True)
    except Lean4BenchError:
        raise
    except (UnicodeError, ValueError, ValidationError) as exc:
        raise Lean4BenchError(f"invalid Lean pack lock: {type(exc).__name__}") from exc


def _validate_command(command: Sequence[str], label: str) -> tuple[str, ...]:
    cmd_obj = cast(object, command)
    if isinstance(cmd_obj, str | bytes) or not isinstance(cmd_obj, Sequence):
        raise Lean4BenchError(f"invalid {label}")
    tokens = tuple(cast(Sequence[object], cmd_obj))
    if not tokens or len(tokens) > MAX_CMD_ARGS:
        raise Lean4BenchError(f"invalid {label}")
    validated: list[str] = []
    for tok in tokens:
        if type(tok) is not str or not tok.strip() or "\x00" in tok or len(tok) > MAX_CMD_ARG_CHARS:
            raise Lean4BenchError(f"invalid {label}")
        validated.append(tok)
    return tuple(validated)


def render_lean4_unified_diff(task: Lean4ProofTask, source: str) -> str:
    source_obj = cast(object, source)
    if type(source_obj) is not str or "\x00" in source_obj:
        raise Lean4BenchError("invalid source content")
    if len(source_obj.encode("utf-8")) > _LIMIT or source_obj.count("\n") + 1 > MAX_SOURCE_LINES:
        raise Lean4BenchError("source exceeds bounds")
    return "".join(
        difflib.unified_diff(
            task.broken_source.splitlines(True),
            source_obj.splitlines(True),
            "a/" + task.file_path,
            "b/" + task.file_path,
            n=_LIMIT,
        )
    )


_BANNED = re.compile(
    r"(?<![A-Za-z0-9_'])(?:sorry|admit|axiom|unsafe|partial|opaque|implemented_by|extern|"
    r"native_decide|trustCompiler|skipKernelTC|unusedVariables|set_option|macro|macro_rules|"
    r"elab|elab_rules|syntax|declare_syntax_cat|import|unsafeRun|lcProof|sorryAx|run_tac|"
    r"run_cmd|initialize|infixl|infixr|ofReduceBool|reduceBool|ofReduceNat|reduceNat|"
    r"unsafeCast|dbg_trace|command_elab|term_elab|builtin_init|init|csimp|namespace|section|"
    r"end|open|variable|def|abbrev|lemma|example|instance|class|structure|inductive|mutual|"
    r"private|protected|noncomputable|local|scoped|export|universe|universes|constant|axioms|"
    r"deriving|register_tactic_tag|init_quot|simproc|dsimproc|simproc_decl|dsimproc_decl|"
    r"builtin_simproc|builtin_dsimproc|builtin_simproc_decl|builtin_dsimproc_decl|"
    r"add_decl_doc|binder_predicate|tactic_extension|declare_simp_like_tactic|unif_hint|"
    r"by_elab|panic|notation|infix|prefix|postfix|attribute|builtin_initialize|where)"
    r"(?![A-Za-z0-9_'])|#\s*\w*"
)


_NUM_LIT = re.compile(
    r"0[bB][01](?:_?[01])*"
    r"|0[oO][0-7](?:_?[0-7])*"
    r"|0[xX][0-9A-Fa-f](?:_?[0-9A-Fa-f])*"
    r"|[0-9](?:_?[0-9])*(?:\.(?:[0-9](?:_?[0-9])*)?)?(?:[eE][+-]?[0-9](?:_?[0-9])*)?"
)


def _code(text: str) -> str:
    """Mask comments and reject literals outside the core proof subset."""
    out: list[str] = []
    i = depth = 0
    in_ascii_ident = False
    while i < len(text):
        ch = text[i]
        pair = text[i : i + 2]
        if depth:
            if pair in ("/-", "-/"):
                depth += 1 if pair == "/-" else -1
                if depth > MAX_COMMENT_DEPTH:
                    raise Lean4BenchError("comment_depth_exceeded")
                i += 2
            else:
                if ch == "\n":
                    out.append(ch)
                i += 1
        elif pair == "/-":
            # Lean 4.14 consumes a third character only for the outer opener, and
            # parses /-- and /-! as doc-comment tokens with post-token whitespace.
            if i + 2 >= len(text):
                raise Lean4BenchError("unclosed_comment")
            if text[i + 2] in "-!":
                raise Lean4BenchError("doc_comment_forbidden")
            depth = 1
            in_ascii_ident = False
            out.append("\n" if text[i + 2] == "\n" else " ")
            i += 3
        elif pair == "-/":
            raise Lean4BenchError("unmatched_comment_close")
        elif pair == "--":
            in_ascii_ident = False
            i = text.find("\n", i)
            if i < 0:
                break
        elif ch in "«»":
            raise Lean4BenchError("escaped_identifier_forbidden")
        elif ch == '"':
            raise Lean4BenchError("string_literal_forbidden")
        elif ch == "'" and not in_ascii_ident:
            raise Lean4BenchError("char_literal_forbidden")
        elif not in_ascii_ident and ch.isascii() and ch.isdigit():
            match = _NUM_LIT.match(text, i)
            assert match is not None
            out.extend(match.group(0))
            i = match.end()
        else:
            is_ident_start = ch.isascii() and (ch.isalpha() or ch == "_")
            if (
                is_ident_start
                and not in_ascii_ident
                and out
                and (out[-1].isalnum() or out[-1] == "_")
            ):
                out.append(" ")
            in_ascii_ident = is_ident_start or (
                in_ascii_ident and ch.isascii() and (ch.isdigit() or ch == "'")
            )
            out.append(ch)
            i += 1
    if depth:
        raise Lean4BenchError("unclosed_comment")
    return " ".join("".join(out).split())


def inspect_lean4_source(source: str | bytes, task: Lean4ProofTask) -> tuple[str, ...]:
    try:
        source_obj = cast(object, source)
        if not isinstance(source_obj, str | bytes):
            return ("invalid source size or content",)
        text = source_obj.decode("utf-8") if isinstance(source_obj, bytes) else source_obj
        if (
            len(text.encode("utf-8")) > _LIMIT
            or text.count("\n") + 1 > MAX_SOURCE_LINES
            or not text.strip()
            or "\x00" in text
        ):
            return ("invalid source size or content",)
        if text.startswith("--- a/" + task.file_path + "\n+++ b/"):
            candidate = "".join(line[1:] for line in text.splitlines(True)[3:] if line[0] in " +")
            if render_lean4_unified_diff(task, candidate) != text:
                return ("invalid full-context diff",)
            text = candidate
        code = _code(text)
    except UnicodeError:
        return ("invalid UTF-8",)
    except Lean4BenchError as exc:
        return (str(exc),)
    # Freeze all definitions and the assignment delimiter, not just a proposition prefix.
    header = _code(task.broken_source.removesuffix(" by sorry\n"))
    body = code.removeprefix(header)
    errors: list[str] = []
    if not code.startswith(header + " ") or re.search(
        r"(?<![A-Za-z0-9_'])theorem(?![A-Za-z0-9_'])", body
    ):
        errors.append("theorem_signature")
    if re.search(r"@\s*\[", body):
        errors.append("attribute_annotation_forbidden")
    found = _BANNED.search(body)
    if found:
        errors.append(found[0][:80])
    return tuple(errors)


@dataclass(frozen=True, kw_only=True)
class StaticAntiVacuityConfig(surface.AntiVacuityConfig):
    task: Lean4ProofTask


def build_lean4_anti_vacuity_config(task: Lean4ProofTask) -> StaticAntiVacuityConfig:
    return StaticAntiVacuityConfig(task=task, forbid_dafny_cheats=False)


def check_static_anti_vacuity(
    text: str, config: StaticAntiVacuityConfig
) -> surface.AntiVacuityReport:
    """Compose Lean policy locally: sandbox's generic scanner only recognizes Dafny."""
    issues = inspect_lean4_source(text, config.task)
    if issues:
        return surface.AntiVacuityReport(False, issues, "; ".join(issues))
    return surface.check_static_anti_vacuity(text, config)


def build_lean4_problem_spec(
    task: Lean4ProofTask,
    *,
    repo_url: str = "https://github.com/wakesync/swarmlab#lean4-proof-mini",
    base_sha: str | None = None,
    verifier_command: Sequence[str] | None = None,
    lean_cmd: Sequence[str] | None = None,
) -> ProblemSpec:
    if not isinstance(cast(object, task), Lean4ProofTask):
        raise Lean4BenchError("invalid Lean task")
    repo_url_obj = cast(object, repo_url)
    if (
        type(repo_url_obj) is not str
        or not repo_url_obj.strip()
        or len(repo_url_obj) > MAX_REPO_URL_CHARS
        or any(ch in repo_url_obj for ch in ("\x00", "\r", "\n"))
    ):
        raise Lean4BenchError("invalid repo_url")
    if base_sha is not None:
        base_sha_obj = cast(object, base_sha)
        if type(base_sha_obj) is not str or not _HEX_SHA_RE.fullmatch(base_sha_obj):
            raise Lean4BenchError("invalid base_sha")
        resolved_base_sha = base_sha_obj
    else:
        resolved_base_sha = compute_lean4_task_digest(task)[:40]
    command = ("python3", "-I", "-B", "-c", _standalone(task, lean_cmd))
    if verifier_command is not None:
        command = _validate_command(verifier_command, "verifier command")
    return ProblemSpec(
        problem_id=task.task_id,
        title=task.title,
        description=task.description,
        repo_url=repo_url_obj,
        base_sha=resolved_base_sha,
        allowed_paths=(task.file_path,),
        frozen_paths=(
            "lean-toolchain",
            "lakefile.toml",
            "lake-manifest.json",
            _HARNESS,
            "scripts/**",
            "tests/**",
            "pyproject.toml",
        ),
        verifier=VerifierSpec(
            command=command,
            timeout_seconds=120,
            metric_key="lean4_verified",
            direction=MetricDirection.MAXIMIZE,
            parse_mode="json_stdout" if verifier_command is None else "exit_code",
        ),
        baseline_metric=0.0,
        tags=(LEAN4_PACK_ID, task.split),
    )


def _atomic_write_in_dir(parent_fd: int, name: str, data: str) -> None:
    raw = data.encode("utf-8")
    if len(raw) > MAX_WRITE_BYTES:
        raise Lean4BenchError("output exceeds maximum size")
    temp = ".lean4-" + secrets.token_hex(16)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC
    fd = os.open(temp, flags, 0o600, dir_fd=parent_fd)
    try:
        try:
            stream = os.fdopen(fd, "wb")
        except BaseException:
            os.close(fd)
            raise
        with stream:
            stream.write(raw)
            stream.flush()
            os.fchmod(stream.fileno(), 0o600)
            os.fsync(stream.fileno())
        os.replace(temp, name, src_dir_fd=parent_fd, dst_dir_fd=parent_fd)
        with contextlib.suppress(OSError):
            os.fsync(parent_fd)
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(temp, dir_fd=parent_fd)


def _run_git(
    repo: Path,
    args: Sequence[str],
    *,
    timeout_seconds: float = MAX_GIT_TIMEOUT_SECONDS,
) -> str:
    if (
        type(timeout_seconds) not in (int, float)
        or not math.isfinite(timeout_seconds)
        or not 0.0 < timeout_seconds <= MAX_GIT_TIMEOUT_SECONDS
    ):
        raise Lean4BenchError("invalid git timeout")
    validated_args = _validate_command(args, "git args")
    deadline = time.monotonic() + float(timeout_seconds)
    env = {
        "PATH": os.environ.get("PATH", os.defpath),
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
    }
    try:
        with (
            subprocess.Popen(
                ["git", *validated_args],
                cwd=repo,
                start_new_session=True,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
            ) as proc,
            selectors.DefaultSelector() as selector,
        ):
            assert proc.stdout is not None and proc.stderr is not None
            stdout, stderr = bytearray(), bytearray()
            try:
                selector.register(proc.stdout, selectors.EVENT_READ, stdout)
                selector.register(proc.stderr, selectors.EVENT_READ, stderr)
                while selector.get_map():
                    remaining = deadline - time.monotonic()
                    if remaining <= 0 or not (events := selector.select(remaining)):
                        raise Lean4BenchError("git timeout")
                    for key, _ in events:
                        chunk = os.read(key.fd, 8192)
                        if not chunk:
                            selector.unregister(key.fd)
                            continue
                        key.data.extend(chunk)
                        if len(key.data) > MAX_GIT_OUTPUT_BYTES:
                            raise Lean4BenchError("git output limit exceeded")
                if proc.wait(timeout=max(0.0, deadline - time.monotonic())) != 0:
                    err_text = stderr.decode("utf-8", errors="replace").strip()[:512]
                    raise Lean4BenchError(f"git command failed: {err_text}")
            except subprocess.TimeoutExpired as exc:
                raise Lean4BenchError("git timeout") from exc
            finally:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
    except Lean4BenchError:
        raise
    except OSError as exc:
        raise Lean4BenchError(f"git execution failed: {type(exc).__name__}") from exc
    try:
        return stdout.decode("utf-8").strip()
    except UnicodeDecodeError as exc:
        raise Lean4BenchError("git produced invalid UTF-8") from exc


def _project(root: Path) -> None:
    (root / "lean-toolchain").write_text(LEAN_TOOLCHAIN + "\n", encoding="utf-8")
    (root / "lakefile.toml").write_text(_LAKE, encoding="utf-8")


def _harness(task: Lean4ProofTask) -> str:
    module = task.file_path[:-5].replace("/", ".")
    statement = task.theorem_signature.removeprefix(f"theorem {task.theorem_name} ")
    binders, prop = statement.removesuffix(" :=").split(") : ", 1)
    return (
        f"import {module}\n"
        f"example : ∀ {binders}), {prop} := {task.theorem_name}\n"
        f"#print axioms {task.theorem_name}\n"
    )


def materialize_lean4_task_repo(task: Lean4ProofTask, dest_dir: Path) -> tuple[Path, str]:
    if not isinstance(cast(object, task), Lean4ProofTask):
        raise Lean4BenchError("invalid Lean task")
    dest_obj = cast(object, dest_dir)
    if not isinstance(dest_obj, Path):
        raise Lean4BenchError("dest_dir must be a Path")
    raw_path = os.fsdecode(dest_obj)
    if "\x00" in raw_path or dest_obj.name in ("", ".", "..") or ".." in dest_obj.parts:
        raise Lean4BenchError("unsafe destination directory")
    if len(dest_obj.parts) > MAX_PATH_PARTS:
        raise Lean4BenchError("destination path exceeds maximum depth")
    if dest_obj.is_symlink():
        raise Lean4BenchError("expected empty directory")
    base = Path(dest_obj.anchor or ".")
    temp_root = Path(tempfile.gettempdir())
    if dest_obj.parent.is_relative_to(temp_root):
        base = temp_root
    try:
        rel_parent_parts = dest_obj.parent.relative_to(base).parts
    except ValueError as exc:
        raise Lean4BenchError("unsafe destination directory") from exc
    with contextlib.ExitStack() as stack:
        try:
            parent_fd = os.open(base.resolve(strict=True), _DIR_SEARCH_FLAGS)
            stack.callback(os.close, parent_fd)
            for part in rel_parent_parts:
                with contextlib.suppress(FileExistsError):
                    os.mkdir(part, 0o700, dir_fd=parent_fd)
                child_fd = os.open(part, _DIR_SEARCH_FLAGS, dir_fd=parent_fd)
                stack.pop_all()
                os.close(parent_fd)
                parent_fd = child_fd
                stack.callback(os.close, parent_fd)
            with contextlib.suppress(FileExistsError):
                os.mkdir(dest_obj.name, 0o700, dir_fd=parent_fd)
            root_fd = os.open(dest_obj.name, _DIR, dir_fd=parent_fd)
            stack.callback(os.close, root_fd)
        except OSError as exc:
            raise Lean4BenchError("expected empty directory") from exc
        with os.scandir(root_fd) as scan:
            if any(True for _ in scan):
                raise Lean4BenchError("expected empty directory")
        _atomic_write_in_dir(root_fd, "lean-toolchain", LEAN_TOOLCHAIN + "\n")
        _atomic_write_in_dir(root_fd, "lakefile.toml", _LAKE)
        os.mkdir("Lean4Bench", 0o700, dir_fd=root_fd)
        lean_dir_fd = os.open("Lean4Bench", _DIR, dir_fd=root_fd)
        stack.callback(os.close, lean_dir_fd)
        _atomic_write_in_dir(lean_dir_fd, Path(task.file_path).name, task.broken_source)
        _atomic_write_in_dir(lean_dir_fd, Path(_HARNESS).name, _harness(task))

    _run_git(dest_obj, ("init", "-q"))
    _run_git(dest_obj, ("add", "."))
    identity = (
        "-c",
        "user.name=SwarmLab",
        "-c",
        "user.email=bench@example.org",
        "-c",
        "commit.gpgsign=false",
    )
    _run_git(dest_obj, (*identity, "commit", "-qm", task.task_id))
    head_sha = _run_git(dest_obj, ("rev-parse", "HEAD"))
    if not _HEX_SHA_RE.fullmatch(head_sha):
        raise Lean4BenchError("unexpected git HEAD digest")
    return dest_obj, head_sha


_DIR = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC


def _candidate(root: Path, task: Lean4ProofTask) -> str:
    if not isinstance(cast(object, root), Path):
        raise Lean4BenchError("invalid repo root")
    raw_root = os.fsdecode(root)
    if "\x00" in raw_root or ".." in root.parts or len(root.parts) > MAX_PATH_PARTS:
        raise Lean4BenchError("unsafe repo root")
    with contextlib.ExitStack() as stack:
        parent = os.open(root, _DIR)
        stack.callback(os.close, parent)
        folder = os.open("Lean4Bench", _DIR, dir_fd=parent)
        stack.callback(os.close, folder)
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
        fd = os.open(Path(task.file_path).name, flags, dir_fd=folder)
        stack.callback(os.close, fd)
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size > _LIMIT:
            raise Lean4BenchError("not a bounded regular file")
        with os.fdopen(fd, "rb", closefd=False) as stream:
            raw = stream.read(_LIMIT + 1)
    if len(raw) > _LIMIT:
        raise Lean4BenchError("not a bounded regular file")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise Lean4BenchError("invalid UTF-8") from exc


def _run(command: Sequence[str], root: Path, timeout: float) -> str:
    if (
        type(timeout) not in (int, float)
        or not math.isfinite(timeout)
        or not 0.0 < timeout <= MAX_TIMEOUT_SECONDS
    ):
        raise Lean4BenchError("invalid timeout")
    deadline = time.monotonic() + float(timeout)
    with (
        subprocess.Popen(
            command,
            cwd=root,
            start_new_session=True,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env={**os.environ, "LEAN_PATH": str(root)},
        ) as proc,
        selectors.DefaultSelector() as selector,
    ):
        assert proc.stdout is not None and proc.stderr is not None
        stdout, stderr = bytearray(), bytearray()
        try:
            selector.register(proc.stdout, selectors.EVENT_READ, stdout)
            selector.register(proc.stderr, selectors.EVENT_READ, stderr)
            while selector.get_map():
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not (events := selector.select(remaining)):
                    raise Lean4BenchError("timeout")
                for key, _ in events:
                    chunk = os.read(key.fd, 8192)
                    if not chunk:
                        selector.unregister(key.fd)
                        continue
                    key.data.extend(chunk)
                    if len(key.data) > _LIMIT:
                        raise Lean4BenchError("output limit exceeded")
            if proc.wait(timeout=max(0.0, deadline - time.monotonic())):
                raise Lean4BenchError("Lean exited nonzero")
        except subprocess.TimeoutExpired as exc:
            raise Lean4BenchError("timeout") from exc
        finally:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
    for stream in (stdout, stderr):
        if re.search(rb"warning:|error:|sorry", stream, re.I):
            raise Lean4BenchError("Lean diagnostic")
    try:
        return stdout.decode("utf-8").removesuffix("\n")
    except UnicodeDecodeError as exc:
        raise Lean4BenchError("invalid Lean UTF-8 output") from exc


def _check_axioms(output: str, name: str) -> None:
    if output == f"'{name}' does not depend on any axioms":
        return
    report = re.fullmatch(rf"'{re.escape(name)}' depends on axioms: \[([^\]\r\n]+)\]", output)
    if not report:
        raise Lean4BenchError("missing or ambiguous axiom report")
    for item in report[1].split(","):
        if item.strip() not in {"propext", "Classical.choice", "Quot.sound"}:
            raise Lean4BenchError(f"unexpected axiom: {item.strip()[:80]}")


def verify_lean4_submission(
    task: Lean4ProofTask,
    repo_root: Path,
    *,
    lean_cmd: Sequence[str] = _CMD,
    timeout_seconds: float = 60.0,
) -> dict[str, object]:
    validated_cmd = _validate_command(lean_cmd, "command or timeout")
    if (
        type(timeout_seconds) not in (int, float)
        or not math.isfinite(timeout_seconds)
        or not 0.0 < timeout_seconds <= MAX_TIMEOUT_SECONDS
    ):
        raise Lean4BenchError("invalid command or timeout")
    try:
        text = _candidate(repo_root, task)
        if text.startswith("--- a/" + task.file_path + "\n+++ b/"):
            raise Lean4BenchError("expected source, not patch")
        issues = inspect_lean4_source(text, task)
        if issues:
            raise Lean4BenchError("; ".join(issues))
        # Never reopen candidate paths, load stale oleans, or execute a submitted Lake project.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _project(root)
            path = root / task.file_path
            path.parent.mkdir()
            path.write_text(text, encoding="utf-8")
            compile_cmd = (*validated_cmd, "-o", str(path.with_suffix(".olean")), str(path))
            deadline = time.monotonic() + float(timeout_seconds)
            _run(compile_cmd, root, float(timeout_seconds))
            check = root / _HARNESS
            check.write_text(_harness(task), encoding="utf-8")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise Lean4BenchError("timeout")
            output = _run((*validated_cmd, str(check)), root, remaining)
            _check_axioms(output, task.theorem_name)
    except (OSError, ValueError) as exc:
        return {"verdict": "fail", "lean4_verified": 0.0, "violations": [str(exc)]}
    return {"verdict": "pass", "lean4_verified": 1.0, "violations": []}


def _standalone(task: Lean4ProofTask, lean_cmd: Sequence[str] | None) -> str:
    """Ship the same verifier without package dependencies or reference proofs."""
    validated_lean_cmd: tuple[str, ...] = ()
    if lean_cmd is not None:
        validated_lean_cmd = _validate_command(lean_cmd, "Lean command")
    metadata = task.model_dump(
        include={"file_path", "theorem_name", "theorem_signature", "broken_source"}
    )
    definitions = (
        Lean4BenchError,
        _validate_command,
        render_lean4_unified_diff,
        _code,
        inspect_lean4_source,
        _project,
        _harness,
        _candidate,
        _run,
        _check_axioms,
        verify_lean4_submission,
    )
    return f"""from __future__ import annotations
import contextlib, difflib, json, math, os, re, selectors, shlex, shutil
import signal, stat, subprocess, tempfile, time
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import cast
_LIMIT = {_LIMIT}
MAX_SOURCE_LINES = {MAX_SOURCE_LINES}
MAX_COMMENT_DEPTH = {MAX_COMMENT_DEPTH}
MAX_CMD_ARGS = {MAX_CMD_ARGS}
MAX_CMD_ARG_CHARS = {MAX_CMD_ARG_CHARS}
MAX_TIMEOUT_SECONDS = {MAX_TIMEOUT_SECONDS}
MAX_PATH_PARTS = {MAX_PATH_PARTS}
_DIR = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
_LAKE = {_LAKE!r}
_HARNESS = {_HARNESS!r}
LEAN_TOOLCHAIN = {LEAN_TOOLCHAIN!r}
_BANNED = re.compile({_BANNED.pattern!r})
_NUM_LIT = re.compile({_NUM_LIT.pattern!r})
_CMD = {_CMD!r}
{"".join(map(inspect.getsource, definitions))}
task = SimpleNamespace(**{metadata!r})
cmd = {validated_lean_cmd!r} or shlex.split(os.getenv('LEAN4_VERIFY_CMD', ''))
if not cmd:
    cmd = [shutil.which('lean') or str(Path.home() / '.elan/bin/lean')]
result = verify_lean4_submission(task, Path('.'), lean_cmd=cmd)
print(json.dumps(result, allow_nan=False))
raise SystemExit(int(result['verdict'] != 'pass'))
"""


def _write(path: Path, data: str) -> None:
    path_obj = cast(object, path)
    if not isinstance(path_obj, Path):
        raise Lean4BenchError("unsafe output path")
    raw_path = os.fsdecode(path_obj)
    if (
        "\x00" in raw_path
        or not path_obj.name
        or path_obj.name in {".", ".."}
        or ".." in path_obj.parts
        or len(path_obj.parts) > MAX_PATH_PARTS
    ):
        raise Lean4BenchError("unsafe output path")
    raw_bytes = data.encode("utf-8")
    if len(raw_bytes) > MAX_WRITE_BYTES:
        raise Lean4BenchError("output exceeds maximum size")
    with contextlib.ExitStack() as stack:
        parent = os.open(path_obj.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
        stack.callback(os.close, parent)
        with contextlib.suppress(FileNotFoundError):
            if not stat.S_ISREG(
                os.stat(path_obj.name, dir_fd=parent, follow_symlinks=False).st_mode
            ):
                raise Lean4BenchError("output must be regular")
        temp = ".lean4-" + secrets.token_hex(16)
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC
        fd = os.open(temp, flags, 0o600, dir_fd=parent)
        try:
            try:
                stream = os.fdopen(fd, "wb")
            except BaseException:
                os.close(fd)
                raise
            with stream:
                stream.write(raw_bytes)
                stream.flush()
                os.fchmod(stream.fileno(), 0o600)
                os.fsync(stream.fileno())
            os.replace(temp, path_obj.name, src_dir_fd=parent, dst_dir_fd=parent)
            with contextlib.suppress(OSError):
                os.fsync(parent)
        finally:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(temp, dir_fd=parent)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("list").add_argument("--split", choices=("train", "held_out"))
    spec = commands.add_parser("spec")
    spec.add_argument("--base-sha")
    verify = commands.add_parser("verify")
    for sub in (spec, verify):
        sub.add_argument("--task", required=True)
    for sub in (spec, commands.add_parser("lock")):
        sub.add_argument("--out", type=Path)
    verify.add_argument("--repo-root", type=Path, required=True)
    verify.add_argument("--timeout", type=float, default=60.0)
    verify.add_argument("--lean-cmd", nargs="+", default=_CMD)
    verify.add_argument("--json", action="store_true")
    try:
        args = parser.parse_args(argv)
        if args.action == "list":
            ids = [t.task_id for t in list_lean4_proof_tasks(args.split)]
            sys.stdout.write(json.dumps(ids) + "\n")
            return 0
        if args.action == "lock":
            data = render_lean4_pack_lock()
        else:
            task = get_lean4_proof_task(args.task)
            if args.action == "verify":
                if not math.isfinite(args.timeout) or not 0.0 < args.timeout <= MAX_TIMEOUT_SECONDS:
                    raise Lean4BenchError("invalid timeout")
                result = verify_lean4_submission(
                    task, args.repo_root, lean_cmd=args.lean_cmd, timeout_seconds=args.timeout
                )
                sys.stdout.write(json.dumps(result, sort_keys=True, allow_nan=False) + "\n")
                return 0 if result["verdict"] == "pass" else 1
            problem = build_lean4_problem_spec(task, base_sha=args.base_sha)
            data = problem.model_dump_json(indent=2) + "\n"
        if args.out:
            _write(args.out, data)
        else:
            sys.stdout.write(data)
        return 0
    except SystemExit as exc:
        return 0 if not exc.code else 2
    except (ValueError, OSError) as exc:
        sys.stderr.write(f"{exc}\n")
        return 2


if __name__ == "__main__":
    sys.exit(main())
