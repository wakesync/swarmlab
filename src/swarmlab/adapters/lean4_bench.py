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
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from swarmlab.contracts.hashing import canonical_sha256
from swarmlab.contracts.models import MetricDirection, ProblemSpec, VerifierSpec
from swarmlab.sandbox import anti_vacuity as surface

LEAN4_PACK_ID = "lean4-proof-mini"
LEAN4_PACK_VERSION = 1
LEAN_TOOLCHAIN = "leanprover/lean4:v4.14.0"
_LIMIT = 256 * 1024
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
    pack_id: str
    pack_version: int
    lean_toolchain: str
    task_count: int
    task_digests: dict[str, str]
    manifest_sha256: str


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
    for task in _TASKS:
        if task.task_id == task_id:
            return task
    raise Lean4BenchError(f"unknown task: {task_id}")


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
    return json.dumps(data, indent=2, sort_keys=True) + "\n"


def verify_lean4_pack_lock(lock: Lean4PackLock) -> None:
    if lock != build_lean4_pack_lock():
        raise Lean4BenchError("Lean pack lock mismatch")


def load_lean4_pack_lock(path: Path) -> Lean4PackLock:
    with path.open("rb") as stream:
        data = stream.read(_LIMIT + 1)
    if len(data) > _LIMIT:
        raise Lean4BenchError("oversized lock")
    return Lean4PackLock.model_validate_json(data, strict=True)


def render_lean4_unified_diff(task: Lean4ProofTask, source: str) -> str:
    return "".join(
        difflib.unified_diff(
            task.broken_source.splitlines(True),
            source.splitlines(True),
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
        text = source.decode() if isinstance(source, bytes) else source
        if len(text.encode()) > _LIMIT or not text.strip() or "\x00" in text:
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
    command = ("python3", "-I", "-B", "-c", _standalone(task, lean_cmd))
    if verifier_command is not None:
        command = tuple(verifier_command)
        if not command or not all(command):
            raise Lean4BenchError("empty verifier command")
    return ProblemSpec(
        problem_id=task.task_id,
        title=task.title,
        description=task.description,
        repo_url=repo_url,
        base_sha=compute_lean4_task_digest(task)[:40] if base_sha is None else base_sha,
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


def _project(root: Path) -> None:
    (root / "lean-toolchain").write_text(LEAN_TOOLCHAIN + "\n")
    (root / "lakefile.toml").write_text(_LAKE)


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
    dest_dir.mkdir(parents=True, exist_ok=True)
    if dest_dir.is_symlink() or any(dest_dir.iterdir()):
        raise Lean4BenchError("expected empty directory")
    _project(dest_dir)
    (dest_dir / "Lean4Bench").mkdir()
    (dest_dir / task.file_path).write_text(task.broken_source, encoding="utf-8")
    (dest_dir / _HARNESS).write_text(_harness(task), encoding="utf-8")

    def git(*args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=dest_dir, text=True).strip()

    git("init", "-q")
    git("add", ".")
    identity = ("-c", "user.name=SwarmLab", "-c", "user.email=bench@example.org")
    git(*identity, "commit", "-qm", task.task_id)
    return dest_dir, git("rev-parse", "HEAD")


_DIR = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW


def _candidate(root: Path, task: Lean4ProofTask) -> str:
    with contextlib.ExitStack() as stack:
        parent = os.open(root, _DIR)
        stack.callback(os.close, parent)
        folder = os.open("Lean4Bench", _DIR, dir_fd=parent)
        stack.callback(os.close, folder)
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
        fd = os.open(Path(task.file_path).name, flags, dir_fd=folder)
        stack.callback(os.close, fd)
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size > _LIMIT:
            raise Lean4BenchError("not a bounded regular file")
        with os.fdopen(fd, "rb", closefd=False) as stream:
            return stream.read(_LIMIT + 1).decode()


def _run(command: Sequence[str], root: Path, timeout: float) -> str:
    deadline = time.monotonic() + timeout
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
            if proc.wait(timeout=max(0, deadline - time.monotonic())):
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
    return stdout.decode().removesuffix("\n")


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
    if (
        not lean_cmd
        or not all(lean_cmd)
        or type(timeout_seconds) not in (int, float)
        or not 0 < timeout_seconds <= 86400
        or not math.isfinite(timeout_seconds)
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
            compile_cmd = (*lean_cmd, "-o", str(path.with_suffix(".olean")), str(path))
            deadline = time.monotonic() + timeout_seconds
            _run(compile_cmd, root, timeout_seconds)
            check = root / _HARNESS
            check.write_text(_harness(task), encoding="utf-8")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise Lean4BenchError("timeout")
            output = _run((*lean_cmd, str(check)), root, remaining)
            _check_axioms(output, task.theorem_name)
    except (OSError, ValueError) as exc:
        return {"verdict": "fail", "lean4_verified": 0.0, "violations": [str(exc)]}
    return {"verdict": "pass", "lean4_verified": 1.0, "violations": []}


def _standalone(task: Lean4ProofTask, lean_cmd: Sequence[str] | None) -> str:
    """Ship the same verifier without package dependencies or reference proofs."""
    if lean_cmd is not None and (not lean_cmd or not all(lean_cmd)):
        raise Lean4BenchError("empty Lean command")
    metadata = task.model_dump(
        include={"file_path", "theorem_name", "theorem_signature", "broken_source"}
    )
    definitions = (
        Lean4BenchError,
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
from pathlib import Path
from types import SimpleNamespace
_LIMIT = {_LIMIT}
_DIR = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
_LAKE = {_LAKE!r}
_HARNESS = {_HARNESS!r}
LEAN_TOOLCHAIN = {LEAN_TOOLCHAIN!r}
_BANNED = re.compile({_BANNED.pattern!r})
_NUM_LIT = re.compile({_NUM_LIT.pattern!r})
_CMD = {_CMD!r}
{"".join(map(inspect.getsource, definitions))}
task = SimpleNamespace(**{metadata!r})
cmd = {tuple(lean_cmd or ())!r} or shlex.split(os.getenv('LEAN4_VERIFY_CMD', ''))
if not cmd:
    cmd = [shutil.which('lean') or str(Path.home() / '.elan/bin/lean')]
result = verify_lean4_submission(task, Path('.'), lean_cmd=cmd)
print(json.dumps(result))
raise SystemExit(int(result['verdict'] != 'pass'))
"""


def _write(path: Path, data: str) -> None:
    if not path.name or path.name in {".", ".."}:
        raise Lean4BenchError("unsafe output path")
    with contextlib.ExitStack() as stack:
        parent = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        stack.callback(os.close, parent)
        with contextlib.suppress(FileNotFoundError):
            if not stat.S_ISREG(os.stat(path.name, dir_fd=parent, follow_symlinks=False).st_mode):
                raise Lean4BenchError("output must be regular")
        temp = ".lean4-" + secrets.token_hex(16)
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
        fd = os.open(temp, flags, 0o600, dir_fd=parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(fd)
            os.replace(temp, path.name, src_dir_fd=parent, dst_dir_fd=parent)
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
                if not math.isfinite(args.timeout):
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
