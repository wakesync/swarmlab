"""Build and authenticate the train-only, dependency-free ASR repository."""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import selectors
import shlex
import signal
import stat
import subprocess
import sys
import tempfile
import time
from contextlib import suppress
from pathlib import Path

from swarmlab.adapters import asr_turn_taking_pack as pack
from swarmlab.contracts import ProblemSpec
from swarmlab.contracts.witness_output import HOSTILE_FLAG

PREFIX = "asr-turn-taking-standalone-v1"
MAX_GIT_OUTPUT_BYTES = 4 * 1024 * 1024
MAX_GIT_ADDRESS_BYTES = 256 * 1024 * 1024
MAX_BENCH_OUTPUT_BYTES = 64 * 1024
MAX_COMMIT_BYTES = 64 * 1024
MAX_REFS = 1024
MAX_GIT_DIR_ENTRIES = 1024
README = """# Streaming turn taking

Edit only the target named in your task. Run `python3 -I -S -B bench.py --task TASK
--replay-seeds JITTER OOD` with the task and seeds from your verifier.
Return (speech bool, endpoint pulse bool, overlap class, next state) from
step(frame, state). Frames contain energy, pitch, flux and running silence in ms.
Overlap: 0 none, 1 barge, 2 backchannel. State: four integers 0..65535, initially zero.
Use one tuple return, constant indices, integers or booleans, comparisons, +/- and
conditional expressions only. Limit: 2048 ASCII bytes and 128 return AST nodes.

Outputs and state must be causal. In each public, jitter and OOD cohort and pooled,
false interruptions must be <=8%, missed turns <=5%, VAD and overlap errors <=10%.
Minimize pooled turn_taking_loss: lag (sum of median and p95 latency in ms divided
by 400 plus interruption and miss rates), VAD error, overlap error and 0.1/rtfx.
Specialists double their corresponding error term. The episode generator and scoring
code are visible, so success here does not establish transfer to unseen tasks.
"""

# Positive allowlist: copy definitions, never module preambles, control builders,
# test fixtures or split selection. Keep source spelling independent of ast.unparse.
_DEFS = {
    "PACK_ID",
    "DEFAULT_TASK_ID",
    "FAMILY_TARGET_FILENAMES",
    "target_filename_for_family",
    "_NICHE_LATENCY_LABELS",
    "_NICHE_FIR_LABELS",
    "MAX_CANDIDATE_BYTES",
    "FRAME_MS",
    "MAX_OPS",
    "Frame",
    "Action",
    "Seeds",
    "State",
    "Task",
    "Episode",
    "_seed",
    "generate_episode",
    "perturb",
    "Scalar",
    "Binary",
    "_OPS",
    "_lower",
    "Policy",
    "screen",
    "Trace",
    "Runner",
    "InvalidStep",
    "_run",
    "prefix_invariant",
    "Metrics",
    "niche",
    "score",
    "Result",
    "verify_candidate",
    "validate_replay_seeds",
    "format_niche_descriptor",
    "format_rejected_json",
    "_exact_metrics_dict",
    "format_fleet_stdout",
}


def _definitions() -> str:
    text = pack.read_pack_file(Path(pack.__file__)).decode("utf-8")
    lines = text.splitlines(keepends=True)
    selected: dict[str, str] = {}
    for node in ast.parse(text).body:
        start = node.lineno
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            name = node.name
            if node.decorator_list:
                start = node.decorator_list[0].lineno
        elif isinstance(node, ast.TypeAlias):
            name = node.name.id
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            name = node.target.id
        elif isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
        else:
            continue
        if name in _DEFS:
            selected[name] = "".join(lines[start - 1 : node.end_lineno]).removeprefix("type ")
    if selected.keys() != _DEFS:
        raise ValueError("adapter definitions changed")
    return (
        "\n".join(selected.values())
        .replace('self.split == "held_out"', "False")
        .replace("split: Split", "split: str")
        .replace(", allow_held_out=allow_held_out", "")
        .replace("allow_held_out: bool = False, ", "")
        .replace("fn.type_params", 'getattr(fn, "type_params", ())')
    )


def _locked_file(name: str) -> bytes:
    data = pack.read_pack_file(pack.PACK_DIR / name)
    if hashlib.sha256(data).hexdigest() != pack.FILE_SHA256[name]:
        raise ValueError(f"{name} differs from lock")
    return data


def baselines() -> dict[str, str]:
    out: dict[str, str] = {}
    for family, name in pack.FAMILY_TARGET_FILENAMES.items():
        out[family] = _locked_file(name).decode("ascii")
    return out


def bench() -> str:
    cli = _locked_file("bench.py").decode("utf-8")
    imports = cli[cli.index("from __future__") : cli.index("_REPO_ROOT =")]
    cli = cli[cli.index("class _Parser") :].replace("pack.", "")
    cli = (
        cli[: cli.index('        "--allow-held-out"')]
        + cli[cli.index('        "--replay-seeds"') :]
    )
    cli = cli.replace(", allow_held_out=args.allow_held_out", "").replace(
        "            allow_held_out=args.allow_held_out,\n", ""
    )
    code = f"""{imports}
import ast, operator, random, re, secrets, time, warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

{_definitions()}
BASELINES = {baselines()!r}
TASKS = {pack.load_tasks()!r}


def load_task(task_id: str) -> Task:
    for task in TASKS:
        if task_id in (task.task_id, task.canonical_id):
            return task
    raise ValueError("unknown task")


{cli}"""
    ast.parse(code, feature_version=(3, 10))
    return code


def files() -> dict[str, bytes]:
    contents = {
        pack.target_filename_for_family(f): text.encode() for f, text in baselines().items()
    }
    contents.update(
        {
            "bench.py": bench().encode(),
            "README.md": README.encode(),
            "check.py": pack.read_pack_file(
                pack.PACK_DIR.parents[1] / "scripts/asr_negative_check.py"
            ),
        }
    )
    for name in ("held_out", "held-out", "delay_ms", "control(", *pack.REFERENCES.values()):
        if any(name.encode() in data for data in contents.values()):
            raise ValueError("unexpected non-training content")
    digests = {k: hashlib.sha256(v).hexdigest() for k, v in contents.items()}
    contents["manifest.json"] = (json.dumps(digests, sort_keys=True, indent=2) + "\n").encode()
    return contents


def _full_sha(value: str) -> bool:
    return type(value) is str and re.fullmatch("[0-9a-f]{40}", value) is not None


def _bounded_output(
    command: list[str], repo: Path, env: dict[str, str], limit: int, label: str
) -> bytes:
    deadline = time.monotonic() + pack.DEFAULT_TIMEOUT_SECONDS
    output = bytearray()
    proc = subprocess.Popen(
        command,
        start_new_session=True,
        cwd=repo,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    assert proc.stdout is not None
    with proc.stdout:
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(proc.stdout, selectors.EVENT_READ)
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0 or not selector.select(remaining):
                        raise ValueError(f"{label} timed out")
                    chunk = os.read(proc.stdout.fileno(), min(65536, limit + 1 - len(output)))
                    if not chunk:
                        break
                    output.extend(chunk)
                    if len(output) > limit:
                        raise ValueError(f"{label} output exceeds {limit} bytes")
            if proc.wait(timeout=deadline - time.monotonic()):
                raise ValueError(f"{label} failed for standalone repository")
        except subprocess.TimeoutExpired as exc:
            raise ValueError(f"{label} timed out") from exc
        finally:
            # Do not poll first: an exited leader can leave pipe holders behind.
            if proc.returncode is None:
                with suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)
                try:
                    proc.wait(timeout=1)
                except subprocess.TimeoutExpired as exc:
                    raise ValueError(f"{label} cleanup timed out") from exc
    return bytes(output)


def _git(repo: Path, *args: str) -> bytes:
    search = os.environ.get("PATH")
    if not search:
        raise ValueError("PATH is required to run git")
    env = {
        "PATH": search,
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_NO_REPLACE_OBJECTS": "1",
        "GIT_NO_LAZY_FETCH": "1",
        "GIT_OPTIONAL_LOCKS": "0",
        "GIT_ALLOW_PROTOCOL": "",
    }
    for role in ("AUTHOR", "COMMITTER"):
        env[f"GIT_{role}_NAME"] = "ASR Benchmark"
        env[f"GIT_{role}_EMAIL"] = "benchmark@example.org"
        env[f"GIT_{role}_DATE"] = "2000-01-01T00:00:00Z"
    command = ["git", "-c", "core.fsmonitor=false", "-c", f"core.hooksPath={os.devnull}", *args]
    # Git can buffer the entire object or ref enumeration before emitting output.
    # Set hard and soft limits in an isolated launcher, not a threaded preexec_fn.
    launcher = (
        "import os,resource,sys;"
        f"limit={MAX_GIT_ADDRESS_BYTES};"
        "resource.setrlimit(resource.RLIMIT_AS,(limit,limit));"
        "os.execvp('git',sys.argv[1:])"
    )
    limited = [sys.executable, "-I", "-S", "-B", "-c", launcher, *command]
    return _bounded_output(limited, repo, env, MAX_GIT_OUTPUT_BYTES, f"git {args[0]}")


def _check_baselines(repo: Path) -> None:
    # A newly introduced global or helper can be absent from the allowlist even
    # when every selected definition still parses. Exercise the actual CLI.
    for family in pack.FAMILIES:
        task = f"train_{family}_0"
        command = [
            sys.executable,
            "-I",
            "-S",
            "-B",
            "bench.py",
            "--task",
            task,
            "--replay-seeds",
            *map(str, pack.DEFAULT_REPLAY_SEEDS),
        ]
        output = _bounded_output(command, repo, {}, MAX_BENCH_OUTPUT_BYTES, f"baseline {family}")
        match json.loads(output):
            case {"ok": True, "task_id": str() as selected} if selected == task:
                continue
            case _:
                raise ValueError(f"standalone baseline failed for {family}")


def export(repo: Path) -> str:
    return _build(repo, files(), check_baselines=True)


def _build(repo: Path, contents: dict[str, bytes], *, check_baselines: bool) -> str:
    repo.mkdir(parents=True)
    _git(repo, "init", "--template=", "--object-format=sha1", "-b", "main")
    for name, data in contents.items():
        path = repo / name
        path.write_bytes(data)
        path.chmod(0o644)
    if check_baselines:
        _check_baselines(repo)
    _git(repo, "add", "--", *contents)
    _git(repo, "commit", "-m", "Streaming turn taking benchmark")
    return _git(repo, "rev-parse", "HEAD").decode().strip()


def _objects(repo: Path) -> set[bytes]:
    # Includes unreachable objects and alternates, not just the reachable history.
    return set(
        _git(repo, "cat-file", "--batch-all-objects", "--batch-check=%(objectname)").splitlines()
    )


def _check_worktree(repo: Path, contents: dict[str, bytes]) -> None:
    # Check disk directly. Neither the index nor Git ignore rules are authoritative.
    if pack.directory_names(repo, len(contents) + 1) != {*contents, ".git"}:
        raise ValueError("unexpected or missing standalone checkout files")
    for name, expected in contents.items():
        path = repo / name
        st = path.lstat()
        if (
            not stat.S_ISREG(st.st_mode)
            or st.st_mode & 0o111
            or st.st_size != len(expected)
            or pack.read_pack_file(path, len(expected)) != expected
        ):
            raise ValueError(f"standalone checkout differs at {name}")


def _check_index(repo: Path, base_sha: str, *, bare: bool) -> None:
    # Any Git command that reads a split index also touches its shared file.
    git_dir = Path(os.fsdecode(_git(repo, "rev-parse", "--absolute-git-dir").removesuffix(b"\n")))
    names = pack.directory_names(git_dir, MAX_GIT_DIR_ENTRIES)
    if len(names) > MAX_GIT_DIR_ENTRIES:
        raise ValueError("too many standalone Git directory entries")
    if any(name.startswith("sharedindex.") for name in names):
        raise ValueError("standalone repository has a split index; use a fresh clone")
    # The H tag also refuses skip-worktree and assume-unchanged entries. Extra
    # names cover intent-to-add. A bare repository must not carry an index.
    tree = b"" if bare else _git(repo, "ls-tree", "-z", base_sha)
    expected = [
        b"H " + entry.replace(b" blob ", b" ").replace(b"\t", b" 0\t")
        for entry in tree.split(b"\0")[:-1]
    ]
    if _git(repo, "ls-files", "-s", "-v", "-z").split(b"\0")[:-1] != expected:
        raise ValueError("standalone index differs from the pin")


def verify_standalone(repo: Path, base_sha: str) -> None:
    """Require the complete repository, index and any checkout to match the clean export."""
    if not _full_sha(base_sha):
        raise ValueError("expected a full standalone commit SHA")
    bare = _git(repo, "rev-parse", "--is-bare-repository").strip() == b"true"
    root = _git(repo, "rev-parse", "--absolute-git-dir" if bare else "--show-toplevel")
    if Path(os.fsdecode(root.removesuffix(b"\n"))).resolve() != repo.resolve():
        raise ValueError("standalone path must be the repository root")
    if _git(repo, "cat-file", "-t", base_sha) != b"commit\n":
        raise ValueError("expected a full standalone commit SHA")
    if int(_git(repo, "cat-file", "-s", base_sha)) > MAX_COMMIT_BYTES:
        raise ValueError("standalone commit is too large")
    header = _git(repo, "cat-file", "commit", base_sha).split(b"\n\n", 1)[0]
    if b"\nparent " in header:
        raise ValueError("standalone commit must have no parent")
    pin = base_sha.encode()
    if _git(repo, "rev-parse", "--verify", "HEAD").strip() != pin:
        raise ValueError("standalone HEAD differs from the pin")
    refs = _git(
        repo, "for-each-ref", f"--count={MAX_REFS + 1}", "--format=%(objecttype) %(objectname)"
    ).splitlines()
    if len(refs) > MAX_REFS:
        raise ValueError("standalone repository has too many refs")
    # rev-list --all also counts a detached HEAD, so require a ref explicitly.
    if (
        not refs
        or any(ref != b"commit " + pin for ref in refs)
        or _git(repo, "rev-list", "--max-count=2", "--all").splitlines() != [pin]
    ):
        raise ValueError("standalone refs or history differ from the pin")
    contents = files()
    with tempfile.TemporaryDirectory() as tmp:
        clean = Path(tmp) / "expected"
        if base_sha != _build(clean, contents, check_baselines=False):
            raise ValueError("standalone SHA does not match this export")
        if _objects(repo) != _objects(clean):
            raise ValueError("standalone object set differs from this export")
    if not bare:
        _check_worktree(repo, contents)
    _check_index(repo, base_sha, bare=bare)
    # Check the repository actually contains every blob, even in a partial clone.
    entries = _git(repo, "ls-tree", "-z", base_sha).split(b"\0")[:-1]
    if len(entries) != len(contents):
        raise ValueError("unexpected standalone tree size")
    for entry in entries:
        meta, name = entry.decode().split("\t", 1)
        mode, kind, oid = meta.split()
        if (
            mode != "100644"
            or kind != "blob"
            or contents.pop(name, None) != _git(repo, "cat-file", "blob", oid)
        ):
            raise ValueError("standalone tree does not match this export")


def build_problem(
    *, task_id: str, base_sha: str, repo_url: str, replay_seeds: pack.Seeds
) -> ProblemSpec:
    if not _full_sha(base_sha):
        raise ValueError("expected a full standalone commit SHA")
    original = pack.build_asr_turn_taking_problem(
        task_id=task_id, base_sha=base_sha, repo_url=repo_url, replay_seeds=replay_seeds
    )
    task = pack.load_task(task_id)
    target = pack.target_filename_for_family(task.family)
    data = original.model_dump()
    data.update(
        problem_id=f"{PREFIX}.{task.task_id}",
        tags=(PREFIX, *original.tags[1:]),
        description=original.description.replace(original.allowed_paths[0], target),
        allowed_paths=(target,),
        frozen_paths=tuple(sorted(files().keys() - {target})),
    )
    data["verifier"]["command"] = (
        "python3",
        "-I",
        "-S",
        "-B",
        "bench.py",
        *original.verifier.command[3:],
    )
    return ProblemSpec.model_validate(data)


def hostile_command(problem: ProblemSpec) -> str:
    """Render the negative check, only for the exact command shape of ``build_problem``."""
    match problem.verifier.command:
        case (
            "python3",
            "-I",
            "-S",
            "-B",
            "bench.py",
            "--task",
            task_id,
            "--replay-seeds",
            jitter,
            ood,
        ) if all(re.fullmatch("[0-9]{1,19}", seed) for seed in (jitter, ood)):
            pack.validate_replay_seeds((int(jitter), int(ood)))
            if task_id != pack.load_task(task_id).task_id:
                raise ValueError("expected short standalone task id")
            if problem.problem_id != f"{PREFIX}.{task_id}":
                raise ValueError("standalone problem id differs from its task")
        case _:
            raise ValueError("not a standalone verifier command")
    return shlex.join(
        ("python3", "-I", "-S", "-B", "check.py", *problem.verifier.command[5:], HOSTILE_FLAG)
    )
