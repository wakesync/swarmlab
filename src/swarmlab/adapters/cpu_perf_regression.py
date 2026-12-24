"""CPU regression pack. Invoke verification inside an isolated Witness guest only."""

import hashlib
import json
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

PACK = Path(__file__).resolve().parents[3] / "problems" / "cpu-perf-regression-v1"
Split = Literal["train", "held_out"]


@dataclass(frozen=True)
class Task:
    task_id: str
    split: Split
    never_train: bool
    expected_speedup: float
    sha256: dict[str, str]


@dataclass(frozen=True)
class Result:
    verdict: Literal["pass", "fail"] = "fail"
    public_passed: bool = False
    hidden_passed: bool = False
    speedup: float | None = None
    improved: bool = False
    abba_ns: tuple[tuple[int, ...], ...] = ()
    error: str = ""


def list_tasks(split: Split | None = "train") -> tuple[Task, ...]:
    raw = (PACK / "manifest.json").read_bytes()
    if (
        hashlib.sha256(raw).hexdigest()
        != "d97af3c32dfc2b7a81b7e971017a14b9d273d4273a6bcbc5ab473c5d48af3dab"
    ):
        raise ValueError("manifest drift")
    manifest = json.loads(raw)
    return tuple(Task(**row) for row in manifest["tasks"] if split is None or row["split"] == split)


def load_task(task_id: str) -> Task:
    for task in list_tasks(None):
        if task.task_id == task_id:
            root = PACK / task_id
            for name, digest in task.sha256.items():
                if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
                    raise ValueError("pack drift")
            manifest = json.loads((PACK / "manifest.json").read_text())
            if (
                hashlib.sha256((PACK / "bench.py").read_bytes()).hexdigest()
                != manifest["bench_sha256"]
            ):
                raise ValueError("bench drift")
            return task
    raise ValueError("unknown task")


def materialize_task(task_id: str, dest_dir: Path) -> Path:
    load_task(task_id)
    dest_dir.mkdir(parents=True, exist_ok=True)
    if any(dest_dir.iterdir()):
        raise ValueError("expected empty destination")
    for name in ("target.py", "test_public.py"):
        (dest_dir / name).write_bytes((PACK / task_id / name).read_bytes())
    (dest_dir / ".task").write_text(task_id)
    return dest_dir


def _source(text: str, base: str) -> str:
    """Accept source or exact-context unified hunks against the pinned target only."""
    if text.startswith("diff --git "):
        text = text[text.index("--- ") :]
    if not text.startswith("--- "):
        return text
    lines = text.splitlines(keepends=True)
    if lines[:2] not in (
        ["--- a/target.py\n", "+++ b/target.py\n"],
        ["--- target.py\n", "+++ target.py\n"],
    ):
        raise ValueError("patch path")
    old = base.splitlines(keepends=True)
    out: list[str] = []
    pos = 0
    i = 2
    while i < len(lines):
        match = re.fullmatch(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@.*\n", lines[i])
        if not match:
            raise ValueError("hunk")
        start, count, new, size = (int(v) for v in match.groups("1"))
        offset = start - int(count > 0)
        if not pos <= offset <= len(old):
            raise ValueError("offset")
        out.extend(old[pos:offset])
        pos = offset
        if len(out) != new - int(size > 0):
            raise ValueError("new offset")
        before = len(out)
        i += 1
        while i < len(lines) and not lines[i].startswith("@@ "):
            op, line = lines[i][0], lines[i][1:]
            i += 1
            if op not in " +-":
                raise ValueError("operation")
            if op != "+":
                if pos >= len(old) or old[pos] != line:
                    raise ValueError("context")
                pos += 1
            if op != "-":
                out.append(line)
        if pos - offset != count or len(out) - before != size:
            raise ValueError("length")
    return "".join(out + old[pos:])


def verify_candidate(
    task_dir: Path, candidate_code_or_patch: str, reps: int = 3, paired: bool = True
) -> Result:
    try:
        if paired is not True or type(reps) is not int or not 1 <= reps <= 20:
            raise ValueError("configuration")
        if {p.name for p in task_dir.iterdir()} != {".task", "test_public.py", "target.py"} or any(
            p.is_symlink() or not p.is_file() for p in task_dir.iterdir()
        ):
            raise ValueError("unexpected files")
        task = load_task((task_dir / ".task").read_text())
        root = PACK / task.task_id
        if (task_dir / "test_public.py").read_bytes() != (root / "test_public.py").read_bytes():
            raise ValueError("public drift")
        source = _source(candidate_code_or_patch, (root / "target.py").read_text())
        proc = subprocess.run(
            [sys.executable, "-IBS", str(PACK / "bench.py"), str(root), str(reps)],
            input=source,
            text=True,
            capture_output=True,
            timeout=6,
            check=True,
        )
        data = json.loads(proc.stdout)
        data["abba_ns"] = tuple(tuple(row) for row in data.get("abba_ns", []))
        return Result(**data)
    except (OSError, ValueError, TypeError, subprocess.SubprocessError):
        return Result(error="invalid submission or worker failure")
