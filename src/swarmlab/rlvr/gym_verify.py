"""Single-call Witness driver. Requires the isolated grader image, not a sandbox.

An unmeasured run deliberately lacks a metric. The signed observation is fail,
but the remote driver distinguishes a missing metric from a nonzero rejection.
"""

import argparse
import contextlib
import difflib
import importlib
import io
import json
import math
import os
import stat
import sys
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

from swarmlab.rlvr import gym_fleet
from swarmlab.rlvr.heldout_eval_packs import OSS, PACKS, GymTask, load_gym_tasks

EXIT_FAIL = 1
MAX_BYTES = 1 << 20
ALGO = "algo-opt-pack-v1"
CPU = "cpu-perf-regression-v1"


class Rejected(Exception):
    """Candidate fault. Never include grader details in output."""


def resolve(pid: str) -> GymTask:
    tasks = load_gym_tasks()
    # Fleet has no public ID or seed helpers at this revision. Share its exact encoding.
    problem_id = gym_fleet._problem_id  # pyright: ignore[reportPrivateUsage]
    registry = {problem_id(t.problem_id): t for t in tasks}
    if len(registry) != len(tasks):
        raise ValueError("ambiguous registry")
    return registry[pid]


def read_candidate(root: Path, name: str, limit: int) -> str:
    if not name or Path(name).name != name or name in {".", ".."}:
        raise Rejected
    path = root / name
    try:
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > limit:
            raise Rejected
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        try:
            stream = os.fdopen(fd, "rb")
        except BaseException:
            os.close(fd)
            raise
        with stream:
            current = os.fstat(fd)
            if (
                not stat.S_ISREG(current.st_mode)
                or current.st_nlink != 1
                or not os.path.samestat(info, current)
            ):
                raise Rejected
            data = stream.read(limit + 1)
            if len(data) > limit or len(data) != current.st_size or b"\0" in data:
                raise Rejected
            return data.decode("utf-8")
    except (FileNotFoundError, UnicodeDecodeError) as exc:
        raise Rejected from exc


def ticket_diff(task: GymTask, source: str) -> str:
    def lines(text: str) -> list[str]:
        # Git splits only at LF. Preserve CR and a missing final newline.
        *full, tail = text.split("\n")
        return [line + "\n" for line in full] + ([tail] if tail else [])

    diff = difflib.unified_diff(
        lines(task.source), lines(source), "a/" + task.filename, "b/" + task.filename
    )
    patch = "".join(
        line if line.endswith("\n") else line + "\n\\ No newline at end of file\n" for line in diff
    )
    if not patch or len(patch.encode()) > MAX_BYTES:
        raise Rejected
    return patch


def grade(
    task: GymTask, root: Path, replay_seeds: tuple[int, ...] | None = None
) -> dict[str, float]:
    pin = PACKS[task.pack]
    adapter = importlib.import_module(pin.adapter)
    verify = getattr(adapter, pin.verifier)
    source = read_candidate(
        root, task.filename, adapter.MAX_CANDIDATE_BYTES if task.pack == ALGO else MAX_BYTES
    )
    if task.pack == OSS:
        ticket = verify(task.name, ticket_diff(task, source), allow_held_out=task.held_out)
        if ticket.infra_error is not None:
            raise RuntimeError
        if ticket.passed is not True:
            raise Rejected
        return {"passed": 1}
    if task.pack not in (ALGO, CPU):
        raise ValueError("unsupported pack")
    # Adapters also accept patches. Never reinterpret checkout bytes as a second edit.
    if source.startswith(("diff --git ", "--- ")):
        raise Rejected
    with TemporaryDirectory(dir="/tmp") as tmp:
        dest = Path(tmp) / "task"
        adapter.materialize_task(task.name, dest, allow_held_out=task.held_out)
        if task.pack == ALGO:
            if replay_seeds is None:
                digest = gym_fleet._digest  # pyright: ignore[reportPrivateUsage]
                replay_seeds = tuple(int(digest([task.problem_id, i])[:15], 16) for i in range(18))
            if (
                len(replay_seeds) != 18
                or len(set(replay_seeds)) != 18
                or any(type(s) is not int or not 0 <= s < 2**63 for s in replay_seeds)
            ):
                raise ValueError("invalid seeds")
            run = partial(verify, dest, expected_task_id=task.name, allow_held_out=task.held_out)
            result = run(source, replay_seeds=replay_seeds)
            if result.conclusive is not True:
                raise RuntimeError
            if result.verdict == "fail":
                # Public tests report a failed worker launch like a wrong answer.
                probe = partial(run, reps=1, replay_seeds=replay_seeds[:2])
                if not result.error and result.public_passed is False:
                    again = probe(source)
                    if (
                        again.verdict != "fail"
                        or again.error
                        or again.public_passed is not False
                        or again.conclusive is not True
                    ):
                        raise RuntimeError
                if probe((dest / task.filename).read_text()).verdict != "pass":
                    raise RuntimeError
        else:
            result = verify(dest, source, reps=9, paired=True, expected_task_id=task.name)
            if result.infra_error is not None:
                raise RuntimeError
        if result.verdict != "pass" or result.improved is not True:
            raise Rejected
        speed = result.speedup
        if type(speed) is not float or not math.isfinite(speed) or speed <= 0:
            raise ValueError("invalid measurement")
        return {"speedup": speed}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("problem_id")
    parser.add_argument("--workspace", type=Path, default=Path("."))
    args = parser.parse_args(argv)
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            metrics = grade(resolve(args.problem_id), args.workspace)
    except Rejected:
        sys.stderr.write('{"error":"rejected"}\n')
        return EXIT_FAIL
    except Exception:
        sys.stdout.write('{"error":"inconclusive"}\n')
        return 0
    sys.stdout.write(json.dumps(metrics, separators=(",", ":"), allow_nan=False) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
