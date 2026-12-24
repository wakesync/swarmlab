"""Witness-only worker for algo-opt-pack-v1. Run inside a disposable sandbox only."""

import ast
import builtins
import contextlib
import ctypes
import json
import marshal
import math
import os
import resource
import signal
import sys
from types import FunctionType, ModuleType, SimpleNamespace
from typing import Any

MAX_CANDIDATE_BYTES = 65_536
MAX_REPLY_BYTES = 4_000_000
DEFAULT_LEG_TIMEOUT_S = 10.0
DEFAULT_MEMORY_LIMIT_BYTES = 1024 * 1024 * 1024
_PR_SET_PDEATHSIG = 1
_PR_SET_NO_NEW_PRIVS = 38


class FrozenNamespace(SimpleNamespace):
    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError(name)

    def __delattr__(self, name: str) -> None:
        raise AttributeError(name)


EXPORTS = {
    "collections": "Counter defaultdict deque OrderedDict",
    "bisect": "bisect bisect_left bisect_right insort insort_left insort_right",
    "heapq": "heapify heappush heappop heappushpop heapreplace merge nlargest nsmallest",
    "itertools": (
        "accumulate chain combinations compress count cycle dropwhile filterfalse "
        "groupby islice pairwise permutations product repeat starmap takewhile tee zip_longest"
    ),
    "math": (
        "ceil floor trunc sqrt isqrt fabs gcd lcm exp log log2 log10 pow prod fsum "
        "factorial comb perm sin cos tan hypot isfinite isnan isinf isclose copysign "
        "fmod dist pi e inf nan tau"
    ),
    "statistics": (
        "mean fmean median median_low median_high mode multimode variance pvariance "
        "stdev pstdev quantiles"
    ),
    "array": "array",
    "functools": "reduce partial cache lru_cache cmp_to_key",
}
FRAME_ATTRIBUTES = frozenset(
    [
        "gi_frame",
        "gi_code",
        "gi_yieldfrom",
        "cr_frame",
        "cr_code",
        "cr_await",
        "ag_frame",
        "ag_code",
        "ag_await",
        "f_back",
        "f_globals",
        "f_builtins",
        "f_locals",
        "f_trace",
        "tb_frame",
        "tb_next",
        "f_code",
    ]
)


def _set_rlimit(res: int, soft: int, hard: int) -> None:
    cur_soft, cur_hard = resource.getrlimit(res)
    if cur_hard != resource.RLIM_INFINITY:
        hard = min(hard, cur_hard)
    if cur_soft != resource.RLIM_INFINITY:
        soft = min(soft, cur_soft)
    soft = min(soft, hard)
    resource.setrlimit(res, (soft, hard))


def _kill_process_group(pid: int) -> None:
    with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
        os.killpg(pid, signal.SIGKILL)


def confine(cpu_limit_s: int = 10) -> None:
    sys.path.clear()
    os.environ.clear()
    if sys.platform == "linux":
        # PR_SET_NO_NEW_PRIVS. Existing pipes survive a zero descriptor limit.
        if ctypes.CDLL(None).prctl(_PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
            raise RuntimeError("no_new_privs failed")
    _set_rlimit(resource.RLIMIT_FSIZE, 0, 0)
    _set_rlimit(resource.RLIMIT_NOFILE, 0, 0)
    _set_rlimit(resource.RLIMIT_CPU, cpu_limit_s, cpu_limit_s)
    _set_rlimit(resource.RLIMIT_AS, DEFAULT_MEMORY_LIMIT_BYTES, DEFAULT_MEMORY_LIMIT_BYTES)
    abort = os._exit

    def audit(event: str, args: tuple[object, ...]) -> None:
        if event in {"open", "import", "compile", "exec"} or event.startswith(
            ("os.", "subprocess.", "socket.", "ctypes.", "shutil.", "tempfile.")
        ):
            abort(99)

    sys.addaudithook(audit)


def compile_source(source: str) -> Any:
    if len(source.encode("utf-8")) > MAX_CANDIDATE_BYTES:
        raise ValueError("candidate too large")
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise ValueError("reserved name")
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and (
            node.name.startswith("__")
        ):
            raise ValueError("reserved name")
        if isinstance(node, ast.arg) and node.arg.startswith("__"):
            raise ValueError("reserved name")
        if isinstance(node, (ast.Global, ast.Nonlocal)) and any(
            name.startswith("__") for name in node.names
        ):
            raise ValueError("reserved name")
        if isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)) and (
            node.name is not None and node.name.startswith("__")
        ):
            raise ValueError("reserved name")
        if isinstance(node, ast.MatchMapping) and (
            node.rest is not None and node.rest.startswith("__")
        ):
            raise ValueError("reserved name")
        if isinstance(node, ast.keyword) and node.arg is not None and node.arg.startswith("__"):
            raise ValueError("reserved name")
        if isinstance(node, (ast.TypeVar, ast.ParamSpec, ast.TypeVarTuple)) and (
            node.name.startswith("__")
        ):
            raise ValueError("reserved name")
        if isinstance(node, ast.alias):
            if any(part.startswith("_") for part in node.name.split(".")):
                raise ValueError("private import")
            if node.asname is not None and node.asname.startswith("__"):
                raise ValueError("reserved name")
        if isinstance(node, ast.ImportFrom) and (
            node.level > 0
            or (
                node.module is not None
                and any(part.startswith("_") for part in node.module.split("."))
            )
        ):
            raise ValueError("private import")
        if isinstance(node, ast.Attribute) and not isinstance(node.ctx, ast.Load):
            raise ValueError("attribute mutation")
        if isinstance(node, ast.Attribute) and (
            node.attr.startswith("_") or node.attr in FRAME_ATTRIBUTES
        ):
            raise ValueError("private attribute")
        if isinstance(node, ast.MatchClass) and any(
            attr.startswith("_") or attr in FRAME_ATTRIBUTES for attr in node.kwd_attrs
        ):
            raise ValueError("private attribute")
    return compile(tree, "target.py", "exec")


def _requested_exports(source: str) -> set[str]:
    tree = ast.parse(source)
    wanted: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in EXPORTS:
                    wanted.add(alias.name)
        elif (
            isinstance(node, ast.ImportFrom)
            and node.level == 0
            and node.module
            and node.module in EXPORTS
        ):
            wanted.add(node.module)
    return wanted


def _build_proxies(names: set[str]) -> dict[str, FrozenNamespace]:
    return {
        name: FrozenNamespace(
            **{key: getattr(__import__(name), key) for key in EXPORTS[name].split()}
        )
        for name in names
        if name in EXPORTS
    }


def module(code: Any, proxies: dict[str, FrozenNamespace]) -> ModuleType:
    def _restricted_import(
        name: str,
        _globals: object = None,
        _locals: object = None,
        _fromlist: object = (),
        level: int = 0,
    ) -> FrozenNamespace:
        if level != 0 or name not in proxies:
            raise ImportError(name)
        return proxies[name]

    restricted_import = FunctionType(
        _restricted_import.__code__,
        {"ImportError": ImportError},
        "__import__",
        _restricted_import.__defaults__,
        _restricted_import.__closure__,
    )

    target = ModuleType("target")
    names = (
        "print abs all any bin bool bytes bytearray dict divmod enumerate filter float "
        "frozenset hex int isinstance iter len list map max min next ord pow range "
        "reversed round set slice sorted str sum tuple zip chr "
        "IndexError KeyError OverflowError StopIteration TypeError ValueError ZeroDivisionError"
    )
    target.__dict__["__builtins__"] = {
        **{k: getattr(builtins, k) for k in names.split()},
        "__import__": restricted_import,
    }
    # Run precompiled module code without allowing any exec audit event.
    FunctionType(code, target.__dict__)()
    return target


def child() -> None:
    if sys.platform == "linux":
        # Ensure kernel kills this leg immediately if the parent dies unexpectedly.
        ctypes.CDLL(None).prctl(_PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0)
        if os.getppid() == 1:
            os._exit(98)
    cpu_limit_s = 10
    if len(sys.argv) >= 3:
        cpu_limit_s = max(2, min(60, int(sys.argv[2])))
    # Only the trusted parent serializes marshal data. Never unmarshal replies.
    source, args = marshal.load(sys.stdin.buffer)
    code = compile_source(source)
    proxies = _build_proxies(_requested_exports(source))
    with os.fdopen(os.dup(1), "wb") as reply:
        os.dup2(2, 1)
        confine(cpu_limit_s)
        reply.write(b"ready\n")
        reply.flush()
        if sys.stdin.buffer.read(1) != b"!":
            raise ValueError("missing start")
        answer = module(code, proxies).solve(*args)
        if type(answer) is not list or any(type(x) is not int for x in answer):
            raise ValueError("invalid answer")
        reply.write(json.dumps(answer).encode() + b"\n")


def _read_line_with_deadline(fd: int, buf: bytearray, deadline: float, max_bytes: int) -> bytes:
    import selectors
    from time import monotonic

    with selectors.DefaultSelector() as sel:
        sel.register(fd, selectors.EVENT_READ)
        while True:
            nl = buf.find(b"\n")
            if nl != -1:
                line = bytes(buf[: nl + 1])
                del buf[: nl + 1]
                return line
            if len(buf) >= max_bytes:
                raise ValueError("leg output too large")
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise TimeoutError("leg timeout")
            if not sel.select(remaining):
                raise TimeoutError("leg timeout")
            chunk = os.read(fd, min(65_536, max_bytes - len(buf)))
            if not chunk:
                raise ValueError("leg eof")
            buf.extend(chunk)


def measure(
    source: str,
    args: tuple[object, ...],
    *,
    leg_timeout_s: float = DEFAULT_LEG_TIMEOUT_S,
) -> tuple[list[int], int]:
    import tempfile

    with tempfile.TemporaryDirectory() as directory:
        os.chmod(directory, 0o500)
        return measure_in(directory, source, args, leg_timeout_s=leg_timeout_s)


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        written = os.write(fd, view)
        if written <= 0:
            raise ValueError("leg write failed")
        view = view[written:]


def measure_in(
    directory: str,
    source: str,
    args: tuple[object, ...],
    *,
    leg_timeout_s: float = DEFAULT_LEG_TIMEOUT_S,
) -> tuple[list[int], int]:
    import subprocess
    from time import monotonic, perf_counter_ns

    cpu_limit_s = max(2, min(60, math.ceil(leg_timeout_s) + 1))
    payload = marshal.dumps((source, args))
    with subprocess.Popen(
        [sys.executable, "-IBS", __file__, "--leg", str(cpu_limit_s)],
        env={},
        cwd=directory,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        bufsize=0,
        start_new_session=True,
    ) as proc:
        assert proc.stdin and proc.stdout
        in_fd = proc.stdin.fileno()
        out_fd = proc.stdout.fileno()
        buf = bytearray()
        try:
            startup_deadline = monotonic() + min(leg_timeout_s, 10.0)
            _write_all(in_fd, payload)
            if _read_line_with_deadline(out_fd, buf, startup_deadline, 64) != b"ready\n":
                raise ValueError("leg startup")
            start = perf_counter_ns()
            exec_deadline = monotonic() + leg_timeout_s
            _write_all(in_fd, b"!")
            raw = _read_line_with_deadline(out_fd, buf, exec_deadline, MAX_REPLY_BYTES)
            elapsed = perf_counter_ns() - start
            remaining = max(0.2, exec_deadline - monotonic())
            if (
                not raw.endswith(b"\n")
                or buf
                or proc.wait(timeout=remaining) != 0
                or os.read(out_fd, 1)
                or elapsed <= 0
            ):
                raise ValueError("leg failure")
        finally:
            _kill_process_group(proc.pid)
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=2)
    output = json.loads(raw)
    if type(output) is not list or any(type(x) is not int for x in output):
        raise ValueError("invalid output")
    return output, elapsed


def solve_tree(source: str) -> str:
    return ast.dump(
        next(
            n
            for n in ast.parse(source).body
            if isinstance(n, ast.FunctionDef) and n.name == "solve"
        )
    )


def _parse_replay_seeds(raw: str, expected_count: int) -> list[int]:
    if not raw:
        raise ValueError("empty seeds")
    parts = raw.split(",")
    if len(parts) != expected_count:
        raise ValueError("seed count mismatch")
    seeds: list[int] = []
    seen: set[int] = set()
    limit = 1 << 63
    for part in parts:
        seed = int(part)
        if not 0 <= seed < limit or seed in seen:
            raise ValueError("invalid seed")
        seen.add(seed)
        seeds.append(seed)
    return seeds


def run(report: dict[str, Any]) -> None:
    import argparse
    import runpy
    import secrets
    import unittest
    from pathlib import Path
    from statistics import median

    def _on_term(_signum: int, _frame: Any) -> None:
        raise TimeoutError("terminated")

    signal.signal(signal.SIGTERM, _on_term)

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("root")
    parser.add_argument("reps", type=int)
    parser.add_argument("--seeds", default=None)
    parser.add_argument("--leg-timeout", type=float, default=DEFAULT_LEG_TIMEOUT_S)
    cli = parser.parse_args(sys.argv[1:])

    reps = cli.reps
    leg_timeout_s = cli.leg_timeout
    if reps < 1 or reps > 20 or not math.isfinite(leg_timeout_s) or leg_timeout_s <= 0:
        raise ValueError("invalid cli args")
    replay_seeds: list[int] | None = (
        _parse_replay_seeds(cli.seeds, 2 * reps) if cli.seeds is not None else None
    )

    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    root = Path(cli.root)
    base = (root / "target.py").read_text(encoding="utf-8")
    candidate = sys.stdin.read(MAX_CANDIDATE_BYTES + 1)
    if len(candidate.encode("utf-8")) > MAX_CANDIDATE_BYTES:
        raise ValueError("candidate too large")
    proxy = ModuleType("target")
    proxy.solve = lambda *args: measure(candidate, args, leg_timeout_s=leg_timeout_s)[0]  # type: ignore[attr-defined]
    sys.modules["target"] = proxy
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(
        runpy.run_path(str(root / "test_public.py"))["Public"]
    )
    result = unittest.TestResult()
    suite.run(result)
    if not result.wasSuccessful() or result.testsRun < 2 or result.skipped:
        return
    report["public_passed"] = True
    hidden = runpy.run_path(str(root / "hidden_tests.py"))
    for args in hidden["cases"]():
        if (
            measure(base, args, leg_timeout_s=leg_timeout_s)[0]
            != measure(candidate, args, leg_timeout_s=leg_timeout_s)[0]
        ):
            return
    report["hidden_passed"] = True
    ratios: list[float] = []
    samples: list[tuple[int, ...]] = []
    recorded_seeds: list[int] = []
    used: set[int] = set()
    seed_iter = iter(replay_seeds) if replay_seeds is not None else None

    def next_workload() -> Any:
        if seed_iter is not None:
            seed = next(seed_iter)
        else:
            seed = secrets.randbits(63)
            while seed in used:
                seed = secrets.randbits(63)
        used.add(seed)
        recorded_seeds.append(seed)
        return hidden["workload"](seed)

    for _ in range(reps):
        args = next_workload()
        expected, a = measure(base, args, leg_timeout_s=leg_timeout_s)
        b1, b = measure(candidate, args, leg_timeout_s=leg_timeout_s)
        args = next_workload()
        b2, c = measure(candidate, args, leg_timeout_s=leg_timeout_s)
        check, d = measure(base, args, leg_timeout_s=leg_timeout_s)
        if not expected or not check or expected != b1 or b2 != check or min(a, d) < 100_000:
            return
        samples.append((a, b, c, d))
        ratios.append((a + d) / (b + c))
    speedup = median(ratios)
    report.update(
        verdict="pass",
        abba_ns=samples,
        seeds=recorded_seeds,
        speedup=speedup,
        improved=speedup >= 1.15
        and sorted(ratios)[(len(ratios) - 1) // 4] > 1.05
        and solve_tree(base) != solve_tree(candidate),
    )


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "--leg":
        child()
        sys.exit(0)
    report: dict[str, Any] = dict(
        verdict="fail",
        public_passed=False,
        hidden_passed=False,
        improved=False,
        abba_ns=[],
        seeds=[],
        speedup=None,
        error="",
    )
    try:
        run(report)
    except Exception:
        report["error"] = "worker failure"
    sys.stdout.write(json.dumps(report))
