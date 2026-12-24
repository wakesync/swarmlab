"""Witness-only worker. Run inside a disposable sandbox, never a security boundary."""

import ast
import builtins
import ctypes
import json
import marshal
import os
import resource
import runpy
import secrets
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from types import FunctionType, ModuleType, SimpleNamespace
from typing import Any


class FrozenNamespace(SimpleNamespace):
    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError(name)

    def __delattr__(self, name: str) -> None:
        raise AttributeError(name)


EXPORTS = {
    "collections": "Counter defaultdict deque OrderedDict",
    "bisect": "bisect bisect_left bisect_right insort insort_left insort_right",
    "heapq": "heapify heappush heappop heappushpop heapreplace merge nlargest nsmallest",
    "itertools": "accumulate chain combinations compress count cycle dropwhile filterfalse groupby islice pairwise permutations product repeat starmap takewhile tee zip_longest",
    "math": "ceil floor trunc sqrt isqrt fabs gcd lcm exp log log2 log10 pow prod fsum factorial comb perm sin cos tan hypot isfinite isnan isinf isclose copysign fmod dist pi e inf nan tau",
    "statistics": "mean fmean median median_low median_high mode multimode variance pvariance stdev pstdev quantiles",
    "array": "array",
    "functools": "reduce partial cache lru_cache cmp_to_key",
}
PROXIES = {
    name: FrozenNamespace(**{key: getattr(__import__(name), key) for key in keys.split()})
    for name, keys in EXPORTS.items()
}
FRAME_ATTRIBUTES = frozenset(
    [
        "gi_frame",
        "cr_frame",
        "ag_frame",
        "f_back",
        "f_globals",
        "f_builtins",
        "f_locals",
        "tb_frame",
        "tb_next",
        "f_code",
    ]
)


def restricted_import(name: str, *args: object) -> FrozenNamespace:
    if name not in PROXIES:
        raise ImportError(name)
    return PROXIES[name]


def confine() -> None:
    sys.path.clear()
    os.environ.clear()
    if sys.platform == "linux":
        # PR_SET_NO_NEW_PRIVS. Existing pipes survive a zero descriptor limit.
        if ctypes.CDLL(None).prctl(38, 1, 0, 0, 0) != 0:
            raise RuntimeError("no_new_privs failed")
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    resource.setrlimit(resource.RLIMIT_NOFILE, (0, 0))
    abort = os._exit

    def audit(event: str, args: tuple[object, ...]) -> None:
        if event in {"open", "import", "compile", "exec"} or event.startswith(
            ("os.", "subprocess.", "socket.", "ctypes.", "shutil.", "tempfile.")
        ):
            abort(99)

    sys.addaudithook(audit)


def compile_source(source: str) -> Any:
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise ValueError("reserved name")
        if isinstance(node, ast.alias) and node.name.startswith("_"):
            raise ValueError("private import")
        if isinstance(node, ast.Attribute) and not isinstance(node.ctx, ast.Load):
            raise ValueError("attribute mutation")
        if isinstance(node, ast.Attribute) and (
            node.attr.startswith("_") or node.attr in FRAME_ATTRIBUTES
        ):
            raise ValueError("private attribute")
    return compile(tree, "target.py", "exec")


def module(code: Any) -> ModuleType:
    target = ModuleType("target")
    names = "print abs all any bool bytes bytearray dict enumerate filter float frozenset int len list map max min next iter ord pow range reversed round set slice sorted str sum tuple zip divmod chr isinstance"
    target.__dict__["__builtins__"] = {
        **{k: getattr(builtins, k) for k in names.split()},
        "__import__": restricted_import,
    }
    # Run precompiled module code without allowing any exec audit event.
    FunctionType(code, target.__dict__)()
    return target


def child() -> None:
    # Only the trusted parent serializes marshal data. Never unmarshal replies.
    source, args = marshal.load(sys.stdin.buffer)
    code = compile_source(source)
    with os.fdopen(os.dup(1), "wb") as reply:
        os.dup2(2, 1)
        confine()
        reply.write(b"ready\n")
        reply.flush()
        if sys.stdin.buffer.read(1) != b"!":
            raise ValueError("missing start")
        answer = module(code).solve(*args)
        if type(answer) is not list or any(type(x) is not int for x in answer):
            raise ValueError("invalid answer")
        reply.write(json.dumps(answer).encode() + b"\n")


def measure(source: str, args: tuple[object, ...]) -> tuple[list[int], int]:
    with tempfile.TemporaryDirectory() as directory:
        os.chmod(directory, 0o500)
        return measure_in(directory, source, args)


def measure_in(directory: str, source: str, args: tuple[object, ...]) -> tuple[list[int], int]:
    with subprocess.Popen(
        [sys.executable, "-IBS", __file__, "--leg"],
        env={},
        cwd=directory,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    ) as proc:
        assert proc.stdin and proc.stdout
        try:
            marshal.dump((source, args), proc.stdin)
            proc.stdin.flush()
            if proc.stdout.readline() != b"ready\n":
                raise ValueError("leg startup")
            start = perf_counter_ns()
            proc.stdin.write(b"!")
            proc.stdin.flush()
            raw = proc.stdout.readline(4_000_000)
            elapsed = perf_counter_ns() - start
            if not raw.endswith(b"\n") or proc.stdout.read(1) or proc.wait() or elapsed <= 0:
                raise ValueError("leg failure")
        finally:
            if proc.poll() is None:
                proc.kill()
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


def run(report: dict[str, Any]) -> None:
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    root = Path(sys.argv[1])
    base = (root / "target.py").read_text()
    candidate = sys.stdin.read()
    proxy = ModuleType("target")
    proxy.solve = lambda *args: measure(candidate, args)[0]
    sys.modules["target"] = proxy
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(
        runpy.run_path(str(root / "test_public.py"))["Public"]
    )
    result = unittest.TestResult()
    suite.run(result)
    if not result.wasSuccessful() or result.testsRun != 2 or result.skipped:
        return
    report["public_passed"] = True
    hidden = runpy.run_path(str(root / "hidden_tests.py"))
    for args in hidden["cases"]():
        if measure(base, args)[0] != measure(candidate, args)[0]:
            return
    report["hidden_passed"] = True
    ratios: list[float] = []
    samples: list[tuple[int, ...]] = []
    used: set[int] = set()

    def fresh_workload() -> Any:
        seed = secrets.randbits(63)
        while seed in used:
            seed = secrets.randbits(63)
        used.add(seed)
        return hidden["workload"](seed)

    for _ in range(int(sys.argv[2])):
        args = fresh_workload()
        expected, a = measure(base, args)
        b1, b = measure(candidate, args)
        args = fresh_workload()
        b2, c = measure(candidate, args)
        check, d = measure(base, args)
        if not expected or not check or expected != b1 or b2 != check or min(a, d) < 100_000:
            return
        samples.append((a, b, c, d))
        ratios.append((a + d) / (b + c))
    speedup = median(ratios)
    report.update(
        verdict="pass",
        abba_ns=samples,
        speedup=speedup,
        improved=speedup >= 1.15
        and sorted(ratios)[(len(ratios) - 1) // 4] > 1.05
        and solve_tree(base) != solve_tree(candidate),
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["--leg"]:
        child()
        sys.exit(0)
    report: dict[str, Any] = dict(
        verdict="fail",
        public_passed=False,
        hidden_passed=False,
        improved=False,
        abba_ns=[],
        speedup=None,
        error="",
    )
    try:
        run(report)
    except Exception:
        report["error"] = "worker failure"
    sys.stdout.write(json.dumps(report))
