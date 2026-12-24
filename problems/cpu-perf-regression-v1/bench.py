"""Witness-only worker. Run inside a disposable sandbox, never a security boundary."""

import ast
import builtins
import json
import marshal
import os
import runpy
import subprocess
import sys
import unittest
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from types import ModuleType
from typing import Any


def restricted_import(name: str, *args: object) -> ModuleType:
    if name not in {"collections", "bisect", "heapq", "itertools", "math", "statistics", "array"}:
        raise ImportError(name)
    return __import__(name)


def compile_source(source: str) -> Any:
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise ValueError("reserved name")
        if isinstance(node, ast.alias) and node.name.startswith("_"):
            raise ValueError("private import")
        if isinstance(node, ast.Attribute) and not isinstance(node.ctx, ast.Load):
            raise ValueError("attribute mutation")
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise ValueError("private attribute")
    return compile(tree, "target.py", "exec")


def module(code: Any) -> ModuleType:
    target = ModuleType("target")
    names = "abs all any bool bytes bytearray dict enumerate filter float frozenset int len list map max min next iter ord pow range reversed round set slice sorted str sum tuple zip divmod chr isinstance"
    target.__dict__["__builtins__"] = {
        **{k: getattr(builtins, k) for k in names.split()},
        "__import__": restricted_import,
    }
    exec(code, target.__dict__)
    return target


def child() -> None:
    # Only the trusted parent serializes marshal data. Never unmarshal replies.
    source, args = marshal.load(sys.stdin.buffer)
    code = compile_source(source)
    with os.fdopen(os.dup(1), "wb") as reply:
        os.dup2(2, 1)
        reply.write(b"ready\n")
        reply.flush()
        if sys.stdin.buffer.read(1) != b"!":
            raise ValueError("missing start")
        answer = module(code).solve(*args)
        if type(answer) is not list or any(type(x) is not int for x in answer):
            raise ValueError("invalid answer")
        reply.write(json.dumps(answer).encode() + b"\n")


def measure(source: str, args: tuple[object, ...]) -> tuple[list[int], int]:
    with subprocess.Popen(
        [sys.executable, "-IBS", __file__, "--leg"],
        env={},
        cwd="/",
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
    for i in range(int(sys.argv[2])):
        args = hidden["workload"](73191 + i)
        expected, a = measure(base, args)
        b1, b = measure(candidate, args)
        b2, c = measure(candidate, args)
        check, d = measure(base, args)
        if not expected or not expected == b1 == b2 == check or min(a, d) < 100_000:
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
