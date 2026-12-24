"""Witness-only worker. Run inside a disposable sandbox, never a security boundary."""

import ast
import builtins
import json
import os
import runpy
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


def measure(code: Any, args: tuple[object, ...]) -> tuple[list[int], int]:
    # A fresh module per leg prevents reusing prior answers. Charge module setup too.
    start = perf_counter_ns()
    output: list[int] = module(code).solve(*args)
    elapsed = perf_counter_ns() - start
    if type(output) is not list or not all(type(v) is int for v in output) or elapsed <= 0:
        raise ValueError("invalid result")
    return output, elapsed


def run(report: dict[str, Any]) -> None:
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    root = Path(sys.argv[1])
    base = compile_source((root / "target.py").read_text())
    candidate = compile_source(sys.stdin.read())
    sys.modules["target"] = module(candidate)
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
        improved=speedup >= 1.10 and base != candidate,
    )


if __name__ == "__main__":
    report: dict[str, Any] = dict(verdict="fail")
    try:
        run(report)
    except Exception:
        report["error"] = "worker failure"
    sys.stdout.write(json.dumps(report))
