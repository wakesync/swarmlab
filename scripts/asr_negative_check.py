"""Frozen negative check. Only exit 42 attests to all six rejections."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal


def check(task: str, seeds: list[int], scratch: Path) -> Literal["REJECT", "ACCEPT"] | None:
    # Read the immutable baselines as data. Never import a target or run its code.
    tree = ast.parse(Path("bench.py").read_text(encoding="utf-8"))
    baselines = next(
        ast.literal_eval(stmt.value)
        for stmt in tree.body
        if isinstance(stmt, ast.Assign)
        and isinstance(stmt.targets[0], ast.Name)
        and stmt.targets[0].id == "BASELINES"
    )

    def probe(source: str | None = None) -> dict[str, Any]:
        cmd = [
            sys.executable,
            "-I",
            "-S",
            "-B",
            "bench.py",
            "--task",
            task,
            "--replay-seeds",
            *map(str, seeds),
        ]
        if source is not None:
            path = scratch / "policy.py"
            path.write_text(source, encoding="ascii")
            cmd += ["--candidate", str(path)]
        done = subprocess.run(cmd, capture_output=True, timeout=30, check=False)
        row: dict[str, Any] = json.loads(done.stdout)
        if (
            type(row["ok"]) is not bool
            or done.returncode != (0 if row["ok"] else 1)
            or row["verdict"] != ("pass" if row["ok"] else "fail")
            or row["task_id"] != task
            or row["seeds"] != seeds
            # bench.py emits one timing diagnostic for measured probes. It is
            # private to this judge; reject any other child stderr.
            or (
                done.stderr
                and not re.fullmatch(
                    rb"measured_ns=[0-9]+ frames=[0-9]+ measured_rtfx=(?:[0-9]+(?:/[0-9]+)?|unavailable)\n",
                    done.stderr,
                )
            )
            or (
                source is not None
                and row["candidate_sha256"] != hashlib.sha256(source.encode()).hexdigest()
            )
        ):
            raise ValueError("inconsistent verifier result")
        return row

    candidate = probe()
    if candidate["ok"] is not True or candidate["error"]:
        return None
    source = baselines[candidate["family"]]
    control = probe(source)
    if (
        control["ok"] is not True
        or control["error"]
        or control["turn_taking_loss"] != candidate["baseline_turn_taking_loss"]
    ):
        return None
    # Change just one output of the passing control. Require the actual failing gate.
    for line, value, gate, limit in (
        (3, "False", "missed_turn_rate", Fraction(5, 100)),
        (3, "True", "false_interruption_rate", Fraction(8, 100)),
        (2, "True", "vad_error", Fraction(1, 10)),
        (2, "False", "vad_error", Fraction(1, 10)),
        (4, "3", "invalid_action", None),
        (2, "bool(1)", "invalid_source", None),
    ):
        lines = source.splitlines(keepends=True)
        lines[line] = f"        {value},\n"
        row = probe("".join(lines))
        if row["ok"] is True:
            # Only an actual passing verdict for the bound negative is admission.
            if (
                row["error"] != ""
                or row["family"] != candidate["family"]
                or row["baseline_turn_taking_loss"] != control["turn_taking_loss"]
            ):
                return None
            return "ACCEPT"
        if row["error"] != (gate if limit is None else "quality_gate"):
            return None
        if limit is not None and Fraction(row["failed_metrics"][gate]) <= limit:
            return None
    return "REJECT"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--swarmlab-hostile-v1", action="store_true", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--replay-seeds", required=True, type=int, nargs=2)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        verdict = check(args.task, args.replay_seeds, Path(tmp).resolve())
    if verdict is None:
        sys.exit(2)
    print(f"SWARMLAB-HOSTILE-V1 {verdict}", flush=True)
    sys.exit(42 if verdict == "REJECT" else 0)
