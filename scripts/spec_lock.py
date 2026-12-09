#!/usr/bin/env python3
"""Verify problem-pack lock files under ``problems/*/lock.json`` (fail-closed).

Prevents silent edits to frozen verifier commands, allowed/frozen path scopes,
optimization directions, baselines, or benchmark task manifests without an
explicit lock update signed off in PR review.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import cast

from pydantic import ValidationError

from swarmlab.adapters.flashprove import (
    LOCK_KIND,
    FlashProveAdapterError,
    build_flashprove_cpu_verifier_problem,
    verify_problem_lock,
)
from swarmlab.contracts import ProblemSpec

ROOT = Path(__file__).resolve().parent.parent
MAX_JSON_BYTES = 1024 * 1024
_SYNTHETIC_SHA = "0" * 40


def _unique_object_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON key")
    return result


def _load_json_dict(path: Path, label: str) -> dict[str, object]:
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise ValueError(f"cannot read {label} {path}: {exc}") from exc
    if len(raw) > MAX_JSON_BYTES:
        raise ValueError(f"{label} exceeds {MAX_JSON_BYTES} bytes: {path}")
    try:
        parsed: object = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_object_pairs)
    except (UnicodeDecodeError, ValueError) as exc:
        raise ValueError(f"malformed {label} {path}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"{label} must be a JSON object: {path}")
    return cast(dict[str, object], parsed)


def _verify_flashprove_lock(lock_path: Path) -> None:
    problem = build_flashprove_cpu_verifier_problem(base_sha=_SYNTHETIC_SHA)
    verify_problem_lock(problem, lock_path)


def _verify_dafny_pack_lock(lock_path: Path) -> None:
    try:
        mod = importlib.import_module("swarmlab.adapters.dafny_bench")
    except ModuleNotFoundError as exc:
        raise ValueError(
            f"dafny-repair-mini lock present at {lock_path}, but adapter module is missing"
        ) from exc
    loader = cast(Callable[[Path], object], mod.load_dafny_pack_lock)
    verifier = cast(Callable[[object], None], mod.verify_dafny_pack_lock)
    lock_obj = loader(lock_path)
    verifier(lock_obj)


def verify_spec_against_lock(spec_path: Path, lock_path: Path) -> None:
    """Verify an arbitrary ProblemSpec JSON file against a ``swarmlab.problem_lock.v1`` lock."""
    raw_spec = _load_json_dict(spec_path, "ProblemSpec")
    try:
        problem = ProblemSpec.model_validate(raw_spec)
    except ValidationError as exc:
        raise ValueError(f"invalid ProblemSpec {spec_path}: {exc}") from exc
    verify_problem_lock(problem, lock_path)


def verify_lock_file(lock_path: Path, *, root: Path = ROOT) -> str | None:
    """Return None if ``lock_path`` verifies cleanly, else an error message."""
    rel = (
        lock_path.relative_to(root).as_posix() if lock_path.is_relative_to(root) else str(lock_path)
    )
    try:
        payload = _load_json_dict(lock_path, "lock file")
    except ValueError as exc:
        return f"{rel}: {exc}"

    kind = payload.get("kind")
    pack_id = payload.get("pack_id")
    problem_id = payload.get("problem_id")

    try:
        if kind == LOCK_KIND and problem_id == "flashprove-cpu-verifier":
            _verify_flashprove_lock(lock_path)
            return None
        if pack_id == "dafny-repair-mini":
            _verify_dafny_pack_lock(lock_path)
            return None

        # Community problem packs may colocate a problem.json beside lock.json.
        sibling_spec = lock_path.parent / "problem.json"
        if kind == LOCK_KIND and sibling_spec.is_file():
            verify_spec_against_lock(sibling_spec, lock_path)
            return None

        return (
            f"{rel}: unrecognized problem lock (kind={kind!r}, problem_id={problem_id!r}, "
            f"pack_id={pack_id!r}) and no sibling problem.json"
        )
    except (FlashProveAdapterError, ValueError) as exc:
        return f"{rel}: {exc}"


def check_all_problem_locks(root: Path = ROOT) -> list[str]:
    """Audit every problem directory under ``root/problems/`` fail-closed."""
    problems_dir = root / "problems"
    if not problems_dir.is_dir():
        return []

    violations: list[str] = []
    pack_dirs = sorted(
        p for p in problems_dir.iterdir() if p.is_dir() and not p.name.startswith(".")
    )
    for pack_dir in pack_dirs:
        lock_path = pack_dir / "lock.json"
        if not lock_path.is_file():
            violations.append(
                f"{pack_dir.relative_to(root).as_posix()}: missing required lock.json"
            )
            continue
        error = verify_lock_file(lock_path, root=root)
        if error is not None:
            violations.append(error)
    return violations


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify SwarmLab problem lock files.")
    parser.add_argument("--root", default=str(ROOT), help="Repository root directory.")
    parser.add_argument("--spec", help="Optional ProblemSpec JSON to verify against --lock.")
    parser.add_argument("--lock", help="Optional lock.json paired with --spec.")
    args = parser.parse_args(argv)

    if args.spec or args.lock:
        if not (args.spec and args.lock):
            print("error: --spec and --lock must be provided together", file=sys.stderr)
            return 2
        try:
            verify_spec_against_lock(Path(args.spec), Path(args.lock))
        except (FlashProveAdapterError, ValueError) as exc:
            print(f"lock verification failed: {exc}", file=sys.stderr)
            return 1
        return 0

    violations = check_all_problem_locks(Path(args.root).resolve())
    for violation in violations:
        print(violation, file=sys.stderr)
    return int(bool(violations))


if __name__ == "__main__":
    raise SystemExit(main())
