"""Tests for scripts/spec_lock.py problem lock verification."""

from __future__ import annotations

import importlib.util
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Protocol, cast

from swarmlab.adapters.flashprove import (
    build_flashprove_cpu_verifier_problem,
    render_problem_lock,
)
from swarmlab.contracts import MetricDirection, ProblemSpec, VerifierSpec

ROOT = Path(__file__).resolve().parents[1]


class _SpecLockModule(Protocol):
    check_all_problem_locks: Callable[[Path], list[str]]
    main: Callable[[list[str] | None], int]


def _load_spec_lock_module() -> _SpecLockModule:
    name = "swarmlab_test_spec_lock"
    existing = sys.modules.get(name)
    if existing is not None:
        return cast(_SpecLockModule, existing)
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "spec_lock.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return cast(_SpecLockModule, mod)


def test_checked_in_problem_locks_pass() -> None:
    mod = _load_spec_lock_module()
    assert mod.check_all_problem_locks(ROOT) == []
    assert mod.main(["--root", str(ROOT)]) == 0


def test_mutating_verifier_command_or_frozen_paths_fails_lock(tmp_path: Path) -> None:
    mod = _load_spec_lock_module()

    problem = ProblemSpec(
        problem_id="community-pack-demo",
        title="Community benchmark",
        description="Deterministic verification demo.",
        repo_url="https://example.invalid/community-pack",
        base_sha="a" * 40,
        allowed_paths=("src/**",),
        frozen_paths=("verifier/**", "tests/**"),
        verifier=VerifierSpec(
            command=("python3", "verifier/run.py"),
            timeout_seconds=30,
            metric_key="score",
            direction=MetricDirection.MAXIMIZE,
        ),
        baseline_metric=1.0,
    )
    spec_path = tmp_path / "problem.json"
    lock_path = tmp_path / "lock.json"
    spec_path.write_text(json.dumps(problem.model_dump(mode="json")), encoding="utf-8")
    lock_path.write_text(render_problem_lock(problem), encoding="utf-8")

    # Matching spec + lock passes.
    assert mod.main(["--spec", str(spec_path), "--lock", str(lock_path)]) == 0

    # Mutating verifier.command must fail lock verification.
    mutated_cmd = problem.model_copy(
        update={
            "verifier": problem.verifier.model_copy(update={"command": ("echo", '{"score": 999}')})
        }
    )
    cmd_spec = tmp_path / "mutated_cmd.json"
    cmd_spec.write_text(json.dumps(mutated_cmd.model_dump(mode="json")), encoding="utf-8")
    assert mod.main(["--spec", str(cmd_spec), "--lock", str(lock_path)]) == 1

    # Mutating frozen_paths must fail lock verification.
    mutated_frozen = problem.model_copy(update={"frozen_paths": ("tests/**",)})
    frozen_spec = tmp_path / "mutated_frozen.json"
    frozen_spec.write_text(json.dumps(mutated_frozen.model_dump(mode="json")), encoding="utf-8")
    assert mod.main(["--spec", str(frozen_spec), "--lock", str(lock_path)]) == 1


def test_directory_audit_catches_missing_duplicate_and_unknown_locks(tmp_path: Path) -> None:
    mod = _load_spec_lock_module()

    # 1. Valid community pack with sibling problem.json + lock.json passes.
    good_dir = tmp_path / "problems" / "good-pack"
    good_dir.mkdir(parents=True)
    fp = build_flashprove_cpu_verifier_problem(base_sha="b" * 40).model_copy(
        update={"problem_id": "good-pack"}
    )
    (good_dir / "problem.json").write_text(json.dumps(fp.model_dump(mode="json")), encoding="utf-8")
    (good_dir / "lock.json").write_text(render_problem_lock(fp), encoding="utf-8")
    assert mod.check_all_problem_locks(tmp_path) == []

    # 2. Pack directory missing lock.json fails closed.
    missing_dir = tmp_path / "problems" / "no-lock"
    missing_dir.mkdir()
    violations = mod.check_all_problem_locks(tmp_path)
    assert any("no-lock" in v and "missing" in v for v in violations)

    # 3. Duplicate JSON key in lock.json fails closed.
    (missing_dir / "lock.json").write_text(
        '{"kind": "swarmlab.problem_lock.v1", "kind": "dup"}',
        encoding="utf-8",
    )
    violations_dup = mod.check_all_problem_locks(tmp_path)
    assert any("no-lock" in v and "duplicate" in v for v in violations_dup)

    # 4. Unrecognized lock kind without sibling problem.json fails closed.
    (missing_dir / "lock.json").write_text('{"kind": "unknown.v1"}', encoding="utf-8")
    violations_unk = mod.check_all_problem_locks(tmp_path)
    assert any("no-lock" in v and "unrecognized" in v for v in violations_unk)
