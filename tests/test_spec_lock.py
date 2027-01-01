"""Tests for scripts/spec_lock.py problem lock verification."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Protocol, cast

from swarmlab.adapters import oss_ticket_pack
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
    prev = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    finally:
        sys.dont_write_bytecode = prev
    return cast(_SpecLockModule, mod)


def test_checked_in_problem_locks_pass() -> None:
    mod = _load_spec_lock_module()
    assert mod.check_all_problem_locks(ROOT) == []
    assert mod.main(["--root", str(ROOT)]) == 0


def test_oss_ticket_fixture_and_lock_cannot_change_together(tmp_path: Path) -> None:
    mod = _load_spec_lock_module()
    shutil.copytree(ROOT / "problems", tmp_path / "problems")
    pack = tmp_path / "problems/oss-ticket-pack-v1"
    lock_path = pack / "lock.json"
    original = lock_path.read_bytes()
    assert hashlib.sha256(original).hexdigest() == oss_ticket_pack.LOCK_SHA256
    assert mod.check_all_problem_locks(tmp_path) == []

    # Same JSON value, other bytes.
    lock_path.write_bytes(original + b"\n")
    drift = ["problems/oss-ticket-pack-v1/lock.json: OSS ticket lock drift"]
    assert mod.check_all_problem_locks(tmp_path) == drift

    # A held-out fixture changes and the lock is regenerated to match it.
    name = "ledger/cases.json"
    fixture = pack / name
    fixture.write_bytes(fixture.read_bytes() + b"\n")
    lock = json.loads(original)
    lock["sha256"][name] = hashlib.sha256(fixture.read_bytes()).hexdigest()
    lock_path.write_text(json.dumps(lock), encoding="utf-8")
    assert mod.check_all_problem_locks(tmp_path) == drift

    # The pin does not replace the fixture check.
    lock_path.write_bytes(original)
    assert mod.check_all_problem_locks(tmp_path) == [
        "problems/oss-ticket-pack-v1/lock.json: OSS ticket fixtures differ from lock.json"
    ]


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


def test_pinned_registry_blocks_downgrade_deletion_symlinks_and_hidden_entries(
    tmp_path: Path,
) -> None:
    mod = _load_spec_lock_module()

    # Copy valid repo problems/ tree into tmp_path.
    work = tmp_path / "repo"
    shutil.copytree(ROOT / "problems", work / "problems")
    assert mod.check_all_problem_locks(work) == []

    # B1a: Replacing dafny-repair-mini lock with self-attesting problem.json + problem_lock fails.
    forged_problem = build_flashprove_cpu_verifier_problem(base_sha="b" * 40).model_copy(
        update={"problem_id": "forged-dafny-bypass"}
    )
    dafny_dir = work / "problems" / "dafny-repair-mini"
    saved_dafny_lock = (dafny_dir / "lock.json").read_text(encoding="utf-8")
    (dafny_dir / "problem.json").write_text(
        json.dumps(forged_problem.model_dump(mode="json")), encoding="utf-8"
    )
    (dafny_dir / "lock.json").write_text(render_problem_lock(forged_problem), encoding="utf-8")
    violations = mod.check_all_problem_locks(work)
    assert any("dafny-repair-mini" in v for v in violations)
    (dafny_dir / "problem.json").unlink()
    (dafny_dir / "lock.json").write_text(saved_dafny_lock, encoding="utf-8")
    assert mod.check_all_problem_locks(work) == []

    # B1a2: Replacing lean4-proof-mini lock with self-attesting problem.json + problem_lock fails.
    lean4_dir = work / "problems" / "lean4-proof-mini"
    saved_lean4_lock = (lean4_dir / "lock.json").read_text(encoding="utf-8")
    (lean4_dir / "problem.json").write_text(
        json.dumps(forged_problem.model_dump(mode="json")), encoding="utf-8"
    )
    (lean4_dir / "lock.json").write_text(render_problem_lock(forged_problem), encoding="utf-8")
    violations_lean4 = mod.check_all_problem_locks(work)
    assert any("lean4-proof-mini" in v for v in violations_lean4)
    (lean4_dir / "problem.json").unlink()
    (lean4_dir / "lock.json").write_text(saved_lean4_lock, encoding="utf-8")
    assert mod.check_all_problem_locks(work) == []

    # B1b: Replacing flashprove lock with altered problem_id + sibling problem.json fails.
    fp_dir = work / "problems" / "flashprove"
    saved_fp_lock = (fp_dir / "lock.json").read_text(encoding="utf-8")
    forged_fp = build_flashprove_cpu_verifier_problem(base_sha="c" * 40).model_copy(
        update={
            "problem_id": "flashprove-cpu-verifier-v2",
            "verifier": VerifierSpec(
                command=("python3", "-c", "print('{\"verify_ms\": 0.001}')"),
                timeout_seconds=10,
                metric_key="verify_ms",
                direction=MetricDirection.MINIMIZE,
            ),
        }
    )
    (fp_dir / "problem.json").write_text(
        json.dumps(forged_fp.model_dump(mode="json")), encoding="utf-8"
    )
    (fp_dir / "lock.json").write_text(render_problem_lock(forged_fp), encoding="utf-8")
    violations_fp = mod.check_all_problem_locks(work)
    assert any("flashprove" in v for v in violations_fp)
    (fp_dir / "problem.json").unlink()
    (fp_dir / "lock.json").write_text(saved_fp_lock, encoding="utf-8")

    # B1c: Unregistered pack directory fails closed.
    extra_dir = work / "problems" / "unregistered-pack"
    extra_dir.mkdir()
    (extra_dir / "lock.json").write_text(render_problem_lock(forged_problem), encoding="utf-8")
    violations_unreg = mod.check_all_problem_locks(work)
    assert any("unregistered" in v for v in violations_unreg)
    shutil.rmtree(extra_dir)

    # N2a: Hidden dotdir under problems/ fails closed.
    hidden_dir = work / "problems" / ".evil"
    hidden_dir.mkdir()
    (hidden_dir / "lock.json").write_text("garbage", encoding="utf-8")
    violations_hidden = mod.check_all_problem_locks(work)
    assert any(".evil" in v and "hidden" in v for v in violations_hidden)
    shutil.rmtree(hidden_dir)

    # N2b: Symlinked pack dir and symlinked lock.json fail closed.
    sym_dir = work / "problems" / "sym-pack"
    sym_dir.symlink_to(fp_dir)
    violations_sym = mod.check_all_problem_locks(work)
    assert any("symlink" in v for v in violations_sym)
    sym_dir.unlink()

    outside_lock = tmp_path / "outside.json"
    outside_lock.write_text(saved_fp_lock, encoding="utf-8")
    (fp_dir / "lock.json").unlink()
    (fp_dir / "lock.json").symlink_to(outside_lock)
    violations_sym_lock = mod.check_all_problem_locks(work)
    assert any("symlink" in v for v in violations_sym_lock)
    (fp_dir / "lock.json").unlink()
    (fp_dir / "lock.json").write_text(saved_fp_lock, encoding="utf-8")

    # B2: Deleting a pinned pack or the entire problems/ directory fails closed.
    shutil.rmtree(lean4_dir)
    violations_del_lean4 = mod.check_all_problem_locks(work)
    assert any("lean4-proof-mini" in v and "missing" in v for v in violations_del_lean4)

    shutil.rmtree(dafny_dir)
    violations_del_pack = mod.check_all_problem_locks(work)
    assert any("dafny-repair-mini" in v and "missing" in v for v in violations_del_pack)

    shutil.rmtree(work / "problems")
    violations_del_all = mod.check_all_problem_locks(work)
    assert any("missing" in v for v in violations_del_all)
