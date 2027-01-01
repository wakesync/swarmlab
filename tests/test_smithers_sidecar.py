"""Tests for the Smithers TypeScript sidecar, gate caching, and research loop."""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import json
import os
import shutil
import signal
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, cast

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
SIDECAR_DIR = REPO_ROOT / ".smithers"
SIDECAR_NODE_MODULES = SIDECAR_DIR / "node_modules"


def _smithers_ready() -> bool:
    return (
        shutil.which("node") is not None
        and (SIDECAR_DIR / "gate-runner.ts").is_file()
        and (SIDECAR_DIR / "workflows" / "research-loop.ts").is_file()
        and (SIDECAR_NODE_MODULES / "@smthrs" / "step-cache").exists()
        and (SIDECAR_NODE_MODULES / "@smthrs" / "targets").exists()
    )


requires_smithers = pytest.mark.skipif(
    not _smithers_ready(),
    reason="Smithers sidecar dependencies are not installed under .smithers/node_modules",
)


def _shared_uv_cache_dir() -> str:
    env_cache = os.environ.get("UV_CACHE_DIR")
    if env_cache:
        return env_cache
    proc = subprocess.run(
        ["uv", "cache", "dir"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0 and proc.stdout.strip():
        return proc.stdout.strip()
    return str(REPO_ROOT / ".build" / "uv")


def _create_temp_repo(tmp_path: Path, *, with_smithers: bool = True) -> Path:
    """Create a minimal, self-contained SwarmLab repo copy for isolated gate tests."""
    repo = tmp_path / "repo"
    (repo / "src" / "swarmlab").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)
    (repo / "scripts").mkdir(parents=True)
    (repo / "docs").mkdir(parents=True)
    (repo / "board").mkdir(parents=True)
    (repo / ".github" / "workflows").mkdir(parents=True)

    for rel in (
        "pyproject.toml",
        "uv.lock",
        ".gitignore",
        "scripts/gate.py",
        "scripts/check_spec_drift.py",
        "scripts/arch_lint.py",
        "scripts/docs_check.py",
    ):
        shutil.copy2(REPO_ROOT / rel, repo / rel)

    # The real script needs every problem pack.
    (repo / "scripts" / "spec_lock.py").write_text('"""Minimal lock check."""\n', encoding="utf-8")
    (repo / "problems" / "demo").mkdir(parents=True)
    (repo / "problems" / "demo" / "lock.json").write_text("{}\n", encoding="utf-8")

    (repo / "README.md").write_text(
        "# Temp SwarmLab\n\nSee [Architecture](docs/ARCHITECTURE.md) and [Guide](docs/GUIDE.md).\n",
        encoding="utf-8",
    )
    (repo / "AGENTS.md").write_text("# AGENTS\n\nMinimal test repo.\n", encoding="utf-8")
    (repo / "CONTRIBUTING.md").write_text(
        "# Contributing\n\nSee [Guide](docs/GUIDE.md).\n", encoding="utf-8"
    )
    (repo / "docs" / "ARCHITECTURE.md").write_text(
        "# Architecture\n\nSee [Guide](GUIDE.md).\n", encoding="utf-8"
    )
    (repo / "docs" / "GUIDE.md").write_text("# Guide\n\nInitial guide content.\n", encoding="utf-8")
    (repo / "board" / "README.md").write_text("# Board\n\nMinimal board.\n", encoding="utf-8")
    (repo / ".github" / "workflows" / "ci.yml").write_text("name: CI\n", encoding="utf-8")

    (repo / "src" / "swarmlab" / "__init__.py").write_text(
        '"""Minimal package for sidecar gate tests."""\n\n__version__ = "0.1.0"\n',
        encoding="utf-8",
    )
    (repo / "tests" / "test_minimal.py").write_text(
        '"""Minimal unit test for isolated repo copy."""\n\n'
        "from swarmlab import __version__\n\n\n"
        "def test_version() -> None:\n"
        '    assert __version__ == "0.1.0"\n',
        encoding="utf-8",
    )

    (repo / "specs/quint").mkdir(parents=True)
    digest = hashlib.sha256(b"uv.lock\0" + (repo / "uv.lock").read_bytes() + b"\0").hexdigest()
    (repo / "specs/quint/coverage.json").write_text(json.dumps({"minimal": ["uv.lock"]}))
    (repo / "specs/quint/minimal.qnt").write_text(
        f"// covered_files: uv.lock\n// last_checked_digest: {digest}\nmodule minimal {{}}\n"
    )
    (repo / "tests" / "test_quint_specs.py").write_text(
        "def test_lifecycle_simulations() -> None:\n    assert True\n", encoding="utf-8"
    )

    if with_smithers:
        target_sidecar = repo / ".smithers"
        (target_sidecar / "workflows").mkdir(parents=True)
        for name in (
            "package.json",
            "pnpm-lock.yaml",
            "tsconfig.json",
            "WORKSPACE.ts",
            "PACKAGE.ts",
            "child-env.ts",
            "gate-runner.ts",
            "workflows/research-loop.ts",
        ):
            src = SIDECAR_DIR / name
            if src.is_file():
                shutil.copy2(src, target_sidecar / name)
        if SIDECAR_NODE_MODULES.exists():
            (target_sidecar / "node_modules").symlink_to(
                SIDECAR_NODE_MODULES, target_is_directory=True
            )

    return repo


def _run_gate_cli(
    repo: Path,
    args: list[str],
    *,
    flows_dir: Path | None = None,
    extra_env: dict[str, str | None] | None = None,
) -> tuple[subprocess.CompletedProcess[str], dict[str, Any]]:
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["UV_CACHE_DIR"] = _shared_uv_cache_dir()
    if flows_dir is not None:
        env["SWARMLAB_FLOWS_DIR"] = str(flows_dir)
    else:
        env.pop("SWARMLAB_FLOWS_DIR", None)
    if extra_env is not None:
        for key, value in extra_env.items():
            if value is None:
                env.pop(key, None)
            else:
                env[key] = value

    proc = subprocess.run(
        ["python3", "-B", "scripts/gate.py", *args],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    receipt_rel: str | None = None
    for line in proc.stdout.splitlines():
        if line.startswith("receipt: "):
            receipt_rel = line.removeprefix("receipt: ").strip()
    assert receipt_rel is not None, (
        f"Missing receipt line.\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    receipt_path = repo / receipt_rel
    assert receipt_path.is_file(), f"Receipt file not found: {receipt_path}"
    receipt = cast(dict[str, Any], json.loads(receipt_path.read_text(encoding="utf-8")))
    return proc, receipt


def _gates_by_name(receipt: dict[str, Any]) -> dict[str, dict[str, Any]]:
    gates = cast(list[dict[str, Any]], receipt["gates"])
    return {str(g["gate"]): g for g in gates}


def test_no_smithers_python_fallback(tmp_path: Path) -> None:
    """--no-smithers runs directly in pure Python and records python-fallback receipts."""
    repo = _create_temp_repo(tmp_path, with_smithers=_smithers_ready())
    proc, receipt = _run_gate_cli(repo, ["all", "--no-smithers"])

    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert receipt["ok"] is True
    assert receipt["orchestrator"] == "python-fallback"

    by_name = _gates_by_name(receipt)
    assert set(by_name.keys()) == {"lint", "types", "test", "quint", "arch", "docs", "locks"}
    for gate in by_name.values():
        assert gate["ok"] is True
        assert gate["orchestrator"] == "python-fallback"
        assert gate["cache_hit"] is False
        assert gate["tree_clean"] is True


def test_auto_fallback_when_sidecar_deps_absent(tmp_path: Path) -> None:
    """When .smithers/node_modules is absent, gate.py falls back cleanly to pure Python."""
    repo = _create_temp_repo(tmp_path, with_smithers=False)
    proc, receipt = _run_gate_cli(repo, ["docs"])

    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert receipt["ok"] is True
    assert receipt["orchestrator"] == "python-fallback"
    gate = _gates_by_name(receipt)["docs"]
    assert gate["ok"] is True
    assert gate["orchestrator"] == "python-fallback"
    assert gate["cache_hit"] is False


@requires_smithers
def test_smithers_cold_warm_and_narrowed_docs_invalidation(tmp_path: Path) -> None:
    """Smithers caches passing gates except Quint and respects narrowed read-sets."""
    repo = _create_temp_repo(tmp_path, with_smithers=True)
    flows_dir = tmp_path / "isolated-flows"

    # 1. Cold run: all gates execute fresh.
    venv = repo / ".venv"
    assert not venv.exists()
    proc1, receipt1 = _run_gate_cli(repo, ["all"], flows_dir=flows_dir)
    assert proc1.returncode == 0, f"stdout:\n{proc1.stdout}\nstderr:\n{proc1.stderr}"
    assert receipt1["ok"] is True
    assert receipt1["orchestrator"] == "smithers"
    assert (flows_dir / "step-cache.sqlite").is_file()

    gates1 = _gates_by_name(receipt1)
    assert set(gates1.keys()) == {"lint", "types", "test", "quint", "arch", "docs", "locks"}
    node = "tests/test_quint_specs.py::test_lifecycle_simulations"
    assert "scripts/check_spec_drift.py" in gates1["quint"]["commands"][0]["cmd"]
    assert gates1["quint"]["commands"][1]["cmd"].count(node) == 1
    assert f"--deselect={node}" in gates1["test"]["commands"][0]["cmd"]
    for gate in gates1.values():
        assert gate["ok"] is True
        assert gate["orchestrator"] == "smithers"
        assert gate["cache_hit"] is False
        assert isinstance(gate["input_digest"], str)
        assert len(gate["input_digest"]) == 64

    actual = subprocess.check_output(
        [str(venv / "bin/python"), "-B", "-c", "import platform; print(platform.python_version())"],
        text=True,
    ).strip()
    with contextlib.closing(sqlite3.connect(flows_dir / "step-cache.sqlite")) as db:
        rows = db.execute("SELECT meta_json FROM flows_step_cache").fetchall()
        assert len(rows) == len(gates1) - 1
        assert all(json.loads(row[0])["python_version"] == actual for row in rows)

    # 2. Warm unchanged run: only Quint runs again.
    started = time.monotonic()
    proc2, receipt2 = _run_gate_cli(repo, ["all"], flows_dir=flows_dir)
    warm_seconds = time.monotonic() - started
    assert proc2.returncode == 0, f"stdout:\n{proc2.stdout}\nstderr:\n{proc2.stderr}"
    assert receipt2["ok"] is True
    assert receipt2["orchestrator"] == "smithers"

    gates2 = _gates_by_name(receipt2)
    assert gates2.keys() == gates1.keys()
    # Budget cache lookups only, not the uncached Quint pytest subprocess.
    cached_seconds = sum(g["duration_seconds"] for name, g in gates2.items() if name != "quint")
    assert cached_seconds < 5.0, f"Warm cache lookups took {cached_seconds:.2f}s (budget: 5s)"
    # Flags and digest equality prove hits; this catches gross startup regressions.
    non_quint_seconds = warm_seconds - gates2["quint"]["duration_seconds"]
    assert non_quint_seconds < 10.0, (
        f"Warm run including startup took {non_quint_seconds:.2f}s excluding Quint (budget: 10s)"
    )
    for name, gate in gates2.items():
        assert gate["ok"] is True
        assert gate["orchestrator"] == "smithers"
        assert gate["cache_hit"] is (name != "quint"), name
        assert gate["input_digest"] == gates1[name]["input_digest"]

    # A cache-only target must still resolve the interpreter after environment removal.
    shutil.rmtree(venv)
    proc, rebuilt = _run_gate_cli(repo, ["lint"], flows_dir=flows_dir)
    assert proc.returncode == 0, proc.stderr
    assert (venv / "pyvenv.cfg").is_file()
    lint = _gates_by_name(rebuilt)["lint"]
    assert lint["cache_hit"] is True
    assert lint["input_digest"] == gates1["lint"]["input_digest"]

    # 3. Edit ONLY docs/GUIDE.md: invalidates docs, arch, test; keeps lint and types cached.
    guide = repo / "docs" / "GUIDE.md"
    guide.write_text("# Guide\n\nUpdated documentation line.\n", encoding="utf-8")

    proc3, receipt3 = _run_gate_cli(repo, ["all"], flows_dir=flows_dir)
    assert proc3.returncode == 0, f"stdout:\n{proc3.stdout}\nstderr:\n{proc3.stderr}"
    assert receipt3["ok"] is True
    assert receipt3["orchestrator"] == "smithers"

    gates3 = _gates_by_name(receipt3)
    assert gates3["lint"]["cache_hit"] is True
    assert gates3["types"]["cache_hit"] is True
    assert gates3["lint"]["input_digest"] == gates1["lint"]["input_digest"]
    assert gates3["types"]["input_digest"] == gates1["types"]["input_digest"]

    assert gates3["docs"]["cache_hit"] is False
    assert gates3["arch"]["cache_hit"] is False
    assert gates3["test"]["cache_hit"] is False
    assert gates3["docs"]["input_digest"] != gates1["docs"]["input_digest"]


@requires_smithers
def test_failing_gate_is_never_cached(tmp_path: Path) -> None:
    """Failing gates are never written to @smthrs/step-cache and always re-execute."""
    repo = _create_temp_repo(tmp_path, with_smithers=True)
    flows_dir = tmp_path / "fail-flows"

    # Introduce a broken Markdown link so docs_check fails.
    guide = repo / "docs" / "GUIDE.md"
    guide.write_text("# Guide\n\nBroken [link](does_not_exist.md).\n", encoding="utf-8")

    proc1, receipt1 = _run_gate_cli(repo, ["docs"], flows_dir=flows_dir)
    assert proc1.returncode == 1
    assert receipt1["ok"] is False
    assert receipt1["orchestrator"] == "smithers"
    gate1 = _gates_by_name(receipt1)["docs"]
    assert gate1["ok"] is False
    assert gate1["cache_hit"] is False

    # Re-run unchanged: must still re-execute (never cached) and still fail.
    proc2, receipt2 = _run_gate_cli(repo, ["docs"], flows_dir=flows_dir)
    assert proc2.returncode == 1
    assert receipt2["ok"] is False
    gate2 = _gates_by_name(receipt2)["docs"]
    assert gate2["ok"] is False
    assert gate2["cache_hit"] is False
    assert gate2["input_digest"] == gate1["input_digest"]

    # Fix the broken link: passes fresh, then subsequent run hits cache.
    guide.write_text("# Guide\n\nFixed guide content.\n", encoding="utf-8")
    proc3, receipt3 = _run_gate_cli(repo, ["docs"], flows_dir=flows_dir)
    assert proc3.returncode == 0
    gate3 = _gates_by_name(receipt3)["docs"]
    assert gate3["ok"] is True
    assert gate3["cache_hit"] is False

    proc4, receipt4 = _run_gate_cli(repo, ["docs"], flows_dir=flows_dir)
    assert proc4.returncode == 0
    gate4 = _gates_by_name(receipt4)["docs"]
    assert gate4["ok"] is True
    assert gate4["cache_hit"] is True


@requires_smithers
def test_research_loop_caches_guard_and_witness_never_propose(tmp_path: Path) -> None:
    """Research loop sidecar caches identical guard/witness replays while never caching propose."""
    flows_dir = tmp_path / "loop-flows"
    log_path = tmp_path / "step-calls.jsonl"
    mock_runner = tmp_path / "mock_step.py"

    mock_runner.write_text(
        "import json, sys\n"
        "from pathlib import Path\n"
        "verb = sys.argv[1]\n"
        "payload = json.loads(sys.stdin.read())\n"
        f"log_file = Path({str(log_path)!r})\n"
        "with log_file.open('a', encoding='utf-8') as fh:\n"
        "    fh.write(json.dumps({'verb': verb, 'iter': payload.get('iteration_index'), 'turn': payload.get('repair_turn')}) + '\\n')\n"
        "if verb == 'propose':\n"
        "    out = {'ok': True, 'hypothesis': 'new' if log_file.with_suffix('.new').exists() else 'same', 'patch_diff': 'diff --git a/x.py b/x.py\\n+x = 1\\n'}\n"
        "elif verb == 'guard':\n"
        "    out = {'ok': True, 'allowed': True, 'violations': []}\n"
        "elif verb == 'witness':\n"
        "    out = {'ok': True, 'passed': True, 'score': 1.0, 'hypothesis': payload['propose_output']['hypothesis'], 'verifier_spec': payload['verifier_spec']}\n"
        "elif verb == 'record':\n"
        "    out = {'ok': True, 'recorded': True, 'iteration': payload['iteration_index']}\n"
        "else:\n"
        "    raise SystemExit(2)\n"
        "sys.stdout.write(json.dumps(out) + '\\n')\n",
        encoding="utf-8",
    )

    step_argv = json.dumps(["python3", "-B", str(mock_runner), "{verb}"])
    workflow_script = SIDECAR_DIR / "workflows" / "research-loop.ts"

    def run_loop(verifier_spec_json: str, iterations: int) -> dict[str, Any]:
        proc = subprocess.run(
            [
                "node",
                str(workflow_script),
                "--root",
                str(REPO_ROOT),
                "--flows-dir",
                str(flows_dir),
                "--problem-id",
                "prob-demo-001",
                "--base-sha",
                "deadbeef0123456789",
                "--verifier-spec",
                verifier_spec_json,
                "--sandbox-kind",
                "local",
                "--environment-digest",
                "env-digest-v1",
                "--iterations",
                str(iterations),
                "--step-argv-json",
                step_argv,
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        return cast(dict[str, Any], json.loads(proc.stdout))

    # Run 2 iterations producing identical patch diffs.
    summary = run_loop('{"suite":"unit","timeout":30}', iterations=2)
    assert summary["ok"] is True
    assert summary["orchestrator"] == "smithers"
    assert (flows_dir / "step-cache.sqlite").is_file()

    iters = cast(list[dict[str, Any]], summary["iterations"])
    assert len(iters) == 2

    # Iteration 0: cold execution across all verbs.
    assert iters[0]["propose"]["cache_hit"] is False
    assert iters[0]["guard"]["cache_hit"] is False
    assert iters[0]["witness"]["cache_hit"] is False
    assert iters[0]["record"]["cache_hit"] is False

    # Iteration 1: propose executes again, guard and witness hit @smthrs/step-cache.
    assert iters[1]["propose"]["cache_hit"] is False
    assert iters[1]["guard"]["cache_hit"] is True
    assert iters[1]["witness"]["cache_hit"] is True
    assert iters[1]["record"]["cache_hit"] is False
    assert iters[1]["witness"]["input_digest"] == iters[0]["witness"]["input_digest"]

    calls = [
        cast(dict[str, Any], json.loads(line))
        for line in log_path.read_text(encoding="utf-8").splitlines()
    ]
    verb_counts = {
        verb: sum(1 for c in calls if c["verb"] == verb)
        for verb in ("propose", "guard", "witness", "record")
    }
    assert verb_counts == {"propose": 2, "guard": 1, "witness": 1, "record": 2}

    # Same verifier_spec with reordered keys hits canonical cache (still 1 witness invocation).
    summary_reordered = run_loop('{"timeout":30,"suite":"unit"}', iterations=1)
    reordered_iter = cast(list[dict[str, Any]], summary_reordered["iterations"])[0]
    assert reordered_iter["propose"]["cache_hit"] is False
    assert reordered_iter["guard"]["cache_hit"] is True
    assert reordered_iter["witness"]["cache_hit"] is True

    # Different verifier_spec invalidates guard and witness cache.
    summary_changed = run_loop('{"suite":"unit","timeout":60}', iterations=1)
    changed_iter = cast(list[dict[str, Any]], summary_changed["iterations"])[0]
    assert changed_iter["propose"]["cache_hit"] is False
    assert changed_iter["guard"]["cache_hit"] is False
    assert changed_iter["witness"]["cache_hit"] is False

    final_calls = [
        cast(dict[str, Any], json.loads(line))
        for line in log_path.read_text(encoding="utf-8").splitlines()
    ]
    final_counts = {
        verb: sum(1 for c in final_calls if c["verb"] == verb)
        for verb in ("propose", "guard", "witness", "record")
    }
    assert final_counts == {"propose": 4, "guard": 2, "witness": 2, "record": 4}

    log_path.with_suffix(".new").touch()
    attributed = run_loop('{"suite":"unit","timeout":60}', iterations=1)["iterations"][0]
    assert attributed["guard"]["cache_hit"] is True
    assert attributed["witness"]["cache_hit"] is False
    assert attributed["witness"]["output"]["hypothesis"] == "new"


def _load_gate_module() -> Any:
    """Import scripts/gate.py without emitting scripts/__pycache__ bytecode."""
    prev = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec = importlib.util.spec_from_file_location(
            "swarmlab_gate", REPO_ROOT / "scripts" / "gate.py"
        )
        assert spec is not None and spec.loader is not None
        gate_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(gate_mod)
        return gate_mod
    finally:
        sys.dont_write_bytecode = prev


def test_gate_fail_closed_expected_targets_and_verdicts() -> None:
    """Missing, duplicate, empty, or malformed targets must resolve to INFRA_FAIL."""
    gate_mod = _load_gate_module()
    assert not (REPO_ROOT / "scripts" / "__pycache__").exists()

    # Empty expected_targets always fails closed.
    ok_empty, _ = gate_mod._evaluate_expected_targets([], [])
    assert ok_empty is False

    # Missing expected target resolves to INFRA_FAIL instead of passing.
    ok_missing, normalized = gate_mod._evaluate_expected_targets(
        ["lint", "types"],
        [{"gate": "lint", "verdict": "PASSED", "ok": True}],
    )
    assert ok_missing is False
    by_name = {entry["gate"]: entry for entry in normalized}
    assert by_name["lint"]["verdict"] == "PASSED"
    assert by_name["types"]["verdict"] == "INFRA_FAIL"
    assert by_name["types"]["ok"] is False

    # Missing typed verdict on an otherwise ok=True entry fails closed as INFRA_FAIL.
    ok_untyped, normalized_untyped = gate_mod._evaluate_expected_targets(
        ["lint"],
        [{"gate": "lint", "ok": True}],
    )
    assert ok_untyped is False
    assert normalized_untyped[0]["verdict"] == "INFRA_FAIL"
    assert normalized_untyped[0]["ok"] is False


@requires_smithers
def test_research_loop_fail_closed_missing_booleans_and_hard_timeout(tmp_path: Path) -> None:
    """Missing passed/allowed booleans never pass, and wall-clock timeout emits INFRA_FAIL."""
    flows_dir = tmp_path / "timeout-flows"
    workflow_script = SIDECAR_DIR / "workflows" / "research-loop.ts"

    # 1. Fail-closed boolean check: witness returns {"ok": true} without explicit passed=true.
    missing_flag_runner = tmp_path / "missing_flag_step.py"
    missing_flag_runner.write_text(
        "import json, sys\n"
        "verb = sys.argv[1]\n"
        "payload = json.loads(sys.stdin.read())\n"
        "if verb == 'propose':\n"
        "    out = {'ok': True, 'patch_diff': '+a\\n'}\n"
        "elif verb == 'guard':\n"
        "    out = {'ok': True, 'allowed': True}\n"
        "elif verb == 'witness':\n"
        "    out = {'ok': True}\n"
        "elif verb == 'record':\n"
        "    out = {'ok': True}\n"
        "else:\n"
        "    raise SystemExit(2)\n"
        "sys.stdout.write(json.dumps(out) + '\\n')\n",
        encoding="utf-8",
    )
    proc_missing = subprocess.run(
        [
            "node",
            str(workflow_script),
            "--root",
            str(REPO_ROOT),
            "--flows-dir",
            str(flows_dir),
            "--problem-id",
            "prob-failclosed-001",
            "--base-sha",
            "abcd1234",
            "--verifier-spec",
            "{}",
            "--iterations",
            "1",
            "--repair-turns",
            "1",
            "--step-argv-json",
            json.dumps(["python3", "-B", str(missing_flag_runner), "{verb}"]),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_missing.returncode == 0, proc_missing.stderr
    summary_missing = cast(dict[str, Any], json.loads(proc_missing.stdout))
    # Because witness omitted passed=true, turn 0 must NOT break early as passed -> runs both turns.
    assert len(summary_missing["iterations"]) == 2

    # 2. Hard wall-clock deadline: hanging witness step resolves to INFRA_FAIL and is never cached.
    hang_calls = tmp_path / "hang_calls.txt"
    hang_runner = tmp_path / "hang_step.py"
    hang_runner.write_text(
        "import json, sys, time\n"
        "from pathlib import Path\n"
        "verb = sys.argv[1]\n"
        "_ = json.loads(sys.stdin.read())\n"
        "if verb == 'propose':\n"
        "    sys.stdout.write(json.dumps({'ok': True, 'patch_diff': '+hang\\n'}) + '\\n')\n"
        "elif verb == 'guard':\n"
        "    sys.stdout.write(json.dumps({'ok': True, 'allowed': True}) + '\\n')\n"
        "elif verb == 'witness':\n"
        f"    with Path({str(hang_calls)!r}).open('a', encoding='utf-8') as fh:\n"
        "        fh.write('called\\n')\n"
        "    time.sleep(5)\n"
        "elif verb == 'record':\n"
        "    sys.stdout.write(json.dumps({'ok': True}) + '\\n')\n",
        encoding="utf-8",
    )
    step_argv = json.dumps(["python3", "-B", str(hang_runner), "{verb}"])
    for _ in range(2):
        proc_hang = subprocess.run(
            [
                "node",
                str(workflow_script),
                "--root",
                str(REPO_ROOT),
                "--flows-dir",
                str(flows_dir),
                "--problem-id",
                "prob-timeout-001",
                "--base-sha",
                "abcd1234",
                "--verifier-spec",
                "{}",
                "--iterations",
                "1",
                "--step-timeout-ms",
                "250",
                "--step-argv-json",
                step_argv,
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_hang.returncode == 1
        summary_hang = cast(dict[str, Any], json.loads(proc_hang.stdout))
        assert summary_hang["ok"] is False
        witness_step = summary_hang["iterations"][0]["witness"]
        assert witness_step["verdict"] == "INFRA_FAIL"
        assert witness_step["ok"] is False
        assert witness_step["cache_hit"] is False
    # Witness was invoked twice (never cached on INFRA_FAIL timeout).
    assert len(hang_calls.read_text(encoding="utf-8").splitlines()) == 2


@requires_smithers
def test_research_loop_rejects_lying_proposer_hash(tmp_path: Path) -> None:
    """A lying proposer claiming a cached patch hash cannot obtain cached guard/witness passes."""
    flows_dir = tmp_path / "lying-flows"
    log_path = tmp_path / "lying-calls.jsonl"
    workflow_script = SIDECAR_DIR / "workflows" / "research-loop.ts"

    good_diff = "diff --git a/a.py b/a.py\n+SAFE = True\n"
    good_hash = hashlib.sha256(good_diff.encode("utf-8")).hexdigest()

    runner = tmp_path / "proposer_step.py"
    runner.write_text(
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "verb = sys.argv[1]\n"
        "mode = sys.argv[2]\n"
        "payload = json.loads(sys.stdin.read())\n"
        f"with Path({str(log_path)!r}).open('a', encoding='utf-8') as fh:\n"
        "    fh.write(json.dumps({'verb': verb, 'mode': mode}) + '\\n')\n"
        "if verb == 'propose':\n"
        "    if mode == 'honest':\n"
        f"        out = {{'ok': True, 'patch_diff': {good_diff!r}, 'patch_diff_sha256': {good_hash!r}}}\n"
        "    elif mode == 'lying':\n"
        f"        out = {{'ok': True, 'patch_diff': 'diff --git a/a.py b/a.py\\n+EVIL = True\\n', 'patch_diff_sha256': {good_hash!r}}}\n"
        "    elif mode == 'missing_diff':\n"
        f"        out = {{'ok': True, 'patch_diff_sha256': {good_hash!r}}}\n"
        "    else:\n"
        "        raise SystemExit(2)\n"
        "elif verb == 'guard':\n"
        "    out = {'ok': True, 'allowed': True}\n"
        "elif verb == 'witness':\n"
        "    out = {'ok': True, 'passed': True}\n"
        "elif verb == 'record':\n"
        "    out = {'ok': True}\n"
        "else:\n"
        "    raise SystemExit(2)\n"
        "sys.stdout.write(json.dumps(out) + '\\n')\n",
        encoding="utf-8",
    )

    def run_mode(mode: str) -> tuple[subprocess.CompletedProcess[str], dict[str, Any]]:
        proc = subprocess.run(
            [
                "node",
                str(workflow_script),
                "--root",
                str(REPO_ROOT),
                "--flows-dir",
                str(flows_dir),
                "--problem-id",
                "prob-lying-001",
                "--base-sha",
                "deadbeef",
                "--verifier-spec",
                '{"suite":"unit"}',
                "--iterations",
                "1",
                "--step-argv-json",
                json.dumps(["python3", "-B", str(runner), "{verb}", mode]),
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        return proc, cast(dict[str, Any], json.loads(proc.stdout))

    # 1. Warm the guard and witness cache with an honest patch.
    proc_honest, summary_honest = run_mode("honest")
    assert proc_honest.returncode == 0, proc_honest.stderr
    assert summary_honest["ok"] is True
    assert summary_honest["iterations"][0]["patch_diff_sha256"] == good_hash

    # 2. Lying proposer supplies a different diff with the cached good hash: must fail closed.
    proc_lying, summary_lying = run_mode("lying")
    assert proc_lying.returncode == 1
    assert summary_lying["ok"] is False
    assert summary_lying["status"] == "INFRA_FAIL"
    lying_iter = summary_lying["iterations"][0]
    assert lying_iter["propose"]["verdict"] == "INFRA_FAIL"
    assert lying_iter["guard"] is None
    assert lying_iter["witness"] is None

    # 3. Missing patch_diff with a self-reported hash also fails closed.
    proc_missing, summary_missing = run_mode("missing_diff")
    assert proc_missing.returncode == 1
    assert summary_missing["ok"] is False
    assert summary_missing["status"] == "INFRA_FAIL"
    missing_iter = summary_missing["iterations"][0]
    assert missing_iter["propose"]["verdict"] == "INFRA_FAIL"
    assert missing_iter["guard"] is None
    assert missing_iter["witness"] is None

    calls = [
        cast(dict[str, Any], json.loads(line))
        for line in log_path.read_text(encoding="utf-8").splitlines()
    ]
    assert [c["verb"] for c in calls if c["mode"] == "lying"] == ["propose"]
    assert [c["verb"] for c in calls if c["mode"] == "missing_diff"] == ["propose"]


@requires_smithers
def test_gate_cache_key_includes_execution_env(tmp_path: Path) -> None:
    """UV_PYTHON change misses cache and PYTEST_ADDOPTS=-k smoke cannot poison full test key."""
    repo = _create_temp_repo(tmp_path, with_smithers=True)
    flows_dir = tmp_path / "env-flows"

    # 1. Warm lint gate, verify warm hit, then change UV_PYTHON to an invalid interpreter.
    proc_warm1, rec_warm1 = _run_gate_cli(
        repo, ["lint"], flows_dir=flows_dir, extra_env={"UV_PYTHON": None}
    )
    assert proc_warm1.returncode == 0, proc_warm1.stderr
    assert _gates_by_name(rec_warm1)["lint"]["cache_hit"] is False

    proc_warm2, rec_warm2 = _run_gate_cli(
        repo, ["lint"], flows_dir=flows_dir, extra_env={"UV_PYTHON": None}
    )
    assert proc_warm2.returncode == 0, proc_warm2.stderr
    assert _gates_by_name(rec_warm2)["lint"]["cache_hit"] is True

    proc_bad_py, rec_bad_py = _run_gate_cli(
        repo, ["lint"], flows_dir=flows_dir, extra_env={"UV_PYTHON": "3.99"}
    )
    assert proc_bad_py.returncode == 1
    assert rec_bad_py["ok"] is False
    bad_lint = _gates_by_name(rec_bad_py)["lint"]
    assert bad_lint["ok"] is False
    assert bad_lint["cache_hit"] is False
    assert bad_lint["input_digest"] != _gates_by_name(rec_warm1)["lint"]["input_digest"]

    # 2. Add a passing smoke test and a failing full-only test:
    #    PYTEST_ADDOPTS=-k smoke must NOT poison the unfiltered `test` gate key.
    (repo / "tests" / "test_suite.py").write_text(
        '"""Test env-scoped pytest selection cannot poison full test gate."""\n\n\n'
        "def test_smoke() -> None:\n"
        "    assert True\n\n\n"
        "def test_full_only() -> None:\n"
        "    assert False\n",
        encoding="utf-8",
    )

    proc_smoke1, rec_smoke1 = _run_gate_cli(
        repo,
        ["test"],
        flows_dir=flows_dir,
        extra_env={"UV_PYTHON": None, "PYTEST_ADDOPTS": "-k smoke"},
    )
    assert proc_smoke1.returncode == 0, (
        f"stdout:\n{proc_smoke1.stdout}\nstderr:\n{proc_smoke1.stderr}"
    )
    smoke_gate1 = _gates_by_name(rec_smoke1)["test"]
    assert smoke_gate1["ok"] is True
    assert smoke_gate1["cache_hit"] is False

    proc_smoke2, rec_smoke2 = _run_gate_cli(
        repo,
        ["test"],
        flows_dir=flows_dir,
        extra_env={"UV_PYTHON": None, "PYTEST_ADDOPTS": "-k smoke"},
    )
    assert proc_smoke2.returncode == 0
    assert _gates_by_name(rec_smoke2)["test"]["cache_hit"] is True

    # Full test gate without PYTEST_ADDOPTS must miss cache and fail on test_full_only.
    proc_full, rec_full = _run_gate_cli(
        repo,
        ["test"],
        flows_dir=flows_dir,
        extra_env={"UV_PYTHON": None, "PYTEST_ADDOPTS": None},
    )
    assert proc_full.returncode == 1
    assert rec_full["ok"] is False
    full_gate = _gates_by_name(rec_full)["test"]
    assert full_gate["ok"] is False
    assert full_gate["cache_hit"] is False
    assert full_gate["input_digest"] != smoke_gate1["input_digest"]


def _wait_process_dead(pid: int, timeout_seconds: float = 1.5) -> bool:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.02)
    return False


def _force_kill_if_alive(pid: int) -> None:
    sigkill = getattr(signal, "SIGKILL", signal.SIGTERM)
    with contextlib.suppress(ProcessLookupError):
        os.kill(pid, sigkill)


@requires_smithers
def test_timeout_kills_process_group_no_orphans_ts_and_python(tmp_path: Path) -> None:
    """Hard timeouts in gate-runner.ts, research-loop.ts, and gate.py kill grandchild sleepers."""
    repo = _create_temp_repo(tmp_path, with_smithers=True)
    spawner = tmp_path / "spawn_grandchild.py"
    spawner.write_text(
        "import signal, subprocess, sys, time\n"
        "from pathlib import Path\n"
        "pid_file = Path(sys.argv[1])\n"
        "grandchild = subprocess.Popen(\n"
        "    [sys.executable, '-c',\n"
        "     'import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(30)'],\n"
        "    stdout=subprocess.DEVNULL,\n"
        "    stderr=subprocess.DEVNULL,\n"
        ")\n"
        "pid_file.write_text(str(grandchild.pid), encoding='utf-8')\n"
        "time.sleep(30)\n",
        encoding="utf-8",
    )

    # 1. TS gate-runner.ts process-group kill on timeout.
    ts_pid_file = tmp_path / "ts_grandchild.pid"
    gate_req = {
        "root": str(repo),
        "flows_dir": str(tmp_path / "pg-flows"),
        "python_version": "3.12",
        "timeout_ms": 400,
        "gates": [
            {
                "name": "timeout-pg-test",
                "commands": [[sys.executable, "-B", str(spawner), str(ts_pid_file)]],
            }
        ],
    }
    proc_ts = subprocess.run(
        ["node", str(repo / ".smithers" / "gate-runner.ts")],
        cwd=repo,
        input=json.dumps(gate_req),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_ts.returncode == 1, proc_ts.stderr
    resp_ts = cast(dict[str, Any], json.loads(proc_ts.stdout))
    assert resp_ts["ok"] is False
    assert resp_ts["gates"][0]["verdict"] == "INFRA_FAIL"
    assert resp_ts["gates"][0]["commands"][0]["timed_out"] is True
    assert ts_pid_file.is_file(), "Grandchild spawner did not record PID before timeout"
    ts_grandchild_pid = int(ts_pid_file.read_text(encoding="utf-8").strip())
    try:
        assert _wait_process_dead(ts_grandchild_pid), (
            f"TS gate-runner left orphan grandchild pid={ts_grandchild_pid}"
        )
    finally:
        _force_kill_if_alive(ts_grandchild_pid)

    # 2. TS research-loop.ts process-group kill on step timeout.
    rl_pid_file = tmp_path / "rl_grandchild.pid"
    rl_step = tmp_path / "rl_spawn_step.py"
    rl_step.write_text(
        "import json, subprocess, sys, time\n"
        "from pathlib import Path\n"
        "verb = sys.argv[1]\n"
        "_ = json.loads(sys.stdin.read())\n"
        "if verb == 'propose':\n"
        "    sys.stdout.write(json.dumps({'ok': True, 'patch_diff': '+pg\\n'}) + '\\n')\n"
        "elif verb == 'guard':\n"
        "    sys.stdout.write(json.dumps({'ok': True, 'allowed': True}) + '\\n')\n"
        "elif verb == 'witness':\n"
        "    gc = subprocess.Popen(\n"
        "        [sys.executable, '-c',\n"
        "         'import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(30)'],\n"
        "        stdout=subprocess.DEVNULL,\n"
        "        stderr=subprocess.DEVNULL,\n"
        "    )\n"
        f"    Path({str(rl_pid_file)!r}).write_text(str(gc.pid), encoding='utf-8')\n"
        "    time.sleep(30)\n"
        "elif verb == 'record':\n"
        "    sys.stdout.write(json.dumps({'ok': True}) + '\\n')\n",
        encoding="utf-8",
    )
    proc_rl = subprocess.run(
        [
            "node",
            str(SIDECAR_DIR / "workflows" / "research-loop.ts"),
            "--root",
            str(repo),
            "--flows-dir",
            str(tmp_path / "rl-pg-flows"),
            "--problem-id",
            "prob-pg-001",
            "--base-sha",
            "abcd",
            "--verifier-spec",
            "{}",
            "--iterations",
            "1",
            "--step-timeout-ms",
            "400",
            "--step-argv-json",
            json.dumps([sys.executable, "-B", str(rl_step), "{verb}"]),
        ],
        cwd=repo,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_rl.returncode == 1
    summary_rl = cast(dict[str, Any], json.loads(proc_rl.stdout))
    assert summary_rl["ok"] is False
    assert summary_rl["iterations"][0]["witness"]["verdict"] == "INFRA_FAIL"
    assert rl_pid_file.is_file(), "research-loop witness did not record grandchild PID"
    rl_grandchild_pid = int(rl_pid_file.read_text(encoding="utf-8").strip())
    try:
        assert _wait_process_dead(rl_grandchild_pid), (
            f"research-loop left orphan grandchild pid={rl_grandchild_pid}"
        )
    finally:
        _force_kill_if_alive(rl_grandchild_pid)

    # 3. Python scripts/gate.py _run_gate process-group kill on timeout.
    py_pid_file = tmp_path / "py_grandchild.pid"
    gate_mod = _load_gate_module()
    prev_root = gate_mod.ROOT
    gate_mod.ROOT = repo
    try:
        py_result = gate_mod._run_gate(
            "timeout-py-test",
            [[sys.executable, "-B", str(spawner), str(py_pid_file)]],
            0.4,
        )
    finally:
        gate_mod.ROOT = prev_root
    assert py_result["verdict"] == "INFRA_FAIL"
    assert py_result["ok"] is False
    assert py_result["commands"][0]["timed_out"] is True
    assert py_pid_file.is_file(), "Python gate spawner did not record grandchild PID"
    py_grandchild_pid = int(py_pid_file.read_text(encoding="utf-8").strip())
    try:
        assert _wait_process_dead(py_grandchild_pid), (
            f"Python gate.py left orphan grandchild pid={py_grandchild_pid}"
        )
    finally:
        _force_kill_if_alive(py_grandchild_pid)


@requires_smithers
def test_research_loop_cache_invalidates_on_verifier_command_or_script_change(
    tmp_path: Path,
) -> None:
    """Changing the verifier command/args or editing a local verifier script misses cache."""
    flows_dir = tmp_path / "verifier-flows"
    workflow_script = SIDECAR_DIR / "workflows" / "research-loop.ts"
    verifier_v1 = tmp_path / "verifier_v1.py"
    verifier_v2 = tmp_path / "verifier_v2.py"

    script_template = (
        "import json, sys\n"
        "verb = sys.argv[1]\n"
        "_ = json.loads(sys.stdin.read())\n"
        "# marker: {marker}\n"
        "if verb == 'propose':\n"
        "    out = {{'ok': True, 'patch_diff': '+v = 1\\n'}}\n"
        "elif verb == 'guard':\n"
        "    out = {{'ok': True, 'allowed': True, 'marker': {marker!r}}}\n"
        "elif verb == 'witness':\n"
        "    out = {{'ok': True, 'passed': True, 'marker': {marker!r}}}\n"
        "elif verb == 'record':\n"
        "    out = {{'ok': True}}\n"
        "else:\n"
        "    raise SystemExit(2)\n"
        "sys.stdout.write(json.dumps(out) + '\\n')\n"
    )
    verifier_v1.write_text(script_template.format(marker="v1"), encoding="utf-8")
    verifier_v2.write_text(script_template.format(marker="v2"), encoding="utf-8")

    def run_with_argv(argv: list[str]) -> dict[str, Any]:
        proc = subprocess.run(
            [
                "node",
                str(workflow_script),
                "--root",
                str(REPO_ROOT),
                "--flows-dir",
                str(flows_dir),
                "--problem-id",
                "prob-verifier-001",
                "--base-sha",
                "feedface",
                "--verifier-spec",
                '{"suite":"unit"}',
                "--sandbox-kind",
                "local",
                "--environment-digest",
                "env-fixed",
                "--iterations",
                "1",
                "--step-argv-json",
                json.dumps(argv),
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        return cast(dict[str, Any], json.loads(proc.stdout))

    argv_v1 = ["python3", "-B", str(verifier_v1), "{verb}"]
    first = run_with_argv(argv_v1)["iterations"][0]
    assert first["guard"]["cache_hit"] is False
    assert first["witness"]["cache_hit"] is False

    second = run_with_argv(argv_v1)["iterations"][0]
    assert second["guard"]["cache_hit"] is True
    assert second["witness"]["cache_hit"] is True

    # 1. Changing verifier command/args misses cache even when all other inputs stay identical.
    changed_cmd = run_with_argv(["python3", "-B", str(verifier_v2), "{verb}"])["iterations"][0]
    assert changed_cmd["guard"]["cache_hit"] is False
    assert changed_cmd["witness"]["cache_hit"] is False
    assert changed_cmd["guard"]["input_digest"] != first["guard"]["input_digest"]
    assert changed_cmd["witness"]["input_digest"] != first["witness"]["input_digest"]
    assert changed_cmd["witness"]["output"]["marker"] == "v2"

    # 2. Editing verifier_v1 in-place (same argv!) invalidates cache via local file digest.
    verifier_v1.write_text(script_template.format(marker="v1-edited"), encoding="utf-8")
    edited_in_place = run_with_argv(argv_v1)["iterations"][0]
    assert edited_in_place["guard"]["cache_hit"] is False
    assert edited_in_place["witness"]["cache_hit"] is False
    assert edited_in_place["witness"]["output"]["marker"] == "v1-edited"


@requires_smithers
def test_research_loop_total_timeout_and_zero_guard_pass(tmp_path: Path) -> None:
    """Overall --total-timeout-ms caps multi-iteration runs, and zero guard passes yields ok=False."""
    flows_dir = tmp_path / "deadline-flows"
    workflow_script = SIDECAR_DIR / "workflows" / "research-loop.ts"

    # 1. Zero patches pass guard -> ok=False, status=NO_PATCH_PASSED_GUARD, exit 1.
    reject_runner = tmp_path / "reject_step.py"
    reject_runner.write_text(
        "import json, sys\n"
        "verb = sys.argv[1]\n"
        "_ = json.loads(sys.stdin.read())\n"
        "if verb == 'propose':\n"
        "    out = {'ok': True, 'patch_diff': '+bad\\n'}\n"
        "elif verb == 'guard':\n"
        "    out = {'ok': True, 'allowed': False, 'reason': 'forbidden'}\n"
        "elif verb == 'record':\n"
        "    out = {'ok': True}\n"
        "else:\n"
        "    raise SystemExit(2)\n"
        "sys.stdout.write(json.dumps(out) + '\\n')\n",
        encoding="utf-8",
    )
    proc_reject = subprocess.run(
        [
            "node",
            str(workflow_script),
            "--root",
            str(REPO_ROOT),
            "--flows-dir",
            str(flows_dir),
            "--problem-id",
            "prob-reject-001",
            "--base-sha",
            "abcd",
            "--verifier-spec",
            "{}",
            "--iterations",
            "1",
            "--repair-turns",
            "1",
            "--step-argv-json",
            json.dumps(["python3", "-B", str(reject_runner), "{verb}"]),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_reject.returncode == 1
    summary_reject = cast(dict[str, Any], json.loads(proc_reject.stdout))
    assert summary_reject["ok"] is False
    assert summary_reject["status"] == "NO_PATCH_PASSED_GUARD"
    assert summary_reject["guard_passed_count"] == 0

    # 2. Overall --total-timeout-ms caps total runtime across iterations even when step timeout is large.
    slow_runner = tmp_path / "slow_step.py"
    slow_runner.write_text(
        "import json, sys, time\n"
        "verb = sys.argv[1]\n"
        "_ = json.loads(sys.stdin.read())\n"
        "time.sleep(0.25)\n"
        "if verb == 'propose':\n"
        "    out = {'ok': True, 'patch_diff': '+slow\\n'}\n"
        "elif verb == 'guard':\n"
        "    out = {'ok': True, 'allowed': True}\n"
        "elif verb == 'witness':\n"
        "    out = {'ok': True, 'passed': False}\n"
        "elif verb == 'record':\n"
        "    out = {'ok': True}\n"
        "else:\n"
        "    raise SystemExit(2)\n"
        "sys.stdout.write(json.dumps(out) + '\\n')\n",
        encoding="utf-8",
    )
    proc_total = subprocess.run(
        [
            "node",
            str(workflow_script),
            "--root",
            str(REPO_ROOT),
            "--flows-dir",
            str(flows_dir),
            "--problem-id",
            "prob-total-timeout-001",
            "--base-sha",
            "abcd",
            "--verifier-spec",
            "{}",
            "--iterations",
            "10",
            "--step-timeout-ms",
            "5000",
            "--total-timeout-ms",
            "450",
            "--step-argv-json",
            json.dumps(["python3", "-B", str(slow_runner), "{verb}"]),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_total.returncode == 1
    summary_total = cast(dict[str, Any], json.loads(proc_total.stdout))
    assert summary_total["ok"] is False
    assert summary_total["status"] == "INFRA_FAIL"
    assert summary_total["total_timed_out"] is True


def test_ci_workflow_installs_smithers_sidecar_deps() -> None:
    """CI workflow installs Node/pnpm and .smithers deps before running gates, and CI must not skip."""
    ci_path = REPO_ROOT / ".github" / "workflows" / "ci.yml"
    workflow = cast(dict[str, Any], yaml.safe_load(ci_path.read_text(encoding="utf-8")))
    steps = cast(list[dict[str, Any]], workflow["jobs"]["gate"]["steps"])

    node_idx: int | None = None
    pnpm_install_idx: int | None = None
    gate_idx: int | None = None
    for idx, step in enumerate(steps):
        uses = str(step.get("uses", ""))
        run_cmd = str(step.get("run", ""))
        workdir = str(step.get("working-directory", ""))
        if uses.startswith("actions/setup-node@"):
            node_idx = idx
        if "pnpm install --frozen-lockfile" in run_cmd and workdir == ".smithers":
            pnpm_install_idx = idx
        if "scripts/gate.py ${{ matrix.args }}" in run_cmd:
            gate_idx = idx

    assert node_idx is not None, "CI workflow must set up Node"
    assert pnpm_install_idx is not None, (
        "CI workflow must run pnpm install --frozen-lockfile in .smithers"
    )
    assert gate_idx is not None, "CI workflow must run scripts/gate.py for each matrix leg"
    assert node_idx < pnpm_install_idx < gate_idx

    if os.environ.get("CI") == "true" or os.environ.get("GITHUB_ACTIONS") == "true":
        assert _smithers_ready(), "Smithers sidecar tests must not skip in CI"


@requires_smithers
def test_tree_digest_watched_files_parity_between_python_and_ts(tmp_path: Path) -> None:
    """gate.py and gate-runner.ts agree on watched root files and ignore a directory with a watched name."""
    repo = _create_temp_repo(tmp_path, with_smithers=True)
    # Replace AGENTS.md with a directory to verify Python uses is_file() like TypeScript.
    (repo / "AGENTS.md").unlink()
    (repo / "AGENTS.md").mkdir()

    flows_dir = tmp_path / "parity-flows"
    proc_ts, rec_ts = _run_gate_cli(repo, ["docs"], flows_dir=flows_dir)
    assert proc_ts.returncode == 0, proc_ts.stderr
    proc_py, rec_py = _run_gate_cli(repo, ["docs", "--no-smithers"], flows_dir=flows_dir)
    assert proc_py.returncode == 0, proc_py.stderr

    assert (
        _gates_by_name(rec_ts)["docs"]["before_sha256"]
        == _gates_by_name(rec_py)["docs"]["before_sha256"]
    )


_SECRET_ENV = {
    "SWARMLAB_FAKE_SECRET": "do-not-leak",
    "OPENAI_API_KEY": "sk-test-do-not-leak",
    "NODE_AUTH_TOKEN": "npm-token-do-not-leak",
}
_ALLOWED_PROBE_ENV = {"SWARMLAB_PROBE_SETTING": "visible"}


def _env_probe_script(tmp_path: Path) -> Path:
    """Script that dumps its own environment as JSON to the path in argv[1]."""
    probe = tmp_path / "env_probe.py"
    probe.write_text(
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "Path(sys.argv[1]).write_text(json.dumps(dict(os.environ)), encoding='utf-8')\n",
        encoding="utf-8",
    )
    return probe


def _ts_env_rules() -> dict[str, Any]:
    """Read the env allowlist constants straight from .smithers/child-env.ts."""
    module_url = (SIDECAR_DIR / "child-env.ts").as_uri()
    script = (
        f"const m = await import({json.dumps(module_url)});\n"
        "process.stdout.write(JSON.stringify({\n"
        "  keys: m.ALLOWED_ENV_KEYS,\n"
        "  prefixes: m.ALLOWED_ENV_PREFIXES,\n"
        "  excluded: m.EXCLUDED_ENV_KEYS,\n"
        "  sensitive: m.SENSITIVE_ENV_KEY_PATTERN,\n"
        "  verdicts: Object.fromEntries(\n"
        "    JSON.parse(process.argv[1]).map((k) => [k, m.isAllowedEnvKey(k)])\n"
        "  ),\n"
        "}));\n"
    )
    probe_keys = [
        *_SECRET_ENV,
        *_ALLOWED_PROBE_ENV,
        "PATH",
        "HOME",
        "PYTHONPATH",
        "UV_INDEX_URL",
        "AWS_SECRET_ACCESS_KEY",
        "GITHUB_TOKEN",
        "SWARMLAB_FLOWS_DIR",
        "PYTEST_CURRENT_TEST",
        "RANDOM_UNLISTED_VAR",
        "LC_ALL",
    ]
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", script, json.dumps(probe_keys)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    return cast(dict[str, Any], json.loads(proc.stdout))


@requires_smithers
def test_env_allowlist_parity_between_python_fallback_and_ts() -> None:
    """scripts/gate.py and .smithers/child-env.ts share identical env allowlist rules."""
    gate_mod = _load_gate_module()
    ts_rules = _ts_env_rules()

    assert list(gate_mod.ALLOWED_ENV_KEYS) == ts_rules["keys"]
    assert list(gate_mod.ALLOWED_ENV_PREFIXES) == ts_rules["prefixes"]
    assert list(gate_mod.EXCLUDED_ENV_KEYS) == ts_rules["excluded"]
    assert ts_rules["sensitive"] == gate_mod.SENSITIVE_ENV_KEY_PATTERN

    verdicts = cast(dict[str, bool], ts_rules["verdicts"])
    for key, ts_allowed in verdicts.items():
        assert gate_mod._is_allowed_env_key(key) is ts_allowed, key
    for key in _SECRET_ENV:
        assert verdicts[key] is False
    assert verdicts["SWARMLAB_PROBE_SETTING"] is True
    assert verdicts["RANDOM_UNLISTED_VAR"] is False


@requires_smithers
def test_secret_env_stripped_in_smithers_and_python_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A secret env var never reaches gate children under either orchestrator."""
    repo = _create_temp_repo(tmp_path, with_smithers=True)
    probe = _env_probe_script(tmp_path)

    # 1. Smithers sidecar path (gate-runner.ts).
    ts_dump = tmp_path / "ts_env.json"
    gate_req = {
        "root": str(repo),
        "flows_dir": str(tmp_path / "env-leak-flows"),
        "python_version": "3.12",
        "timeout_ms": 30_000,
        "gates": [
            {"name": "env-probe", "commands": [[sys.executable, "-B", str(probe), str(ts_dump)]]}
        ],
    }
    proc_ts = subprocess.run(
        ["node", str(repo / ".smithers" / "gate-runner.ts")],
        cwd=repo,
        input=json.dumps(gate_req),
        env={**os.environ, **_SECRET_ENV, **_ALLOWED_PROBE_ENV},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_ts.returncode == 0, proc_ts.stderr
    ts_env = cast(dict[str, str], json.loads(ts_dump.read_text(encoding="utf-8")))

    # 2. --no-smithers python-fallback path (scripts/gate.py _run_gate).
    for key, value in {**_SECRET_ENV, **_ALLOWED_PROBE_ENV}.items():
        monkeypatch.setenv(key, value)
    py_dump = tmp_path / "py_env.json"
    gate_mod = _load_gate_module()
    prev_root = gate_mod.ROOT
    gate_mod.ROOT = repo
    try:
        py_result = gate_mod._run_gate(
            "env-probe", [[sys.executable, "-B", str(probe), str(py_dump)]], 30.0
        )
    finally:
        gate_mod.ROOT = prev_root
    assert py_result["verdict"] == "PASSED", py_result
    py_env = cast(dict[str, str], json.loads(py_dump.read_text(encoding="utf-8")))

    for child_env in (ts_env, py_env):
        for key in _SECRET_ENV:
            assert key not in child_env
        assert "do-not-leak" not in json.dumps(child_env)
        assert child_env["SWARMLAB_PROBE_SETTING"] == "visible"
        assert child_env["PYTHONDONTWRITEBYTECODE"] == "1"

    # Both orchestrators forward the same key set (the interpreter may add a few
    # of its own runtime keys, so compare on keys the parent actually provided).
    parent_keys = set(os.environ)
    assert {k for k in ts_env if k in parent_keys} == {k for k in py_env if k in parent_keys}


def _research_loop_cmd(flows_dir: Path, step_argv: list[str], problem_id: str) -> list[str]:
    return [
        "node",
        str(SIDECAR_DIR / "workflows" / "research-loop.ts"),
        "--root",
        str(REPO_ROOT),
        "--flows-dir",
        str(flows_dir),
        "--problem-id",
        problem_id,
        "--base-sha",
        "cafebabe",
        "--verifier-spec",
        '{"suite":"unit"}',
        "--environment-digest",
        "env-fixed",
        "--iterations",
        "1",
        "--step-argv-json",
        json.dumps(step_argv),
    ]


@requires_smithers
def test_research_loop_sanitized_step_env_and_env_digest_in_key(tmp_path: Path) -> None:
    """Step children never see secrets, and allowed env changes miss the guard/witness cache."""
    flows_dir = tmp_path / "rl-env-flows"
    dump_dir = tmp_path / "dumps"
    dump_dir.mkdir()
    runner = tmp_path / "env_step.py"
    runner.write_text(
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "verb = sys.argv[1]\n"
        "_ = json.loads(sys.stdin.read())\n"
        f"Path({str(dump_dir)!r}, verb + '.json').write_text("
        "json.dumps(dict(os.environ)), encoding='utf-8')\n"
        "out = {'ok': True}\n"
        "if verb == 'propose':\n"
        "    out['patch_diff'] = '+env\\n'\n"
        "elif verb == 'guard':\n"
        "    out['allowed'] = True\n"
        "elif verb == 'witness':\n"
        "    out['passed'] = True\n"
        "sys.stdout.write(json.dumps(out) + '\\n')\n",
        encoding="utf-8",
    )
    argv = ["python3", "-B", str(runner), "{verb}"]

    def run(extra: dict[str, str]) -> dict[str, Any]:
        base_env = {
            k: v
            for k, v in os.environ.items()
            if k not in _SECRET_ENV and k not in _ALLOWED_PROBE_ENV
        }
        proc = subprocess.run(
            _research_loop_cmd(flows_dir, argv, "prob-env-001"),
            cwd=REPO_ROOT,
            env={**base_env, **extra},
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        return cast(dict[str, Any], json.loads(proc.stdout))

    first = run({**_SECRET_ENV, **_ALLOWED_PROBE_ENV})
    for verb in ("propose", "guard", "witness", "record"):
        child_env = cast(
            dict[str, str], json.loads((dump_dir / f"{verb}.json").read_text(encoding="utf-8"))
        )
        for key in _SECRET_ENV:
            assert key not in child_env, f"{key} leaked into {verb}"
        assert child_env["SWARMLAB_PROBE_SETTING"] == "visible"
    assert isinstance(first["env_digest"], str)
    assert len(first["env_digest"]) == 64

    # Changing only a secret value does not perturb the env digest: still a hit.
    rotated = run({**_ALLOWED_PROBE_ENV, "OPENAI_API_KEY": "sk-rotated"})
    assert rotated["env_digest"] == first["env_digest"]
    assert rotated["iterations"][0]["guard"]["cache_hit"] is True
    assert rotated["iterations"][0]["witness"]["cache_hit"] is True

    # Changing an allowed execution-affecting var changes env_digest and misses cache.
    changed = run({"SWARMLAB_PROBE_SETTING": "different"})
    assert changed["env_digest"] != first["env_digest"]
    changed_iter = changed["iterations"][0]
    assert changed_iter["guard"]["cache_hit"] is False
    assert changed_iter["witness"]["cache_hit"] is False
    first_guard_digest = first["iterations"][0]["guard"]["input_digest"]
    assert changed_iter["guard"]["input_digest"] != first_guard_digest


@requires_smithers
def test_research_loop_solution_found_vs_ok(tmp_path: Path) -> None:
    """ok means the loop ran cleanly; solution_found is true only on a genuine witness pass."""
    flows_dir = tmp_path / "solution-flows"
    runner = tmp_path / "solution_step.py"
    runner.write_text(
        "import json, sys\n"
        "verb, mode = sys.argv[1], sys.argv[2]\n"
        "_ = json.loads(sys.stdin.read())\n"
        "out = {'ok': True}\n"
        "if verb == 'propose':\n"
        "    out['patch_diff'] = '+' + mode + '\\n'\n"
        "elif verb == 'guard':\n"
        "    out['allowed'] = mode != 'reject'\n"
        "elif verb == 'witness':\n"
        "    out['passed'] = mode == 'solve'\n"
        "sys.stdout.write(json.dumps(out) + '\\n')\n",
        encoding="utf-8",
    )

    def run(mode: str) -> tuple[int, dict[str, Any]]:
        proc = subprocess.run(
            _research_loop_cmd(
                flows_dir, ["python3", "-B", str(runner), "{verb}", mode], f"prob-{mode}"
            ),
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        return proc.returncode, cast(dict[str, Any], json.loads(proc.stdout))

    rc_solve, solved = run("solve")
    assert rc_solve == 0
    assert solved["status"] == "PASSED"
    assert solved["ok"] is True
    assert solved["solution_found"] is True

    rc_no_witness, no_witness = run("no-witness")
    assert rc_no_witness == 0
    assert no_witness["status"] == "GUARD_PASSED_NO_WITNESS_PASS"
    assert no_witness["ok"] is True
    assert no_witness["solution_found"] is False

    rc_reject, rejected = run("reject")
    assert rc_reject == 1
    assert rejected["status"] == "NO_PATCH_PASSED_GUARD"
    assert rejected["ok"] is False
    assert rejected["solution_found"] is False


@requires_smithers
def test_quint_version_changes_test_digest(tmp_path: Path) -> None:
    repo = _create_temp_repo(tmp_path, with_smithers=True)
    cli = tmp_path / "quint"
    request = {
        "root": str(repo),
        "flows_dir": str(tmp_path / "flows"),
        "python_version": "3.12",
        "timeout_ms": 5000,
        "gates": [{"name": "test", "commands": [[sys.executable, "-B", "-V"]]}],
    }
    digests: set[str] = set()
    for version in ("0.33.1", "0.33.2"):
        cli.write_text(f"#!/bin/sh\necho {version}\n", encoding="utf-8")
        cli.chmod(0o755)
        result = subprocess.run(
            ["node", str(repo / ".smithers/gate-runner.ts")],
            cwd=repo,
            input=json.dumps(request),
            capture_output=True,
            text=True,
            check=True,
            env=dict(os.environ, PATH=f"{tmp_path}:{os.environ['PATH']}"),
        )
        digests.add(json.loads(result.stdout)["gates"][0]["input_digest"])
    assert len(digests) == 2


@requires_smithers
def test_empty_python_version_bypasses_warm_sidecar_cache(tmp_path: Path) -> None:
    repo = _create_temp_repo(tmp_path, with_smithers=True)
    flows_dir = tmp_path / "flows"

    def run(python_version: str) -> dict[str, Any]:
        request = {
            "root": str(repo),
            "flows_dir": str(flows_dir),
            "python_version": python_version,
            "timeout_ms": 5000,
            "gates": [{"name": "lint", "commands": [[sys.executable, "-B", "-V"]]}],
        }
        result = subprocess.run(
            ["node", str(repo / ".smithers/gate-runner.ts")],
            cwd=repo,
            input=json.dumps(request),
            capture_output=True,
            text=True,
            check=True,
        )
        gate = cast(dict[str, Any], json.loads(result.stdout)["gates"][0])
        assert gate["ok"] is True
        return gate

    assert run("3.12")["cache_hit"] is False
    assert run("3.12")["cache_hit"] is True
    with contextlib.closing(sqlite3.connect(flows_dir / "step-cache.sqlite")) as db:
        query = "SELECT * FROM flows_step_cache"
        warm_rows = db.execute(query).fetchall()
        assert len(warm_rows) == 1
        assert run("")["cache_hit"] is False
        assert db.execute(query).fetchall() == warm_rows


def test_test_and_quint_targets_track_specs_and_problems() -> None:
    package = (SIDECAR_DIR / "PACKAGE.ts").read_text()
    sources = package.split("const test = S.Filegroup({", 1)[1].split("});", 1)[0]
    assert 'S.glob("//specs/**")' in sources
    assert 'S.glob("//problems/**")' in sources
    assert "quint: test" in package.split("targets:", 1)[1]
