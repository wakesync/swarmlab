"""Tests for the Smithers TypeScript sidecar, gate caching, and research loop."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, cast

import pytest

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
        "scripts/arch_lint.py",
        "scripts/docs_check.py",
    ):
        shutil.copy2(REPO_ROOT / rel, repo / rel)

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

    if with_smithers:
        target_sidecar = repo / ".smithers"
        (target_sidecar / "workflows").mkdir(parents=True)
        for name in (
            "package.json",
            "pnpm-lock.yaml",
            "tsconfig.json",
            "WORKSPACE.ts",
            "PACKAGE.ts",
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
) -> tuple[subprocess.CompletedProcess[str], dict[str, Any]]:
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["UV_CACHE_DIR"] = _shared_uv_cache_dir()
    if flows_dir is not None:
        env["SWARMLAB_FLOWS_DIR"] = str(flows_dir)
    else:
        env.pop("SWARMLAB_FLOWS_DIR", None)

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
    assert set(by_name.keys()) == {"lint", "types", "test", "arch", "docs"}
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
    """Smithers caches passing gates, hits 100% on warm runs, and respects narrowed read-sets."""
    repo = _create_temp_repo(tmp_path, with_smithers=True)
    flows_dir = tmp_path / "isolated-flows"

    # 1. Cold run: all 5 gates execute fresh and populate SQLite step cache.
    proc1, receipt1 = _run_gate_cli(repo, ["all"], flows_dir=flows_dir)
    assert proc1.returncode == 0, f"stdout:\n{proc1.stdout}\nstderr:\n{proc1.stderr}"
    assert receipt1["ok"] is True
    assert receipt1["orchestrator"] == "smithers"
    assert (flows_dir / "step-cache.sqlite").is_file()

    gates1 = _gates_by_name(receipt1)
    assert set(gates1.keys()) == {"lint", "types", "test", "arch", "docs"}
    for gate in gates1.values():
        assert gate["ok"] is True
        assert gate["orchestrator"] == "smithers"
        assert gate["cache_hit"] is False
        assert isinstance(gate["input_digest"], str)
        assert len(gate["input_digest"]) == 64

    # 2. Warm unchanged run: 100% cache hit in under 5 seconds.
    t0 = time.monotonic()
    proc2, receipt2 = _run_gate_cli(repo, ["all"], flows_dir=flows_dir)
    warm_elapsed = time.monotonic() - t0
    assert proc2.returncode == 0, f"stdout:\n{proc2.stdout}\nstderr:\n{proc2.stderr}"
    assert warm_elapsed < 5.0, f"Warm cached run took {warm_elapsed:.3f}s (expected < 5s)"
    assert receipt2["ok"] is True
    assert receipt2["orchestrator"] == "smithers"

    gates2 = _gates_by_name(receipt2)
    for name, gate in gates2.items():
        assert gate["ok"] is True
        assert gate["orchestrator"] == "smithers"
        assert gate["cache_hit"] is True, f"Expected cache hit for {name}"
        assert gate["input_digest"] == gates1[name]["input_digest"]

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
        "    out = {'ok': True, 'attempt_id': f\"att-{payload['iteration_index']}-{payload['repair_turn']}\", 'patch_diff': 'diff --git a/x.py b/x.py\\n+x = 1\\n'}\n"
        "elif verb == 'guard':\n"
        "    out = {'ok': True, 'allowed': True, 'violations': []}\n"
        "elif verb == 'witness':\n"
        "    out = {'ok': True, 'passed': True, 'score': 1.0, 'verifier_spec': payload['verifier_spec']}\n"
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


def test_gate_fail_closed_expected_targets_and_verdicts() -> None:
    """Missing, duplicate, empty, or malformed targets must resolve to INFRA_FAIL."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "swarmlab_gate", REPO_ROOT / "scripts" / "gate.py"
    )
    assert spec is not None and spec.loader is not None
    gate_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate_mod)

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
