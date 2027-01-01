"""Sharded test gate: every test file runs in exactly one CI leg."""

from __future__ import annotations

import argparse
import contextlib
import gc
import importlib.util
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import time
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
CI_SHARDS = 16


def _load_gate() -> Any:
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec = importlib.util.spec_from_file_location("gate_shards", ROOT / "scripts/gate.py")
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.dont_write_bytecode = previous


gate = _load_gate()


def _capture_commands(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, argv: list[str]
) -> dict[str, list[list[str]]]:
    """Run gate.main with execution stubbed out and return the commands per gate."""
    seen: dict[str, list[list[str]]] = {}

    def fake_run(name: str, cmds: list[list[str]], _timeout: float) -> dict[str, object]:
        seen[name] = cmds
        return {"gate": name, "verdict": "PASSED", "ok": True}

    files = gate._discover_test_files()
    monkeypatch.setattr(gate, "_run_gate", fake_run)
    monkeypatch.setattr(gate, "_discover_test_files", lambda: files)
    commands = gate._gate_commands()
    monkeypatch.setattr(gate, "_gate_commands", lambda: commands)
    monkeypatch.setattr(gate, "ROOT", tmp_path)
    assert gate.main([*argv, "--no-smithers"]) == 0
    return seen


@pytest.mark.parametrize("total", [1, 2, 3, 4, 6, 8, 10, CI_SHARDS])
def test_shards_cover_every_test_file_exactly_once(total: int) -> None:
    tests_dir = ROOT / "tests"
    expected = sorted(
        p.relative_to(ROOT).as_posix()
        for p in {*tests_dir.rglob("test_*.py"), *tests_dir.rglob("*_test.py")}
        if p.is_file()
    )
    files = gate._discover_test_files()
    assert files == expected
    assert "tests/test_gate_shards.py" in files

    shards = gate._partition_tests(files, total)
    assert len(shards) == total
    assert all(shards)
    # Equal as sorted lists, so nothing is dropped and nothing is repeated.
    assert sorted(name for shard in shards for name in shard) == expected


def test_partition_is_deterministic_and_ignores_input_order() -> None:
    files = gate._discover_test_files()
    assert gate._partition_tests(files, CI_SHARDS) == gate._partition_tests(files[::-1], CI_SHARDS)


def test_unmeasured_files_spread_evenly_despite_skewed_known_costs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    known = {f"tests/test_known_{i}.py": 100 for i in range(9)}
    monkeypatch.setattr(gate, "TEST_SECONDS", known)
    new = [f"tests/test_new_{i}.py" for i in range(20)]
    files = [*known, *new]
    shards = gate._partition_tests(files, 10)
    assert shards == gate._partition_tests(files[::-1], 10)
    assert sorted(name for shard in shards for name in shard) == sorted(files)
    assert all(len(set(shard).intersection(new)) == 2 for shard in shards)


def test_ci_shards_are_balanced_by_recorded_seconds() -> None:
    loads = [
        sum(gate.TEST_SECONDS.get(name, gate.DEFAULT_TEST_SECONDS) for name in shard)
        for shard in gate._partition_tests(gate._discover_test_files(), CI_SHARDS)
    ]
    # Leave half the timeout free: hosted runners vary, and new tests start unmeasured.
    assert max(loads) < gate.DEFAULT_GATE_TIMEOUT_SECONDS / 2, loads
    assert max(loads) <= 1.15 * sum(loads) / len(loads), loads


def test_slow_files_that_once_overloaded_shards_are_measured() -> None:
    """Counted at the default cost, these files pushed CI shards past the gate timeout."""
    slow = {
        "tests/test_coordination_ablation.py",
        "tests/test_itf_durable_recovery.py",
        "tests/test_itf_rlvr_env.py",
        "tests/test_itf_sandbox_witness.py",
        "tests/test_replay_fp2_patches.py",
        "tests/test_swarm_ci_runner.py",
    }
    assert slow <= set(gate._discover_test_files())
    costs = {name: gate.TEST_SECONDS.get(name, gate.DEFAULT_TEST_SECONDS) for name in slow}
    assert min(costs.values()) > 10 * gate.DEFAULT_TEST_SECONDS, costs


def test_recorded_seconds_are_fresh() -> None:
    files = gate._discover_test_files()
    stale = sorted(set(gate.TEST_SECONDS) - set(files))
    assert not stale, f"remove deleted files from TEST_SECONDS: {stale}"
    bad = {k: v for k, v in gate.TEST_SECONDS.items() if not (math.isfinite(v) and v > 0)}
    assert not bad, bad
    # New files may start unmeasured. At 14% they hid a 145 s file and overloaded one shard.
    unmeasured = sorted(set(files) - set(gate.TEST_SECONDS))
    assert len(unmeasured) <= len(files) // 10, (
        f"measure these in TEST_SECONDS, see docs/playbooks/gate-triage.md: {unmeasured}"
    )


_SKIP_OUTPUT = """\
..s.ss                                                                   [100%]
- generated xml file: /repo/.runs/gates/junit-shard-1-of-16.xml -
=========================== short test summary info ============================
SKIPPED [2] tests/test_a.py:12: tool: not installed
SKIPPED [1] tests/test_b.py:7: needs KVM
XFAIL tests/test_c.py::test_known - later
3 passed, 3 skipped, 1 xfailed in 61.20s (0:01:01)
"""
_SKIP_ENTRIES = [
    "[2] tests/test_a.py:12: tool: not installed",
    "[1] tests/test_b.py:7: needs KVM",
]


_SKIP_CASES: list[tuple[str, tuple[int, list[str]] | None]] = [
    (_SKIP_OUTPUT, (3, _SKIP_ENTRIES)),
    ("..\n2 passed in 0.10s\n", (0, [])),
    ("===== 1 passed, 2 skipped in 0.10s =====\n", (2, [])),
    ("\x1b[32m1 passed\x1b[0m, \x1b[33m1 skipped\x1b[0m\x1b[32m in 0.1s\x1b[0m\n", (1, [])),
    ("no tests ran in 0.01s\n", (0, [])),
    ("1 passed in 1m 2s\n", (0, [])),
    ("1 passed, 2 skipped, 1 warning, 1 deselected, 1 rerun in 1m 2.5s\n", (2, [])),
    ("===== 1 passed, 1 error in 0.12s =====\n", (0, [])),
    (
        "=========================== short test summary info ============================\n"
        "SKIPPED [1] tests/conftest.py: needs env\n"
        "1 passed, 1 skipped in 0.12s\n",
        (1, ["[1] tests/conftest.py: needs env"]),
    ),
    # Text printed by a failing test is not the report.
    ("SKIPPED [9] x.py:1: fake\n9 skipped in 1.0s\n1 failed in 0.10s\n", (0, [])),
    ("SKIPPED [9] x.py:1: fake\n1 passed, 1 skipped in 0.10s\n", (1, [])),
    ("SKIPPED [9] x.py:1: fake\n" + _SKIP_OUTPUT, (3, _SKIP_ENTRIES)),
    # Corrupt, truncated, or non-terminal output must read as unknown, not zero skips.
    ("", None),
    ("..s.", None),
    ("1 garbage in ..s", None),
    ("2 passed in 0.1s\n..s.", None),
    ("2 passed in ..s\n", None),
    ("1 passed, 1 garbage in 0.10s\n", None),
    ("===== 1 passed in 0.10s\n", None),
]


@pytest.mark.parametrize(("stdout", "expected"), _SKIP_CASES)
def test_pytest_skips_are_parsed(stdout: str, expected: tuple[int, list[str]] | None) -> None:
    assert gate._parse_pytest_skips(stdout) == expected


def test_skips_match_a_real_pytest_run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    (tmp_path / "test_real.py").write_text(
        "import pytest\n\n"
        "@pytest.mark.parametrize('n', [1, 2])\n"
        "@pytest.mark.skip(reason='no tool')\n"
        "def test_skip(n): pass\n\n"
        "@pytest.mark.xfail\n"
        "def test_xfail(): assert False\n\n"
        "def test_ok(): pass\n"
    )
    # Developer PYTEST_ADDOPTS (for example -q doubled into -qq) must not perturb the run.
    monkeypatch.setenv("PYTEST_ADDOPTS", "-q")
    env = {k: v for k, v in os.environ.items() if k != "PYTEST_ADDOPTS"}
    proc = subprocess.run(
        [sys.executable, "-B", "-m", "pytest", "-q", "-ra", "-p", "no:cacheprovider", "."],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout
    parsed = gate._parse_pytest_skips(proc.stdout)
    assert parsed is not None
    count, entries = parsed
    assert count == 2
    (entry,) = entries
    assert entry.startswith("[2] test_real.py:") and entry.endswith(": no tool")


def test_skips_are_summed_over_shards_or_left_unknown() -> None:
    def result(*outputs: str) -> dict[str, Any]:
        commands = [{"cmd": ["uv", "run", "pytest"], "stdout": out} for out in outputs]
        return {"gate": "test", "verdict": "PASSED", "ok": True, "commands": commands}

    both = result(_SKIP_OUTPUT, _SKIP_OUTPUT)
    gate._record_skips(both)
    assert both["skipped_count"] == 6 and both["skipped_tests"] == _SKIP_ENTRIES * 2
    assert gate._skip_summary(both) == ("  skipped: 6 in tests/test_a.py (4), tests/test_b.py (2)")
    for partial in (result(_SKIP_OUTPUT, ""), result()):
        gate._record_skips(partial)
        assert "skipped_count" not in partial
        assert gate._skip_summary(partial) is None


def test_skip_summary_counts_conftest_skips_without_line_numbers() -> None:
    output = (
        "=========================== short test summary info ============================\n"
        "SKIPPED [2] tests/conftest.py: needs KVM\n"
        "SKIPPED [1] tests/test_a.py:12: tool: not installed\n"
        "SKIPPED [3] tests/test_a.py: conftest hook skip\n"
        "1 passed, 6 skipped in 0.45s\n"
    )
    result: dict[str, Any] = {
        "gate": "test",
        "verdict": "PASSED",
        "ok": True,
        "commands": [{"cmd": ["uv", "run", "pytest"], "stdout": output}],
    }
    gate._record_skips(result)
    assert result["skipped_count"] == 6
    assert result["skipped_tests"] == [
        "[2] tests/conftest.py: needs KVM",
        "[1] tests/test_a.py:12: tool: not installed",
        "[3] tests/test_a.py: conftest hook skip",
    ]
    assert gate._skip_summary(result) == (
        "  skipped: 6 in tests/conftest.py (2), tests/test_a.py (4)"
    )


@pytest.mark.parametrize(
    "bad_commands",
    [
        None,
        "not-a-list",
        [None],
        [{"cmd": None, "stdout": "1 passed in 0.10s\n"}],
        [{"cmd": ["pytest", 123], "stdout": "1 passed in 0.10s\n"}],
        [{"cmd": ["pytest"], "stdout": None}],
    ],
)
def test_malformed_sidecar_and_command_payloads_do_not_crash_reporting(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    bad_commands: Any,
) -> None:
    sidecar_gate: dict[str, Any] = {
        "gate": "test",
        "verdict": "PASSED",
        "ok": True,
        "cache_hit": False,
        "input_digest": "a" * 64,
        "commands": bad_commands,
    }
    sidecar_payload = json.dumps({"expected_targets": ["test"], "gates": [sidecar_gate]})
    assert gate._parse_runner_gates(sidecar_payload, ["test"]) is None

    # Direct _record_skips must also stay defensive and leave skips unknown.
    direct = dict(sidecar_gate)
    gate._record_skips(direct)
    assert "skipped_count" not in direct
    assert gate._skip_summary(direct) is None

    # Sidecar rejection falls back to Python, writes a receipt, and preserves exit code.
    def fake_sidecar(*_args: object, **_kwargs: object) -> tuple[int, str, str, bool]:
        return 0, sidecar_payload, "", False

    def fake_run(name: str, cmds: list[list[str]], _timeout: float) -> dict[str, object]:
        return {
            "gate": name,
            "verdict": "PASSED",
            "ok": True,
            "commands": [
                {"cmd": cmd, "returncode": 0, "stdout": "2 passed in 0.10s\n"} for cmd in cmds
            ],
        }

    sidecar_root = tmp_path / "sidecar"
    sidecar_root.mkdir()
    monkeypatch.setattr(gate, "ROOT", sidecar_root)
    monkeypatch.setattr(gate, "_smithers_available", lambda: True)
    monkeypatch.setattr(gate, "_run_with_process_group_timeout", fake_sidecar)
    monkeypatch.setattr(gate, "_run_gate", fake_run)
    assert gate.main(["test"]) == 0
    (sidecar_receipt_path,) = (sidecar_root / ".runs/gates").glob("receipt-*.json")
    sidecar_receipt = json.loads(sidecar_receipt_path.read_text("utf-8"))
    assert sidecar_receipt["ok"] is True
    assert sidecar_receipt["orchestrator"] == "python-fallback"
    assert "unexpected response" in sidecar_receipt["smithers_error"]

    # Even if a malformed GateResult reaches main directly, receipt creation and exit code hold.
    def fake_malformed_run(name: str, _cmds: list[list[str]], _timeout: float) -> dict[str, Any]:
        return {
            "gate": name,
            "verdict": "FAILED",
            "ok": False,
            "commands": bad_commands,
        }

    direct_root = tmp_path / "direct"
    direct_root.mkdir()
    monkeypatch.setattr(gate, "ROOT", direct_root)
    monkeypatch.setattr(gate, "_run_gate", fake_malformed_run)
    assert gate.main(["test", "--no-smithers"]) == 1
    (direct_receipt_path,) = (direct_root / ".runs/gates").glob("receipt-*.json")
    direct_receipt = json.loads(direct_receipt_path.read_text("utf-8"))
    assert direct_receipt["ok"] is False
    assert "skipped_count" not in direct_receipt["gates"][0]


@pytest.mark.parametrize("skipping", [False, True])
def test_main_reports_skips_without_changing_the_verdict(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    skipping: bool,
) -> None:
    stdout = _SKIP_OUTPUT if skipping else "2 passed in 0.10s\n"

    def fake_run(name: str, cmds: list[list[str]], _timeout: float) -> dict[str, object]:
        commands = [{"cmd": cmd, "returncode": 0, "stdout": stdout} for cmd in cmds]
        return {"gate": name, "verdict": "PASSED", "ok": True, "commands": commands}

    monkeypatch.setattr(gate, "ROOT", tmp_path)
    monkeypatch.setattr(gate, "_run_gate", fake_run)
    assert gate.main(["test", "--no-smithers"]) == 0
    line = "  skipped: 3 in tests/test_a.py (2), tests/test_b.py (1)"
    assert (line in capsys.readouterr().out.splitlines()) is skipping
    (path,) = (tmp_path / ".runs/gates").glob("receipt-*.json")
    receipt = json.loads(path.read_text("utf-8"))
    assert receipt["ok"] is True
    (recorded,) = receipt["gates"]
    assert recorded["verdict"] == "PASSED"
    assert recorded["skipped_count"] == (3 if skipping else 0)
    assert recorded["skipped_tests"] == (_SKIP_ENTRIES if skipping else [])


@pytest.mark.parametrize("raw", [None, "", "abc", "0", "-1", "nan", "inf", "-inf", "1e999"])
def test_default_timeout_fires_before_the_ci_job_limit(
    monkeypatch: pytest.MonkeyPatch, raw: str | None
) -> None:
    if raw is None:
        monkeypatch.delenv("SWARMLAB_GATE_TIMEOUT_SECONDS", raising=False)
    else:
        monkeypatch.setenv("SWARMLAB_GATE_TIMEOUT_SECONDS", raw)
    assert gate._gate_timeout_seconds() == 900.0
    workflow = cast(
        dict[str, Any], yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text("utf-8"))
    )
    # Setup and the receipt upload need the rest of the job.
    assert workflow["jobs"]["gate"]["timeout-minutes"] * 60 - gate._gate_timeout_seconds() >= 300


def test_discovery_matches_pytest_patterns(tmp_path: Path) -> None:
    for name in ("tests/test_a.py", "tests/sub/test_b.py", "tests/c_test.py", "tests/helper.py"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    assert gate._discover_test_files(tmp_path) == [
        "tests/c_test.py",
        "tests/sub/test_b.py",
        "tests/test_a.py",
    ]


@pytest.mark.parametrize(
    "spec",
    ["0/4", "5/4", "1/0", "0/0", "-1/4", "1", "", "/", "1/", "/4", "a/b", "1/4/4", " 1/4", "1/4\n"],
)
def test_invalid_shard_specs_are_rejected(spec: str) -> None:
    with pytest.raises(argparse.ArgumentTypeError):
        gate._parse_shard(spec)
    with pytest.raises(SystemExit) as exc:
        gate.main(["test", f"--shard={spec}"])
    assert exc.value.code == 2


@pytest.mark.parametrize("target", ["all", "static", "lint"])
def test_shard_is_only_valid_for_the_test_gate(target: str) -> None:
    with pytest.raises(SystemExit) as exc:
        gate.main([target, "--shard", "1/4"])
    assert exc.value.code == 2


def test_empty_shard_fails_instead_of_running_the_whole_suite(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(gate, "_discover_test_files", lambda: ["tests/test_only.py"])
    with pytest.raises(SystemExit) as exc:
        gate.main(["test", "--shard", "2/2"])
    assert exc.value.code == 2


def test_all_stays_unsharded(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    seen = _capture_commands(monkeypatch, tmp_path, ["all"])
    assert list(seen) == ["lint", "types", "quint", "test", "arch", "docs", "locks"]
    assert seen["test"] == [
        ["uv", "run", "--locked", "pytest", f"--deselect={gate.QUINT_TEST}"],
    ]


@pytest.mark.parametrize(
    ("name", "script"),
    [("arch", "arch_lint.py"), ("docs", "docs_check.py"), ("locks", "spec_lock.py")],
)
def test_integrity_gate_fails_closed_without_its_script(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, name: str, script: str
) -> None:
    expected = gate._gate_commands()
    assert expected[name] == [["uv", "run", "--locked", "python3", "-B", f"scripts/{script}"]]
    monkeypatch.setattr(gate, "ROOT", tmp_path)
    monkeypatch.setattr(gate, "_cancel", False)
    assert gate._gate_commands() == expected
    # Run the script itself without uv, which needs a project.
    command = [sys.executable, *expected[name][0][4:]]
    result = gate._run_gate(name, [command], 60.0)
    assert result["verdict"] == "FAILED" and result["ok"] is False
    assert script in result["commands"][0]["stderr"]


@pytest.mark.parametrize("name", ["problems/p/lock.json", "specs/a.dfy", "uv.lock"])
def test_tree_digest_covers_locked_inputs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, name: str
) -> None:
    monkeypatch.setattr(gate, "ROOT", tmp_path)
    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("a")
    before = gate._tree_digest()
    path.write_text("b")
    after = gate._tree_digest()
    assert before[0] != after[0] and before[1] == after[1] == []


def _run_parallel(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, verdicts: dict[str, list[str]]
) -> tuple[list[dict[str, Any]], list[tuple[str, list[list[str]]]]]:
    """Run every gate with three jobs. ``verdicts`` lists results per gate or test file."""
    calls: list[tuple[str, list[list[str]]]] = []

    def fake_run(name: str, cmds: list[list[str]], _limit: float, _tree: str) -> dict[str, object]:
        calls.append((name, cmds))
        key = next((arg for arg in cmds[0] if arg in verdicts), name)
        queue = verdicts.get(key, [])
        verdict = queue.pop(0) if queue else "PASSED"
        return {"gate": name, "verdict": verdict, "ok": verdict == "PASSED", "commands": []}

    files = gate._discover_test_files()
    monkeypatch.setattr(gate, "_run_gate", fake_run)
    monkeypatch.setattr(gate, "_discover_test_files", lambda: files)
    commands = gate._gate_commands()
    monkeypatch.setattr(gate, "ROOT", tmp_path)
    return gate._run_gates_parallel(list(commands), commands, 60.0, 3), calls


def test_parallel_run_covers_every_gate_and_test_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    results, calls = _run_parallel(monkeypatch, tmp_path, {})
    order = ["lint", "types", "quint", "test", "arch", "docs", "locks"]
    assert sorted(result["gate"] for result in results) == sorted(order)
    assert all(result["ok"] for result in results)
    assert sorted(name for name, _ in calls if name != "test") == sorted(set(order) - {"test"})
    ran = [arg for name, cmds in calls if name == "test" for arg in cmds[0]]
    assert sorted(a for a in ran if a.startswith("tests/")) == gate._discover_test_files()


def test_parallel_failures_are_confirmed_alone(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    file = "tests/test_gate_shards.py"

    def verdict(replies: dict[str, list[str]], name: str = "test") -> str:
        with monkeypatch.context() as patch:
            results, _ = _run_parallel(patch, tmp_path, replies)
        (result,) = (r for r in results if r["gate"] == name)
        assert result.get("ok") is True or result["verdict"] != "PASSED"
        return result["verdict"]

    assert verdict({file: ["FAILED", "FAILED"]}) == "FAILED"
    # Load broke the shard, so nothing is proven either way.
    assert verdict({file: ["FAILED", "PASSED"]}) == "INFRA_FAIL"
    assert verdict({file: ["INFRA_FAIL"]}) == "INFRA_FAIL"
    assert verdict({"lint": ["FAILED"]}, "lint") == "FAILED"


def test_parallel_run_fails_if_the_tree_changes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    trees: list[tuple[str, list[str]]] = [("a", []), ("b", [])]
    monkeypatch.setattr(gate, "_tree_digest", lambda: trees.pop(0))
    results, _ = _run_parallel(monkeypatch, tmp_path, {})
    assert {result["verdict"] for result in results} == {"INFRA_FAIL"}


@pytest.mark.parametrize(
    "argv", [["--jobs", "0"], ["--jobs", "65"], ["test", "--shard", "1/4", "--jobs", "2"]]
)
def test_invalid_jobs_are_rejected(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        gate.main(argv)
    assert exc.value.code == 2


# Stands in for uv. It ignores SIGTERM, as a stuck test run might, and has a child.
_STUBBORN = """#!{python} -B
import os, signal, subprocess, sys, time
from pathlib import Path
signal.signal(signal.SIGTERM, signal.SIG_IGN)
subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
Path({started!r}, str(os.getpgrp())).touch()
time.sleep(120)
"""


def _group_exists(group: int) -> bool:
    try:
        os.killpg(group, 0)
    except ProcessLookupError:
        return False
    return True


def _until(condition: Callable[[], bool]) -> None:
    deadline = time.monotonic() + 20
    while not condition():
        assert time.monotonic() < deadline
        time.sleep(0.02)


@pytest.mark.parametrize("jobs", [1, 2])
@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM])
def test_signal_stops_every_command(tmp_path: Path, signum: signal.Signals, jobs: int) -> None:
    started, uv = tmp_path / "started", tmp_path / "bin/uv"
    for directory in (started, uv.parent, tmp_path / "scripts"):
        directory.mkdir()
    shutil.copyfile(ROOT / "scripts/gate.py", tmp_path / "scripts/gate.py")
    uv.write_text(_STUBBORN.format(python=sys.executable, started=str(started)))
    uv.chmod(0o755)
    # The first two static gates run uv, and the later ones are still queued.
    argv = ["scripts/gate.py", "static", "--no-smithers", "--jobs", str(jobs)]
    proc = subprocess.Popen(
        [sys.executable, "-B", *argv],
        cwd=tmp_path,
        env={**os.environ, "PATH": f"{uv.parent}{os.pathsep}{os.environ['PATH']}"},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    groups: list[int] = []
    try:
        _until(lambda: len(list(started.iterdir())) == jobs)
        groups = [int(path.name) for path in started.iterdir()]
        assert all(map(_group_exists, groups))
        proc.send_signal(signum)
        # A second signal must not cut the cleanup short.
        time.sleep(0.05)
        proc.send_signal(signal.SIGTERM)
        out, err = proc.communicate(timeout=15)
        assert proc.returncode == 128 + signum, err
        assert out == "" and f"stopped by signal {int(signum)}" in err
        _until(lambda: not any(map(_group_exists, groups)))
        assert len(list(started.iterdir())) == jobs
        assert not list((tmp_path / ".runs/gates").iterdir())
    finally:
        proc.kill()
        proc.communicate()
        for group in groups:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(group, signal.SIGKILL)


# Leaves a child that holds no pipe, signals the gate, then exits 0 at once.
_QUICK_LEADER = """
import os, subprocess, sys
from pathlib import Path
null = subprocess.DEVNULL
sleeper = [sys.executable, "-c", "import time; time.sleep(120)"]
subprocess.Popen(sleeper, stdin=null, stdout=null, stderr=null)
Path(sys.argv[1]).write_text(str(os.getpgrp()))
os.kill(os.getppid(), int(sys.argv[2]))
"""


@pytest.mark.skipif(not hasattr(os, "waitid"), reason="requires a non-reaping ownership check")
@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM])
def test_signal_stops_the_child_of_a_command_that_just_exited(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, signum: signal.Signals
) -> None:
    # No poll can expire first, so communicate() returns normally after the signal.
    monkeypatch.setattr(gate, "CANCEL_POLL_SECONDS", 60.0)
    monkeypatch.setattr(gate, "_cancel", False)
    group_file = tmp_path / "group"
    cmd = [sys.executable, "-c", _QUICK_LEADER, str(group_file), str(int(signum))]
    try:
        with gate._cancel_on_signals() as received:
            with pytest.raises(gate.Cancelled):
                gate._run_with_process_group_timeout(
                    cmd, cwd=tmp_path, env=None, timeout_seconds=60.0
                )
            assert received == [signum] and not gate._active
            group = int(group_file.read_text())
            _until(lambda: not _group_exists(group))
            received.clear()
    finally:
        if group_file.exists():
            with contextlib.suppress(ProcessLookupError):
                os.killpg(int(group_file.read_text()), signal.SIGKILL)


def test_main_restores_signal_handlers(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    before = [signal.getsignal(signum) for signum in (signal.SIGINT, signal.SIGTERM)]
    _capture_commands(monkeypatch, tmp_path, ["lint"])
    assert [signal.getsignal(signum) for signum in (signal.SIGINT, signal.SIGTERM)] == before


_NEEDS_SIGCHLD = pytest.mark.skipif(
    not hasattr(signal, "SIGCHLD"), reason="platform has no SIGCHLD"
)


def _patch_sigchld(monkeypatch: pytest.MonkeyPatch, disposition: Callable[[], object]) -> None:
    """Fake the SIGCHLD disposition. Forbid changing it and starting commands."""
    real_getsignal, real_signal = signal.getsignal, signal.signal

    def getsignal(signum: int) -> object:
        return disposition() if signum == signal.SIGCHLD else real_getsignal(signum)

    def set_signal(signum: int, handler: Any) -> object:
        assert signum != signal.SIGCHLD, "changed the SIGCHLD disposition"
        return real_signal(signum, handler)

    def popen(*_args: object, **_kwargs: object) -> None:
        pytest.fail("started a command")

    monkeypatch.setattr(gate.signal, "getsignal", getsignal)
    monkeypatch.setattr(gate.signal, "signal", set_signal)
    monkeypatch.setattr(gate, "_Command", popen)


_NONDEFAULT_SIGCHLD = pytest.mark.parametrize(
    "disposition",
    [signal.SIG_IGN, None, signal.default_int_handler],
    ids=["ignored", "unknown", "custom"],
)


@_NEEDS_SIGCHLD
@_NONDEFAULT_SIGCHLD
def test_main_refuses_nondefault_sigchld_before_receipts(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    disposition: object,
) -> None:
    monkeypatch.setattr(gate, "ROOT", tmp_path)
    _patch_sigchld(monkeypatch, lambda: disposition)
    with pytest.raises(SystemExit) as exc:
        gate.main(["lint", "--no-smithers"])
    assert exc.value.code == 2
    assert "SIGCHLD must be SIG_DFL" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


@_NEEDS_SIGCHLD
@_NONDEFAULT_SIGCHLD
def test_command_refuses_nondefault_sigchld_before_launch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, disposition: object
) -> None:
    locked: list[bool] = []

    def observe() -> object:
        locked.append(gate._active_lock.locked())
        return disposition

    def run() -> None:
        gate._run_with_process_group_timeout(["x"], cwd=tmp_path, env=None, timeout_seconds=1.0)

    _patch_sigchld(monkeypatch, observe)
    monkeypatch.setattr(gate, "_cancel", False)
    with pytest.raises(RuntimeError, match="SIGCHLD must be SIG_DFL"):
        run()
    assert locked == [True]
    assert not gate._active and not gate._active_lock.locked()
    # Cancellation is checked first.
    monkeypatch.setattr(gate, "_cancel", True)
    with pytest.raises(gate.Cancelled):
        run()
    assert locked == [True]


@_NEEDS_SIGCHLD
@pytest.mark.parametrize("jobs", [1, 2])
def test_sigchld_changed_after_startup_leaves_no_receipt(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, jobs: int
) -> None:
    seen: list[object] = []

    def change_after_first() -> object:
        seen.append(None)
        return signal.SIG_DFL if len(seen) == 1 else signal.SIG_IGN

    monkeypatch.setattr(gate, "ROOT", tmp_path)
    monkeypatch.setattr(gate, "_cancel", False)
    _patch_sigchld(monkeypatch, change_after_first)
    with pytest.raises(RuntimeError, match="SIGCHLD must be SIG_DFL"):
        gate.main(["lint", "--no-smithers", "--jobs", str(jobs)])
    assert len(seen) == 2
    assert not list((tmp_path / ".runs/gates").iterdir())


@_NEEDS_SIGCHLD
@pytest.mark.parametrize("cancelled", [False, True])
def test_sigchld_changed_during_wait_rejects_status_after_cancellation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, cancelled: bool
) -> None:
    disposition: list[object] = [signal.SIG_DFL]

    real_command = gate._Command
    real_communicate = real_command.communicate

    def communicate(proc: object, **kwargs: object) -> object:
        output = real_communicate(proc, **kwargs)
        disposition[0] = signal.SIG_IGN
        gate._cancel = cancelled
        return output

    _patch_sigchld(monkeypatch, lambda: disposition[0])
    monkeypatch.setattr(gate, "_Command", real_command)
    monkeypatch.setattr(real_command, "communicate", communicate)
    monkeypatch.setattr(gate, "_cancel", False)
    with pytest.raises(gate.Cancelled if cancelled else RuntimeError):
        gate._run_with_process_group_timeout(
            [sys.executable, "-c", ""], cwd=tmp_path, env=None, timeout_seconds=60.0
        )
    assert disposition == [signal.SIG_IGN]
    assert not gate._active


def test_platform_without_sigchld_still_runs_commands(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delattr(gate.signal, "SIGCHLD", raising=False)
    monkeypatch.setattr(gate, "_cancel", False)
    _capture_commands(monkeypatch, tmp_path, ["lint"])
    result = gate._run_with_process_group_timeout(
        [sys.executable, "-c", "raise SystemExit(3)"],
        cwd=tmp_path,
        env=None,
        timeout_seconds=60.0,
    )
    assert result == (3, "", "", False)


# Runs the gate under a real disposition, in its own interpreter and never in pytest.
_REAL_SIGCHLD = """
import os, runpy, signal, sys

def reap(*_):
    try:
        while os.waitpid(-1, os.WNOHANG)[0]:
            pass
    except ChildProcessError:
        pass

handler = signal.SIG_IGN if sys.argv.pop(1) == "ignored" else reap
signal.signal(signal.SIGCHLD, handler)
try:
    runpy.run_path("scripts/gate.py", run_name="__main__")
finally:
    assert signal.getsignal(signal.SIGCHLD) is handler
"""


@_NEEDS_SIGCHLD
@pytest.mark.parametrize("kind", ["ignored", "reaper"])
def test_real_nondefault_sigchld_is_refused_and_preserved(tmp_path: Path, kind: str) -> None:
    uv = tmp_path / "bin/uv"
    for directory in (uv.parent, tmp_path / "scripts"):
        directory.mkdir()
    shutil.copyfile(ROOT / "scripts/gate.py", tmp_path / "scripts/gate.py")
    # Every gate command fails, so a pass could only come from a lost exit status.
    uv.write_text("#!/bin/sh\nexit 1\n")
    uv.chmod(0o755)
    proc = subprocess.run(
        [sys.executable, "-B", "-c", _REAL_SIGCHLD, kind, "lint", "--no-smithers"],
        cwd=tmp_path,
        env={**os.environ, "PATH": f"{uv.parent}{os.pathsep}{os.environ['PATH']}"},
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 2, proc.stderr
    assert proc.stdout == "" and "error: SIGCHLD must be SIG_DFL" in proc.stderr
    assert not (tmp_path / ".runs").exists()


# Really ignores SIGCHLD when the running command asks for it, then lets that command exit.
_SIGCHLD_DURING_WAIT = """
import runpy, signal
from pathlib import Path

def ignore(*_):
    signal.signal(signal.SIGCHLD, signal.SIG_IGN)
    Path("changed").touch()

signal.signal(signal.SIGCHLD, signal.SIG_DFL)
signal.signal(signal.SIGUSR1, ignore)
runpy.run_path("scripts/gate.py", run_name="__main__")
"""


@_NEEDS_SIGCHLD
@pytest.mark.parametrize("jobs", [1, 2])
def test_real_sigchld_change_during_final_command_leaves_no_receipt(
    tmp_path: Path, jobs: int
) -> None:
    uv = tmp_path / "bin/uv"
    for directory in (uv.parent, tmp_path / "scripts"):
        directory.mkdir()
    shutil.copyfile(ROOT / "scripts/gate.py", tmp_path / "scripts/gate.py")
    # Only the last lint command has --check. No later launch check can catch its lost failure.
    uv.write_text(
        "#!/bin/sh\n"
        'case " $* " in *" --check "*) ;; *) exit 0 ;; esac\n'
        "kill -USR1 $PPID\n"
        "while [ ! -e changed ]; do sleep 0.02; done\n"
        "exit 1\n"
    )
    uv.chmod(0o755)
    command = [sys.executable, "-B", "-c", _SIGCHLD_DURING_WAIT, "lint", "--no-smithers"]
    proc = subprocess.run(
        [*command, "--jobs", str(jobs)],
        cwd=tmp_path,
        env={**os.environ, "PATH": f"{uv.parent}{os.pathsep}{os.environ['PATH']}"},
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert (tmp_path / "changed").exists(), proc.stderr
    assert proc.returncode == 1 and proc.stdout == ""
    assert "RuntimeError: SIGCHLD must be SIG_DFL" in proc.stderr
    assert not list((tmp_path / ".runs/gates").iterdir())


def _unexpected_pid_use(*args: int) -> None:
    pytest.fail(f"reused a reaped PID: {args}")


def _ignore_briefly(pid: int) -> None:
    """Let the kernel discard the exit status. SIGCHLD is back at its default on return."""
    previous = signal.signal(signal.SIGCHLD, signal.SIG_IGN)
    try:
        # Raises once the kernel has reaped the child, returns if it had already exited.
        with contextlib.suppress(ChildProcessError):
            os.waitpid(pid, 0)
    finally:
        signal.signal(signal.SIGCHLD, previous)


def _reap(pid: int) -> None:
    os.waitpid(pid, 0)


def _after_launch(monkeypatch: pytest.MonkeyPatch, action: Callable[[int], None]) -> None:
    """Call ``action`` with the PID of each command between its launch and the first wait."""
    real_command = gate._Command

    def launch(cmd: list[str], **kwargs: Any) -> Any:
        proc = real_command(cmd, **kwargs)
        action(proc.pid)
        return proc

    monkeypatch.setattr(gate, "_Command", launch)


def _run_python(tmp_path: Path, code: str, timeout: float = 60.0) -> Any:
    return gate._run_with_process_group_timeout(
        [sys.executable, "-B", "-c", code], cwd=tmp_path, env=None, timeout_seconds=timeout
    )


@_NEEDS_SIGCHLD
def test_commands_without_waitid(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delattr(os, "waitid", raising=False)
    monkeypatch.setattr(gate, "_cancel", False)
    assert _run_python(tmp_path, "print(42)") == (0, "42\n", "", False)
    monkeypatch.setattr(os, "killpg", _unexpected_pid_use)
    _after_launch(monkeypatch, _reap)
    with pytest.raises(RuntimeError, match="was lost"):
        _run_python(tmp_path, "")


@_NEEDS_SIGCHLD
def test_timeout_without_waitid(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delattr(os, "waitid", raising=False)
    monkeypatch.setattr(gate, "_cancel", False)
    code = _STUBBORN.format(python=sys.executable, started=str(tmp_path))
    assert _run_python(tmp_path, code, timeout=2) == (124, "", "", True)
    (marker,) = tmp_path.iterdir()
    _until(lambda: not _group_exists(int(marker.name)))


@_NEEDS_SIGCHLD
def test_leader_reaped_during_grace_period(monkeypatch: pytest.MonkeyPatch) -> None:
    proc = gate._Command(
        [sys.executable, "-c", "import time; time.sleep(10)"], start_new_session=True
    )
    signals: list[int] = []
    assert proc._sigint_wait_secs == 0
    killpg = os.killpg

    def send(group: int, sig: int) -> None:
        signals.append(sig)
        if sig == signal.SIGTERM:
            killpg(group, sig)

    def reap_during_grace(delay: float) -> None:
        assert signals == [signal.SIGTERM]
        _reap(proc.pid)

    monkeypatch.setattr(os, "killpg", send)
    monkeypatch.setattr(gate.time, "sleep", reap_during_grace)
    gate._terminate_process_group(proc)
    assert proc.returncode == gate.LOST_STATUS
    assert signals == [signal.SIGTERM]


@_NEEDS_SIGCHLD
@pytest.mark.parametrize("lose", [_ignore_briefly, _reap])
@pytest.mark.parametrize("code", [0, 1])
def test_status_lost_between_checks_is_rejected(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, lose: Callable[[int], None], code: int
) -> None:
    monkeypatch.setattr(gate, "_cancel", False)
    monkeypatch.setattr(os, "killpg", _unexpected_pid_use)
    _after_launch(monkeypatch, lose)
    with pytest.raises(RuntimeError, match=r"exit status of .* was lost"):
        _run_python(tmp_path, f"raise SystemExit({code})")
    # Both checks of the disposition passed.
    assert signal.getsignal(signal.SIGCHLD) is signal.SIG_DFL
    assert not gate._active


@_NEEDS_SIGCHLD
def test_status_lost_while_waiting_is_rejected(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    code = "import sys; sys.stdin.read(); sys.exit(1)"
    proc = gate._Command([sys.executable, "-B", "-c", code], stdin=subprocess.PIPE, text=True)
    real_sleep = time.sleep
    polls: list[float] = []

    def pause(delay: float, child: Any = proc) -> None:
        # The first poll saw a live child. Only now let it exit.
        if not polls:
            child.stdin.close()
            _ignore_briefly(child.pid)
        polls.append(delay)
        real_sleep(delay)

    try:
        with monkeypatch.context() as patch:
            patch.setattr(gate.time, "sleep", pause)
            assert proc.wait(timeout=20) == gate.LOST_STATUS
        assert polls and proc.wait() == gate.LOST_STATUS
        monkeypatch.setattr(os, "waitpid", _unexpected_pid_use)
        with proc:
            assert proc.returncode == gate.LOST_STATUS
    finally:
        if proc.returncode is None:
            proc.kill()
            proc.wait()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ResourceWarning)
        del pause
        del proc
        gc.collect()
    assert not any(item.category is ResourceWarning for item in caught)


@_NEEDS_SIGCHLD
@pytest.mark.parametrize("args", [["--no-smithers"], ["--jobs", "2"], []])
def test_lost_status_leaves_no_receipt(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, args: list[str]
) -> None:
    launched: list[int] = []

    def lose(pid: int) -> None:
        launched.append(pid)
        _reap(pid)

    real_run = gate._run_with_process_group_timeout

    def run(_cmd: list[str], **kwargs: object) -> object:
        return real_run([sys.executable, "-B", "-c", "raise SystemExit(1)"], **kwargs)

    def python_version(_timeout: float) -> str:
        return "3.12.0"

    monkeypatch.setattr(gate, "ROOT", tmp_path)
    monkeypatch.setattr(gate, "_cancel", False)
    monkeypatch.setattr(gate, "_smithers_available", lambda: True)
    monkeypatch.setattr(gate, "_venv_python_version", python_version)
    monkeypatch.setattr(gate, "_run_with_process_group_timeout", run)
    _after_launch(monkeypatch, lose)
    with pytest.raises(RuntimeError, match="was lost"):
        gate.main(["lint", *args])
    # Without arguments the sidecar is used. Its lost status must not start the fallback.
    assert len(launched) == 1
    assert not list((tmp_path / ".runs/gates").iterdir())


@_NEEDS_SIGCHLD
def test_cancellation_wins_over_a_lost_status(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def lose_and_cancel(pid: int) -> None:
        _reap(pid)
        gate._cancel = True

    monkeypatch.setattr(gate, "_cancel", False)
    monkeypatch.setattr(os, "killpg", _unexpected_pid_use)
    _after_launch(monkeypatch, lose_and_cancel)
    with pytest.raises(gate.Cancelled):
        _run_python(tmp_path, "")
    assert not gate._active


@_NEEDS_SIGCHLD
@pytest.mark.parametrize("lost", [False, True], ids=["control", "lost"])
def test_timeout_keeps_its_result(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, lost: bool
) -> None:
    # In the lost case the leader is gone, but its child keeps the pipes open.
    code = "import time; print('out', flush=True); time.sleep(120)"
    if lost:
        code = (
            "import subprocess, sys; print('out', flush=True); "
            "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(0.6)'])"
        )
        monkeypatch.setattr(os, "killpg", _unexpected_pid_use)
        _after_launch(monkeypatch, _reap)
    monkeypatch.setattr(gate, "_cancel", False)
    assert _run_python(tmp_path, code, timeout=0.1 if lost else 2.0) == (124, "out\n", "", True)
    assert not gate._active


@pytest.mark.skipif(os.name == "nt", reason="POSIX signal status")
def test_a_command_killed_by_a_signal_keeps_its_status(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(gate, "_cancel", False)
    code = "import os, signal; os.kill(os.getpid(), signal.SIGKILL)"
    assert _run_python(tmp_path, code) == (-signal.SIGKILL, "", "", False)


def test_an_exception_in_a_parallel_run_stops_the_other_commands(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    real_run = gate._run_gate

    def run(name: str, *args: object) -> object:
        if name == "broken":
            _until(lambda: bool(gate._active))
            raise KeyboardInterrupt
        return real_run(name, *args)

    monkeypatch.setattr(gate, "ROOT", tmp_path)
    monkeypatch.setattr(gate, "_cancel", False)
    monkeypatch.setattr(gate, "_run_gate", run)
    sleeper = [sys.executable, "-c", "import time; time.sleep(120)"]
    before = time.monotonic()
    with pytest.raises(KeyboardInterrupt):
        gate._run_gates_parallel(
            ["broken", "slow"], {"broken": [["x"]], "slow": [sleeper]}, 60.0, 2
        )
    assert time.monotonic() - before < 30 and not gate._active


def test_ci_legs_run_everything_all_runs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The matrix covers each non-test gate once and each test file once."""
    workflow = cast(
        dict[str, Any], yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text("utf-8"))
    )
    files = gate._discover_test_files()
    gates_run: list[str] = []
    files_run: list[str] = []
    for leg in workflow["jobs"]["gate"]["strategy"]["matrix"]["include"]:
        with monkeypatch.context() as patch:
            seen = _capture_commands(patch, tmp_path, str(leg["args"]).split())
        for name, commands in seen.items():
            if name == "test":
                assert f"--deselect={gate.QUINT_TEST}" in commands[0]
                files_run += [arg for arg in commands[0] if arg.startswith("tests/")]
            else:
                gates_run.append(name)
    assert sorted(gates_run) == ["arch", "docs", "lint", "locks", "quint", "types"]
    assert sorted(files_run) == files


def test_ci_gates_check_cannot_pass_without_every_leg() -> None:
    workflow = cast(
        dict[str, Any], yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text("utf-8"))
    )
    jobs = workflow["jobs"]
    assert set(jobs) == {"gate", "gates"}
    assert "if" not in jobs["gate"]
    assert jobs["gate"]["strategy"]["fail-fast"] is False
    legs = jobs["gate"]["strategy"]["matrix"]["include"]
    assert sorted(leg["args"] for leg in legs) == sorted(
        ["static", *(f"test --shard {i}/{CI_SHARDS}" for i in range(1, CI_SHARDS + 1))]
    )
    for job in jobs.values():
        assert "continue-on-error" not in job
        assert all("continue-on-error" not in step for step in job["steps"])

    aggregator = jobs["gates"]
    assert aggregator["name"] == "gates"
    assert aggregator["if"] == "always()"
    assert aggregator["needs"] == ["gate"]
    (step,) = aggregator["steps"]
    assert "if" not in step
    assert step["env"] == {"GATE_RESULT": "${{ needs.gate.result }}"}
    assert step["run"].splitlines()[-1] == 'test "$GATE_RESULT" = "success"'
