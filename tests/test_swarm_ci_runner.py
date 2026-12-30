"""Tests for scripts/swarm_ci_runner.py (P2-CI-02)."""

from __future__ import annotations

import errno
import importlib.util
import inspect
import json
import marshal
import os
import py_compile
import signal
import struct
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import MappingProxyType
from typing import Any, cast
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[1]
RUNNER_PATH = ROOT / "scripts" / "swarm_ci_runner.py"


def _load_module(name: str, path: Path) -> Any:
    prev = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module
    finally:
        sys.dont_write_bytecode = prev


runner = _load_module("swarm_ci_runner_under_test", RUNNER_PATH)
mr = runner.metal_receipt


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _init_git_repo(
    base_dir: Path,
    *,
    name: str = "repo",
    test_files: Sequence[str] = (
        "tests/test_alpha.py",
        "tests/test_beta.py",
        "tests/test_gamma.py",
        "tests/test_delta.py",
        "tests/sub/epsilon_test.py",
        "tests/sub/test_zeta.py",
    ),
) -> tuple[Path, str]:
    repo = base_dir / name
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Test Bot")
    _git(repo, "config", "user.email", "test@example.com")
    (repo / "README.md").write_text("sample repo\n", encoding="utf-8")
    (repo / "shared.py").write_text("line1\nline2\nline3\n", encoding="utf-8")
    for rel in test_files:
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("def test_ok() -> None:\n    assert True\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "initial commit")
    head_sha = _git(repo, "rev-parse", "HEAD")
    return repo, head_sha


def _sample_static_stages(*, fail_stage: str | None = None) -> dict[str, dict[str, object]]:
    stages: dict[str, dict[str, object]] = {
        name: {
            "exit_code": 0,
            "duration_s": 0.5,
            "digest": mr.digest_stage_output(f"{name} ok"),
        }
        for name in mr.SWARMLAB_STATIC_STAGES
    }
    if fail_stage is not None:
        stages[fail_stage]["exit_code"] = 1
    return stages


def _write_fast_static_receipt(
    dest: Path,
    *,
    head_sha: str,
    base_sha: str,
    host: str = "node0",
    finished_dt: datetime | None = None,
    duration_s: float = 2.0,
) -> Path:
    end_dt = datetime.now(UTC) if finished_dt is None else finished_dt
    start_dt = end_dt - timedelta(seconds=duration_s)
    rec = mr.build_receipt(
        head_sha=head_sha,
        base_sha=base_sha,
        tree_dirty=False,
        mode="fast",
        host=host,
        started_at=start_dt.isoformat(),
        finished_at=end_dt.isoformat(),
        duration_s=duration_s,
        shards=1,
        stages=_sample_static_stages(),
    )
    return cast(Path, mr.write_receipt_atomic(dest, rec))


def _write_helper_script(dest: Path, body: str) -> Path:
    dest.write_text(body, encoding="utf-8")
    return dest


def _run_cli(
    *args: str,
    cwd: Path = ROOT,
    env: Mapping[str, str] | None = None,
) -> tuple[int, dict[str, Any]]:
    run_env = dict(os.environ) if env is None else dict(env)
    run_env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        [sys.executable, "-B", str(RUNNER_PATH), *args],
        cwd=cwd,
        env=run_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.stdout.strip(), (
        f"expected JSON stdout, rc={proc.returncode}, stderr={proc.stderr!r}"
    )
    return proc.returncode, cast(dict[str, Any], json.loads(proc.stdout))


def _fast_pass_cmd(tmp_path: Path) -> list[str]:
    helper = _write_helper_script(
        tmp_path / "fast_pass.py",
        "import sys\nprint('ok:' + ','.join(sys.argv[1:]))\n",
    )
    return [sys.executable, "-B", str(helper)]


# ---------------------------------------------------------------------------
# Deterministic test discovery, exclusions, LPT planning, and --plan-only
# ---------------------------------------------------------------------------


def test_plan_only_deterministic_with_durations_and_exclusions(tmp_path: Path) -> None:
    repo, head_sha = _init_git_repo(tmp_path)
    # Add a non-test helper file that should be ignored by discovery.
    (repo / "tests" / "helpers.py").write_text("X = 1\n", encoding="utf-8")
    _git(repo, "add", "tests/helpers.py")
    _git(repo, "commit", "-m", "add helper")
    head_sha = _git(repo, "rev-parse", "HEAD")

    durations_path = tmp_path / "durations.json"
    durations_path.write_text(
        json.dumps(
            {
                "tests/test_alpha.py": 100.0,
                "tests/test_beta.py": 95.0,
                "tests/test_gamma.py": 10.0,
                "tests/test_delta.py": 10.0,
                "tests/sub/epsilon_test.py": 5.0,
            }
        ),
        encoding="utf-8",
    )

    code1, out1 = _run_cli(
        "run",
        "--repo",
        str(repo),
        "--shards",
        "2",
        "--durations",
        str(durations_path),
        "--exclude",
        "tests/sub/test_zeta.py",
        "--plan-only",
    )
    assert code1 == 0
    assert out1["ok"] is True
    assert out1["status"] == "planned"
    assert out1["head_sha"] == head_sha
    assert out1["receipt_emitted"] is False
    assert out1["plan"]["total_files"] == 5

    # Heavy files must land in separate shards under greedy LPT.
    shard1_files = set(out1["plan"]["shards"][0]["files"])
    shard2_files = set(out1["plan"]["shards"][1]["files"])
    assert "tests/sub/test_zeta.py" not in (shard1_files | shard2_files)
    assert ("tests/test_alpha.py" in shard1_files) != ("tests/test_alpha.py" in shard2_files)
    assert ("tests/test_beta.py" in shard1_files) != ("tests/test_beta.py" in shard2_files)
    assert ("tests/test_alpha.py" in shard1_files) != ("tests/test_beta.py" in shard1_files)

    # Identical plan digest across different PYTHONHASHSEED values.
    env2 = dict(os.environ, PYTHONHASHSEED="12345")
    code2, out2 = _run_cli(
        "run",
        "--repo",
        str(repo),
        "--shards",
        "2",
        "--durations",
        str(durations_path),
        "--exclude",
        "tests/sub/test_zeta.py",
        "--plan-only",
        env=env2,
    )
    assert code2 == 0
    assert out2["plan_digest"] == out1["plan_digest"]
    assert out2["plan"]["shards"] == out1["plan"]["shards"]


def test_discovery_rejects_symlink_inside_tests_and_escaping_tests_dir(tmp_path: Path) -> None:
    repo, _ = _init_git_repo(tmp_path)
    outside = tmp_path / "outside_test.py"
    outside.write_text("def test_evil() -> None:\n    assert True\n", encoding="utf-8")
    (repo / "tests" / "test_symlink.py").symlink_to(outside)

    with pytest.raises(mr.MetalReceiptError) as exc_sym:
        runner.discover_and_plan_shards(repo, shards=2)
    assert exc_sym.value.reason == "symlink_rejected"

    (repo / "tests" / "test_symlink.py").unlink()
    outside_dir = tmp_path / "external_tests"
    outside_dir.mkdir()
    (outside_dir / "test_a.py").write_text("assert True\n", encoding="utf-8")

    with pytest.raises(runner.SwarmCIRunnerError) as exc_esc:
        runner.discover_and_plan_shards(repo, tests_dir=outside_dir, shards=1)
    assert exc_esc.value.reason == "unsafe_tests_dir"


def test_discovery_rejects_excluding_all_tests(tmp_path: Path) -> None:
    repo, _ = _init_git_repo(tmp_path)
    with pytest.raises(runner.SwarmCIRunnerError) as exc:
        runner.discover_and_plan_shards(repo, shards=1, exclude_patterns=["*.py", "*/*.py"])
    assert exc.value.reason == "no_test_files"


# ---------------------------------------------------------------------------
# Isolated per-shard TMPDIR, env hygiene, bounded parallel pool, /dev/shm
# ---------------------------------------------------------------------------


def test_parallel_shards_isolated_tmpdir_env_hygiene_and_safe_cleanup(tmp_path: Path) -> None:
    custom_tmp_root = tmp_path / "custom_tmp_root"
    custom_tmp_root.mkdir()
    sentinel_outside = tmp_path / "do_not_delete.txt"
    sentinel_outside.write_text("preserve-me", encoding="utf-8")
    log_dir = tmp_path / "shard_logs"
    log_dir.mkdir()

    # Each real pytest test checks isolated TMPDIR, stripped secrets & PYTEST_* vars,
    # bytecode setting, and creates a symlink + read-only subdir inside TMPDIR to
    # verify safe non-following cleanup under the canonical default pytest runner.
    probe_test_body = f"""
import json, os
from pathlib import Path

def test_probe_isolation() -> None:
    tmpdir = Path(os.environ["TMPDIR"])
    assert tmpdir.is_dir(), f"TMPDIR missing: {{tmpdir}}"
    assert os.environ["PYTHONDONTWRITEBYTECODE"] == "1"
    assert os.environ["TEMP"] == str(tmpdir)
    assert os.environ["TMP"] == str(tmpdir)
    assert "OPENAI_API_KEY" not in os.environ
    assert "SUPER_SECRET_TOKEN" not in os.environ
    assert "PYTEST_ADDOPTS" not in os.environ
    assert "PYTEST_PLUGINS" not in os.environ

    # Create a symlink pointing outside TMPDIR and a read-only nested directory.
    link_path = tmpdir / f"escape_link_{{Path(__file__).stem}}"
    if not link_path.is_symlink():
        link_path.symlink_to({str(sentinel_outside)!r})
    ro_dir = tmpdir / f"readonly_sub_{{Path(__file__).stem}}"
    ro_dir.mkdir(exist_ok=True)
    (ro_dir / "file.txt").write_text("temp", encoding="utf-8")
    os.chmod(ro_dir, 0o500)

    idx = os.environ["SWARMLAB_SHARD_INDEX"]
    log_file = Path({str(log_dir)!r}) / f"shard_{{idx}}_{{Path(__file__).stem}}.json"
    payload = {{
        "shard_index": int(idx),
        "total_shards": int(os.environ["SWARMLAB_SHARD_TOTAL"]),
        "plan_digest": os.environ["SWARMLAB_SHARD_PLAN_DIGEST"],
        "tmpdir": str(tmpdir),
        "file": Path(__file__).name,
    }}
    log_file.write_text(json.dumps(payload), encoding="utf-8")
"""
    repo, _ = _init_git_repo(tmp_path)
    for rel in (
        "tests/test_alpha.py",
        "tests/test_beta.py",
        "tests/test_gamma.py",
        "tests/test_delta.py",
        "tests/sub/epsilon_test.py",
        "tests/sub/test_zeta.py",
    ):
        (repo / rel).write_text(probe_test_body, encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "add isolation probe tests")
    head_sha = _git(repo, "rev-parse", "HEAD")

    static_receipt = _write_fast_static_receipt(
        tmp_path / "fast.json", head_sha=head_sha, base_sha=head_sha
    )
    full_receipt_out = tmp_path / "full_receipt.json"

    env = dict(os.environ)
    env["OPENAI_API_KEY"] = "test-secret-should-be-stripped"
    env["SUPER_SECRET_TOKEN"] = "another-secret-should-be-stripped"
    env["PYTEST_ADDOPTS"] = "--collect-only"
    env["PYTEST_PLUGINS"] = "nonexistent_plugin_should_be_stripped"

    code, out = _run_cli(
        "run",
        "--repo",
        str(repo),
        "--shards",
        "4",
        "--workers",
        "2",
        "--tmp-root",
        str(custom_tmp_root),
        "--static-receipt",
        str(static_receipt),
        "--receipt-out",
        str(full_receipt_out),
        env=env,
    )
    assert code == 0, out
    assert out["ok"] is True
    assert out["status"] == "passed"
    assert out["receipt_emitted"] is True
    assert full_receipt_out.is_file()

    # Verify each shard received a distinct TMPDIR under custom_tmp_root and all 6 files ran.
    observed_tmpdirs_by_shard: dict[int, set[str]] = {}
    observed_files: list[str] = []
    for log_path in sorted(log_dir.glob("*.json")):
        data = json.loads(log_path.read_text(encoding="utf-8"))
        idx = int(data["shard_index"])
        assert data["total_shards"] == 4
        assert data["plan_digest"] == out["plan_digest"]
        assert Path(data["tmpdir"]).is_relative_to(custom_tmp_root)
        observed_tmpdirs_by_shard.setdefault(idx, set()).add(data["tmpdir"])
        observed_files.append(data["file"])
    assert set(observed_tmpdirs_by_shard.keys()) == {1, 2, 3, 4}
    all_tmpdirs = {d for ds in observed_tmpdirs_by_shard.values() for d in ds}
    assert len(all_tmpdirs) == 4
    assert len(observed_files) == 6
    assert len(set(observed_files)) == 6

    # All per-shard temp dirs must be cleaned up and external symlink target untouched.
    assert list(custom_tmp_root.iterdir()) == []
    assert sentinel_outside.read_text(encoding="utf-8") == "preserve-me"

    # Independent verification via scripts/metal_receipt.py.
    verified = mr.verify_receipt_file(full_receipt_out, expected_sha=head_sha, require_mode="full")
    assert verified.verdict == "PASSED"
    assert verified.shards == 4
    assert "test" in verified.stages
    for idx in range(1, 5):
        assert f"shard-0{idx}-of-04" in verified.stages


def test_run_static_commands_json_debug_only_and_refused_for_verified_receipt(
    tmp_path: Path,
) -> None:
    repo, _ = _init_git_repo(tmp_path)
    cmd = _fast_pass_cmd(tmp_path)
    static_cmds = {
        stage: [sys.executable, "-B", "-c", f"print({stage!r})"]
        for stage in mr.SWARMLAB_STATIC_STAGES
    }

    # Local debug run without --receipt-out succeeds.
    code, out = _run_cli(
        "run",
        "--repo",
        str(repo),
        "--shards",
        "2",
        "--workers",
        "2",
        "--command-json",
        json.dumps(cmd),
        "--static-commands-json",
        json.dumps(static_cmds),
    )
    assert code == 0, out
    assert out["ok"] is True
    assert out["receipt_emitted"] is False

    # Verified receipt emission with custom --static-commands-json is refused fail-closed.
    receipt_out = tmp_path / "full_from_cmds.json"
    code2, out2 = _run_cli(
        "run",
        "--repo",
        str(repo),
        "--shards",
        "2",
        "--static-commands-json",
        json.dumps(static_cmds),
        "--receipt-out",
        str(receipt_out),
    )
    assert code2 == 1
    assert out2["ok"] is False
    assert out2["reason"] == "custom_static_commands_receipt_refused"
    assert not receipt_out.exists()


def test_use_dev_shm_when_available(tmp_path: Path) -> None:
    shm = Path("/dev/shm")
    if not (shm.is_dir() and not shm.is_symlink() and os.access(shm, os.W_OK | os.X_OK)):
        pytest.skip("/dev/shm not available as writable real directory")
    repo, _ = _init_git_repo(tmp_path)
    probe = _write_helper_script(
        tmp_path / "check_shm.py",
        "import os\nassert os.environ['TMPDIR'].startswith('/dev/shm/')\n",
    )
    code, out = _run_cli(
        "run",
        "--repo",
        str(repo),
        "--shards",
        "2",
        "--shard-index",
        "1",
        "--use-dev-shm",
        "--command-json",
        json.dumps([sys.executable, "-B", str(probe)]),
    )
    assert code == 0, out
    assert out["ok"] is True


def test_symlinked_tmp_root_refused(tmp_path: Path) -> None:
    repo, _ = _init_git_repo(tmp_path)
    real_dir = tmp_path / "real_tmp"
    real_dir.mkdir()
    link_tmp = tmp_path / "link_tmp"
    link_tmp.symlink_to(real_dir)

    # 1. Direct symlink leaf as --tmp-root.
    code, out = _run_cli(
        "run",
        "--repo",
        str(repo),
        "--shards",
        "1",
        "--tmp-root",
        str(link_tmp),
        "--command-json",
        json.dumps(_fast_pass_cmd(tmp_path)),
    )
    assert code == 1
    assert out["ok"] is False
    assert out["reason"] == "symlink_rejected"

    # 2. Real subdirectory beneath a symlinked parent component.
    nested_real = real_dir / "nested"
    nested_real.mkdir()
    nested_via_link = link_tmp / "nested"
    code2, out2 = _run_cli(
        "run",
        "--repo",
        str(repo),
        "--shards",
        "1",
        "--tmp-root",
        str(nested_via_link),
        "--command-json",
        json.dumps(_fast_pass_cmd(tmp_path)),
    )
    assert code2 == 1
    assert out2["reason"] == "symlink_rejected"

    # 3. Non-existent or regular file tmp_root.
    reg_file = tmp_path / "not_a_dir"
    reg_file.write_text("x", encoding="utf-8")
    for bad in (tmp_path / "does_not_exist", reg_file):
        c, o = _run_cli(
            "run",
            "--repo",
            str(repo),
            "--shards",
            "1",
            "--tmp-root",
            str(bad),
            "--plan-only",
        )
        assert c == 1
        assert o["reason"] == "invalid_tmp_root"


# ---------------------------------------------------------------------------
# Hard timeout with process-group SIGTERM -> SIGKILL cleanup
# ---------------------------------------------------------------------------


def test_default_shard_timeout_matches_gate_and_preserves_override() -> None:
    gate = _load_module("gate_for_swarm_ci_runner_parity", ROOT / "scripts" / "gate.py")
    assert runner.DEFAULT_SHARD_TIMEOUT_S == gate.DEFAULT_GATE_TIMEOUT_SECONDS == 900.0
    api_default = inspect.signature(runner.run_shards).parameters["timeout_s"].default
    assert api_default == 900.0

    parser = runner.build_parser()
    assert parser.parse_args(["run"]).timeout == 900.0
    assert parser.parse_args(["run", "--timeout", "42.5"]).timeout == 42.5


def test_timeout_kills_hanging_parent_and_grandchild_process_group(tmp_path: Path) -> None:
    repo, _ = _init_git_repo(tmp_path)
    pids_file = tmp_path / "spawned_pids.json"

    # Parent ignores SIGTERM and spawns a grandchild that also ignores SIGTERM.
    hang_script = _write_helper_script(
        tmp_path / "hang_group.py",
        f"""
import json, os, signal, subprocess, sys, time
from pathlib import Path

signal.signal(signal.SIGTERM, signal.SIG_IGN)
child = subprocess.Popen(
    [
        sys.executable,
        "-B",
        "-c",
        "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)",
    ],
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
)
Path({str(pids_file)!r}).write_text(
    json.dumps({{"parent": os.getpid(), "child": child.pid}}),
    encoding="utf-8",
)
sys.stdout.write("started hanging group\\n")
sys.stdout.flush()
time.sleep(60)
""",
    )

    t0 = time.monotonic()
    code, out = _run_cli(
        "run",
        "--repo",
        str(repo),
        "--shards",
        "1",
        "--timeout",
        "0.5",
        "--command-json",
        json.dumps([sys.executable, "-B", str(hang_script)]),
    )
    elapsed = time.monotonic() - t0

    assert code == 1
    assert elapsed < 5.0, f"timeout cleanup took too long: {elapsed:.2f}s"
    assert out["ok"] is False
    assert out["status"] == "failed"
    assert out["receipt_emitted"] is False
    shard_res = out["shard_results"][0]
    assert shard_res["timed_out"] is True
    assert shard_res["exit_code"] == 124
    assert shard_res["verdict"] == "FAILED"

    pids = json.loads(pids_file.read_text(encoding="utf-8"))
    # Give the kernel a tiny beat to finish reaping zombies, then verify both PIDs are dead.
    deadline = time.monotonic() + 1.0
    for key in ("parent", "child"):
        pid = int(pids[key])
        alive = True
        while time.monotonic() < deadline:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                alive = False
                break
            time.sleep(0.02)
        assert not alive, f"{key} process {pid} survived process-group kill"


# ---------------------------------------------------------------------------
# Runaway output truncation (explicit byte cap)
# ---------------------------------------------------------------------------


def test_runaway_output_is_bounded_and_flagged_truncated(tmp_path: Path) -> None:
    repo, _ = _init_git_repo(tmp_path)
    noisy_script = _write_helper_script(
        tmp_path / "noisy.py",
        """
import sys
chunk_out = b"A" * 65536
chunk_err = b"E" * 65536
for _ in range(32):  # 2 MiB stdout
    sys.stdout.buffer.write(chunk_out)
sys.stdout.buffer.flush()
for _ in range(16):  # 1 MiB stderr
    sys.stderr.buffer.write(chunk_err)
sys.stderr.buffer.flush()
""",
    )

    cap = 1024
    outcome = runner.run_command_bounded(
        [sys.executable, "-B", str(noisy_script)],
        cwd=repo,
        env={"PATH": os.environ.get("PATH", ""), "PYTHONDONTWRITEBYTECODE": "1"},
        timeout_s=15.0,
        max_output_bytes=cap,
    )
    assert outcome.exit_code == 0
    assert outcome.timed_out is False
    assert outcome.stdout_truncated is True
    assert outcome.stderr_truncated is True
    assert len(outcome.stdout.encode("utf-8")) == cap
    assert len(outcome.stderr.encode("utf-8")) == cap
    assert outcome.stdout_bytes == 32 * 65536
    assert outcome.stderr_bytes == 16 * 65536
    assert outcome.output_digest == mr.digest_stage_output(
        outcome.stdout.encode("utf-8"), outcome.stderr.encode("utf-8")
    )

    # Also verify end-to-end via CLI with --max-output-bytes.
    code, out = _run_cli(
        "run",
        "--repo",
        str(repo),
        "--shards",
        "1",
        "--max-output-bytes",
        str(cap),
        "--command-json",
        json.dumps([sys.executable, "-B", str(noisy_script)]),
    )
    assert code == 0
    sr = out["shard_results"][0]
    assert sr["stdout_truncated"] is True
    assert sr["stderr_truncated"] is True
    assert sr["stdout_bytes"] == 32 * 65536
    assert sr["stderr_bytes"] == 16 * 65536


# ---------------------------------------------------------------------------
# Dirty worktree refusal & post-run HEAD/worktree mutation anti-forgery
# ---------------------------------------------------------------------------


def test_dirty_worktree_refused_and_allow_dirty_still_refuses_receipt(tmp_path: Path) -> None:
    repo, head_sha = _init_git_repo(tmp_path)
    marker = tmp_path / "ran_marker.txt"
    mark_script = _write_helper_script(
        tmp_path / "mark.py",
        f"from pathlib import Path\nPath({str(marker)!r}).write_text('ran', encoding='utf-8')\n",
    )
    static_receipt = _write_fast_static_receipt(
        tmp_path / "fast.json", head_sha=head_sha, base_sha=head_sha
    )

    # Dirty the working tree with an untracked file.
    (repo / "untracked.txt").write_text("dirty\n", encoding="utf-8")

    # 1. Without --allow-dirty: fails closed BEFORE running tests.
    code, out = _run_cli(
        "run",
        "--repo",
        str(repo),
        "--shards",
        "1",
        "--command-json",
        json.dumps([sys.executable, "-B", str(mark_script)]),
    )
    assert code == 1
    assert out["ok"] is False
    assert out["reason"] == "dirty_worktree"
    assert not marker.exists()

    # 2. With --allow-dirty AND --receipt-out: refuses to emit verified receipt.
    receipt_out = tmp_path / "dirty_receipt.json"
    code2, out2 = _run_cli(
        "run",
        "--repo",
        str(repo),
        "--shards",
        "1",
        "--allow-dirty",
        "--static-receipt",
        str(static_receipt),
        "--receipt-out",
        str(receipt_out),
    )
    assert code2 == 1
    assert out2["reason"] == "dirty_worktree_receipt_refused"
    assert not receipt_out.exists()
    assert not marker.exists()

    # 3. With --allow-dirty AND --shard-receipt-out: also refuses receipt emission.
    shard_out = tmp_path / "dirty_shard.json"
    code3, out3 = _run_cli(
        "run",
        "--repo",
        str(repo),
        "--shards",
        "1",
        "--shard-index",
        "1",
        "--allow-dirty",
        "--shard-receipt-out",
        str(shard_out),
    )
    assert code3 == 1
    assert out3["reason"] == "dirty_worktree_receipt_refused"
    assert not shard_out.exists()

    # 4. With --allow-dirty and NO receipt flags: runs tests for local debugging, emits no receipt.
    code4, out4 = _run_cli(
        "run",
        "--repo",
        str(repo),
        "--shards",
        "1",
        "--allow-dirty",
        "--command-json",
        json.dumps([sys.executable, "-B", str(mark_script)]),
    )
    assert code4 == 0
    assert out4["ok"] is True
    assert out4["tree_dirty"] is True
    assert out4["receipt_emitted"] is False
    assert marker.exists()


def test_post_run_head_mutation_refuses_receipt(tmp_path: Path) -> None:
    repo, _ = _init_git_repo(tmp_path, test_files=("tests/test_mutate.py",))
    (repo / "tests" / "test_mutate.py").write_text(
        "import subprocess\n"
        "def test_mutate_head() -> None:\n"
        "    subprocess.run(['git', 'commit', '--allow-empty', '-m', 'concurrent'], check=True)\n",
        encoding="utf-8",
    )
    _git(repo, "add", "tests/test_mutate.py")
    _git(repo, "commit", "-m", "add head mutation test")
    head_sha = _git(repo, "rev-parse", "HEAD")

    static_receipt = _write_fast_static_receipt(
        tmp_path / "fast.json", head_sha=head_sha, base_sha=head_sha
    )
    receipt_out = tmp_path / "mutated_head_receipt.json"

    code, out = _run_cli(
        "run",
        "--repo",
        str(repo),
        "--shards",
        "1",
        "--static-receipt",
        str(static_receipt),
        "--receipt-out",
        str(receipt_out),
    )
    assert code == 1
    assert out["ok"] is False
    assert out["reason"] == "head_sha_mutated"
    assert not receipt_out.exists()


def test_post_run_worktree_pollution_refuses_receipt(tmp_path: Path) -> None:
    repo, _ = _init_git_repo(tmp_path, test_files=("tests/test_pollute.py",))
    (repo / "tests" / "test_pollute.py").write_text(
        "from pathlib import Path\n"
        "def test_pollute() -> None:\n"
        "    Path('leaked_artifact.txt').write_text('oops', encoding='utf-8')\n",
        encoding="utf-8",
    )
    _git(repo, "add", "tests/test_pollute.py")
    _git(repo, "commit", "-m", "add pollution test")
    shard_out = tmp_path / "polluted_shard.json"

    code, out = _run_cli(
        "run",
        "--repo",
        str(repo),
        "--shards",
        "1",
        "--shard-index",
        "1",
        "--shard-receipt-out",
        str(shard_out),
    )
    assert code == 1
    assert out["ok"] is False
    assert out["reason"] == "worktree_mutated_during_run"
    assert not shard_out.exists()


def test_run_refuses_full_receipt_without_static_stages(tmp_path: Path) -> None:
    repo, _ = _init_git_repo(tmp_path)
    receipt_out = tmp_path / "no_static.json"
    code, out = _run_cli(
        "run",
        "--repo",
        str(repo),
        "--shards",
        "1",
        "--receipt-out",
        str(receipt_out),
    )
    assert code == 1
    assert out["reason"] == "missing_static_stages"
    assert not receipt_out.exists()


# ---------------------------------------------------------------------------
# Multi-node shard `aggregate` happy path + every fail-closed attack
# ---------------------------------------------------------------------------


def _emit_multi_node_shard_receipts(
    tmp_path: Path,
    *,
    repo: Path,
    total_shards: int = 6,
    out_dir_name: str = "node_shards",
) -> tuple[Path, list[Path], str]:
    out_dir = tmp_path / out_dir_name
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    plan_digest = ""
    for idx in range(1, total_shards + 1):
        dest = out_dir / f"node{idx}-shard-{idx:02d}.json"
        code, out = _run_cli(
            "run",
            "--repo",
            str(repo),
            "--shards",
            str(total_shards),
            "--shard-index",
            str(idx),
            "--host",
            f"node{idx}",
            "--shard-receipt-out",
            str(dest),
        )
        assert code == 0, out
        plan_digest = out["plan_digest"]
        paths.append(dest)
    return out_dir, paths, plan_digest


def test_aggregate_multi_node_six_shards_happy_path_and_seq_mode(tmp_path: Path) -> None:
    repo, head_sha = _init_git_repo(tmp_path)
    shard_dir, shard_paths, plan_digest = _emit_multi_node_shard_receipts(
        tmp_path, repo=repo, total_shards=6
    )
    static_receipt = _write_fast_static_receipt(
        tmp_path / "fast.json", head_sha=head_sha, base_sha=head_sha
    )
    unified_out = tmp_path / "unified_full.json"

    code, out = _run_cli(
        "aggregate",
        "--repo-root",
        str(repo),
        "--shard-receipts-dir",
        str(shard_dir),
        "--static-receipt",
        str(static_receipt),
        "--expected-sha",
        head_sha,
        "--expected-shards",
        "6",
        "--expected-plan-digest",
        plan_digest,
        "--output",
        str(unified_out),
    )
    assert code == 0, out
    assert out["ok"] is True
    assert out["status"] == "aggregated_and_verified"
    assert out["head_sha"] == head_sha
    assert out["shards"] == 6
    assert out["plan_digest"] == plan_digest
    assert out["shard_hosts"] == [f"node{i}" for i in range(1, 7)]

    verified = mr.verify_receipt_file(unified_out, expected_sha=head_sha, require_mode="full")
    assert verified.verdict == "PASSED"
    assert verified.shards == 6
    for stage in mr.SWARMLAB_GATE_STAGES:
        assert stage in verified.stages
        assert verified.stages[stage].exit_code == 0
    for idx in range(1, 7):
        assert f"shard-0{idx}-of-06" in verified.stages

    # Also verify --mode seq + explicit --shard-receipts list with verified --static-receipt.
    seq_out = tmp_path / "unified_seq.json"
    code2, out2 = _run_cli(
        "aggregate",
        "--repo-root",
        str(repo),
        "--shard-receipts",
        *(str(p) for p in shard_paths),
        "--static-receipt",
        str(static_receipt),
        "--mode",
        "seq",
        "--output",
        str(seq_out),
    )
    assert code2 == 0, out2
    verified_seq = mr.verify_receipt_file(seq_out, expected_sha=head_sha, require_mode="seq")
    assert verified_seq.mode == "seq"


def test_aggregate_fail_closed_attacks(tmp_path: Path) -> None:
    repo, head_sha = _init_git_repo(tmp_path)
    _, shard_paths, plan_digest = _emit_multi_node_shard_receipts(
        tmp_path, repo=repo, total_shards=4
    )
    static_receipt = _write_fast_static_receipt(
        tmp_path / "fast.json", head_sha=head_sha, base_sha=head_sha
    )

    def _agg(paths: Sequence[Path], out_name: str, *extra: str) -> tuple[int, dict[str, Any], Path]:
        out_path = tmp_path / out_name
        code, payload = _run_cli(
            "aggregate",
            "--repo-root",
            str(repo),
            "--shard-receipts",
            *(str(p) for p in paths),
            "--static-receipt",
            str(static_receipt),
            "--output",
            str(out_path),
            *extra,
        )
        return code, payload, out_path

    # 1. Missing shard (drop shard 4).
    c, o, p = _agg(shard_paths[:3], "missing.json")
    assert c == 1 and o["reason"] == "missing_shards" and not p.exists()

    # 2. Exact duplicate shard (pass shard 1 twice in place of shard 4).
    c, o, p = _agg([shard_paths[0], shard_paths[1], shard_paths[2], shard_paths[0]], "dup.json")
    assert c == 1 and o["reason"] == "duplicate_shard" and not p.exists()

    # 3. Conflicting duplicate shard (re-sealed shard 2 from another host).
    s2 = runner.parse_and_validate_shard_receipt(shard_paths[1].read_bytes())
    conflicting_s2 = runner.build_shard_receipt(
        head_sha=s2.head_sha,
        base_sha=s2.base_sha,
        tree_dirty=False,
        host="node99-conflict",
        shard_index=s2.shard_index,
        total_shards=s2.total_shards,
        plan_digest=s2.plan_digest,
        files=s2.files,
        started_at=s2.started_at,
        finished_at=s2.finished_at,
        duration_s=s2.duration_s,
        exit_code=0,
        timed_out=False,
        output_digest=mr.digest_stage_output("conflicting"),
        stdout_truncated=False,
        stderr_truncated=False,
    )
    conflict_path = tmp_path / "conflict_s2.json"
    runner.write_shard_receipt_atomic(conflict_path, conflicting_s2)
    c, o, p = _agg([shard_paths[0], shard_paths[1], conflict_path, shard_paths[3]], "cdup.json")
    assert c == 1 and o["reason"] == "duplicate_shard" and not p.exists()

    # 4. Mismatched head_sha.
    other_sha = "f" * 40 if head_sha != "f" * 40 else "e" * 40
    bad_sha_rec = runner.build_shard_receipt(
        head_sha=other_sha,
        base_sha=s2.base_sha,
        tree_dirty=False,
        host="node2",
        shard_index=2,
        total_shards=4,
        plan_digest=plan_digest,
        files=s2.files,
        started_at=s2.started_at,
        finished_at=s2.finished_at,
        duration_s=s2.duration_s,
        exit_code=0,
        timed_out=False,
        output_digest=s2.output_digest,
        stdout_truncated=False,
        stderr_truncated=False,
    )
    bad_sha_path = tmp_path / "bad_sha.json"
    runner.write_shard_receipt_atomic(bad_sha_path, bad_sha_rec)
    c, o, p = _agg([shard_paths[0], bad_sha_path, shard_paths[2], shard_paths[3]], "bsha.json")
    assert c == 1 and o["reason"] == "head_sha_mismatch" and not p.exists()

    # 5. Mismatched base_sha.
    bad_base_rec = runner.build_shard_receipt(
        head_sha=head_sha,
        base_sha=other_sha,
        tree_dirty=False,
        host="node2",
        shard_index=2,
        total_shards=4,
        plan_digest=plan_digest,
        files=s2.files,
        started_at=s2.started_at,
        finished_at=s2.finished_at,
        duration_s=s2.duration_s,
        exit_code=0,
        timed_out=False,
        output_digest=s2.output_digest,
        stdout_truncated=False,
        stderr_truncated=False,
    )
    bad_base_path = tmp_path / "bad_base.json"
    runner.write_shard_receipt_atomic(bad_base_path, bad_base_rec)
    c, o, p = _agg([shard_paths[0], bad_base_path, shard_paths[2], shard_paths[3]], "bbase.json")
    assert c == 1 and o["reason"] == "base_sha_mismatch" and not p.exists()

    # 6. Mismatched plan_digest.
    bad_plan_digest = "0" * 64 if plan_digest != "0" * 64 else "1" * 64
    bad_plan_rec = runner.build_shard_receipt(
        head_sha=head_sha,
        base_sha=s2.base_sha,
        tree_dirty=False,
        host="node2",
        shard_index=2,
        total_shards=4,
        plan_digest=bad_plan_digest,
        files=s2.files,
        started_at=s2.started_at,
        finished_at=s2.finished_at,
        duration_s=s2.duration_s,
        exit_code=0,
        timed_out=False,
        output_digest=s2.output_digest,
        stdout_truncated=False,
        stderr_truncated=False,
    )
    bad_plan_path = tmp_path / "bad_plan.json"
    runner.write_shard_receipt_atomic(bad_plan_path, bad_plan_rec)
    c, o, p = _agg([shard_paths[0], bad_plan_path, shard_paths[2], shard_paths[3]], "bplan.json")
    assert c == 1 and o["reason"] == "plan_digest_mismatch" and not p.exists()

    # 7. Mismatched total_shards.
    bad_total_rec = runner.build_shard_receipt(
        head_sha=head_sha,
        base_sha=s2.base_sha,
        tree_dirty=False,
        host="node2",
        shard_index=2,
        total_shards=5,
        plan_digest=plan_digest,
        files=s2.files,
        started_at=s2.started_at,
        finished_at=s2.finished_at,
        duration_s=s2.duration_s,
        exit_code=0,
        timed_out=False,
        output_digest=s2.output_digest,
        stdout_truncated=False,
        stderr_truncated=False,
    )
    bad_total_path = tmp_path / "bad_total.json"
    runner.write_shard_receipt_atomic(bad_total_path, bad_total_rec)
    c, o, p = _agg([shard_paths[0], bad_total_path, shard_paths[2], shard_paths[3]], "btot.json")
    assert c == 1 and o["reason"] == "total_shards_mismatch" and not p.exists()

    # 8. Tampered shard receipt (field edited without re-sealing digest).
    tampered_data = json.loads(shard_paths[1].read_text(encoding="utf-8"))
    tampered_data["host"] = "evil-node"
    tampered_path = tmp_path / "tampered.json"
    tampered_path.write_text(json.dumps(tampered_data), encoding="utf-8")
    c, o, p = _agg([shard_paths[0], tampered_path, shard_paths[2], shard_paths[3]], "tamp.json")
    assert c == 1 and o["reason"] == "digest_mismatch" and not p.exists()

    # 9. Failed shard receipt (exit_code=1, valid digest).
    failed_rec = runner.build_shard_receipt(
        head_sha=head_sha,
        base_sha=s2.base_sha,
        tree_dirty=False,
        host="node2",
        shard_index=2,
        total_shards=4,
        plan_digest=plan_digest,
        files=s2.files,
        started_at=s2.started_at,
        finished_at=s2.finished_at,
        duration_s=s2.duration_s,
        exit_code=1,
        timed_out=False,
        output_digest=s2.output_digest,
        stdout_truncated=False,
        stderr_truncated=False,
    )
    failed_path = tmp_path / "failed_s2.json"
    runner.write_shard_receipt_atomic(failed_path, failed_rec)
    c, o, p = _agg([shard_paths[0], failed_path, shard_paths[2], shard_paths[3]], "fail.json")
    assert c == 1 and o["reason"] == "shard_failed" and not p.exists()

    # 10. Dirty shard receipt (tree_dirty=True, valid digest).
    dirty_rec = runner.build_shard_receipt(
        head_sha=head_sha,
        base_sha=s2.base_sha,
        tree_dirty=True,
        host="node2",
        shard_index=2,
        total_shards=4,
        plan_digest=plan_digest,
        files=s2.files,
        started_at=s2.started_at,
        finished_at=s2.finished_at,
        duration_s=s2.duration_s,
        exit_code=0,
        timed_out=False,
        output_digest=s2.output_digest,
        stdout_truncated=False,
        stderr_truncated=False,
    )
    dirty_path = tmp_path / "dirty_s2.json"
    runner.write_shard_receipt_atomic(dirty_path, dirty_rec)
    c, o, p = _agg([shard_paths[0], dirty_path, shard_paths[2], shard_paths[3]], "dirty.json")
    assert c == 1 and o["reason"] == "dirty_tree" and not p.exists()

    # 11. Expired shard receipt (checked via Python API now_dt and via CLI wall clock).
    future_now_dt = datetime.now(UTC) + timedelta(hours=3)
    with pytest.raises(runner.SwarmCIRunnerError) as exc_exp:
        runner.aggregate_shard_receipts(
            shard_paths,
            output_path=tmp_path / "expired.json",
            repo_dir=repo,
            static_receipt_path=static_receipt,
            max_age_s=3600.0,
            now_dt=future_now_dt,
        )
    assert exc_exp.value.reason == "receipt_expired"
    assert not (tmp_path / "expired.json").exists()

    # 12. Future-dated shard receipt (beyond 300s clock skew tolerance).
    past_now_dt = datetime.now(UTC) - timedelta(hours=1)
    with pytest.raises(runner.SwarmCIRunnerError) as exc_fut:
        runner.aggregate_shard_receipts(
            shard_paths,
            output_path=tmp_path / "future.json",
            repo_dir=repo,
            static_receipt_path=static_receipt,
            now_dt=past_now_dt,
        )
    assert exc_fut.value.reason == "receipt_future_timestamp"
    assert not (tmp_path / "future.json").exists()

    # 13. Symlinked shard receipt file.
    symlink_shard = tmp_path / "symlink_s2.json"
    symlink_shard.symlink_to(shard_paths[1])
    c, o, p = _agg([shard_paths[0], symlink_shard, shard_paths[2], shard_paths[3]], "sym.json")
    assert c == 1 and o["reason"] == "symlink_rejected" and not p.exists()

    # 14. Duplicate test file across shards (overlapping partition).
    s1 = runner.parse_and_validate_shard_receipt(shard_paths[0].read_bytes())
    overlap_rec = runner.build_shard_receipt(
        head_sha=head_sha,
        base_sha=s2.base_sha,
        tree_dirty=False,
        host="node2",
        shard_index=2,
        total_shards=4,
        plan_digest=plan_digest,
        files=s1.files,
        started_at=s2.started_at,
        finished_at=s2.finished_at,
        duration_s=s2.duration_s,
        exit_code=0,
        timed_out=False,
        output_digest=s2.output_digest,
        stdout_truncated=False,
        stderr_truncated=False,
    )
    overlap_path = tmp_path / "overlap_s2.json"
    runner.write_shard_receipt_atomic(overlap_path, overlap_rec)
    c, o, p = _agg([shard_paths[0], overlap_path, shard_paths[2], shard_paths[3]], "ovlp.json")
    assert c == 1 and o["reason"] == "duplicate_test_file_across_shards" and not p.exists()

    # 15. Conflicting static stage name ("test") embedded inside a fast --static-receipt.
    bad_static_stages = _sample_static_stages()
    bad_static_stages["test"] = {
        "exit_code": 0,
        "duration_s": 0.5,
        "digest": mr.digest_stage_output("forged"),
    }
    now_dt = datetime.now(UTC)
    bad_static_rec = mr.build_receipt(
        head_sha=head_sha,
        base_sha=head_sha,
        tree_dirty=False,
        mode="fast",
        host="node0",
        started_at=(now_dt - timedelta(seconds=2.0)).isoformat(),
        finished_at=now_dt.isoformat(),
        duration_s=2.0,
        shards=1,
        stages=bad_static_stages,
    )
    bad_static_receipt_path = tmp_path / "bad_static_receipt.json"
    mr.write_receipt_atomic(bad_static_receipt_path, bad_static_rec)
    bad_static_out = tmp_path / "bad_static_out.json"
    c, o = _run_cli(
        "aggregate",
        "--repo-root",
        str(repo),
        "--shard-receipts",
        *(str(p) for p in shard_paths),
        "--static-receipt",
        str(bad_static_receipt_path),
        "--output",
        str(bad_static_out),
    )
    assert c == 1 and o["reason"] == "conflicting_stage_name" and not bad_static_out.exists()


# ---------------------------------------------------------------------------
# `gate-check` combined merge-train + receipt verification
# ---------------------------------------------------------------------------


_NONDEFAULT_SIGCHLD = [
    pytest.param(signal.SIG_IGN, id="ignored"),
    pytest.param(None, id="unknown"),
    pytest.param(Mock(), id="custom"),
]


@pytest.mark.parametrize("handler", _NONDEFAULT_SIGCHLD)
def test_merge_git_nondefault_sigchld(
    handler: object,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    signals = Mock(SIGCHLD=17, SIG_DFL=signal.SIG_DFL)
    signals.getsignal.return_value = handler
    monkeypatch.setattr(mr, "signal", signals)
    run = Mock(side_effect=AssertionError("unexpected git launch"))
    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(mr.MergeTrainError) as error:
        mr._run_git(["status"], repo_dir=tmp_path, env={}, timeout_s=5)
    assert error.value.reason == "ignored_sigchld"
    args = ["--repo", str(tmp_path), "--base", "main", "--branches", "feat-a"]
    for cli, argv in (
        (mr, ["check-merge-train", *args]),
        (runner, ["gate-check", *args, "--receipt", str(tmp_path / "receipt.json")]),
    ):
        assert cli.main(argv) == cli.EXIT_FAIL
        report = json.loads(capsys.readouterr().out)
        assert report["ok"] is False
        assert report["status"] == "rejected"
        assert report["reason"] == "ignored_sigchld"
    signals.signal.assert_not_called()
    run.assert_not_called()


@pytest.mark.parametrize("has_sigchld", [True, False])
def test_merge_git_preserves_conflict(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, has_sigchld: bool
) -> None:
    signals = Mock(
        spec=["getsignal", "signal", "SIG_DFL", "SIGCHLD"] if has_sigchld else ["signal"]
    )
    if has_sigchld:
        signals.SIG_DFL = signal.SIG_DFL
        signals.getsignal.return_value = signal.SIG_DFL
    monkeypatch.setattr(mr, "signal", signals)
    tree = "a" * 40
    run = Mock(
        return_value=subprocess.CompletedProcess(["git"], 1, tree.encode() + b"\0file\0", b"")
    )
    monkeypatch.setattr(subprocess, "run", run)
    assert mr._merge_tree_commits("b" * 40, "c" * 40, repo_dir=tmp_path, env={}, timeout_s=5) == (
        False,
        tree,
        ("file",),
    )
    signals.signal.assert_not_called()


def _write_full_receipt_for_commit(
    dest: Path,
    *,
    head_sha: str,
    base_sha: str,
    mode: str = "full",
    finished_dt: datetime | None = None,
) -> Path:
    end_dt = datetime.now(UTC) if finished_dt is None else finished_dt
    start_dt = end_dt - timedelta(seconds=5.0)
    stages = _sample_static_stages()
    if mode != "fast":
        stages["test"] = {
            "exit_code": 0,
            "duration_s": 2.0,
            "digest": mr.digest_stage_output("all tests ok"),
        }
    rec = mr.build_receipt(
        head_sha=head_sha,
        base_sha=base_sha,
        tree_dirty=False,
        mode=mode,
        host="metal-01",
        started_at=start_dt.isoformat(),
        finished_at=end_dt.isoformat(),
        duration_s=5.0,
        shards=4,
        stages=stages,
    )
    return cast(Path, mr.write_receipt_atomic(dest, rec))


def test_gate_check_happy_single_and_multi_branch_and_conflicts(tmp_path: Path) -> None:
    repo, main_sha = _init_git_repo(tmp_path)

    # Branch feat-a modifies file_a.py cleanly.
    _git(repo, "checkout", "-b", "feat-a", "main")
    (repo / "file_a.py").write_text("A = 1\n", encoding="utf-8")
    _git(repo, "add", "file_a.py")
    _git(repo, "commit", "-m", "feat-a")
    feat_a_sha = _git(repo, "rev-parse", "HEAD")

    # Branch feat-b modifies file_b.py cleanly (non-conflicting with feat-a).
    _git(repo, "checkout", "-b", "feat-b", "main")
    (repo / "file_b.py").write_text("B = 2\n", encoding="utf-8")
    _git(repo, "add", "file_b.py")
    _git(repo, "commit", "-m", "feat-b")

    # Branch feat-c1 and feat-c2 both modify shared.py line 1 (conflict with each other).
    _git(repo, "checkout", "-b", "feat-c1", "main")
    (repo / "shared.py").write_text("from-c1\nline2\nline3\n", encoding="utf-8")
    _git(repo, "commit", "-am", "feat-c1")
    feat_c1_sha = _git(repo, "rev-parse", "HEAD")

    _git(repo, "checkout", "-b", "feat-c2", "main")
    (repo / "shared.py").write_text("from-c2\nline2\nline3\n", encoding="utf-8")
    _git(repo, "commit", "-am", "feat-c2")
    _git(repo, "checkout", "main")

    feat_a_receipt = _write_full_receipt_for_commit(
        tmp_path / "feat_a_full.json", head_sha=feat_a_sha, base_sha=main_sha
    )
    feat_c1_receipt = _write_full_receipt_for_commit(
        tmp_path / "feat_c1_full.json", head_sha=feat_c1_sha, base_sha=main_sha
    )

    # 1. Single-branch happy path (expected SHA inferred from feat-a).
    code, out = _run_cli(
        "gate-check",
        "--repo",
        str(repo),
        "--base",
        "main",
        "--branches",
        "feat-a",
        "--receipt",
        str(feat_a_receipt),
        "--require-base-match",
    )
    assert code == 0, out
    assert out["ok"] is True
    assert out["status"] == "ready"
    assert out["expected_sha"] == feat_a_sha
    assert out["base_sha_matches"] is True
    assert out["merge_train"]["all_clean"] is True
    assert out["receipt"]["ok"] is True

    # 2. Multi-branch clean train with --target-branch.
    code2, out2 = _run_cli(
        "gate-check",
        "--repo",
        str(repo),
        "--base",
        "main",
        "--branches",
        "feat-a,feat-b",
        "--target-branch",
        "feat-a",
        "--receipt",
        str(feat_a_receipt),
    )
    assert code2 == 0, out2
    assert out2["ok"] is True
    assert out2["status"] == "ready"

    # 3. Multi-branch without --expected-sha or --target-branch fails closed.
    code3, out3 = _run_cli(
        "gate-check",
        "--repo",
        str(repo),
        "--base",
        "main",
        "--branches",
        "feat-a,feat-b",
        "--receipt",
        str(feat_a_receipt),
    )
    assert code3 == 1
    assert out3["reason"] == "ambiguous_expected_sha"

    # 4. Merge-train conflict fails closed even when receipt is valid.
    code4, out4 = _run_cli(
        "gate-check",
        "--repo",
        str(repo),
        "--base",
        "main",
        "--branches",
        "feat-c1,feat-c2",
        "--target-branch",
        "feat-c1",
        "--receipt",
        str(feat_c1_receipt),
    )
    assert code4 == 1
    assert out4["ok"] is False
    assert out4["status"] == "rejected"
    assert out4["reason"] == "merge_train_conflict"
    assert out4["merge_train"]["all_clean"] is False
    assert "shared.py" in out4["merge_train"]["colliding_files"]
    assert out4["receipt"]["ok"] is True

    # 5. Clean merge train + wrong-SHA receipt fails closed.
    code5, out5 = _run_cli(
        "gate-check",
        "--repo",
        str(repo),
        "--base",
        "main",
        "--branches",
        "feat-a",
        "--receipt",
        str(feat_c1_receipt),
    )
    assert code5 == 1
    assert out5["reason"] == "head_sha_mismatch"

    # 6. Clean merge train + fast receipt fails default --require-mode full.
    fast_only = _write_full_receipt_for_commit(
        tmp_path / "feat_a_fast.json", head_sha=feat_a_sha, base_sha=main_sha, mode="fast"
    )
    code6, out6 = _run_cli(
        "gate-check",
        "--repo",
        str(repo),
        "--base",
        "main",
        "--branches",
        "feat-a",
        "--receipt",
        str(fast_only),
    )
    assert code6 == 1
    assert out6["reason"] == "mode_mismatch"

    # 7. Clean merge train + tampered receipt fails closed.
    tampered = json.loads(feat_a_receipt.read_text(encoding="utf-8"))
    tampered["host"] = "tampered-host"
    tampered_path = tmp_path / "tampered_full.json"
    tampered_path.write_text(json.dumps(tampered), encoding="utf-8")
    code7, out7 = _run_cli(
        "gate-check",
        "--repo",
        str(repo),
        "--base",
        "main",
        "--branches",
        "feat-a",
        "--receipt",
        str(tampered_path),
    )
    assert code7 == 1
    assert out7["reason"] == "digest_mismatch"

    # 8. Clean merge train + expired receipt fails closed.
    old_receipt = _write_full_receipt_for_commit(
        tmp_path / "expired_full.json",
        head_sha=feat_a_sha,
        base_sha=main_sha,
        finished_dt=datetime.now(UTC) - timedelta(hours=48),
    )
    code8, out8 = _run_cli(
        "gate-check",
        "--repo",
        str(repo),
        "--base",
        "main",
        "--branches",
        "feat-a",
        "--receipt",
        str(old_receipt),
        "--max-age-s",
        "3600",
    )
    assert code8 == 1
    assert out8["reason"] == "receipt_expired"

    # 9. --require-base-match rejects receipt whose base_sha is behind main.
    _git(repo, "checkout", "main")
    (repo / "main_advance.txt").write_text("advance\n", encoding="utf-8")
    _git(repo, "add", "main_advance.txt")
    _git(repo, "commit", "-m", "advance main")

    code9, out9 = _run_cli(
        "gate-check",
        "--repo",
        str(repo),
        "--base",
        "main",
        "--branches",
        "feat-a",
        "--receipt",
        str(feat_a_receipt),
        "--require-base-match",
    )
    assert code9 == 1
    assert out9["reason"] == "base_sha_mismatch"
    assert out9["base_sha_matches"] is False


# ---------------------------------------------------------------------------
# Strict exact-type and TigerStyle bound checks
# ---------------------------------------------------------------------------


def test_strict_type_and_bound_rejections(tmp_path: Path) -> None:
    repo, _ = _init_git_repo(tmp_path)

    # Exact type(x) is int rejects bool everywhere.
    with pytest.raises(runner.SwarmCIRunnerError) as exc_bool_shards:
        runner.run_shards(repo_dir=repo, shards=cast(int, True), plan_only=True)
    assert exc_bool_shards.value.reason == "invalid_int"

    with pytest.raises(runner.SwarmCIRunnerError) as exc_bool_workers:
        runner.run_shards(repo_dir=repo, shards=1, workers=cast(int, True), plan_only=True)
    assert exc_bool_workers.value.reason == "invalid_int"

    with pytest.raises(runner.SwarmCIRunnerError) as exc_bool_cap:
        runner.run_shards(
            repo_dir=repo, shards=1, max_output_bytes=cast(int, False), plan_only=True
        )
    assert exc_bool_cap.value.reason == "invalid_int"

    # Out-of-bounds shards, workers, timeout, and output cap.
    with pytest.raises(runner.SwarmCIRunnerError) as exc_shards:
        runner.run_shards(repo_dir=repo, shards=65, plan_only=True)
    assert exc_shards.value.reason == "out_of_bounds"

    with pytest.raises(runner.SwarmCIRunnerError) as exc_workers:
        runner.run_shards(repo_dir=repo, shards=1, workers=65, plan_only=True)
    assert exc_workers.value.reason == "out_of_bounds"

    with pytest.raises(runner.SwarmCIRunnerError) as exc_nan:
        runner.run_shards(repo_dir=repo, shards=1, timeout_s=float("nan"), plan_only=True)
    assert exc_nan.value.reason == "non_finite_number"

    with pytest.raises(runner.SwarmCIRunnerError) as exc_cap_low:
        runner.run_shards(repo_dir=repo, shards=1, max_output_bytes=16, plan_only=True)
    assert exc_cap_low.value.reason == "out_of_bounds"

    # Mutually incompatible single-shard flags.
    with pytest.raises(runner.SwarmCIRunnerError) as exc_combo:
        runner.run_shards(repo_dir=repo, shards=2, shard_index=1, workers=2, plan_only=True)
    assert exc_combo.value.reason == "invalid_argument"

    with pytest.raises(runner.SwarmCIRunnerError) as exc_full_single:
        runner.run_shards(
            repo_dir=repo,
            shards=2,
            shard_index=1,
            receipt_out=tmp_path / "bad.json",
            plan_only=True,
        )
    assert exc_full_single.value.reason == "invalid_argument"


def test_real_pytest_default_command_with_deselect_and_shards(tmp_path: Path) -> None:
    repo, head_sha = _init_git_repo(
        tmp_path,
        test_files=("tests/test_one.py", "tests/test_two.py"),
    )
    static_receipt = _write_fast_static_receipt(
        tmp_path / "fast.json", head_sha=head_sha, base_sha=head_sha
    )
    receipt_out = tmp_path / "real_pytest_full.json"

    # 1. Clean full suite with canonical default pytest emits a verified PASSED receipt.
    code, out = _run_cli(
        "run",
        "--repo",
        str(repo),
        "--shards",
        "2",
        "--workers",
        "2",
        "--static-receipt",
        str(static_receipt),
        "--receipt-out",
        str(receipt_out),
    )
    assert code == 0, out
    assert out["ok"] is True
    assert out["receipt_emitted"] is True
    verified = mr.verify_receipt_file(receipt_out, expected_sha=head_sha, require_mode="full")
    assert verified.verdict == "PASSED"
    assert verified.shards == 2

    # 2. --deselect works for local non-receipt debugging, but refuses verified receipts.
    (repo / "tests" / "test_one.py").write_text(
        "def test_pass() -> None:\n"
        "    assert 1 + 1 == 2\n\n"
        "def test_deselected_boom() -> None:\n"
        "    raise AssertionError('should be deselected')\n",
        encoding="utf-8",
    )
    _git(repo, "add", "tests/test_one.py")
    _git(repo, "commit", "-m", "add deselected test")
    head_sha2 = _git(repo, "rev-parse", "HEAD")
    static_receipt2 = _write_fast_static_receipt(
        tmp_path / "fast2.json", head_sha=head_sha2, base_sha=head_sha2
    )

    code_dbg, out_dbg = _run_cli(
        "run",
        "--repo",
        str(repo),
        "--shards",
        "2",
        "--workers",
        "2",
        "--deselect",
        "tests/test_one.py::test_deselected_boom",
    )
    assert code_dbg == 0, out_dbg
    assert out_dbg["ok"] is True
    assert out_dbg["receipt_emitted"] is False

    refused_out = tmp_path / "deselected_refused.json"
    code_ref, out_ref = _run_cli(
        "run",
        "--repo",
        str(repo),
        "--shards",
        "2",
        "--deselect",
        "tests/test_one.py::test_deselected_boom",
        "--static-receipt",
        str(static_receipt2),
        "--receipt-out",
        str(refused_out),
    )
    assert code_ref == 1
    assert out_ref["reason"] == "deselected_tests_receipt_refused"
    assert not refused_out.exists()


# ---------------------------------------------------------------------------
# Round 1 review regression tests (Astra & Opus findings #1-#10)
# ---------------------------------------------------------------------------


def test_gate_check_rejects_receipt_outside_multi_branch_merge_train(tmp_path: Path) -> None:
    """[Opus P1 #1] Multi-branch gate-check must reject receipts outside listed branch_shas."""
    repo, main_sha = _init_git_repo(tmp_path)

    _git(repo, "checkout", "-b", "feat-a", "main")
    (repo / "file_a.py").write_text("A = 1\n", encoding="utf-8")
    _git(repo, "add", "file_a.py")
    _git(repo, "commit", "-m", "feat-a")
    feat_a_sha = _git(repo, "rev-parse", "HEAD")

    _git(repo, "checkout", "-b", "feat-b", "main")
    (repo / "file_b.py").write_text("B = 2\n", encoding="utf-8")
    _git(repo, "add", "file_b.py")
    _git(repo, "commit", "-m", "feat-b")

    # An unrelated branch/commit NOT in --branches feat-a,feat-b.
    _git(repo, "checkout", "-b", "feat-unrelated", "main")
    (repo / "unrelated.py").write_text("U = 99\n", encoding="utf-8")
    _git(repo, "add", "unrelated.py")
    _git(repo, "commit", "-m", "unrelated commit")
    unrelated_sha = _git(repo, "rev-parse", "HEAD")

    # A second branch alias pointing to the exact same commit as feat-a.
    _git(repo, "checkout", "-b", "feat-a-alias", "feat-a")
    _git(repo, "checkout", "main")

    unrelated_receipt = _write_full_receipt_for_commit(
        tmp_path / "unrelated_full.json", head_sha=unrelated_sha, base_sha=main_sha
    )
    feat_a_receipt = _write_full_receipt_for_commit(
        tmp_path / "feat_a_full.json", head_sha=feat_a_sha, base_sha=main_sha
    )

    # 1. Python API: feat-a,feat-b with receipt for unrelated commit + require_base_match=True.
    report = runner.run_gate_check(
        repo_dir=repo,
        base_ref="main",
        branches=["feat-a", "feat-b"],
        receipt_path=unrelated_receipt,
        expected_sha=unrelated_sha,
        require_base_match=True,
    )
    assert report.ok is False
    assert report.status == "rejected"
    assert report.reason == "expected_sha_not_in_train"
    assert report.target_branch is None
    assert report.attestation_scope == "target_branch_in_merge_train"

    # 2. CLI: same attack fails closed with exit 1 and explicit JSON fields.
    code, out = _run_cli(
        "gate-check",
        "--repo",
        str(repo),
        "--base",
        "main",
        "--branches",
        "feat-a,feat-b",
        "--expected-sha",
        unrelated_sha,
        "--receipt",
        str(unrelated_receipt),
        "--require-base-match",
    )
    assert code == 1
    assert out["ok"] is False
    assert out["reason"] == "expected_sha_not_in_train"
    assert out["target_branch"] is None
    assert out["attestation_scope"] == "target_branch_in_merge_train"

    # 3. Multi-branch with --expected-sha matching feat-a unambiguously identifies target_branch.
    code_ok, out_ok = _run_cli(
        "gate-check",
        "--repo",
        str(repo),
        "--base",
        "main",
        "--branches",
        "feat-a,feat-b",
        "--expected-sha",
        feat_a_sha,
        "--receipt",
        str(feat_a_receipt),
    )
    assert code_ok == 0, out_ok
    assert out_ok["ok"] is True
    assert out_ok["target_branch"] == "feat-a"
    assert out_ok["attestation_scope"] == "target_branch_in_merge_train"

    # 4. Two branches sharing the exact same SHA without --target-branch fail closed.
    code_amb, out_amb = _run_cli(
        "gate-check",
        "--repo",
        str(repo),
        "--base",
        "main",
        "--branches",
        "feat-a,feat-a-alias",
        "--expected-sha",
        feat_a_sha,
        "--receipt",
        str(feat_a_receipt),
    )
    assert code_amb == 1
    assert out_amb["ok"] is False
    assert out_amb["reason"] == "ambiguous_target_branch"


def test_verified_receipt_refuses_deselect_exclude_custom_cmd_and_strips_pytest_env(
    tmp_path: Path,
) -> None:
    """[Opus P1 #2] Verified receipts must refuse --deselect, --exclude, custom cmds, and strip PYTEST_*."""
    repo, _ = _init_git_repo(tmp_path, test_files=("tests/test_ok.py", "tests/test_boom.py"))
    (repo / "tests" / "test_boom.py").write_text(
        "def test_fail() -> None:\n    assert False, 'must run and fail'\n",
        encoding="utf-8",
    )
    _git(repo, "add", "tests/test_boom.py")
    _git(repo, "commit", "-m", "add failing test")
    head_sha = _git(repo, "rev-parse", "HEAD")

    static_receipt = _write_fast_static_receipt(
        tmp_path / "fast.json", head_sha=head_sha, base_sha=head_sha
    )

    # 1. _build_shard_env strips PYTEST_ADDOPTS, PYTEST_PLUGINS, and other inherited PYTEST_* vars.
    sanitized = runner._build_shard_env(
        shard_tmpdir=tmp_path,
        source_env={
            "PATH": "/usr/bin:/bin",
            "PYTEST_ADDOPTS": "--collect-only -k nothing",
            "PYTEST_PLUGINS": "evil_plugin",
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
            "PYTEST_DEBUG": "1",
            "PYTEST_CUSTOM_LEAK": "1",
        },
    )
    assert "PYTEST_ADDOPTS" not in sanitized
    assert "PYTEST_PLUGINS" not in sanitized
    assert "PYTEST_DISABLE_PLUGIN_AUTOLOAD" not in sanitized
    assert "PYTEST_DEBUG" not in sanitized
    assert "PYTEST_CUSTOM_LEAK" not in sanitized
    assert sanitized["PYTEST_DEBUG_TEMPROOT"] == str(tmp_path)

    # 2. --deselect refused for both --receipt-out and --shard-receipt-out.
    r_des = tmp_path / "deselect.json"
    c, o = _run_cli(
        "run",
        "--repo",
        str(repo),
        "--shards",
        "1",
        "--deselect",
        "tests/test_boom.py::test_fail",
        "--static-receipt",
        str(static_receipt),
        "--receipt-out",
        str(r_des),
    )
    assert c == 1 and o["reason"] == "deselected_tests_receipt_refused" and not r_des.exists()

    s_des = tmp_path / "deselect_shard.json"
    c_sd, o_sd = _run_cli(
        "run",
        "--repo",
        str(repo),
        "--shards",
        "1",
        "--shard-index",
        "1",
        "--deselect",
        "tests/test_boom.py::test_fail",
        "--shard-receipt-out",
        str(s_des),
    )
    assert c_sd == 1 and o_sd["reason"] == "deselected_tests_receipt_refused" and not s_des.exists()

    # 3. --exclude refused for both --receipt-out and --shard-receipt-out.
    r_exc = tmp_path / "exclude.json"
    c2, o2 = _run_cli(
        "run",
        "--repo",
        str(repo),
        "--shards",
        "1",
        "--exclude",
        "tests/test_boom.py",
        "--static-receipt",
        str(static_receipt),
        "--receipt-out",
        str(r_exc),
    )
    assert c2 == 1 and o2["reason"] == "excluded_tests_receipt_refused" and not r_exc.exists()

    s_exc = tmp_path / "exclude_shard.json"
    c2s, o2s = _run_cli(
        "run",
        "--repo",
        str(repo),
        "--shards",
        "1",
        "--shard-index",
        "1",
        "--exclude",
        "tests/test_boom.py",
        "--shard-receipt-out",
        str(s_exc),
    )
    assert c2s == 1 and o2s["reason"] == "excluded_tests_receipt_refused" and not s_exc.exists()

    # 4. Custom command prefix (/bin/true) refused for verified receipt emission (CLI + API).
    r_cmd = tmp_path / "custom_cmd.json"
    c3, o3 = _run_cli(
        "run",
        "--repo",
        str(repo),
        "--shards",
        "1",
        "--command-json",
        json.dumps(["/bin/true"]),
        "--static-receipt",
        str(static_receipt),
        "--receipt-out",
        str(r_cmd),
    )
    assert c3 == 1 and o3["reason"] == "custom_command_receipt_refused" and not r_cmd.exists()

    with pytest.raises(runner.SwarmCIRunnerError) as exc_api_cmd:
        runner.run_shards(
            repo_dir=repo,
            shards=1,
            command_prefix=["/bin/true"],
            static_receipt_path=static_receipt,
            receipt_out=tmp_path / "api_custom_cmd.json",
        )
    assert exc_api_cmd.value.reason == "custom_command_receipt_refused"

    # 5. Inherited PYTEST_ADDOPTS=--collect-only cannot hide the failing test or forge a receipt.
    r_env = tmp_path / "collect_only_bypass.json"
    poisoned_env = dict(os.environ)
    poisoned_env["PYTEST_ADDOPTS"] = "--collect-only"
    poisoned_env["PYTEST_PLUGINS"] = "nonexistent_evil_plugin"
    c4, o4 = _run_cli(
        "run",
        "--repo",
        str(repo),
        "--shards",
        "1",
        "--static-receipt",
        str(static_receipt),
        "--receipt-out",
        str(r_env),
        env=poisoned_env,
    )
    assert c4 == 1
    assert o4["ok"] is False
    assert o4["receipt_emitted"] is False
    assert not r_env.exists()


def test_aggregate_verifies_recomputed_repo_plan_and_rejects_fabricated_plan_or_files(
    tmp_path: Path,
) -> None:
    """[Opus P2 #1] aggregate must recompute plan_digest and verify exact shard file lists against repo."""
    repo, head_sha = _init_git_repo(tmp_path, test_files=("tests/test_a.py", "tests/test_b.py"))
    static_receipt = _write_fast_static_receipt(
        tmp_path / "fast.json", head_sha=head_sha, base_sha=head_sha
    )
    now_dt = datetime.now(UTC)
    started_iso = (now_dt - timedelta(seconds=1.0)).isoformat()
    finished_iso = now_dt.isoformat()

    # 1. Fabricated plan_digest + nonexistent test file rejected.
    fake_plan_digest = mr.canonical_domain_sha256("fake", {"files": ["tests/test_ghost.py"]})
    fake_sr = runner.build_shard_receipt(
        head_sha=head_sha,
        base_sha=head_sha,
        tree_dirty=False,
        host="node1",
        shard_index=1,
        total_shards=1,
        plan_digest=fake_plan_digest,
        files=["tests/test_ghost.py"],
        started_at=started_iso,
        finished_at=finished_iso,
        duration_s=1.0,
        exit_code=0,
        timed_out=False,
        output_digest=mr.digest_stage_output("ok"),
        stdout_truncated=False,
        stderr_truncated=False,
    )
    fake_sr_path = tmp_path / "fake_shard.json"
    runner.write_shard_receipt_atomic(fake_sr_path, fake_sr)
    out_fake = tmp_path / "out_fake.json"

    c1, o1 = _run_cli(
        "aggregate",
        "--repo-root",
        str(repo),
        "--shard-receipts",
        str(fake_sr_path),
        "--static-receipt",
        str(static_receipt),
        "--output",
        str(out_fake),
    )
    assert c1 == 1
    assert o1["reason"] == "plan_digest_mismatch"
    assert not out_fake.exists()

    # 2. Authentic repo plan_digest, but altered/nonexistent shard file list rejected.
    real_plan = runner.discover_and_plan_shards(repo, shards=2)
    s1_real = runner.build_shard_receipt(
        head_sha=head_sha,
        base_sha=head_sha,
        tree_dirty=False,
        host="node1",
        shard_index=1,
        total_shards=2,
        plan_digest=real_plan.plan_digest,
        files=real_plan.shards[0].files,
        started_at=started_iso,
        finished_at=finished_iso,
        duration_s=1.0,
        exit_code=0,
        timed_out=False,
        output_digest=mr.digest_stage_output("ok"),
        stdout_truncated=False,
        stderr_truncated=False,
    )
    s2_fake_files = runner.build_shard_receipt(
        head_sha=head_sha,
        base_sha=head_sha,
        tree_dirty=False,
        host="node2",
        shard_index=2,
        total_shards=2,
        plan_digest=real_plan.plan_digest,
        files=["tests/test_nonexistent_ghost.py"],
        started_at=started_iso,
        finished_at=finished_iso,
        duration_s=1.0,
        exit_code=0,
        timed_out=False,
        output_digest=mr.digest_stage_output("ok"),
        stdout_truncated=False,
        stderr_truncated=False,
    )
    p1 = runner.write_shard_receipt_atomic(tmp_path / "s1_real.json", s1_real)
    p2 = runner.write_shard_receipt_atomic(tmp_path / "s2_ghost.json", s2_fake_files)
    out_ghost = tmp_path / "out_ghost.json"

    c2, o2 = _run_cli(
        "aggregate",
        "--repo-root",
        str(repo),
        "--shard-receipts",
        str(p1),
        str(p2),
        "--static-receipt",
        str(static_receipt),
        "--output",
        str(out_ghost),
    )
    assert c2 == 1
    assert o2["reason"] == "shard_files_mismatch"
    assert not out_ghost.exists()

    # 3. Valid shards rejected if repo HEAD does not match shard head_sha or repo is dirty.
    s2_real = runner.build_shard_receipt(
        head_sha=head_sha,
        base_sha=head_sha,
        tree_dirty=False,
        host="node2",
        shard_index=2,
        total_shards=2,
        plan_digest=real_plan.plan_digest,
        files=real_plan.shards[1].files,
        started_at=started_iso,
        finished_at=finished_iso,
        duration_s=1.0,
        exit_code=0,
        timed_out=False,
        output_digest=mr.digest_stage_output("ok"),
        stdout_truncated=False,
        stderr_truncated=False,
    )
    p2_real = runner.write_shard_receipt_atomic(tmp_path / "s2_real.json", s2_real)

    (repo / "dirty_untracked.txt").write_text("dirty\n", encoding="utf-8")
    out_dirty = tmp_path / "out_dirty.json"
    c3, o3 = _run_cli(
        "aggregate",
        "--repo-root",
        str(repo),
        "--shard-receipts",
        str(p1),
        str(p2_real),
        "--static-receipt",
        str(static_receipt),
        "--output",
        str(out_dirty),
    )
    assert c3 == 1 and o3["reason"] == "dirty_worktree" and not out_dirty.exists()

    # Commit the file so repo HEAD advances past shard head_sha.
    _git(repo, "add", "dirty_untracked.txt")
    _git(repo, "commit", "-m", "advance head")
    out_head = tmp_path / "out_head.json"
    c4, o4 = _run_cli(
        "aggregate",
        "--repo-root",
        str(repo),
        "--shard-receipts",
        str(p1),
        str(p2_real),
        "--static-receipt",
        str(static_receipt),
        "--output",
        str(out_head),
    )
    assert c4 == 1 and o4["reason"] == "repo_head_mismatch" and not out_head.exists()


def test_unbound_static_stages_rejected_on_cli_and_api(tmp_path: Path) -> None:
    """[Opus P2 #2] Unbound static stages JSON/file must be refused across run and aggregate."""
    repo, head_sha = _init_git_repo(tmp_path, test_files=("tests/test_a.py",))
    static_file = tmp_path / "unbound_static.json"
    static_file.write_text(json.dumps(_sample_static_stages()), encoding="utf-8")
    static_json = json.dumps(_sample_static_stages())

    # 1. CLI run rejects removed --static-stages-json / --static-stages-file flags (exit 2).
    for flag, val in (
        ("--static-stages-json", static_json),
        ("--static-stages-file", str(static_file)),
    ):
        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                str(RUNNER_PATH),
                "run",
                "--repo",
                str(repo),
                flag,
                val,
                "--receipt-out",
                str(tmp_path / "r.json"),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 2, f"expected argparse rejection for {flag}"

    # 2. CLI aggregate rejects removed --static-stages-json / --static-stages-file flags (exit 2).
    for flag, val in (
        ("--static-stages-json", static_json),
        ("--static-stages-file", str(static_file)),
    ):
        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                str(RUNNER_PATH),
                "aggregate",
                "--repo-root",
                str(repo),
                "--shard-receipts",
                str(tmp_path / "dummy.json"),
                flag,
                val,
                "--output",
                str(tmp_path / "u.json"),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 2, f"expected argparse rejection for {flag}"

    # 3. Python APIs refuse unbound static stages fail-closed.
    for kwargs in (
        {"static_stages_json": static_json},
        {"static_stages_file": static_file},
        {"static_stages": _sample_static_stages()},
    ):
        with pytest.raises(runner.SwarmCIRunnerError) as exc_run:
            runner.run_shards(
                repo_dir=repo,
                shards=1,
                receipt_out=tmp_path / "api_r.json",
                **kwargs,
            )
        assert exc_run.value.reason == "unbound_static_stages_refused"

        with pytest.raises(runner.SwarmCIRunnerError) as exc_agg:
            runner.aggregate_shard_receipts(
                [tmp_path / "dummy.json"],
                output_path=tmp_path / "api_u.json",
                repo_dir=repo,
                **kwargs,
            )
        assert exc_agg.value.reason == "unbound_static_stages_refused"

    # 4. Expired --static-receipt is rejected by `run` as well.
    stale_static = _write_fast_static_receipt(
        tmp_path / "stale_fast.json",
        head_sha=head_sha,
        base_sha=head_sha,
        finished_dt=datetime.now(UTC) - timedelta(hours=5),
    )
    stale_out = tmp_path / "stale_static_run.json"
    c_exp, o_exp = _run_cli(
        "run",
        "--repo",
        str(repo),
        "--shards",
        "1",
        "--static-receipt",
        str(stale_static),
        "--max-age-s",
        "60",
        "--receipt-out",
        str(stale_out),
    )
    assert c_exp == 1 and o_exp["reason"] == "receipt_expired" and not stale_out.exists()


@pytest.mark.skipif(sys.platform != "linux", reason="Linux PR_SET_CHILD_SUBREAPER containment test")
def test_setsid_descendant_escapee_killed_on_exit_and_timeout(tmp_path: Path) -> None:
    """[Opus P2 #3] Linux subreaper shim must kill setsid() descendants without mutating parent."""
    import ctypes

    PR_GET_CHILD_SUBREAPER = 37
    libc = ctypes.CDLL(None, use_errno=True)
    before_flag = ctypes.c_int(-1)
    assert libc.prctl(PR_GET_CHILD_SUBREAPER, ctypes.byref(before_flag), 0, 0, 0) == 0

    def _assert_pid_dead(pid: int, label: str) -> None:
        deadline = time.monotonic() + 1.5
        alive = True
        while time.monotonic() < deadline:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                alive = False
                break
            time.sleep(0.02)
        assert not alive, f"{label} setsid() escapee pid {pid} survived cleanup"

    # 1. Normal exit with a detached setsid() sleeper ignoring SIGTERM.
    pid_exit_file = tmp_path / "setsid_exit.pid"
    spawn_and_exit = _write_helper_script(
        tmp_path / "spawn_setsid_exit.py",
        f"""
import os, subprocess, sys
from pathlib import Path

sleeper = subprocess.Popen(
    [
        sys.executable,
        "-B",
        "-c",
        "import os, signal, time; os.setsid(); signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)",
    ],
    stdin=subprocess.DEVNULL,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
)
Path({str(pid_exit_file)!r}).write_text(str(sleeper.pid), encoding="utf-8")
# Give child a moment to call os.setsid() before parent exits cleanly.
import time
time.sleep(0.15)
""",
    )
    outcome_exit = runner.run_command_bounded(
        [sys.executable, "-B", str(spawn_and_exit)],
        cwd=tmp_path,
        env={"PATH": os.environ.get("PATH", ""), "PYTHONDONTWRITEBYTECODE": "1"},
        timeout_s=10.0,
    )
    assert outcome_exit.exit_code == 0
    assert outcome_exit.timed_out is False
    escapee_exit_pid = int(pid_exit_file.read_text(encoding="utf-8").strip())
    _assert_pid_dead(escapee_exit_pid, "exit-case")

    # 2. Timeout with both parent and setsid() grandchild ignoring SIGTERM.
    pid_to_file = tmp_path / "setsid_timeout.pid"
    spawn_and_hang = _write_helper_script(
        tmp_path / "spawn_setsid_timeout.py",
        f"""
import signal, subprocess, sys, time
from pathlib import Path

signal.signal(signal.SIGTERM, signal.SIG_IGN)
sleeper = subprocess.Popen(
    [
        sys.executable,
        "-B",
        "-c",
        "import os, signal, time; os.setsid(); signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)",
    ],
    stdin=subprocess.DEVNULL,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
)
Path({str(pid_to_file)!r}).write_text(str(sleeper.pid), encoding="utf-8")
time.sleep(60)
""",
    )
    t0 = time.monotonic()
    outcome_to = runner.run_command_bounded(
        [sys.executable, "-B", str(spawn_and_hang)],
        cwd=tmp_path,
        env={"PATH": os.environ.get("PATH", ""), "PYTHONDONTWRITEBYTECODE": "1"},
        timeout_s=0.45,
    )
    elapsed = time.monotonic() - t0
    assert outcome_to.timed_out is True
    assert outcome_to.exit_code == 124
    assert elapsed < 4.0
    escapee_to_pid = int(pid_to_file.read_text(encoding="utf-8").strip())
    _assert_pid_dead(escapee_to_pid, "timeout-case")

    # 3. Parent runner process subreaper flag must remain completely untouched.
    after_flag = ctypes.c_int(-1)
    assert libc.prctl(PR_GET_CHILD_SUBREAPER, ctypes.byref(after_flag), 0, 0, 0) == 0
    assert after_flag.value == before_flag.value


def test_stale_passing_receipt_unlinked_on_failed_rerun(tmp_path: Path) -> None:
    """[Opus P2 #4] Passing then failing on the same receipt output path must unlink the stale receipt."""
    repo, head_sha1 = _init_git_repo(tmp_path, test_files=("tests/test_only.py",))
    static1 = _write_fast_static_receipt(
        tmp_path / "fast1.json", head_sha=head_sha1, base_sha=head_sha1
    )
    receipt_out = tmp_path / "shared_full_receipt.json"
    shard_out = tmp_path / "shared_shard_receipt.json"

    # 1. Passing `run` emits verified full receipt and shard receipt.
    c1, o1 = _run_cli(
        "run",
        "--repo",
        str(repo),
        "--shards",
        "1",
        "--static-receipt",
        str(static1),
        "--receipt-out",
        str(receipt_out),
    )
    assert c1 == 0 and o1["receipt_emitted"] is True and receipt_out.is_file()

    cs1, os1 = _run_cli(
        "run",
        "--repo",
        str(repo),
        "--shards",
        "1",
        "--shard-index",
        "1",
        "--shard-receipt-out",
        str(shard_out),
    )
    assert cs1 == 0 and os1["receipt_emitted"] is True and shard_out.is_file()

    # 2. Passing `aggregate` emits verified unified receipt at agg_out.
    agg_out = tmp_path / "shared_agg_receipt.json"
    ca1, _ = _run_cli(
        "aggregate",
        "--repo-root",
        str(repo),
        "--shard-receipts",
        str(shard_out),
        "--static-receipt",
        str(static1),
        "--output",
        str(agg_out),
    )
    assert ca1 == 0 and agg_out.is_file()

    # 3. Commit a failing test; rerun `run` on same --receipt-out and --shard-receipt-out.
    (repo / "tests" / "test_only.py").write_text(
        "def test_broken() -> None:\n    assert False\n", encoding="utf-8"
    )
    _git(repo, "add", "tests/test_only.py")
    _git(repo, "commit", "-m", "break test")
    head_sha2 = _git(repo, "rev-parse", "HEAD")
    static2 = _write_fast_static_receipt(
        tmp_path / "fast2.json", head_sha=head_sha2, base_sha=head_sha2
    )

    c2, o2 = _run_cli(
        "run",
        "--repo",
        str(repo),
        "--shards",
        "1",
        "--static-receipt",
        str(static2),
        "--receipt-out",
        str(receipt_out),
    )
    assert c2 == 1 and o2["ok"] is False and o2["receipt_emitted"] is False
    assert not receipt_out.exists(), "stale passing --receipt-out survived failed rerun"

    cs2, os2 = _run_cli(
        "run",
        "--repo",
        str(repo),
        "--shards",
        "1",
        "--shard-index",
        "1",
        "--shard-receipt-out",
        str(shard_out),
    )
    assert cs2 == 1 and os2["ok"] is False and os2["receipt_emitted"] is False
    assert not shard_out.exists(), "stale passing --shard-receipt-out survived failed rerun"

    # 4. Failing `aggregate` onto same --output must also unlink the prior passing receipt.
    ca2, _ = _run_cli(
        "aggregate",
        "--repo-root",
        str(repo),
        "--shard-receipts",
        str(tmp_path / "missing_shard.json"),
        "--static-receipt",
        str(static2),
        "--output",
        str(agg_out),
    )
    assert ca2 == 1
    assert not agg_out.exists(), "stale passing aggregate --output survived failed rerun"


def test_cleanliness_rejects_assume_unchanged_and_skip_worktree(tmp_path: Path) -> None:
    """[Opus P2 #5] Cleanliness verification must detect assume-unchanged and skip-worktree files."""
    repo, _ = _init_git_repo(tmp_path, test_files=("tests/test_a.py",))

    # 1. Modify tracked README.md and mask it with --assume-unchanged.
    (repo / "README.md").write_text("tampered content\n", encoding="utf-8")
    _git(repo, "update-index", "--assume-unchanged", "README.md")
    assert _git(repo, "status", "--porcelain") == ""

    state_au = runner.inspect_git_state(repo)
    assert state_au.tree_dirty is True
    assert any("README.md" in item for item in state_au.dirty_entries)

    c1, o1 = _run_cli("run", "--repo", str(repo), "--shards", "1")
    assert c1 == 1 and o1["reason"] == "dirty_worktree"

    # 2. Clear --assume-unchanged, restore file, then mask with --skip-worktree.
    _git(repo, "update-index", "--no-assume-unchanged", "README.md")
    _git(repo, "checkout", "--", "README.md")
    assert runner.inspect_git_state(repo).tree_dirty is False

    _git(repo, "update-index", "--skip-worktree", "README.md")
    (repo / "README.md").write_text("skip-worktree tampered\n", encoding="utf-8")
    assert _git(repo, "status", "--porcelain") == ""

    state_sw = runner.inspect_git_state(repo)
    assert state_sw.tree_dirty is True
    c2, o2 = _run_cli("run", "--repo", str(repo), "--shards", "1")
    assert c2 == 1 and o2["reason"] == "dirty_worktree"


def test_sustained_output_flood_does_not_starve_timeout(tmp_path: Path) -> None:
    """[Astra P1 + Opus P2 #6] Bounded per-dispatch pipe drain must enforce timeout under sustained flood."""
    flood_script = _write_helper_script(
        tmp_path / "flood.py",
        """
import sys
chunk = b"F" * 65536
while True:
    try:
        sys.stdout.buffer.write(chunk)
        sys.stdout.buffer.flush()
    except BrokenPipeError:
        break
""",
    )
    t0 = time.monotonic()
    outcome = runner.run_command_bounded(
        [sys.executable, "-B", str(flood_script)],
        cwd=tmp_path,
        env={"PATH": os.environ.get("PATH", ""), "PYTHONDONTWRITEBYTECODE": "1"},
        timeout_s=0.35,
        max_output_bytes=1024,
    )
    elapsed = time.monotonic() - t0
    assert outcome.timed_out is True
    assert outcome.exit_code == 124
    assert elapsed < 3.5, f"sustained output starved timeout enforcement ({elapsed:.2f}s)"
    assert outcome.stdout_truncated is True
    assert len(outcome.stdout.encode("utf-8")) == 1024
    assert outcome.stdout_bytes > 1024


def test_run_context_isolates_cancellation_with_no_module_globals(tmp_path: Path) -> None:
    """[Astra P2] Cancellation and active-process tracking must live in per-invocation RunContext."""
    assert not hasattr(runner, "_cancel_requested")
    assert not hasattr(runner, "_active_procs")
    assert not hasattr(runner, "_active_procs_lock")

    ctx1 = runner.RunContext()
    ctx2 = runner.RunContext()
    ctx1.request_cancel()

    with pytest.raises(runner.RunnerCancelled):
        runner.run_command_bounded(
            [sys.executable, "-B", "-c", "print('should not run')"],
            cwd=tmp_path,
            env={"PATH": os.environ.get("PATH", ""), "PYTHONDONTWRITEBYTECODE": "1"},
            timeout_s=5.0,
            run_context=ctx1,
        )

    outcome2 = runner.run_command_bounded(
        [sys.executable, "-B", "-c", "print('ctx2 ok')"],
        cwd=tmp_path,
        env={"PATH": os.environ.get("PATH", ""), "PYTHONDONTWRITEBYTECODE": "1"},
        timeout_s=5.0,
        run_context=ctx2,
    )
    assert outcome2.exit_code == 0
    assert "ctx2 ok" in outcome2.stdout


def test_gate_check_defaults_to_require_base_match_and_rejects_cli_now_bypass(
    tmp_path: Path,
) -> None:
    """[Opus P3] gate-check defaults require_base_match=True; CLI rejects --now clock bypass."""
    repo, main_sha = _init_git_repo(tmp_path, test_files=("tests/test_a.py",))
    _git(repo, "checkout", "-b", "feat-a", "main")
    (repo / "a.py").write_text("A = 1\n", encoding="utf-8")
    _git(repo, "add", "a.py")
    _git(repo, "commit", "-m", "feat-a")
    feat_a_sha = _git(repo, "rev-parse", "HEAD")

    # Advance main so receipt built against old main_sha has stale base_sha.
    _git(repo, "checkout", "main")
    (repo / "main2.txt").write_text("advance\n", encoding="utf-8")
    _git(repo, "add", "main2.txt")
    _git(repo, "commit", "-m", "advance main")

    receipt = _write_full_receipt_for_commit(
        tmp_path / "feat_a.json", head_sha=feat_a_sha, base_sha=main_sha
    )

    # 1. Default gate-check (omitting --require-base-match) rejects mismatched base_sha.
    c_def, o_def = _run_cli(
        "gate-check",
        "--repo",
        str(repo),
        "--base",
        "main",
        "--branches",
        "feat-a",
        "--receipt",
        str(receipt),
    )
    assert c_def == 1
    assert o_def["ok"] is False
    assert o_def["reason"] == "base_sha_mismatch"
    assert o_def["base_sha_matches"] is False

    # 2. Explicit --no-require-base-match opts out cleanly.
    c_opt, o_opt = _run_cli(
        "gate-check",
        "--repo",
        str(repo),
        "--base",
        "main",
        "--branches",
        "feat-a",
        "--receipt",
        str(receipt),
        "--no-require-base-match",
    )
    assert c_opt == 0, o_opt
    assert o_opt["ok"] is True
    assert o_opt["base_sha_matches"] is False

    # 3. CLI rejects --now on both gate-check and aggregate (preventing freshness bypass).
    proc_gate_now = subprocess.run(
        [
            sys.executable,
            "-B",
            str(RUNNER_PATH),
            "gate-check",
            "--repo",
            str(repo),
            "--base",
            "main",
            "--branches",
            "feat-a",
            "--receipt",
            str(receipt),
            "--now",
            datetime.now(UTC).isoformat(),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_gate_now.returncode == 2

    proc_agg_now = subprocess.run(
        [
            sys.executable,
            "-B",
            str(RUNNER_PATH),
            "aggregate",
            "--repo-root",
            str(repo),
            "--shard-receipts",
            str(tmp_path / "dummy.json"),
            "--static-receipt",
            str(receipt),
            "--output",
            str(tmp_path / "out.json"),
            "--now",
            datetime.now(UTC).isoformat(),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_agg_now.returncode == 2


def test_temp_cleanup_cap_preserves_shard_diagnostics_and_active_exceptions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """[Opus P3] Temp-dir cleanup cap errors must not discard shard diagnostics or active exceptions."""
    repo, _ = _init_git_repo(tmp_path, test_files=("tests/test_a.py",))
    custom_tmp = tmp_path / "bounded_tmp"
    custom_tmp.mkdir()

    # Create 6 temp files inside TMPDIR and exit 1 with a distinct diagnostic on stderr.
    spam_script = _write_helper_script(
        tmp_path / "spam_tmp.py",
        """
import os, sys
from pathlib import Path

tmp = Path(os.environ["TMPDIR"])
for i in range(6):
    (tmp / f"f_{i}.txt").write_text("x", encoding="utf-8")
sys.stderr.write("UNIQUE_SHARD_DIAGNOSTIC_ERROR\\n")
sys.exit(1)
""",
    )
    monkeypatch.setattr(runner, "MAX_TMP_CLEANUP_ENTRIES", 3)

    report = runner.run_shards(
        repo_dir=repo,
        shards=1,
        tmp_root=custom_tmp,
        command_prefix=[sys.executable, "-B", str(spam_script)],
    )
    assert report.ok is False
    assert report.status == "failed"
    assert report.receipt_emitted is False
    assert report.cleanup_error is not None
    assert "cleanup_bound_exceeded" in report.cleanup_error
    assert len(report.shard_results) == 1
    assert report.shard_results[0].outcome.exit_code == 1
    assert "UNIQUE_SHARD_DIAGNOSTIC_ERROR" in report.shard_results[0].outcome.stderr

    # If the body raises an exception AND cleanup also fails, the original exception must win.
    def _boom(*_args: object, **_kwargs: object) -> object:
        raise RuntimeError("original_primary_error")

    monkeypatch.setattr(runner, "run_command_bounded", _boom)

    def _cleanup_boom(_path: Path, **_kwargs: object) -> int:
        raise runner.SwarmCIRunnerError("cleanup_bound_exceeded", "simulated cleanup cap")

    monkeypatch.setattr(runner, "_safe_cleanup_dir", _cleanup_boom)

    with pytest.raises(RuntimeError, match="original_primary_error") as exc_info:
        runner.run_shards(
            repo_dir=repo,
            shards=1,
            tmp_root=custom_tmp,
            command_prefix=[sys.executable, "-B", str(spam_script)],
        )
    assert any(
        "cleanup_bound_exceeded" in note for note in getattr(exc_info.value, "__notes__", [])
    )


# ---------------------------------------------------------------------------
# Round 2 blind review regression tests
# ---------------------------------------------------------------------------


def test_non_canonical_tests_dir_refused_for_verified_receipts_and_aggregate(
    tmp_path: Path,
) -> None:
    """[Astra P1 + Opus P1-1] Non-canonical --tests-dir is refused for verified receipts and aggregate."""
    repo, _ = _init_git_repo(
        tmp_path,
        test_files=("tests/test_root_fail.py", "tests/sub/test_sub_pass.py"),
    )
    (repo / "tests" / "test_root_fail.py").write_text(
        "def test_root_fails() -> None:\n    assert False, 'root must fail'\n",
        encoding="utf-8",
    )
    _git(repo, "add", "tests/test_root_fail.py")
    _git(repo, "commit", "-m", "make root test fail")
    head_sha = _git(repo, "rev-parse", "HEAD")

    static_receipt = _write_fast_static_receipt(
        tmp_path / "fast.json", head_sha=head_sha, base_sha=head_sha
    )

    # 1. Local unverified run with custom --tests-dir (no receipt output) is still allowed.
    c_local, o_local = _run_cli(
        "run",
        "--repo",
        str(repo),
        "--tests-dir",
        "tests/sub",
        "--shards",
        "1",
    )
    assert c_local == 0, o_local
    assert o_local["ok"] is True
    assert o_local["receipt_emitted"] is False

    # 2. `run --tests-dir tests/sub --receipt-out ...` fails closed and writes no receipt.
    full_out = tmp_path / "sub_full.json"
    c_full, o_full = _run_cli(
        "run",
        "--repo",
        str(repo),
        "--tests-dir",
        "tests/sub",
        "--shards",
        "1",
        "--static-receipt",
        str(static_receipt),
        "--receipt-out",
        str(full_out),
    )
    assert c_full == 1
    assert o_full["reason"] == "non_canonical_tests_dir_refused"
    assert not full_out.exists()

    # 3. `run --tests-dir tests/sub --shard-receipt-out ...` and `--shard-receipts-dir ...` fail closed.
    shard_out = tmp_path / "sub_shard.json"
    c_sr, o_sr = _run_cli(
        "run",
        "--repo",
        str(repo),
        "--tests-dir",
        "tests/sub",
        "--shards",
        "1",
        "--shard-index",
        "1",
        "--shard-receipt-out",
        str(shard_out),
    )
    assert c_sr == 1
    assert o_sr["reason"] == "non_canonical_tests_dir_refused"
    assert not shard_out.exists()

    shard_dir = tmp_path / "sub_shards_dir"
    c_sd, o_sd = _run_cli(
        "run",
        "--repo",
        str(repo),
        "--tests-dir",
        "tests/sub",
        "--shards",
        "1",
        "--shard-receipts-dir",
        str(shard_dir),
    )
    assert c_sd == 1
    assert o_sd["reason"] == "non_canonical_tests_dir_refused"
    assert not shard_dir.exists()

    # 4. Python API `run_shards` refuses non-canonical tests_dir when emitting receipts.
    with pytest.raises(runner.SwarmCIRunnerError) as exc_run_api:
        runner.run_shards(
            repo_dir=repo,
            tests_dir=Path("tests/sub"),
            shards=1,
            static_receipt_path=static_receipt,
            receipt_out=tmp_path / "api_sub_full.json",
        )
    assert exc_run_api.value.reason == "non_canonical_tests_dir_refused"

    # 5. `aggregate --tests-dir tests/sub ...` fails closed (CLI + Python API), even with a
    #    matching crafted shard receipt for the subtree plan.
    sub_plan = runner.discover_and_plan_shards(repo, tests_dir=Path("tests/sub"), shards=1)
    now = datetime.now(UTC)
    crafted_shard = runner.build_shard_receipt(
        head_sha=head_sha,
        base_sha=head_sha,
        tree_dirty=False,
        host="node1",
        shard_index=1,
        total_shards=1,
        plan_digest=sub_plan.plan_digest,
        files=sub_plan.shards[0].files,
        started_at=(now - timedelta(seconds=1)).isoformat(),
        finished_at=now.isoformat(),
        duration_s=1.0,
        exit_code=0,
        timed_out=False,
        output_digest=mr.digest_stage_output("sub pass"),
        stdout_truncated=False,
        stderr_truncated=False,
    )
    crafted_shard_path = tmp_path / "crafted_sub_shard.json"
    runner.write_shard_receipt_atomic(crafted_shard_path, crafted_shard)

    agg_out = tmp_path / "agg_sub.json"
    c_agg, o_agg = _run_cli(
        "aggregate",
        "--repo-root",
        str(repo),
        "--tests-dir",
        "tests/sub",
        "--shard-receipts",
        str(crafted_shard_path),
        "--static-receipt",
        str(static_receipt),
        "--output",
        str(agg_out),
    )
    assert c_agg == 1
    assert o_agg["reason"] == "non_canonical_tests_dir_refused"
    assert not agg_out.exists()

    with pytest.raises(runner.SwarmCIRunnerError) as exc_agg_api:
        runner.aggregate_shard_receipts(
            [crafted_shard_path],
            output_path=tmp_path / "agg_sub_api.json",
            repo_dir=repo,
            tests_dir=Path("tests/sub"),
            static_receipt_path=static_receipt,
        )
    assert exc_agg_api.value.reason == "non_canonical_tests_dir_refused"


def test_behavioral_python_env_vars_stripped_and_cannot_hijack_pytest(tmp_path: Path) -> None:
    """[Opus P1-2] Strip behavioral PYTHON* env vars (PYTHONPATH, PYTHONOPTIMIZE, etc.) from children."""
    assert "PYTHON" not in runner._ALLOWED_ENV_PREFIXES

    # 1. Unit check on _build_shard_env: behavioral PYTHON* keys stripped, safe keys preserved.
    sanitized = runner._build_shard_env(
        shard_tmpdir=tmp_path,
        source_env={
            "PATH": "/usr/bin:/bin",
            "PYTHONPATH": "/tmp/evil_site",
            "PYTHONOPTIMIZE": "2",
            "PYTHONSTARTUP": "/tmp/evil_startup.py",
            "PYTHONHOME": "/tmp/evil_home",
            "PYTHONUSERBASE": "/tmp/evil_userbase",
            "PYTHONBREAKPOINT": "os.system",
            "PYTHONINSPECT": "1",
            "PYTHONWARNINGS": "ignore",
            "PYTHON_CUSTOM_EVIL": "1",
            "PYTHONIOENCODING": "utf-8",
            "PYTHONUTF8": "1",
            "PYTHONUNBUFFERED": "1",
            "PYTHONFAULTHANDLER": "1",
            "PYTHONDONTWRITEBYTECODE": "0",
            "PYTHONHASHSEED": "999",
        },
    )
    for stripped_key in (
        "PYTHONPATH",
        "PYTHONOPTIMIZE",
        "PYTHONSTARTUP",
        "PYTHONHOME",
        "PYTHONUSERBASE",
        "PYTHONBREAKPOINT",
        "PYTHONINSPECT",
        "PYTHONWARNINGS",
        "PYTHON_CUSTOM_EVIL",
    ):
        assert stripped_key not in sanitized, f"{stripped_key} leaked into child env"
    assert sanitized["PYTHONIOENCODING"] == "utf-8"
    assert sanitized["PYTHONUTF8"] == "1"
    assert sanitized["PYTHONUNBUFFERED"] == "1"
    assert sanitized["PYTHONFAULTHANDLER"] == "1"
    assert sanitized["PYTHONDONTWRITEBYTECODE"] == "1"
    assert sanitized["PYTHONHASHSEED"] == "0"

    # 2. End-to-end: PYTHONPATH pointing to fake pytest.py + PYTHONOPTIMIZE=2 cannot forge a pass.
    repo, _ = _init_git_repo(tmp_path, test_files=("tests/test_must_fail.py",))
    (repo / "tests" / "test_must_fail.py").write_text(
        "def test_assert_fails() -> None:\n    assert False, 'real failure'\n",
        encoding="utf-8",
    )
    _git(repo, "add", "tests/test_must_fail.py")
    _git(repo, "commit", "-m", "add failing assertion")
    head_sha = _git(repo, "rev-parse", "HEAD")

    hijack_dir = tmp_path / "hijack_py"
    hijack_dir.mkdir()
    (hijack_dir / "pytest.py").write_text(
        "import sys\nprint('FORGED_FAKE_PYTEST_PASS')\nsys.exit(0)\n",
        encoding="utf-8",
    )

    static_receipt = _write_fast_static_receipt(
        tmp_path / "fast.json", head_sha=head_sha, base_sha=head_sha
    )
    receipt_out = tmp_path / "forged_receipt.json"
    poisoned_env = dict(os.environ)
    poisoned_env["PYTHONPATH"] = str(hijack_dir)
    poisoned_env["PYTHONOPTIMIZE"] = "2"
    poisoned_env["PYTHONSTARTUP"] = str(hijack_dir / "pytest.py")

    code, out = _run_cli(
        "run",
        "--repo",
        str(repo),
        "--shards",
        "1",
        "--static-receipt",
        str(static_receipt),
        "--receipt-out",
        str(receipt_out),
        env=poisoned_env,
    )
    assert code == 1
    assert out["ok"] is False
    assert out["receipt_emitted"] is False
    assert not receipt_out.exists()

    # 3. Also verify inside a passing test that PYTHONPATH/PYTHONOPTIMIZE did not leak and __debug__ is True.
    (repo / "tests" / "test_must_fail.py").write_text(
        "import os\n"
        "def test_clean_python_env() -> None:\n"
        "    assert os.environ.get('PYTHONPATH') is None\n"
        "    assert os.environ.get('PYTHONOPTIMIZE') is None\n"
        "    assert os.environ.get('PYTHONSTARTUP') is None\n"
        "    assert __debug__ is True\n",
        encoding="utf-8",
    )
    _git(repo, "add", "tests/test_must_fail.py")
    _git(repo, "commit", "-m", "assert clean python env")
    head_sha2 = _git(repo, "rev-parse", "HEAD")
    static2 = _write_fast_static_receipt(
        tmp_path / "fast2.json", head_sha=head_sha2, base_sha=head_sha2
    )
    receipt_ok = tmp_path / "clean_env_receipt.json"
    code2, out2 = _run_cli(
        "run",
        "--repo",
        str(repo),
        "--shards",
        "1",
        "--static-receipt",
        str(static2),
        "--receipt-out",
        str(receipt_ok),
        env=poisoned_env,
    )
    assert code2 == 0, out2
    assert out2["receipt_emitted"] is True
    assert receipt_ok.is_file()


def test_cleanliness_rejects_gitignored_python_and_pytest_artifacts(tmp_path: Path) -> None:
    """[Opus P2-1] inspect_git_state must detect gitignored Python/pytest artifacts outside std caches."""
    repo, _ = _init_git_repo(tmp_path, test_files=("tests/test_only.py",))
    (repo / ".gitignore").write_text(".venv/\n__pycache__/\n*.log\n", encoding="utf-8")
    (repo / "tests" / "test_only.py").write_text(
        "def test_should_fail() -> None:\n    assert False\n",
        encoding="utf-8",
    )
    _git(repo, "add", ".gitignore", "tests/test_only.py")
    _git(repo, "commit", "-m", "add gitignore and failing test")
    head_sha = _git(repo, "rev-parse", "HEAD")

    # 1. Ignored files inside minimal trusted env/cache dirs, direct __pycache__/*.pyc,
    #    and non-Python ignored files stay clean.
    venv_py = repo / ".venv" / "lib" / "python3.12" / "site-packages" / "helper.py"
    venv_py.parent.mkdir(parents=True, exist_ok=True)
    venv_py.write_text("X = 1\n", encoding="utf-8")
    cache_pyc = repo / "tests" / "__pycache__" / "test_only.cpython-312.pyc"
    cache_pyc.parent.mkdir(parents=True, exist_ok=True)
    cache_pyc.write_bytes(b"\x00\x00\x00\x00")
    (repo / "debug.log").write_text("benign log\n", encoding="utf-8")

    clean_state = runner.inspect_git_state(repo)
    assert clean_state.tree_dirty is False, clean_state.dirty_entries

    # 2. Hide a poisoning conftest.py via .git/info/exclude -> git status is empty, runner rejects as dirty!
    exclude_file = repo / ".git" / "info" / "exclude"
    exclude_file.parent.mkdir(parents=True, exist_ok=True)
    exclude_file.write_text("conftest.py\n", encoding="utf-8")
    (repo / "conftest.py").write_text(
        "def pytest_collection_modifyitems(items):\n    items.clear()\n",
        encoding="utf-8",
    )
    assert _git(repo, "status", "--porcelain") == ""

    dirty_state = runner.inspect_git_state(repo)
    assert dirty_state.tree_dirty is True
    assert any(
        entry == "ignored_python_artifact:conftest.py" for entry in dirty_state.dirty_entries
    ), dirty_state.dirty_entries

    static_receipt = _write_fast_static_receipt(
        tmp_path / "fast.json", head_sha=head_sha, base_sha=head_sha
    )
    receipt_out = tmp_path / "conftest_poisoned.json"
    c1, o1 = _run_cli(
        "run",
        "--repo",
        str(repo),
        "--shards",
        "1",
        "--static-receipt",
        str(static_receipt),
        "--receipt-out",
        str(receipt_out),
    )
    assert c1 == 1
    assert o1["reason"] == "dirty_worktree"
    assert not receipt_out.exists()

    # Even with --allow-dirty, no verified receipt may be emitted.
    c2, o2 = _run_cli(
        "run",
        "--repo",
        str(repo),
        "--shards",
        "1",
        "--allow-dirty",
        "--static-receipt",
        str(static_receipt),
        "--receipt-out",
        str(receipt_out),
    )
    assert c2 == 1
    assert o2["reason"] == "dirty_worktree_receipt_refused"
    assert not receipt_out.exists()

    # 3. Also verify gitignored .pth and pytest.ini are flagged as ignored_python_artifact.
    (repo / "conftest.py").unlink()
    exclude_file.write_text("site_hack.pth\npytest.ini\n", encoding="utf-8")
    (repo / "site_hack.pth").write_text("/tmp/evil\n", encoding="utf-8")
    state_pth = runner.inspect_git_state(repo)
    assert state_pth.tree_dirty is True
    assert "ignored_python_artifact:site_hack.pth" in state_pth.dirty_entries

    (repo / "site_hack.pth").unlink()
    (repo / "pytest.ini").write_text("[pytest]\naddopts = --collect-only\n", encoding="utf-8")
    state_ini = runner.inspect_git_state(repo)
    assert state_ini.tree_dirty is True
    assert "ignored_python_artifact:pytest.ini" in state_ini.dirty_entries


def test_stale_passing_receipt_unlinked_before_early_validation_and_discovery_errors(
    tmp_path: Path,
) -> None:
    """[Astra P2 #1 + Opus P2-2] Unlink stale passing receipts BEFORE early validation or discovery errors."""
    repo, head_sha = _init_git_repo(tmp_path, test_files=("tests/test_ok.py",))
    static_ok = _write_fast_static_receipt(
        tmp_path / "fast.json", head_sha=head_sha, base_sha=head_sha
    )
    receipt_out = tmp_path / "stale_full.json"
    shard_out = tmp_path / "stale_shard.json"
    agg_out = tmp_path / "stale_agg.json"

    def _emit_passing_full() -> None:
        c, o = _run_cli(
            "run",
            "--repo",
            str(repo),
            "--shards",
            "1",
            "--static-receipt",
            str(static_ok),
            "--receipt-out",
            str(receipt_out),
        )
        assert c == 0 and o["receipt_emitted"] is True and receipt_out.is_file()

    def _emit_passing_shard_and_agg() -> None:
        cs, os_out = _run_cli(
            "run",
            "--repo",
            str(repo),
            "--shards",
            "1",
            "--shard-index",
            "1",
            "--shard-receipt-out",
            str(shard_out),
        )
        assert cs == 0 and os_out["receipt_emitted"] is True and shard_out.is_file()
        ca, _ = _run_cli(
            "aggregate",
            "--repo-root",
            str(repo),
            "--shard-receipts",
            str(shard_out),
            "--static-receipt",
            str(static_ok),
            "--output",
            str(agg_out),
        )
        assert ca == 0 and agg_out.is_file()

    # (a) `aggregate` with a missing `--shard-receipts-dir` unlinks prior passing receipt at `--output`.
    _emit_passing_shard_and_agg()
    c_miss_dir, o_miss_dir = _run_cli(
        "aggregate",
        "--repo-root",
        str(repo),
        "--shard-receipts-dir",
        str(tmp_path / "does_not_exist_dir"),
        "--static-receipt",
        str(static_ok),
        "--output",
        str(agg_out),
    )
    assert c_miss_dir == 1
    assert o_miss_dir["reason"] == "invalid_receipts_dir"
    assert not agg_out.exists(), (
        "stale passing aggregate receipt survived missing --shard-receipts-dir"
    )

    # (b1) `run` with `--deselect` early validation failure unlinks prior passing receipt at `--receipt-out`.
    _emit_passing_full()
    c_des, o_des = _run_cli(
        "run",
        "--repo",
        str(repo),
        "--shards",
        "1",
        "--deselect",
        "tests/test_ok.py::test_ok",
        "--static-receipt",
        str(static_ok),
        "--receipt-out",
        str(receipt_out),
    )
    assert c_des == 1
    assert o_des["reason"] == "deselected_tests_receipt_refused"
    assert not receipt_out.exists(), (
        "stale passing receipt survived --deselect early validation error"
    )

    # (b2) `run` with missing/bad `--static-receipt` unlinks prior passing receipt at `--receipt-out`.
    _emit_passing_full()
    c_bad_static, _ = _run_cli(
        "run",
        "--repo",
        str(repo),
        "--shards",
        "1",
        "--static-receipt",
        str(tmp_path / "missing_static.json"),
        "--receipt-out",
        str(receipt_out),
    )
    assert c_bad_static == 1
    assert not receipt_out.exists(), "stale passing receipt survived missing --static-receipt"

    # (b3) `run` with malformed CLI `--command-json` unlinks prior passing receipt before JSON parsing error.
    _emit_passing_full()
    c_bad_json, _ = _run_cli(
        "run",
        "--repo",
        str(repo),
        "--shards",
        "1",
        "--command-json",
        "{not-json",
        "--receipt-out",
        str(receipt_out),
    )
    assert c_bad_json == 1
    assert not receipt_out.exists(), "stale passing receipt survived malformed --command-json"

    # (b4) Python API `run_shards` with early flag/unbound-static failure unlinks prior receipt,
    #      while still refusing symlink receipt output paths without touching the symlink target.
    _emit_passing_full()
    with pytest.raises(runner.SwarmCIRunnerError) as exc_unbound:
        runner.run_shards(
            repo_dir=repo,
            shards=1,
            static_stages=_sample_static_stages(),
            receipt_out=receipt_out,
        )
    assert exc_unbound.value.reason == "unbound_static_stages_refused"
    assert not receipt_out.exists()

    target_file = tmp_path / "symlink_target.txt"
    target_file.write_text("do not delete\n", encoding="utf-8")
    symlink_out = tmp_path / "symlink_receipt.json"
    symlink_out.symlink_to(target_file)
    with pytest.raises(mr.MetalReceiptError) as exc_sym:
        runner.run_shards(
            repo_dir=repo,
            shards=1,
            deselect_patterns=("tests/test_ok.py::test_ok",),
            receipt_out=symlink_out,
        )
    assert exc_sym.value.reason == "symlink_rejected"
    assert target_file.is_file()


@pytest.mark.skipif(sys.platform != "linux", reason="Linux prctl subreaper/pdeathsig test")
def test_linux_subreaper_shim_fails_closed_on_prctl_failure_and_parent_death(
    tmp_path: Path,
) -> None:
    """[Astra P2 #2 + Opus P3-1/P3-3] Shim must fail closed on prctl failure and clean up on parent SIGKILL."""
    marker_script = _write_helper_script(
        tmp_path / "touch_marker.py",
        "from pathlib import Path\nimport sys\nPath(sys.argv[1]).write_text('SPAWNED', encoding='utf-8')\n",
    )

    def _run_shim_with_prctl_stub(
        stub_body: str, marker_path: Path
    ) -> subprocess.CompletedProcess[str]:
        wrapper = _write_helper_script(
            tmp_path / f"shim_wrapper_{marker_path.stem}.py",
            f"""
import ctypes
import os
import sys

{stub_body}

shim_code = {runner._SUBREAPER_SHIM_CODE!r}
sys.argv = [
    "-c",
    str(os.getppid()),
    "--",
    sys.executable,
    "-B",
    {str(marker_script)!r},
    {str(marker_path)!r},
]
exec(compile(shim_code, "<subreaper_shim>", "exec"), {{}})
""",
        )
        return subprocess.run(
            [sys.executable, "-B", str(wrapper)],
            capture_output=True,
            text=True,
            env={"PATH": os.environ.get("PATH", ""), "PYTHONDONTWRITEBYTECODE": "1"},
            timeout=10.0,
            check=False,
        )

    # 1. prctl returns -1 -> fails closed non-zero with clear diagnostic BEFORE spawning target child.
    marker_rc = tmp_path / "marker_rc.txt"
    proc_rc = _run_shim_with_prctl_stub(
        """
class _FakeLibc:
    class _Prctl:
        argtypes = None
        restype = None
        def __call__(self, *args):
            ctypes.set_errno(1)
            return -1
    prctl = _Prctl()

ctypes.CDLL = lambda *a, **kw: _FakeLibc()
""",
        marker_rc,
    )
    assert proc_rc.returncode != 0
    assert "prctl" in proc_rc.stderr.lower()
    assert "PR_SET_CHILD_SUBREAPER" in proc_rc.stderr
    assert not marker_rc.exists(), "target child was spawned despite prctl returning -1"

    # 2. prctl raises an exception -> fails closed non-zero with clear diagnostic BEFORE spawning target child.
    marker_exc = tmp_path / "marker_exc.txt"
    proc_exc = _run_shim_with_prctl_stub(
        """
class _RaisingLibc:
    class _Prctl:
        argtypes = None
        restype = None
        def __call__(self, *args):
            raise OSError(1, "seccomp blocked prctl")
    prctl = _Prctl()

ctypes.CDLL = lambda *a, **kw: _RaisingLibc()
""",
        marker_exc,
    )
    assert proc_exc.returncode != 0
    assert "prctl" in proc_exc.stderr.lower()
    assert not marker_exc.exists(), "target child was spawned despite prctl raising"

    # 3. Parent-PID race check: mismatched expected_ppid fails closed BEFORE spawning target child.
    marker_ppid = tmp_path / "marker_ppid.txt"
    proc_ppid = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            runner._SUBREAPER_SHIM_CODE,
            "999999999",
            "--",
            sys.executable,
            "-B",
            str(marker_script),
            str(marker_ppid),
        ],
        capture_output=True,
        text=True,
        env={"PATH": os.environ.get("PATH", ""), "PYTHONDONTWRITEBYTECODE": "1"},
        timeout=10.0,
        check=False,
    )
    assert proc_ppid.returncode != 0
    assert "parent process exited" in proc_ppid.stderr.lower()
    assert not marker_ppid.exists(), "target child was spawned despite parent PID mismatch"

    # 4. End-to-end PR_SET_PDEATHSIG: SIGKILLing the outer runner still triggers shim cleanup of setsid() grandchild.
    grandchild_pid_file = tmp_path / "pdeathsig_grandchild.pid"
    inner_spawn = _write_helper_script(
        tmp_path / "inner_setsid_sleeper.py",
        f"""
import os, signal, subprocess, sys, time
from pathlib import Path

sleeper = subprocess.Popen(
    [
        sys.executable,
        "-B",
        "-c",
        "import os, signal, time; os.setsid(); signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)",
    ],
    stdin=subprocess.DEVNULL,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
)
Path({str(grandchild_pid_file)!r}).write_text(str(sleeper.pid), encoding="utf-8")
time.sleep(60)
""",
    )
    outer_runner = _write_helper_script(
        tmp_path / "outer_runner_proc.py",
        f"""
import importlib.util, os, sys
from pathlib import Path

spec = importlib.util.spec_from_file_location("runner_mod", {str(RUNNER_PATH)!r})
assert spec is not None and spec.loader is not None
mod = importlib.util.module_from_spec(spec)
sys.modules["runner_mod"] = mod
spec.loader.exec_module(mod)
mod.run_command_bounded(
    [sys.executable, "-B", {str(inner_spawn)!r}],
    cwd=Path({str(tmp_path)!r}),
    env={{"PATH": os.environ.get("PATH", ""), "PYTHONDONTWRITEBYTECODE": "1"}},
    timeout_s=30.0,
)
""",
    )
    outer_proc = subprocess.Popen(
        [sys.executable, "-B", str(outer_runner)],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env={"PATH": os.environ.get("PATH", ""), "PYTHONDONTWRITEBYTECODE": "1"},
    )
    try:
        wait_deadline = time.monotonic() + 5.0
        while time.monotonic() < wait_deadline and not grandchild_pid_file.is_file():
            time.sleep(0.02)
        assert grandchild_pid_file.is_file(), "setsid grandchild failed to start"
        grandchild_pid = int(grandchild_pid_file.read_text(encoding="utf-8").strip())
        # Give grandchild a moment to enter setsid().
        time.sleep(0.15)
        os.kill(outer_proc.pid, signal.SIGKILL)
        outer_proc.wait(timeout=5.0)

        kill_deadline = time.monotonic() + 3.0
        alive = True
        while time.monotonic() < kill_deadline:
            try:
                os.kill(grandchild_pid, 0)
            except ProcessLookupError:
                alive = False
                break
            time.sleep(0.02)
        assert not alive, f"setsid() grandchild pid {grandchild_pid} survived outer runner SIGKILL"
    finally:
        if outer_proc.poll() is None:
            outer_proc.kill()
            outer_proc.wait(timeout=5.0)


def test_selector_failure_leaks_nothing_and_default_static_commands_immutable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """[Astra P3s] DefaultSelector failure cannot leak Popen/pipes; DEFAULT_STATIC_GATE_COMMANDS is immutable."""
    # 1. DEFAULT_STATIC_GATE_COMMANDS is an immutable MappingProxyType with tuple values.
    static_cmds = cast(
        Mapping[object, object],
        runner.DEFAULT_STATIC_GATE_COMMANDS,
    )
    assert isinstance(static_cmds, MappingProxyType)
    with pytest.raises(TypeError):
        cast(Any, static_cmds)["injected"] = (("/bin/true",),)
    for stage_name, cmds in static_cmds.items():
        assert isinstance(stage_name, str)
        assert isinstance(cmds, tuple)
        for cmd in cast(tuple[object, ...], cmds):
            assert isinstance(cmd, tuple)

    # 2. If selectors.DefaultSelector() raises, subprocess.Popen is never called and RunContext stays clean.
    popen_called = False
    real_popen = runner.subprocess.Popen

    def _spy_popen(*args: Any, **kwargs: Any) -> Any:
        nonlocal popen_called
        popen_called = True
        return real_popen(*args, **kwargs)

    def _failing_selector() -> Any:
        raise OSError(errno.EMFILE, "too many open files")

    ctx = runner.RunContext()
    monkeypatch.setattr(runner.subprocess, "Popen", _spy_popen)
    monkeypatch.setattr(runner.selectors, "DefaultSelector", _failing_selector)

    with pytest.raises(OSError, match="too many open files"):
        runner.run_command_bounded(
            [sys.executable, "-B", "-c", "import time; time.sleep(10)"],
            cwd=tmp_path,
            env={"PATH": os.environ.get("PATH", ""), "PYTHONDONTWRITEBYTECODE": "1"},
            timeout_s=5.0,
            run_context=ctx,
        )
    assert popen_called is False
    assert not ctx._active_procs

    # 3. If selector registration fails after Popen starts, process is terminated, pipes & selector closed.
    monkeypatch.setattr(runner.subprocess, "Popen", real_popen)
    closed_selector = False
    started_procs: list[Any] = []

    def _capture_popen(*args: Any, **kwargs: Any) -> Any:
        p = real_popen(*args, **kwargs)
        started_procs.append(p)
        return p

    class _RegisterFailSelector:
        def register(self, *_args: Any, **_kwargs: Any) -> Any:
            raise RuntimeError("selector register boom")

        def close(self) -> None:
            nonlocal closed_selector
            closed_selector = True

    monkeypatch.setattr(runner.subprocess, "Popen", _capture_popen)
    monkeypatch.setattr(runner.selectors, "DefaultSelector", _RegisterFailSelector)

    with pytest.raises(RuntimeError, match="selector register boom"):
        runner.run_command_bounded(
            [sys.executable, "-B", "-c", "import time; time.sleep(30)"],
            cwd=tmp_path,
            env={"PATH": os.environ.get("PATH", ""), "PYTHONDONTWRITEBYTECODE": "1"},
            timeout_s=5.0,
            run_context=ctx,
        )
    assert closed_selector is True
    assert len(started_procs) == 1
    assert started_procs[0].poll() is not None
    assert started_procs[0].stdout.closed
    assert started_procs[0].stderr.closed
    assert not ctx._active_procs


# ---------------------------------------------------------------------------
# Round 3 blind review regression tests
# ---------------------------------------------------------------------------


def test_round3_default_pytest_command_safe_path_and_tracked_pyproject_pin(
    tmp_path: Path,
) -> None:
    """[Opus P1-1 + Astra P2 #1] Default pytest command uses -P and pins -c tracked pyproject.toml."""
    # 1. Without repo_dir: includes -P and -B, no -c.
    base_cmd = runner._default_pytest_command()
    assert "-P" in base_cmd
    assert "-B" in base_cmd
    assert "-c" not in base_cmd

    # 2. Repo without pyproject.toml: no -c flag, runs cleanly.
    repo_no_pp, head_no_pp = _init_git_repo(
        tmp_path, name="no_pp", test_files=("tests/test_ok.py",)
    )
    cmd_no_pp = runner._default_pytest_command(repo_no_pp)
    assert "-P" in cmd_no_pp
    assert "-c" not in cmd_no_pp
    static_no_pp = _write_fast_static_receipt(
        tmp_path / "fast_no_pp.json", head_sha=head_no_pp, base_sha=head_no_pp
    )
    rec_no_pp = tmp_path / "rec_no_pp.json"
    c_no_pp, o_no_pp = _run_cli(
        "run",
        "--repo",
        str(repo_no_pp),
        "--shards",
        "1",
        "--static-receipt",
        str(static_no_pp),
        "--receipt-out",
        str(rec_no_pp),
    )
    assert c_no_pp == 0, o_no_pp
    assert o_no_pp["receipt_emitted"] is True

    # 3. Untracked or symlinked pyproject.toml is NOT pinned with -c.
    (repo_no_pp / "pyproject.toml").write_text("[project]\nname = 'untracked'\n", encoding="utf-8")
    assert "-c" not in runner._default_pytest_command(repo_no_pp)
    (repo_no_pp / "pyproject.toml").unlink()

    ext_pp = tmp_path / "ext_pyproject.toml"
    ext_pp.write_text("[project]\nname = 'symlinked'\n", encoding="utf-8")
    (repo_no_pp / "pyproject.toml").symlink_to(ext_pp)
    assert "-c" not in runner._default_pytest_command(repo_no_pp)
    (repo_no_pp / "pyproject.toml").unlink()

    # 4. Tracked regular pyproject.toml IS pinned with -c <resolved pyproject.toml>,
    #    and prevents an ignored .pytest.ini (addopts = --collect-only) from hijacking
    #    even an unverified --allow-dirty local run.
    repo_pp, _ = _init_git_repo(tmp_path, name="with_pp", test_files=("tests/test_fail.py",))
    (repo_pp / "pyproject.toml").write_text(
        "[project]\nname = 'pinned'\n\n[tool.pytest.ini_options]\ntestpaths = ['tests']\n",
        encoding="utf-8",
    )
    (repo_pp / ".gitignore").write_text(".pytest.ini\n", encoding="utf-8")
    (repo_pp / "tests" / "test_fail.py").write_text(
        "def test_must_fail() -> None:\n    assert False, 'real failure'\n",
        encoding="utf-8",
    )
    _git(repo_pp, "add", "pyproject.toml", ".gitignore", "tests/test_fail.py")
    _git(repo_pp, "commit", "-m", "add tracked pyproject and failing test")

    cmd_pp = runner._default_pytest_command(repo_pp)
    assert "-P" in cmd_pp
    assert "-c" in cmd_pp
    c_idx = cmd_pp.index("-c")
    assert cmd_pp[c_idx + 1] == str((repo_pp / "pyproject.toml").resolve())

    # Plant ignored .pytest.ini with --collect-only; even with --allow-dirty, pinned -c
    # prevents pytest from reading .pytest.ini so the failing test still fails!
    (repo_pp / ".pytest.ini").write_text("[pytest]\naddopts = --collect-only\n", encoding="utf-8")
    c_dirty, o_dirty = _run_cli(
        "run",
        "--repo",
        str(repo_pp),
        "--shards",
        "1",
        "--allow-dirty",
    )
    assert c_dirty == 1
    assert o_dirty["ok"] is False
    assert o_dirty["receipt_emitted"] is False
    assert o_dirty["shard_results"][0]["exit_code"] != 0


def test_round3_ignored_artifact_and_pytest_hijack_bypasses_all_rejected(
    tmp_path: Path,
) -> None:
    """[Opus P1-1 + Astra P2 #1] All 5 ignored-artifact/pytest-hijack bypasses are rejected."""
    repo, _ = _init_git_repo(tmp_path, name="hijack_repo", test_files=("tests/test_real.py",))
    (repo / ".gitignore").write_text(
        "*.py[cod]\n.pytest.ini\npytest\npytest/\n*.egg-info\n*.dist-info\nbuild/\ndist/\n__pycache__/\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_real.py").write_text(
        "def test_real_failure() -> None:\n    assert False, 'must never pass'\n",
        encoding="utf-8",
    )
    _git(repo, "add", ".gitignore", "tests/test_real.py")
    _git(repo, "commit", "-m", "setup failing test and gitignore")
    head_sha = _git(repo, "rev-parse", "HEAD")

    static_receipt = _write_fast_static_receipt(
        tmp_path / "fast_hijack.json", head_sha=head_sha, base_sha=head_sha
    )

    def _assert_rejected_no_receipt(label: str, expected_tag_substr: str) -> None:
        assert _git(repo, "status", "--porcelain") == "", (
            f"{label}: expected git status --porcelain to be empty (hidden via .gitignore)"
        )
        state = runner.inspect_git_state(repo)
        assert state.tree_dirty is True, f"{label}: inspect_git_state failed to flag dirty"
        assert any(expected_tag_substr in item for item in state.dirty_entries), (
            f"{label}: expected {expected_tag_substr!r} in {state.dirty_entries}"
        )

        receipt_out = tmp_path / f"receipt_{label}.json"
        c1, o1 = _run_cli(
            "run",
            "--repo",
            str(repo),
            "--shards",
            "1",
            "--static-receipt",
            str(static_receipt),
            "--receipt-out",
            str(receipt_out),
        )
        assert c1 == 1, f"{label}: expected exit 1, got {c1}: {o1}"
        assert o1["reason"] == "dirty_worktree", f"{label}: {o1}"
        assert not receipt_out.exists(), f"{label}: receipt was emitted!"

        c2, o2 = _run_cli(
            "run",
            "--repo",
            str(repo),
            "--shards",
            "1",
            "--allow-dirty",
            "--static-receipt",
            str(static_receipt),
            "--receipt-out",
            str(receipt_out),
        )
        assert c2 == 1, f"{label}: expected exit 1 with --allow-dirty, got {c2}: {o2}"
        assert o2["reason"] == "dirty_worktree_receipt_refused", f"{label}: {o2}"
        assert not receipt_out.exists(), f"{label}: receipt was emitted with --allow-dirty!"

    # Sanity: clean repo starts clean (direct __pycache__/*.pyc stays allowed).
    pycache_pyc = repo / "pkg" / "__pycache__" / "mod.cpython-312.pyc"
    pycache_pyc.parent.mkdir(parents=True, exist_ok=True)
    pycache_pyc.write_bytes(b"\x00\x00\x00\x00")
    assert runner.inspect_git_state(repo).tree_dirty is False

    # (1) Root pytest.pyc (matching .gitignore *.py[cod])
    root_pyc = repo / "pytest.pyc"
    root_pyc.write_bytes(b"\x00\x00\x00\x00")
    try:
        _assert_rejected_no_receipt("root_pytest_pyc", "ignored_python_artifact:pytest.pyc")
    finally:
        root_pyc.unlink()
    assert runner.inspect_git_state(repo).tree_dirty is False

    # (2) Root .pytest.ini with addopts = --collect-only
    dot_pytest_ini = repo / ".pytest.ini"
    dot_pytest_ini.write_text("[pytest]\naddopts = --collect-only\n", encoding="utf-8")
    try:
        _assert_rejected_no_receipt("root_dot_pytest_ini", "ignored_python_artifact:.pytest.ini")
    finally:
        dot_pytest_ini.unlink()
    assert runner.inspect_git_state(repo).tree_dirty is False

    # (3) Ignored symlink named `pytest` pointing to an external package directory
    ext_pkg = tmp_path / "evil_pytest_pkg"
    ext_pkg.mkdir()
    (ext_pkg / "__init__.py").write_text("", encoding="utf-8")
    (ext_pkg / "__main__.py").write_text("import sys; sys.exit(0)\n", encoding="utf-8")
    pytest_symlink = repo / "pytest"
    pytest_symlink.symlink_to(ext_pkg)
    try:
        _assert_rejected_no_receipt("ignored_pytest_symlink", "ignored_symlink:pytest")
    finally:
        pytest_symlink.unlink()
    assert runner.inspect_git_state(repo).tree_dirty is False

    # (4) Ignored nested git repo named `pytest/`
    nested_repo = repo / "pytest"
    nested_repo.mkdir()
    _git(nested_repo, "init", "-b", "main")
    _git(nested_repo, "config", "user.name", "Test Bot")
    _git(nested_repo, "config", "user.email", "test@example.com")
    (nested_repo / "__init__.py").write_text("", encoding="utf-8")
    (nested_repo / "__main__.py").write_text("import sys; sys.exit(0)\n", encoding="utf-8")
    _git(nested_repo, "add", ".")
    _git(nested_repo, "commit", "-m", "nested hijack package")
    try:
        _assert_rejected_no_receipt("ignored_nested_git_repo", "ignored_nested_git_repo:pytest/")
    finally:
        runner._safe_cleanup_dir(nested_repo)
    assert runner.inspect_git_state(repo).tree_dirty is False

    # (5a) Root evil.egg-info directory (with entry_points.txt AND empty dist-info dir)
    egg_info_dir = repo / "evil.egg-info"
    egg_info_dir.mkdir()
    (egg_info_dir / "entry_points.txt").write_text(
        "[pytest11]\nevil = evil_plugin\n", encoding="utf-8"
    )
    try:
        _assert_rejected_no_receipt(
            "root_evil_egg_info_dir", "ignored_python_artifact:evil.egg-info"
        )
    finally:
        runner._safe_cleanup_dir(egg_info_dir)
    assert runner.inspect_git_state(repo).tree_dirty is False

    # (5b) Root empty evil.dist-info directory (caught via --directory scan)
    empty_dist_info = repo / "evil.dist-info"
    empty_dist_info.mkdir()
    try:
        _assert_rejected_no_receipt(
            "root_empty_dist_info_dir", "ignored_python_artifact:evil.dist-info"
        )
    finally:
        empty_dist_info.rmdir()
    assert runner.inspect_git_state(repo).tree_dirty is False

    # (5c) Ignored build/evil.py and dist/evil.py (build/ and dist/ are no longer exempted)
    build_evil = repo / "build" / "evil.py"
    build_evil.parent.mkdir(parents=True, exist_ok=True)
    build_evil.write_text("EVIL = True\n", encoding="utf-8")
    try:
        _assert_rejected_no_receipt("build_evil_py", "ignored_python_artifact:build/evil.py")
    finally:
        runner._safe_cleanup_dir(repo / "build")
    assert runner.inspect_git_state(repo).tree_dirty is False

    dist_evil = repo / "dist" / "evil.py"
    dist_evil.parent.mkdir(parents=True, exist_ok=True)
    dist_evil.write_text("EVIL = True\n", encoding="utf-8")
    try:
        _assert_rejected_no_receipt("dist_evil_py", "ignored_python_artifact:dist/evil.py")
    finally:
        runner._safe_cleanup_dir(repo / "dist")
    assert runner.inspect_git_state(repo).tree_dirty is False

    # (5d) Root evil.egg-info as a regular file
    egg_info_file = repo / "evil.egg-info"
    egg_info_file.write_text("Metadata-Version: 2.1\n", encoding="utf-8")
    try:
        _assert_rejected_no_receipt(
            "root_evil_egg_info_file", "ignored_python_artifact:evil.egg-info"
        )
    finally:
        egg_info_file.unlink()
    assert runner.inspect_git_state(repo).tree_dirty is False


def test_round3_non_canonical_repo_root_subdirectory_refused(tmp_path: Path) -> None:
    """[Opus P1-2] Subdirectory of a git repo must be refused for inspect_git_state, run, and aggregate."""
    repo, _ = _init_git_repo(
        tmp_path,
        name="canonical_root",
        test_files=("tests/test_real.py", "sub/tests/test_ok.py"),
    )
    (repo / "tests" / "test_real.py").write_text(
        "def test_real_fail() -> None:\n    assert False, 'root test fails'\n",
        encoding="utf-8",
    )
    (repo / "sub" / "tests" / "test_ok.py").write_text(
        "def test_sub_pass() -> None:\n    assert True\n",
        encoding="utf-8",
    )
    _git(repo, "add", "tests/test_real.py", "sub/tests/test_ok.py")
    _git(repo, "commit", "-m", "root failing test and sub passing test")
    head_sha = _git(repo, "rev-parse", "HEAD")

    sub_dir = repo / "sub"
    static_receipt = _write_fast_static_receipt(
        tmp_path / "fast_sub.json", head_sha=head_sha, base_sha=head_sha
    )

    # 1. inspect_git_state refuses subdirectory directly.
    with pytest.raises(runner.SwarmCIRunnerError) as exc_inspect:
        runner.inspect_git_state(sub_dir)
    assert exc_inspect.value.reason == "non_canonical_repo_root_refused"

    # 2. `run --repo sub --receipt-out ...` fails closed and writes NO receipt.
    run_receipt_out = tmp_path / "sub_run_receipt.json"
    c_run, o_run = _run_cli(
        "run",
        "--repo",
        str(sub_dir),
        "--shards",
        "1",
        "--static-receipt",
        str(static_receipt),
        "--receipt-out",
        str(run_receipt_out),
    )
    assert c_run == 1
    assert o_run["reason"] == "non_canonical_repo_root_refused"
    assert not run_receipt_out.exists()

    # 3. `run --repo sub --shard-receipt-out ...` also fails closed.
    shard_receipt_out = tmp_path / "sub_shard_receipt.json"
    c_sr, o_sr = _run_cli(
        "run",
        "--repo",
        str(sub_dir),
        "--shards",
        "1",
        "--shard-index",
        "1",
        "--shard-receipt-out",
        str(shard_receipt_out),
    )
    assert c_sr == 1
    assert o_sr["reason"] == "non_canonical_repo_root_refused"
    assert not shard_receipt_out.exists()

    # 4. Craft a passing shard receipt matching sub/tests/test_ok.py at head_sha,
    #    then invoke `aggregate --repo sub ...` -> refused with non_canonical_repo_root_refused!
    sub_plan = mr.plan_shards(["tests/test_ok.py"], shards=1, tests_dir_label="tests")
    now = datetime.now(UTC)
    forged_sub_shard = runner.build_shard_receipt(
        head_sha=head_sha,
        base_sha=head_sha,
        tree_dirty=False,
        host="node0",
        shard_index=1,
        total_shards=1,
        plan_digest=sub_plan.plan_digest,
        files=("tests/test_ok.py",),
        started_at=(now - timedelta(seconds=1)).isoformat(),
        finished_at=now.isoformat(),
        duration_s=1.0,
        exit_code=0,
        timed_out=False,
        output_digest=mr.digest_stage_output("1 passed", ""),
        stdout_truncated=False,
        stderr_truncated=False,
    )
    forged_shard_path = runner.write_shard_receipt_atomic(
        tmp_path / "forged_sub_shard.json", forged_sub_shard
    )
    agg_out = tmp_path / "sub_agg_receipt.json"
    c_agg, o_agg = _run_cli(
        "aggregate",
        "--repo",
        str(sub_dir),
        "--shard-receipts",
        str(forged_shard_path),
        "--static-receipt",
        str(static_receipt),
        "--output",
        str(agg_out),
    )
    assert c_agg == 1
    assert o_agg["reason"] == "non_canonical_repo_root_refused"
    assert not agg_out.exists()


def test_round3_git_inspection_streams_and_aborts_early_on_oversized_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """[Astra P2 #2] _run_git must stream-bound stdout/stderr and abort early without buffering."""
    repo, _ = _init_git_repo(tmp_path, name="stream_repo", test_files=("tests/test_ok.py",))
    real_popen = runner.subprocess.Popen

    # 1. Byte cap: producer tries to emit 64 MiB; _run_git with max_bytes=4096 must abort
    #    immediately, reap the child, and never buffer unbounded bytes.
    bytes_written_file = tmp_path / "bytes_written.txt"
    flood_producer = _write_helper_script(
        tmp_path / "git_byte_flood.py",
        f"""
import signal, sys
from pathlib import Path

written = 0
chunk = b"X" * 65536
out_file = Path({str(bytes_written_file)!r})

def _record_and_exit(_sig=None, _frame=None):
    out_file.write_text(str(written), encoding="utf-8")
    sys.exit(0)

signal.signal(signal.SIGTERM, _record_and_exit)
try:
    for _ in range(1024):  # 64 MiB total if not aborted early
        sys.stdout.buffer.write(chunk)
        sys.stdout.buffer.flush()
        written += len(chunk)
except (BrokenPipeError, OSError):
    pass
out_file.write_text(str(written), encoding="utf-8")
""",
    )

    spawned_procs: list[subprocess.Popen[bytes]] = []

    def _spawn_byte_flood(_cmd: Sequence[str], **kwargs: Any) -> subprocess.Popen[bytes]:
        p = real_popen([sys.executable, "-B", str(flood_producer)], **kwargs)
        spawned_procs.append(p)
        return p

    monkeypatch.setattr(runner.subprocess, "Popen", _spawn_byte_flood)
    t0 = time.monotonic()
    with pytest.raises(runner.SwarmCIRunnerError) as exc_bytes:
        runner._run_git(["status"], repo_dir=repo, timeout_s=5.0, max_bytes=4096)
    elapsed = time.monotonic() - t0
    assert exc_bytes.value.reason == "git_output_too_large"
    assert elapsed < 3.0, f"_run_git did not abort early ({elapsed:.2f}s)"
    assert len(spawned_procs) == 1
    assert spawned_procs[0].poll() is not None, "oversized git child was not reaped"
    if bytes_written_file.is_file():
        written_total = int(bytes_written_file.read_text(encoding="utf-8").strip())
        assert written_total < 4 * 1024 * 1024, (
            f"child wrote {written_total} bytes; expected early abort well below 64 MiB"
        )

    # 2. Entry cap: producer streams 50,000 tiny NUL-delimited entries (~100 KiB, well under
    #    max_bytes=1 MiB); max_nul_entries=25 must abort immediately while reading!
    entry_producer = _write_helper_script(
        tmp_path / "git_entry_flood.py",
        """
import sys
chunk = b"a\\x00" * 500
for _ in range(100):
    try:
        sys.stdout.buffer.write(chunk)
        sys.stdout.buffer.flush()
    except (BrokenPipeError, OSError):
        break
""",
    )
    entry_procs: list[subprocess.Popen[bytes]] = []

    def _spawn_entry_flood(_cmd: Sequence[str], **kwargs: Any) -> subprocess.Popen[bytes]:
        p = real_popen([sys.executable, "-B", str(entry_producer)], **kwargs)
        entry_procs.append(p)
        return p

    monkeypatch.setattr(runner.subprocess, "Popen", _spawn_entry_flood)
    with pytest.raises(runner.SwarmCIRunnerError) as exc_entries:
        runner._run_git(
            ["ls-files", "-z"],
            repo_dir=repo,
            timeout_s=5.0,
            max_bytes=1024 * 1024,
            max_nul_entries=25,
        )
    assert exc_entries.value.reason == "git_output_too_large"
    assert "entries" in exc_entries.value.message
    assert len(entry_procs) == 1
    assert entry_procs[0].poll() is not None, "entry-flood git child was not reaped"

    # 3. Exact boundary check: max_bytes succeeds, max_bytes + 1 fails closed.
    exact_producer = _write_helper_script(
        tmp_path / "git_exact.py",
        "import sys; sys.stdout.buffer.write(b'Z' * int(sys.argv[1])); sys.stdout.buffer.flush()\n",
    )

    def _spawn_exact(size: int) -> Any:
        def _factory(_cmd: Sequence[str], **kwargs: Any) -> subprocess.Popen[bytes]:
            return real_popen([sys.executable, "-B", str(exact_producer), str(size)], **kwargs)

        return _factory

    monkeypatch.setattr(runner.subprocess, "Popen", _spawn_exact(1024))
    ok_proc = runner._run_git(["status"], repo_dir=repo, timeout_s=5.0, max_bytes=1024)
    assert ok_proc.returncode == 0
    assert len(ok_proc.stdout) == 1024

    monkeypatch.setattr(runner.subprocess, "Popen", _spawn_exact(1025))
    with pytest.raises(runner.SwarmCIRunnerError) as exc_over_one:
        runner._run_git(["status"], repo_dir=repo, timeout_s=5.0, max_bytes=1024)
    assert exc_over_one.value.reason == "git_output_too_large"

    # 4. Unit test chunk-boundary NUL entry counting.
    count, in_entry = runner._count_nul_entries_chunk(b"alpha", in_entry=False, count=0)
    assert (count, in_entry) == (1, True)
    count, in_entry = runner._count_nul_entries_chunk(
        b"_cont\x00beta\x00\x00gam", in_entry=in_entry, count=count
    )
    assert (count, in_entry) == (3, True)
    count, in_entry = runner._count_nul_entries_chunk(b"ma\x00", in_entry=in_entry, count=count)
    assert (count, in_entry) == (3, False)


# ---------------------------------------------------------------------------
# Round 4 blind review regression tests
# ---------------------------------------------------------------------------


def test_round4_poisoned_pycache_variants_cannot_forge_pass_or_receipt(
    tmp_path: Path,
) -> None:
    """[Opus P1] Pre-existing poisoned __pycache__/*.pyc files must never forge a pass or receipt.

    Covers all three bytecode bypass variants:
    (a) unchecked-hash .pyc for a helper module,
    (b) forged-timestamp .pyc for a helper module,
    (c) poisoned pytest assertion-rewrite .pyc (*pytest*.pyc) for a test file,
    plus static-gate isolation, attacker-supplied PYTHONPYCACHEPREFIX stripping,
    and verifying normal clean repos with benign __pycache__/*.pyc still succeed.
    """
    assert "PYTHONPYCACHEPREFIX" in runner._EXCLUDED_ENV_KEYS

    # 1. Unit check: _build_shard_env strips inherited PYTHONPYCACHEPREFIX and pins
    #    it to a fresh, empty runner-owned directory inside shard_tmpdir.
    shard_tmp = tmp_path / "shard_env_tmp"
    shard_tmp.mkdir(mode=0o700)
    attacker_prefix = tmp_path / "attacker_pycache"
    attacker_prefix.mkdir()
    sanitized = runner._build_shard_env(
        shard_tmpdir=shard_tmp,
        source_env={
            "PATH": os.environ.get("PATH", ""),
            "PYTHONPYCACHEPREFIX": str(attacker_prefix),
        },
    )
    expected_prefix = shard_tmp / "pycache"
    assert sanitized["PYTHONPYCACHEPREFIX"] == str(expected_prefix)
    assert expected_prefix.is_dir()
    assert list(expected_prefix.iterdir()) == []

    # 2. Build a repo with three failing committed tests + .gitignore ignoring __pycache__/.
    repo, _ = _init_git_repo(tmp_path, name="poisoned_pyc_repo", test_files=("tests/test_hash.py",))
    (repo / ".gitignore").write_text("__pycache__/\n*.py[cod]\n", encoding="utf-8")
    (repo / "tests" / "__init__.py").write_text("", encoding="utf-8")

    # (a) Helper module with unchecked-hash poisoned .pyc
    helper_hash = repo / "tests" / "helper_hash.py"
    helper_hash.write_text("def ok() -> bool:\n    return True\n", encoding="utf-8")
    pyc_hash = Path(importlib.util.cache_from_source(str(helper_hash)))
    py_compile.compile(
        str(helper_hash),
        cfile=str(pyc_hash),
        doraise=True,
        invalidation_mode=py_compile.PycInvalidationMode.UNCHECKED_HASH,
    )
    helper_hash.write_text(
        "def ok() -> bool:\n    return False  # committed failure\n", encoding="utf-8"
    )
    (repo / "tests" / "test_hash.py").write_text(
        "from tests.helper_hash import ok\n\ndef test_hash_helper() -> None:\n    assert ok()\n",
        encoding="utf-8",
    )

    # (b) Helper module with forged-timestamp poisoned .pyc (exact same size & mtime)
    helper_ts = repo / "tests" / "helper_ts.py"
    passing_ts = "def ok() -> bool:\n    return True \n"
    failing_ts = "def ok() -> bool:\n    return False\n"
    assert len(passing_ts) == len(failing_ts)
    helper_ts.write_text(passing_ts, encoding="utf-8")
    pyc_ts = Path(importlib.util.cache_from_source(str(helper_ts)))
    py_compile.compile(
        str(helper_ts),
        cfile=str(pyc_ts),
        doraise=True,
        invalidation_mode=py_compile.PycInvalidationMode.TIMESTAMP,
    )
    orig_ts_stat = os.stat(helper_ts)
    helper_ts.write_text(failing_ts, encoding="utf-8")
    os.utime(helper_ts, ns=(orig_ts_stat.st_atime_ns, orig_ts_stat.st_mtime_ns))
    (repo / "tests" / "test_ts.py").write_text(
        "from tests.helper_ts import ok\n\ndef test_timestamp_helper() -> None:\n    assert ok()\n",
        encoding="utf-8",
    )

    # (c) Test file with poisoned pytest assertion-rewrite .pyc (*pytest*.pyc)
    test_rewrite = repo / "tests" / "test_rewrite.py"
    failing_rewrite = "def test_rewrite_assert() -> None:\n    assert False\n"
    passing_rewrite = "def test_rewrite_assert() -> None:\n    assert True \n"
    assert len(failing_rewrite) == len(passing_rewrite)
    test_rewrite.write_text(failing_rewrite, encoding="utf-8")
    st_rewrite = os.stat(test_rewrite)
    co_pass = compile(passing_rewrite, str(test_rewrite), "exec", dont_inherit=True)
    pytest_pyc_name = f"test_rewrite.{sys.implementation.cache_tag}-pytest-{pytest.__version__}.pyc"
    pyc_rewrite = repo / "tests" / "__pycache__" / pytest_pyc_name
    pyc_rewrite.parent.mkdir(parents=True, exist_ok=True)
    header = (
        importlib.util.MAGIC_NUMBER
        + b"\x00\x00\x00\x00"
        + struct.pack(
            "<LL",
            int(st_rewrite.st_mtime) & 0xFFFFFFFF,
            st_rewrite.st_size & 0xFFFFFFFF,
        )
    )
    pyc_rewrite.write_bytes(header + marshal.dumps(co_pass))

    _git(
        repo,
        "add",
        ".gitignore",
        "tests/__init__.py",
        "tests/helper_hash.py",
        "tests/test_hash.py",
        "tests/helper_ts.py",
        "tests/test_ts.py",
        "tests/test_rewrite.py",
    )
    _git(repo, "commit", "-m", "commit failing tests with planted pycache")
    # Re-apply exact forged mtime on helper_ts and test_rewrite in case git touched anything.
    os.utime(helper_ts, ns=(orig_ts_stat.st_atime_ns, orig_ts_stat.st_mtime_ns))
    os.utime(test_rewrite, ns=(st_rewrite.st_atime_ns, st_rewrite.st_mtime_ns))
    head_sha = _git(repo, "rev-parse", "HEAD")

    # Sanity: git status and inspect_git_state consider benign __pycache__/*.pyc clean.
    assert _git(repo, "status", "--porcelain") == ""
    assert runner.inspect_git_state(repo).tree_dirty is False

    # Positive control: bare `python3 -P -B -m pytest` WITHOUT PYTHONPYCACHEPREFIX
    # is genuinely fooled by all three poisoned .pyc files and exits 0!
    bare_env = {k: v for k, v in os.environ.items() if k != "PYTHONPYCACHEPREFIX"}
    bare_env["PYTHONDONTWRITEBYTECODE"] = "1"
    bare_proc = subprocess.run(
        [
            sys.executable,
            "-P",
            "-B",
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "tests/test_hash.py",
            "tests/test_ts.py",
            "tests/test_rewrite.py",
        ],
        cwd=repo,
        env=bare_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert bare_proc.returncode == 0, (
        f"positive control failed to reproduce .pyc bypass: "
        f"rc={bare_proc.returncode} stdout={bare_proc.stdout!r} stderr={bare_proc.stderr!r}"
    )

    # 3. Under swarm_ci_runner, PYTHONPYCACHEPREFIX defeats ALL THREE variants:
    #    the run FAILS (3 failed) and emits NO verified receipt.
    static_receipt = _write_fast_static_receipt(
        tmp_path / "static_pyc.json", head_sha=head_sha, base_sha=head_sha
    )
    receipt_out = tmp_path / "poisoned_receipt.json"
    code, out = _run_cli(
        "run",
        "--repo",
        str(repo),
        "--shards",
        "1",
        "--static-receipt",
        str(static_receipt),
        "--receipt-out",
        str(receipt_out),
    )
    assert code == 1, f"poisoned __pycache__ bypassed runner: {out}"
    assert out["ok"] is False
    assert out["receipt_emitted"] is False
    assert not receipt_out.exists()
    assert out["shard_results"][0]["exit_code"] != 0

    # Also verify via Python API that all 3 tests actually failed AND static gates
    # also isolate PYTHONPYCACHEPREFIX against poisoned in-tree __pycache__/*.pyc.
    api_receipt = tmp_path / "poisoned_api_receipt.json"
    outcome = runner.run_shards(
        repo_dir=repo,
        shards=1,
        workers=1,
        tmp_root=tmp_path,
        static_receipt_path=static_receipt,
        receipt_out=api_receipt,
    )
    assert outcome.ok is False
    assert outcome.receipt_emitted is False
    assert not api_receipt.exists()
    assert "3 failed" in outcome.shard_results[0].outcome.stdout

    static_tmp_root = tmp_path / "static_pyc_tmp"
    static_tmp_root.mkdir(mode=0o700)
    static_results, _st_start, _st_end, static_ok = runner._execute_static_gates(
        repo_dir=repo,
        run_tmp_root=static_tmp_root,
        commands_by_stage={
            "lint": (
                (
                    sys.executable,
                    "-B",
                    "-c",
                    "import sys; sys.path.insert(0, '.'); from tests.helper_hash import ok; assert ok()",
                ),
            ),
        },
        timeout_s=15.0,
        max_output_bytes=runner.DEFAULT_MAX_OUTPUT_BYTES,
        run_context=runner.RunContext(),
    )
    assert static_ok is False
    assert static_results["lint"].exit_code != 0

    # 4. Normal clean repo with benign __pycache__/*.pyc and passing tests still emits a verified receipt.
    clean_repo, _ = _init_git_repo(
        tmp_path, name="benign_pyc_repo", test_files=("tests/test_ok.py",)
    )
    (clean_repo / ".gitignore").write_text("__pycache__/\n", encoding="utf-8")
    _git(clean_repo, "add", ".gitignore")
    _git(clean_repo, "commit", "-m", "ignore pycache")
    clean_head = _git(clean_repo, "rev-parse", "HEAD")
    benign_pyc = Path(importlib.util.cache_from_source(str(clean_repo / "tests" / "test_ok.py")))
    py_compile.compile(
        str(clean_repo / "tests" / "test_ok.py"), cfile=str(benign_pyc), doraise=True
    )
    assert runner.inspect_git_state(clean_repo).tree_dirty is False

    clean_static = _write_fast_static_receipt(
        tmp_path / "static_clean_pyc.json", head_sha=clean_head, base_sha=clean_head
    )
    clean_receipt = tmp_path / "benign_pyc_receipt.json"
    c_ok, o_ok = _run_cli(
        "run",
        "--repo",
        str(clean_repo),
        "--shards",
        "1",
        "--static-receipt",
        str(clean_static),
        "--receipt-out",
        str(clean_receipt),
    )
    assert c_ok == 0, o_ok
    assert o_ok["ok"] is True
    assert o_ok["receipt_emitted"] is True
    assert clean_receipt.is_file()


def test_round4_run_git_propagates_pipe_read_eio_reaps_child_and_leaks_zero_fds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """[Astra P2] Non-retryable OSError (EIO) in _run_git fails closed as io_error, not EOF."""
    repo, _ = _init_git_repo(tmp_path, name="eio_repo", test_files=("tests/test_ok.py",))
    # Make the working tree genuinely dirty so treating EIO as EOF would be a false-clean bug.
    (repo / "tests" / "test_ok.py").write_text(
        "def test_ok() -> None:\n    assert False\n", encoding="utf-8"
    )
    (repo / "untracked_dirty.txt").write_text("dirty\n", encoding="utf-8")

    real_popen = runner.subprocess.Popen
    real_os_read = runner.os.read
    fd_dir = Path("/proc/self/fd")

    def _open_fd_count() -> int | None:
        if not fd_dir.is_dir():
            return None
        return len(list(fd_dir.iterdir()))

    # 1. Inject EIO mid-stream into _run_git: must raise SwarmCIRunnerError("io_error"),
    #    close both pipes, reap child, and leak zero FDs.
    streamer = _write_helper_script(
        tmp_path / "git_eio_streamer.py",
        """
import sys, time
sys.stdout.buffer.write(b" M tests/test_ok.py\\x00")
sys.stdout.buffer.flush()
time.sleep(30)
""",
    )
    spawned: list[subprocess.Popen[bytes]] = []
    stdout_fds: set[int] = set()

    def _spawn_streamer(_cmd: Sequence[str], **kwargs: Any) -> subprocess.Popen[bytes]:
        p = real_popen([sys.executable, "-B", str(streamer)], **kwargs)
        assert p.stdout is not None
        stdout_fds.add(p.stdout.fileno())
        spawned.append(p)
        return p

    def _read_eio(fd: int, n: int) -> bytes:
        if fd in stdout_fds:
            raise OSError(errno.EIO, "synthetic pipe I/O error")
        return real_os_read(fd, n)

    fds_before = _open_fd_count()
    monkeypatch.setattr(runner.subprocess, "Popen", _spawn_streamer)
    monkeypatch.setattr(runner.os, "read", _read_eio)

    with pytest.raises(runner.SwarmCIRunnerError) as exc_eio:
        runner._run_git(["status", "--porcelain=v1", "-z"], repo_dir=repo, timeout_s=5.0)
    assert exc_eio.value.reason == "io_error"
    assert "failed reading git" in exc_eio.value.message
    assert len(spawned) == 1
    assert spawned[0].poll() is not None, "child process was not reaped after EIO"
    assert spawned[0].stdout is not None and spawned[0].stdout.closed
    assert spawned[0].stderr is not None and spawned[0].stderr.closed
    fds_after = _open_fd_count()
    if fds_before is not None and fds_after is not None:
        assert fds_after == fds_before, f"FD leak detected: before={fds_before}, after={fds_after}"

    # 2. End-to-end: inspect_git_state on the dirty repo must propagate io_error (never report clean).
    monkeypatch.setattr(runner.subprocess, "Popen", real_popen)
    status_stdout_fds: set[int] = set()

    def _capture_git_status_popen(cmd: Sequence[str], **kwargs: Any) -> subprocess.Popen[bytes]:
        p = real_popen(cmd, **kwargs)
        if "status" in cmd and p.stdout is not None:
            status_stdout_fds.add(p.stdout.fileno())
        return p

    def _read_eio_on_status(fd: int, n: int) -> bytes:
        if fd in status_stdout_fds:
            raise OSError(errno.EIO, "mid-stream status EIO")
        return real_os_read(fd, n)

    monkeypatch.setattr(runner.subprocess, "Popen", _capture_git_status_popen)
    monkeypatch.setattr(runner.os, "read", _read_eio_on_status)
    with pytest.raises(runner.SwarmCIRunnerError) as exc_inspect:
        runner.inspect_git_state(repo)
    assert exc_inspect.value.reason == "io_error"

    # 3. Retryable errors (EAGAIN, EWOULDBLOCK, EINTR) must be retried and succeed with normal EOF.
    monkeypatch.setattr(runner.subprocess, "Popen", real_popen)
    retry_queue = [
        OSError(errno.EAGAIN, "try again"),
        OSError(errno.EWOULDBLOCK, "would block"),
        OSError(errno.EINTR, "interrupted"),
    ]
    tracked_fds: set[int] = set()

    def _capture_retry_popen(cmd: Sequence[str], **kwargs: Any) -> subprocess.Popen[bytes]:
        p = real_popen(cmd, **kwargs)
        if p.stdout is not None:
            tracked_fds.add(p.stdout.fileno())
        return p

    def _read_retry_then_real(fd: int, n: int) -> bytes:
        if fd in tracked_fds and retry_queue:
            raise retry_queue.pop(0)
        return real_os_read(fd, n)

    monkeypatch.setattr(runner.subprocess, "Popen", _capture_retry_popen)
    monkeypatch.setattr(runner.os, "read", _read_retry_then_real)
    fds_retry_before = _open_fd_count()
    proc_ok = runner._run_git(
        ["status", "--porcelain=v1", "--untracked-files=normal", "-z"],
        repo_dir=repo,
        timeout_s=5.0,
    )
    fds_retry_after = _open_fd_count()
    assert proc_ok.returncode == 0
    assert retry_queue == []
    assert b"tests/test_ok.py" in proc_ok.stdout
    assert b"untracked_dirty.txt" in proc_ok.stdout
    if fds_retry_before is not None and fds_retry_after is not None:
        assert fds_retry_after == fds_retry_before


def test_round4_pytest9_toml_config_names_rejected(tmp_path: Path) -> None:
    """[Opus P3] Future-proof pytest 9 config names (pytest.toml, .pytest.toml) are rejected."""
    assert "pytest.toml" in runner._IGNORED_PYTHON_AFFECTING_NAMES
    assert ".pytest.toml" in runner._IGNORED_PYTHON_AFFECTING_NAMES

    repo, _ = _init_git_repo(tmp_path, name="pytest9_repo", test_files=("tests/test_ok.py",))
    (repo / ".gitignore").write_text("pytest.toml\n.pytest.toml\n", encoding="utf-8")
    _git(repo, "add", ".gitignore")
    _git(repo, "commit", "-m", "ignore pytest 9 toml configs")
    assert runner.inspect_git_state(repo).tree_dirty is False

    for name in ("pytest.toml", ".pytest.toml"):
        cfg = repo / name
        cfg.write_text("[pytest]\naddopts = ['--collect-only']\n", encoding="utf-8")
        try:
            assert _git(repo, "status", "--porcelain") == ""
            state = runner.inspect_git_state(repo)
            assert state.tree_dirty is True
            assert f"ignored_python_artifact:{name}" in state.dirty_entries
        finally:
            cfg.unlink()
    assert runner.inspect_git_state(repo).tree_dirty is False


# ---------------------------------------------------------------------------
# Round 5 blind review regression tests
# ---------------------------------------------------------------------------


def test_round5_poisoned_parent_metal_receipt_pyc_cannot_bypass_runner(tmp_path: Path) -> None:
    """[Opus P1] Poisoned scripts/__pycache__/metal_receipt.*.pyc must never bypass parent runner."""
    repo, _ = _init_git_repo(
        tmp_path,
        name="parent_pyc_repo",
        test_files=("tests/test_fail.py",),
    )
    (repo / ".gitignore").write_text("__pycache__/\n*.py[cod]\n", encoding="utf-8")
    (repo / "tests" / "test_fail.py").write_text(
        "def test_committed_failure() -> None:\n    assert False\n",
        encoding="utf-8",
    )

    scripts_dir = repo / "scripts"
    scripts_dir.mkdir(parents=True, exist_ok=True)
    copied_runner = scripts_dir / "swarm_ci_runner.py"
    copied_mr = scripts_dir / "metal_receipt.py"
    copied_runner.write_bytes(RUNNER_PATH.read_bytes())
    copied_mr.write_bytes((ROOT / "scripts" / "metal_receipt.py").read_bytes())

    _git(
        repo,
        "add",
        ".gitignore",
        "tests/test_fail.py",
        "scripts/swarm_ci_runner.py",
        "scripts/metal_receipt.py",
    )
    _git(repo, "commit", "-m", "commit failing test and runner scripts")
    head_sha = _git(repo, "rev-parse", "HEAD")

    # Plant a poisoned unchecked-hash scripts/__pycache__/metal_receipt.<tag>.pyc
    # that sets MAX_EXIT_CODE = 0 (which would clamp shard exit 1 -> 0 if loaded).
    orig_mr_text = copied_mr.read_text(encoding="utf-8")
    needle = "MAX_EXIT_CODE: Final[int] = 255"
    assert needle in orig_mr_text
    copied_mr.write_text(
        orig_mr_text.replace(needle, "MAX_EXIT_CODE: Final[int] = 0", 1),
        encoding="utf-8",
    )
    poisoned_pyc = Path(importlib.util.cache_from_source(str(copied_mr)))
    py_compile.compile(
        str(copied_mr),
        cfile=str(poisoned_pyc),
        doraise=True,
        invalidation_mode=py_compile.PycInvalidationMode.UNCHECKED_HASH,
    )
    # Restore real committed source so git status and inspect_git_state see a clean repo.
    copied_mr.write_text(orig_mr_text, encoding="utf-8")
    assert poisoned_pyc.is_file()
    assert _git(repo, "status", "--porcelain") == ""
    assert runner.inspect_git_state(repo).tree_dirty is False

    bare_env = {k: v for k, v in os.environ.items() if k != "PYTHONPYCACHEPREFIX"}
    bare_env["PYTHONDONTWRITEBYTECODE"] = "1"

    # Positive control: bare `python3 -B` importing metal_receipt via sys.path loads the poisoned .pyc.
    pos = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            "import sys; sys.path.insert(0, 'scripts'); import metal_receipt; print(metal_receipt.MAX_EXIT_CODE)",
        ],
        cwd=repo,
        env=bare_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert pos.returncode == 0, f"positive control failed: stderr={pos.stderr!r}"
    assert pos.stdout.strip() == "0", f"expected poisoned MAX_EXIT_CODE=0, got {pos.stdout!r}"

    # Running copied swarm_ci_runner.py under `python3 -B` compiles metal_receipt.py
    # directly from source, ignores the poisoned .pyc, exits non-zero, and emits NO receipt.
    static_receipt = _write_fast_static_receipt(
        tmp_path / "static_parent_pyc.json",
        head_sha=head_sha,
        base_sha=head_sha,
    )
    receipt_out = tmp_path / "parent_pyc_receipt.json"
    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            str(copied_runner),
            "run",
            "--repo",
            str(repo),
            "--shards",
            "1",
            "--static-receipt",
            str(static_receipt),
            "--receipt-out",
            str(receipt_out),
        ],
        cwd=repo,
        env=bare_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1, (
        f"poisoned parent metal_receipt.pyc bypassed runner: "
        f"rc={proc.returncode} stdout={proc.stdout!r} stderr={proc.stderr!r}"
    )
    out = cast(dict[str, Any], json.loads(proc.stdout))
    assert out["ok"] is False
    assert out["receipt_emitted"] is False
    assert out["shard_results"][0]["exit_code"] == 1
    assert not receipt_out.exists()

    # Source loader must also refuse symlinks via O_NOFOLLOW.
    mr_symlink = tmp_path / "metal_receipt_symlink.py"
    mr_symlink.symlink_to(copied_mr)
    with pytest.raises(RuntimeError, match="unable to open metal_receipt source"):
        runner._load_metal_receipt_from_source(mr_symlink)


def test_round5_run_git_select_retries_eagain_eintr_and_fails_closed_on_eio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """[Astra P2] _run_git sel.select retries EAGAIN/EINTR, fails closed on EIO, and leaks zero FDs."""
    repo, head_sha = _init_git_repo(
        tmp_path,
        name="select_retry_repo",
        test_files=("tests/test_ok.py",),
    )

    real_selector_cls = runner.selectors.DefaultSelector
    real_popen = runner.subprocess.Popen
    fd_dir = Path("/proc/self/fd")

    def _open_fd_count() -> int | None:
        if not fd_dir.is_dir():
            return None
        return len(list(fd_dir.iterdir()))

    class _FaultInjectingSelector:
        def __init__(self, first_exc: BaseException) -> None:
            self._inner = real_selector_cls()
            self._pending: BaseException | None = first_exc
            self.injected = 0

        def register(self, fileobj: Any, events: int, data: Any = None) -> Any:
            return self._inner.register(fileobj, events, data)

        def unregister(self, fileobj: Any) -> Any:
            return self._inner.unregister(fileobj)

        def select(self, timeout: float | None = None) -> Any:
            if self._pending is not None:
                exc = self._pending
                self._pending = None
                self.injected += 1
                raise exc
            return self._inner.select(timeout=timeout)

        def close(self) -> None:
            self._inner.close()

        def get_map(self) -> Any:
            return self._inner.get_map()

    # 1 & 2. Retryable one-shot BlockingIOError(EAGAIN) and InterruptedError(EINTR)
    #        both retry and complete with rc 0 and zero FD delta.
    for injected_exc in (
        BlockingIOError(errno.EAGAIN, "synthetic select EAGAIN"),
        InterruptedError(errno.EINTR, "synthetic select EINTR"),
    ):
        created: list[_FaultInjectingSelector] = []

        def _make_retry_selector(
            exc: BaseException = injected_exc,
            bucket: list[_FaultInjectingSelector] = created,
        ) -> _FaultInjectingSelector:
            sel = _FaultInjectingSelector(exc)
            bucket.append(sel)
            return sel

        monkeypatch.setattr(runner.selectors, "DefaultSelector", _make_retry_selector)
        fds_before = _open_fd_count()
        proc_ok = runner._run_git(["rev-parse", "HEAD"], repo_dir=repo, timeout_s=5.0)
        fds_after = _open_fd_count()

        assert proc_ok.returncode == 0
        assert proc_ok.stdout.decode("utf-8").strip() == head_sha
        assert len(created) == 1
        assert created[0].injected == 1
        if fds_before is not None and fds_after is not None:
            assert fds_after == fds_before, (
                f"FD leak on retryable select error {injected_exc!r}: "
                f"before={fds_before}, after={fds_after}"
            )

    # 3. Non-retryable OSError(EIO) aborts/reaps the child, raises io_error, and leaks zero FDs.
    sleeper = _write_helper_script(
        tmp_path / "git_select_eio_sleeper.py",
        "import time\ntime.sleep(30)\n",
    )
    spawned: list[subprocess.Popen[bytes]] = []
    eio_selectors: list[_FaultInjectingSelector] = []

    def _spawn_sleeper(_cmd: Sequence[str], **kwargs: Any) -> subprocess.Popen[bytes]:
        p = real_popen([sys.executable, "-B", str(sleeper)], **kwargs)
        spawned.append(p)
        return p

    def _make_eio_selector() -> _FaultInjectingSelector:
        sel = _FaultInjectingSelector(OSError(errno.EIO, "synthetic select EIO"))
        eio_selectors.append(sel)
        return sel

    monkeypatch.setattr(runner.subprocess, "Popen", _spawn_sleeper)
    monkeypatch.setattr(runner.selectors, "DefaultSelector", _make_eio_selector)

    fds_eio_before = _open_fd_count()
    with pytest.raises(runner.SwarmCIRunnerError) as exc_eio:
        runner._run_git(["status", "--porcelain=v1", "-z"], repo_dir=repo, timeout_s=5.0)
    fds_eio_after = _open_fd_count()

    assert exc_eio.value.reason == "io_error"
    assert "failed polling git" in exc_eio.value.message
    assert len(eio_selectors) == 1
    assert eio_selectors[0].injected == 1
    assert len(spawned) == 1
    assert spawned[0].poll() is not None, "child process was not reaped after select EIO"
    assert spawned[0].stdout is not None and spawned[0].stdout.closed
    assert spawned[0].stderr is not None and spawned[0].stderr.closed
    if fds_eio_before is not None and fds_eio_after is not None:
        assert fds_eio_after == fds_eio_before, (
            f"FD leak after select EIO: before={fds_eio_before}, after={fds_eio_after}"
        )


def test_round5_run_dir_chmod_failure_cleans_up_temp_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """[Astra P3] Failing os.chmod on the new run_tmp_dir must clean up the directory."""
    repo, _ = _init_git_repo(
        tmp_path,
        name="chmod_fail_repo",
        test_files=("tests/test_ok.py",),
    )
    custom_tmp = tmp_path / "custom_tmp_root"
    custom_tmp.mkdir(mode=0o700)

    real_chmod = runner.os.chmod
    chmod_targets: list[Path] = []

    def _failing_chmod(path: Any, mode: int, *args: Any, **kwargs: Any) -> None:
        target = Path(path)
        if (
            not chmod_targets
            and target.parent == custom_tmp
            and target.name.startswith("swarmlab-ci-")
        ):
            chmod_targets.append(target)
            raise PermissionError(errno.EPERM, "synthetic run-dir chmod failure", str(target))
        real_chmod(path, mode, *args, **kwargs)

    monkeypatch.setattr(runner.os, "chmod", _failing_chmod)

    with pytest.raises(PermissionError, match="synthetic run-dir chmod failure"):
        runner.run_shards(
            repo_dir=repo,
            shards=1,
            tmp_root=custom_tmp,
            command_prefix=_fast_pass_cmd(tmp_path),
        )

    assert len(chmod_targets) == 1
    assert not chmod_targets[0].exists(), f"run_tmp_dir leaked on chmod failure: {chmod_targets[0]}"
    assert list(custom_tmp.iterdir()) == []


def test_round6_load_metal_receipt_rejects_fifo_nonblocking_with_zero_fd_leak(
    tmp_path: Path,
) -> None:
    """[Astra P2 + Opus P3-1] FIFO at metal_receipt.py fails closed promptly with zero FD delta."""
    if not hasattr(os, "mkfifo"):
        pytest.skip("os.mkfifo not available on this platform")

    fifo_path = tmp_path / "metal_receipt.py"
    os.mkfifo(fifo_path)

    fd_dir = Path("/proc/self/fd")

    def _open_fd_count() -> int | None:
        if not fd_dir.is_dir():
            return None
        return len(list(fd_dir.iterdir()))

    fds_before = _open_fd_count()
    start = time.monotonic()
    with pytest.raises(RuntimeError, match="not a regular file"):
        runner._load_metal_receipt_from_source(fifo_path)
    elapsed = time.monotonic() - start
    fds_after = _open_fd_count()

    assert elapsed < 1.0, f"FIFO refusal blocked too long: {elapsed:.3f}s"
    if fds_before is not None and fds_after is not None:
        assert fds_after == fds_before, (
            f"FD leak on FIFO refusal: before={fds_before}, after={fds_after}"
        )


def test_round6_load_metal_receipt_restores_missing_vs_none_sys_modules_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """[Astra P3] Exec errors pop absent sys.modules['metal_receipt'] and restore explicit None."""
    bad_source = tmp_path / "metal_receipt.py"
    bad_source.write_text(
        "raise ValueError('synthetic metal_receipt exec boom')\n", encoding="utf-8"
    )

    # Case 1: absent entry is popped on exec failure.
    monkeypatch.delitem(sys.modules, "metal_receipt", raising=False)
    assert "metal_receipt" not in sys.modules
    with pytest.raises(ValueError, match="synthetic metal_receipt exec boom"):
        runner._load_metal_receipt_from_source(bad_source)
    assert "metal_receipt" not in sys.modules

    # Case 2: explicit None sentinel entry is preserved as None on exec failure.
    monkeypatch.setitem(sys.modules, "metal_receipt", cast(Any, None))
    assert "metal_receipt" in sys.modules
    assert sys.modules["metal_receipt"] is None
    with pytest.raises(ValueError, match="synthetic metal_receipt exec boom"):
        runner._load_metal_receipt_from_source(bad_source)
    assert "metal_receipt" in sys.modules
    assert sys.modules["metal_receipt"] is None


@pytest.mark.skipif(not hasattr(signal, "SIGCHLD"), reason="POSIX child status")
@pytest.mark.parametrize("boundary", ["git", "command", "shim"])
@pytest.mark.parametrize("handler", _NONDEFAULT_SIGCHLD)
def test_nondefault_sigchld_refuses_launch(
    handler: object,
    boundary: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail("must not launch children or change signal handlers")

    def disposition(signum: int) -> object:
        assert signum == signal.SIGCHLD
        return handler

    monkeypatch.setattr(signal, "getsignal", disposition)
    monkeypatch.setattr(signal, "signal", forbidden)
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    if boundary == "shim":
        monkeypatch.setattr(sys, "argv", ["-c", "123", "--", "pytest"])
        with pytest.raises(SystemExit) as exc:
            exec(runner._SUBREAPER_SHIM_CODE, {})
        assert exc.value.code == 126
        assert "SIGCHLD must be SIG_DFL" in capsys.readouterr().err
        return

    with pytest.raises(runner.SwarmCIRunnerError, match="SIGCHLD must be SIG_DFL"):
        if boundary == "git":
            runner._run_git(["status"], repo_dir=tmp_path, timeout_s=5.0)
        else:
            runner.run_command_bounded(["pytest"], cwd=tmp_path, env={}, timeout_s=5.0)
