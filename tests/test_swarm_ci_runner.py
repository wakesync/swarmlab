"""Tests for scripts/swarm_ci_runner.py (P2-CI-02)."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast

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
    repo, head_sha = _init_git_repo(tmp_path)
    custom_tmp_root = tmp_path / "custom_tmp_root"
    custom_tmp_root.mkdir()
    sentinel_outside = tmp_path / "do_not_delete.txt"
    sentinel_outside.write_text("preserve-me", encoding="utf-8")
    log_dir = tmp_path / "shard_logs"
    log_dir.mkdir()

    # Helper checks isolated TMPDIR, stripped secrets, bytecode setting, and creates
    # a symlink + read-only subdir inside TMPDIR to verify safe non-following cleanup.
    probe_script = _write_helper_script(
        tmp_path / "probe_shard.py",
        f"""
import json, os, sys
from pathlib import Path

tmpdir = Path(os.environ["TMPDIR"])
assert tmpdir.is_dir(), f"TMPDIR missing: {{tmpdir}}"
assert os.environ["PYTHONDONTWRITEBYTECODE"] == "1"
assert os.environ["TEMP"] == str(tmpdir)
assert os.environ["TMP"] == str(tmpdir)
assert "OPENAI_API_KEY" not in os.environ
assert "SUPER_SECRET_TOKEN" not in os.environ

# Create a symlink pointing outside TMPDIR and a read-only nested directory.
(tmpdir / "escape_link").symlink_to({str(sentinel_outside)!r})
ro_dir = tmpdir / "readonly_sub"
ro_dir.mkdir()
(ro_dir / "file.txt").write_text("temp", encoding="utf-8")
os.chmod(ro_dir, 0o500)

idx = os.environ["SWARMLAB_SHARD_INDEX"]
payload = {{
    "shard_index": int(idx),
    "total_shards": int(os.environ["SWARMLAB_SHARD_TOTAL"]),
    "plan_digest": os.environ["SWARMLAB_SHARD_PLAN_DIGEST"],
    "tmpdir": str(tmpdir),
    "files": sys.argv[1:],
}}
Path({str(log_dir)!r}, f"shard_{{idx}}.json").write_text(json.dumps(payload), encoding="utf-8")
print(f"shard {{idx}} ran {{len(sys.argv[1:])}} files")
""",
    )

    static_receipt = _write_fast_static_receipt(
        tmp_path / "fast.json", head_sha=head_sha, base_sha=head_sha
    )
    full_receipt_out = tmp_path / "full_receipt.json"

    env = dict(os.environ)
    env["OPENAI_API_KEY"] = "test-secret-should-be-stripped"
    env["SUPER_SECRET_TOKEN"] = "another-secret-should-be-stripped"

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
        "--command-json",
        json.dumps([sys.executable, "-B", str(probe_script)]),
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

    # Verify each shard received a distinct TMPDIR under custom_tmp_root.
    observed_tmpdirs: set[str] = set()
    observed_files: list[str] = []
    for idx in range(1, 5):
        data = json.loads((log_dir / f"shard_{idx}.json").read_text(encoding="utf-8"))
        assert data["shard_index"] == idx
        assert data["total_shards"] == 4
        assert data["plan_digest"] == out["plan_digest"]
        assert Path(data["tmpdir"]).is_relative_to(custom_tmp_root)
        observed_tmpdirs.add(data["tmpdir"])
        observed_files.extend(data["files"])
    assert len(observed_tmpdirs) == 4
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


def test_run_with_static_commands_json_emits_self_verified_full_receipt(tmp_path: Path) -> None:
    repo, head_sha = _init_git_repo(tmp_path)
    cmd = _fast_pass_cmd(tmp_path)
    static_cmds = {
        stage: [sys.executable, "-B", "-c", f"print({stage!r})"]
        for stage in mr.SWARMLAB_STATIC_STAGES
    }
    receipt_out = tmp_path / "full_from_cmds.json"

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
        "--receipt-out",
        str(receipt_out),
    )
    assert code == 0, out
    assert out["receipt_emitted"] is True
    verified = mr.verify_receipt_file(receipt_out, expected_sha=head_sha, require_mode="full")
    assert verified.verdict == "PASSED"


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


def test_timeout_kills_hanging_parent_and_grandchild_process_group(tmp_path: Path) -> None:
    repo, head_sha = _init_git_repo(tmp_path)
    pids_file = tmp_path / "spawned_pids.json"
    receipt_out = tmp_path / "should_not_exist.json"
    static_receipt = _write_fast_static_receipt(
        tmp_path / "fast.json", head_sha=head_sha, base_sha=head_sha
    )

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
        "0.4",
        "--command-json",
        json.dumps([sys.executable, "-B", str(hang_script)]),
        "--static-receipt",
        str(static_receipt),
        "--receipt-out",
        str(receipt_out),
    )
    elapsed = time.monotonic() - t0

    assert code == 1
    assert elapsed < 5.0, f"timeout cleanup took too long: {elapsed:.2f}s"
    assert out["ok"] is False
    assert out["status"] == "failed"
    assert out["receipt_emitted"] is False
    assert not receipt_out.exists()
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
        "--command-json",
        json.dumps([sys.executable, "-B", str(mark_script)]),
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
        "--command-json",
        json.dumps([sys.executable, "-B", str(mark_script)]),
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
    repo, head_sha = _init_git_repo(tmp_path)
    static_receipt = _write_fast_static_receipt(
        tmp_path / "fast.json", head_sha=head_sha, base_sha=head_sha
    )
    receipt_out = tmp_path / "mutated_head_receipt.json"

    # Simulated concurrent branch mutation during test execution.
    mutate_head_script = _write_helper_script(
        tmp_path / "mutate_head.py",
        """
import subprocess
subprocess.run(["git", "commit", "--allow-empty", "-m", "concurrent commit"], check=True)
""",
    )

    code, out = _run_cli(
        "run",
        "--repo",
        str(repo),
        "--shards",
        "1",
        "--command-json",
        json.dumps([sys.executable, "-B", str(mutate_head_script)]),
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
    repo, _ = _init_git_repo(tmp_path)
    shard_out = tmp_path / "polluted_shard.json"
    pollute_script = _write_helper_script(
        tmp_path / "pollute.py",
        "from pathlib import Path\nPath('leaked_artifact.txt').write_text('oops', encoding='utf-8')\n",
    )

    code, out = _run_cli(
        "run",
        "--repo",
        str(repo),
        "--shards",
        "1",
        "--shard-index",
        "1",
        "--command-json",
        json.dumps([sys.executable, "-B", str(pollute_script)]),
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
        "--command-json",
        json.dumps(_fast_pass_cmd(tmp_path)),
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
    cmd = _fast_pass_cmd(tmp_path)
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
            "--command-json",
            json.dumps(cmd),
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

    # Also verify --static-stages-file + --mode seq + explicit --shard-receipts list.
    static_stages_file = tmp_path / "static_stages.json"
    static_stages_file.write_text(json.dumps(_sample_static_stages()), encoding="utf-8")
    seq_out = tmp_path / "unified_seq.json"
    code2, out2 = _run_cli(
        "aggregate",
        "--shard-receipts",
        *(str(p) for p in shard_paths),
        "--static-stages-file",
        str(static_stages_file),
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

    # 11. Expired shard receipt.
    future_now = (datetime.now(UTC) + timedelta(hours=3)).isoformat()
    c, o, p = _agg(shard_paths, "expired.json", "--max-age-s", "3600", "--now", future_now)
    assert c == 1 and o["reason"] == "receipt_expired" and not p.exists()

    # 12. Future-dated shard receipt (beyond 300s clock skew tolerance).
    past_now = (datetime.now(UTC) - timedelta(hours=1)).isoformat()
    c, o, p = _agg(shard_paths, "future.json", "--now", past_now)
    assert c == 1 and o["reason"] == "receipt_future_timestamp" and not p.exists()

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

    # 15. Conflicting static stage name ("test") in --static-stages-json.
    bad_static = _sample_static_stages()
    bad_static["test"] = {
        "exit_code": 0,
        "duration_s": 1.0,
        "digest": mr.digest_stage_output("forged"),
    }
    bad_static_out = tmp_path / "bad_static_out.json"
    c, o = _run_cli(
        "aggregate",
        "--shard-receipts",
        *(str(p) for p in shard_paths),
        "--static-stages-json",
        json.dumps(bad_static),
        "--output",
        str(bad_static_out),
    )
    assert c == 1 and o["reason"] == "conflicting_stage_name" and not bad_static_out.exists()


# ---------------------------------------------------------------------------
# `gate-check` combined merge-train + receipt verification
# ---------------------------------------------------------------------------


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
    (repo / "tests" / "test_one.py").write_text(
        "def test_pass() -> None:\n"
        "    assert 1 + 1 == 2\n\n"
        "def test_deselected_boom() -> None:\n"
        "    raise AssertionError('should be deselected')\n",
        encoding="utf-8",
    )
    _git(repo, "add", "tests/test_one.py")
    _git(repo, "commit", "-m", "add deselected test")
    head_sha = _git(repo, "rev-parse", "HEAD")

    static_receipt = _write_fast_static_receipt(
        tmp_path / "fast.json", head_sha=head_sha, base_sha=head_sha
    )
    receipt_out = tmp_path / "real_pytest_full.json"

    code, out = _run_cli(
        "run",
        "--repo",
        str(repo),
        "--shards",
        "2",
        "--workers",
        "2",
        "--deselect",
        "tests/test_one.py::test_deselected_boom",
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
