"""Tests for worker build_sha resolution, /v1/health reporting, and registry drift detection."""

from __future__ import annotations

import http.server
import json
import logging
import os
import subprocess
import threading
import urllib.request
from pathlib import Path
from typing import cast

import pytest

from swarmlab.cluster import portfolio_cli, worker_daemon
from swarmlab.cluster.fleet_runner import NodeState
from swarmlab.cluster.portfolio_cli import (
    HillConfig,
    PortfolioDaemonApp,
    PortfolioManifest,
    WorkerBootstrap,
)
from swarmlab.cluster.portfolio_daemon import WorkerHealthPoller
from swarmlab.cluster.registry import (
    WorkerRecord,
    WorkerRegistry,
    is_build_sha_mismatch,
    parse_worker_build_sha,
)
from swarmlab.cluster.worker_daemon import ClusterWorkerDaemon, resolve_build_sha
from swarmlab.harness.live_agent import RemoteWorkerClient, WorkerHealth
from swarmlab.sandbox.firecracker import FirecrackerSnapshotPool

TEST_TOKEN = "t" * 32


def _init_git_repo(repo: Path) -> str:
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "test@example.com"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "Test User"], check=True)
    (repo / "README.md").write_text("hello\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "README.md"], check=True)
    subprocess.run(
        ["git", "-C", str(repo), "commit", "-q", "-m", "init"],
        check=True,
        env={
            "GIT_AUTHOR_DATE": "2026-01-01T00:00:00Z",
            "GIT_COMMITTER_DATE": "2026-01-01T00:00:00Z",
        },
    )
    return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()


# ---------------------------------------------------------------------------
# 1. resolve_build_sha
# ---------------------------------------------------------------------------


def test_resolve_build_sha_env_override_and_invalid_handling(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    assert resolve_build_sha(repo_dir=tmp_path, env={"SWARMLAB_BUILD_SHA": "  c4cd10e \n"}) == (
        "c4cd10e"
    )

    # Empty/whitespace env falls back to git/None cleanly.
    assert resolve_build_sha(repo_dir=tmp_path, env={"SWARMLAB_BUILD_SHA": "   "}) is None

    # Invalid env (control chars / internal whitespace / oversized) warns and returns None.
    caplog.set_level(logging.WARNING, logger="swarmlab.cluster.worker_daemon")
    for bad in ("bad sha", "bad\nsha", "x" * 129):
        caplog.clear()
        assert resolve_build_sha(repo_dir=tmp_path, env={"SWARMLAB_BUILD_SHA": bad}) is None
        assert any("SWARMLAB_BUILD_SHA" in rec.message for rec in caplog.records)


def test_resolve_build_sha_git_repo_worktree_detached_and_packed_refs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    sha = _init_git_repo(repo)
    nested = repo / "src" / "pkg"
    nested.mkdir(parents=True)

    # Standard git rev-parse HEAD from nested directory.
    assert resolve_build_sha(repo_dir=nested, env={}) == sha

    # Unrelated GIT_DIR in env does not hijack probe of repo.
    assert resolve_build_sha(repo_dir=nested, env={"GIT_DIR": str(tmp_path / "missing")}) == sha

    # Worktree checkout.
    wt = tmp_path / "wt"
    subprocess.run(
        ["git", "-C", str(repo), "worktree", "add", "-q", "-b", "wt-branch", str(wt)], check=True
    )
    assert resolve_build_sha(repo_dir=wt, env={}) == sha

    # Pure-Python .git fallback when git binary is unavailable or times out.
    real_run = subprocess.run

    def _no_git(*_args: object, **_kwargs: object) -> object:
        raise FileNotFoundError("git not found")

    monkeypatch.setattr(worker_daemon.subprocess, "run", _no_git)
    assert resolve_build_sha(repo_dir=nested, env={}) == sha
    assert resolve_build_sha(repo_dir=wt, env={}) == sha

    # Packed-refs fallback (remove loose ref after packing).
    real_run(["git", "-C", str(repo), "pack-refs", "--all"], check=True)
    head_ref = (repo / ".git" / "HEAD").read_text(encoding="utf-8").strip().removeprefix("ref: ")
    loose_ref = repo / ".git" / head_ref
    if loose_ref.exists():
        loose_ref.unlink()
    assert resolve_build_sha(repo_dir=nested, env={}) == sha

    # Detached HEAD fallback.
    (repo / ".git" / "HEAD").write_text(f"{sha}\n", encoding="utf-8")
    assert resolve_build_sha(repo_dir=nested, env={}) == sha

    # Timeout fallback on non-git directory returns None without raising.
    def _timeout(*_args: object, **_kwargs: object) -> object:
        raise subprocess.TimeoutExpired(cmd=["git"], timeout=0.1)

    monkeypatch.setattr(worker_daemon.subprocess, "run", _timeout)
    non_git = tmp_path / "no_repo"
    non_git.mkdir()
    assert resolve_build_sha(repo_dir=non_git, env={}) is None


# ---------------------------------------------------------------------------
# 2. ClusterWorkerDaemon startup resolution and /v1/health reporting
# ---------------------------------------------------------------------------


def test_worker_daemon_resolves_build_sha_once_and_exposes_in_health(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = 0

    def _fake_resolve() -> str:
        nonlocal calls
        calls += 1
        return "ebf9589"

    monkeypatch.setattr(worker_daemon, "resolve_build_sha", _fake_resolve)
    daemon = ClusterWorkerDaemon(
        port=0,
        token=TEST_TOKEN,
        pool=FirecrackerSnapshotPool(ramdisk=tmp_path),
        repo_root=tmp_path,
        max_sessions=2,
    )
    assert calls == 1
    assert daemon.build_sha == "ebf9589"

    # Repeated /v1/health checks reuse startup value without re-probing.
    h1 = daemon._health()  # pyright: ignore[reportPrivateUsage]
    h2 = daemon._health()  # pyright: ignore[reportPrivateUsage]
    assert calls == 1
    assert h1["build_sha"] == "ebf9589"
    assert h2["build_sha"] == "ebf9589"


def test_worker_daemon_handles_unavailable_and_explicit_build_sha(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(worker_daemon, "resolve_build_sha", lambda: None)
    daemon_none = ClusterWorkerDaemon(
        port=0,
        token=TEST_TOKEN,
        pool=FirecrackerSnapshotPool(ramdisk=tmp_path),
        repo_root=tmp_path,
        max_sessions=1,
    )
    assert daemon_none.build_sha is None
    assert daemon_none._health()["build_sha"] is None  # pyright: ignore[reportPrivateUsage]

    daemon_explicit = ClusterWorkerDaemon(
        port=0,
        token=TEST_TOKEN,
        pool=FirecrackerSnapshotPool(ramdisk=tmp_path),
        repo_root=tmp_path,
        max_sessions=1,
        build_sha="c4cd10e",
    )
    assert daemon_explicit.build_sha == "c4cd10e"
    assert daemon_explicit._health()["build_sha"] == "c4cd10e"  # pyright: ignore[reportPrivateUsage]

    with pytest.raises(ValueError, match="build_sha"):
        ClusterWorkerDaemon(
            port=0,
            token=TEST_TOKEN,
            pool=FirecrackerSnapshotPool(ramdisk=tmp_path),
            repo_root=tmp_path,
            max_sessions=1,
            build_sha="bad sha",
        )


# ---------------------------------------------------------------------------
# 3. Registry parsing, mismatch detection, snapshot compatibility, end-to-end
# ---------------------------------------------------------------------------


def test_parse_worker_build_sha_and_mismatch_semantics() -> None:
    # Backwards-compatible omitted or null.
    assert parse_worker_build_sha({"ok": True}) is None
    assert parse_worker_build_sha({"ok": True, "build_sha": None}) is None
    assert parse_worker_build_sha({"ok": True, "build_sha": "c4cd10e"}) == "c4cd10e"

    for bad_payload in (
        "not-a-dict",
        {"build_sha": 123},
        {"build_sha": True},
        {"build_sha": ""},
        {"build_sha": " c4cd10e"},
        {"build_sha": "c4cd\n10e"},
        {"build_sha": "a" * 129},
    ):
        with pytest.raises(ValueError):
            parse_worker_build_sha(bad_payload)

    # Mismatch detection rules.
    full_sha = "c4cd10e1234567890abcdef1234567890abcdef0"
    assert is_build_sha_mismatch("ebf9589", "c4cd10e") is True
    assert is_build_sha_mismatch("c4cd10e", "c4cd10e") is False
    assert is_build_sha_mismatch(full_sha, "c4cd10e") is False
    assert is_build_sha_mismatch("c4cd10e", full_sha) is False
    assert is_build_sha_mismatch("C4CD10E", full_sha) is False
    # Too-short hex (<7 chars) does not prefix-match.
    assert is_build_sha_mismatch("c4cd10", full_sha) is True
    # Legacy/missing worker SHA is non-fatal by default, opt-in strict mode flags it.
    assert is_build_sha_mismatch(None, "c4cd10e") is False
    assert is_build_sha_mismatch(None, "c4cd10e", treat_missing_as_mismatch=True) is True
    assert is_build_sha_mismatch("ebf9589", None) is False
    assert is_build_sha_mismatch(None, None) is False


def test_registry_tracks_build_sha_warns_on_drift_and_preserves_legacy_compat(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING, logger="swarmlab.cluster.registry")

    coordinator_sha = "c4cd10e1234567890abcdef1234567890abcdef0"
    reg = WorkerRegistry(expected_build_sha=coordinator_sha)
    assert reg.expected_build_sha == coordinator_sha

    # 1. Matching worker (short SHA prefix matches full coordinator SHA).
    reg.register(
        WorkerRecord(
            worker_id="w-match",
            url="http://10.0.0.1:18910",
            hardware="cpu_firecracker",
            max_slots=4,
            build_sha="c4cd10e",
        ),
        now=100.0,
    )
    # 2. Legacy worker omitting build_sha -> build_sha=None, not flagged as mismatch.
    reg.register(
        WorkerRecord(
            worker_id="w-legacy",
            url="http://10.0.0.2:18910",
            hardware="cpu_firecracker",
            max_slots=4,
        ),
        now=100.0,
    )
    assert not caplog.records

    # 3. Drifted worker registered -> logs warning.
    reg.register(
        WorkerRecord(
            worker_id="w-drift",
            url="http://10.0.0.3:18910",
            hardware="cpu_firecracker",
            max_slots=4,
            build_sha="ebf9589",
        ),
        now=100.0,
    )
    assert any("w-drift" in rec.message and "ebf9589" in rec.message for rec in caplog.records)

    # Snapshot surfaces sha_mismatch accurately without breaking scheduling views.
    snaps = {s.record.worker_id: s for s in reg.snapshot(now=105.0, ttl_s=60.0)}
    assert snaps["w-match"].sha_mismatch is False
    assert snaps["w-legacy"].sha_mismatch is False
    assert snaps["w-legacy"].record.build_sha is None
    assert snaps["w-drift"].sha_mismatch is True
    assert len(reg.active_workers(now=105.0, ttl_s=60.0)) == 3

    # mismatched_workers helper respects include_missing flag.
    assert [w.worker_id for w in reg.mismatched_workers()] == ["w-drift"]
    assert [w.worker_id for w in reg.mismatched_workers(include_missing=True)] == [
        "w-drift",
        "w-legacy",
    ]

    # Heartbeat without build_sha preserves existing build_sha.
    assert reg.heartbeat("w-drift", active_slots=1, now=110.0) is True
    drift_rec = reg.get("w-drift")
    assert drift_rec is not None and drift_rec.build_sha == "ebf9589"

    # Heartbeat updating drifted worker to matching SHA clears mismatch.
    assert reg.heartbeat("w-drift", build_sha=coordinator_sha, now=115.0) is True
    assert reg.mismatched_workers() == []

    # Heartbeat updating legacy worker to drifted SHA logs warning and flags mismatch.
    caplog.clear()
    assert reg.heartbeat("w-legacy", build_sha="ebf9589", now=120.0) is True
    assert any("w-legacy" in rec.message and "ebf9589" in rec.message for rec in caplog.records)
    assert [w.worker_id for w in reg.mismatched_workers()] == ["w-legacy"]

    # Round-trip save_snapshot / from_snapshot preserves build_sha and warns on drift.
    snap_path = tmp_path / "registry.json"
    reg.save_snapshot(snap_path)
    caplog.clear()
    loaded = WorkerRegistry.from_snapshot(snap_path, expected_build_sha=coordinator_sha)
    assert [w.worker_id for w in loaded.mismatched_workers()] == ["w-legacy"]
    assert any("w-legacy" in rec.message for rec in caplog.records)
    match_rec = loaded.get("w-match")
    assert match_rec is not None and match_rec.build_sha == "c4cd10e"

    # Legacy snapshot JSON without build_sha loads cleanly with build_sha=None.
    legacy_path = tmp_path / "legacy.json"
    legacy_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "workers": [
                    {
                        "worker_id": "old-w1",
                        "url": "http://10.0.0.9:18910",
                        "hardware": "cpu_firecracker",
                        "tags": [],
                        "max_slots": 2,
                        "active_slots": 0,
                        "witness_only": False,
                        "draining": False,
                        "last_heartbeat_s": 500.0,
                        "metadata": {},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    legacy_reg = WorkerRegistry.from_snapshot(legacy_path)
    old_rec = legacy_reg.get("old-w1")
    assert old_rec is not None and old_rec.build_sha is None


def test_end_to_end_daemon_health_to_registry_drift_detection(tmp_path: Path) -> None:
    daemon = ClusterWorkerDaemon(
        port=0,
        token=TEST_TOKEN,
        pool=FirecrackerSnapshotPool(ramdisk=tmp_path),
        repo_root=tmp_path,
        max_sessions=2,
        build_sha="ebf9589",
    )
    health = daemon._health()  # pyright: ignore[reportPrivateUsage]
    parsed_sha = parse_worker_build_sha(health)
    assert parsed_sha == "ebf9589"

    reg = WorkerRegistry(expected_build_sha="c4cd10e")
    reg.register(
        WorkerRecord(
            worker_id="worker-1",
            url="http://10.0.0.1:18910",
            hardware="cpu_firecracker",
            max_slots=2,
        ),
        now=100.0,
    )
    assert reg.heartbeat("worker-1", build_sha=parsed_sha, now=105.0) is True
    assert [w.worker_id for w in reg.mismatched_workers()] == ["worker-1"]
    snaps = reg.snapshot(now=106.0, ttl_s=60.0)
    assert len(snaps) == 1
    assert snaps[0].record.build_sha == "ebf9589"
    assert snaps[0].sha_mismatch is True


# ---------------------------------------------------------------------------
# 4. R2 hardening: resolve_build_sha edge cases (env scrub, NUL, UTF-8, FIFO, symrefs)
# ---------------------------------------------------------------------------


def test_resolve_build_sha_scrubs_all_git_env_vars(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    sha = _init_git_repo(repo)
    seen_env: dict[str, str] = {}
    real_run = subprocess.run

    def _capture_run(*args: object, **kwargs: object) -> object:
        raw_env = kwargs.get("env")
        if isinstance(raw_env, dict):
            seen_env.clear()
            for k, v in cast(dict[object, object], raw_env).items():
                if isinstance(k, str) and isinstance(v, str):
                    seen_env[k] = v
        return real_run(*args, **kwargs)  # type: ignore[call-overload]

    monkeypatch.setattr(worker_daemon.subprocess, "run", _capture_run)
    dirty_env = {
        "PATH": os.environ.get("PATH", ""),
        "KEEP_ME": "1",
        "GIT_DIR": "/nonexistent",
        "GIT_WORK_TREE": "/nonexistent",
        "GIT_COMMON_DIR": "/nonexistent",
        "GIT_INDEX_FILE": "/nonexistent",
        "GIT_OBJECT_DIRECTORY": "/nonexistent",
        "GIT_ALTERNATE_OBJECT_DIRECTORIES": "/nonexistent",
        "GIT_CONFIG_PARAMETERS": "'core.bare=true'",
        "GIT_CEILING_DIRECTORIES": str(repo),
        "GIT_EXEC_PATH": "/nonexistent",
    }
    assert resolve_build_sha(repo_dir=repo, env=dirty_env) == sha
    assert seen_env.get("KEEP_ME") == "1"
    assert not any(k.startswith("GIT_") for k in seen_env)


def test_resolve_build_sha_handles_nul_bytes_and_non_utf8_subprocess(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    sha = _init_git_repo(repo)

    # Embedded NUL in repo_dir never raises.
    assert resolve_build_sha(repo_dir=Path(f"{tmp_path}/bad\x00dir"), env={}) is None

    # Embedded NUL in env value falls back cleanly to pure-Python .git probe.
    assert resolve_build_sha(repo_dir=repo, env={"OTHER_VAR": "bad\x00val"}) == sha

    # Non-UTF-8 subprocess output raises UnicodeDecodeError -> falls back cleanly.
    def _bad_utf8(*_args: object, **_kwargs: object) -> object:
        raise UnicodeDecodeError("utf-8", b"\xff\xfe", 0, 1, "invalid start byte")

    monkeypatch.setattr(worker_daemon.subprocess, "run", _bad_utf8)
    assert resolve_build_sha(repo_dir=repo, env={}) == sha

    # Embedded NUL in .git file gitdir pointer or commondir never raises.
    bad_wt = tmp_path / "bad_wt"
    bad_wt.mkdir()
    (bad_wt / ".git").write_text("gitdir: /tmp/foo\x00bar\n", encoding="utf-8")
    assert resolve_build_sha(repo_dir=bad_wt, env={}) is None

    bad_common = tmp_path / "bad_common"
    (bad_common / ".git").mkdir(parents=True)
    (bad_common / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (bad_common / ".git" / "commondir").write_text("../common\x00dir\n", encoding="utf-8")
    assert resolve_build_sha(repo_dir=bad_common, env={}) is None


def test_resolve_build_sha_rejects_fifo_metadata_without_blocking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _no_git(*_args: object, **_kwargs: object) -> object:
        raise FileNotFoundError("git not found")

    monkeypatch.setattr(worker_daemon.subprocess, "run", _no_git)

    # 1. FIFO at .git/HEAD must not block and must return None.
    repo_head_fifo = tmp_path / "fifo_head"
    (repo_head_fifo / ".git").mkdir(parents=True)
    os.mkfifo(repo_head_fifo / ".git" / "HEAD")
    assert resolve_build_sha(repo_dir=repo_head_fifo, env={}) is None

    # 2. FIFO at .git itself must not block and must return None.
    repo_dotgit_fifo = tmp_path / "fifo_dotgit"
    repo_dotgit_fifo.mkdir()
    os.mkfifo(repo_dotgit_fifo / ".git")
    assert resolve_build_sha(repo_dir=repo_dotgit_fifo, env={}) is None

    # 3. FIFO at loose ref must not block and must NOT fall back to packed-refs.
    repo_ref_fifo = tmp_path / "fifo_ref"
    (repo_ref_fifo / ".git" / "refs" / "heads").mkdir(parents=True)
    (repo_ref_fifo / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    os.mkfifo(repo_ref_fifo / ".git" / "refs" / "heads" / "main")
    (repo_ref_fifo / ".git" / "packed-refs").write_text(
        f"{'a' * 40} refs/heads/main\n", encoding="utf-8"
    )
    assert resolve_build_sha(repo_dir=repo_ref_fifo, env={}) is None


def test_resolve_build_sha_chained_symrefs_cycles_and_loose_overrides_packed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _no_git(*_args: object, **_kwargs: object) -> object:
        raise FileNotFoundError("git not found")

    monkeypatch.setattr(worker_daemon.subprocess, "run", _no_git)

    target_sha = "1" * 40
    stale_packed_sha = "2" * 40

    # 1. Valid chained symbolic refs: HEAD -> refs/heads/alias -> refs/heads/main -> sha.
    repo = tmp_path / "chained"
    heads = repo / ".git" / "refs" / "heads"
    heads.mkdir(parents=True)
    (repo / ".git" / "HEAD").write_text("ref: refs/heads/alias\n", encoding="utf-8")
    (heads / "alias").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (heads / "main").write_text(f"{target_sha}\n", encoding="utf-8")
    assert resolve_build_sha(repo_dir=repo, env={}) == target_sha

    # 2. Loose symbolic ref overrides obsolete packed-refs entry (dangling target -> None).
    (repo / ".git" / "packed-refs").write_text(
        f"{stale_packed_sha} refs/heads/alias\n", encoding="utf-8"
    )
    (heads / "alias").write_text("ref: refs/heads/missing\n", encoding="utf-8")
    assert resolve_build_sha(repo_dir=repo, env={}) is None

    # 3. Corrupt loose ref overrides obsolete packed-refs entry (returns None, not stale SHA).
    (heads / "alias").write_text("not-a-valid-sha\n", encoding="utf-8")
    assert resolve_build_sha(repo_dir=repo, env={}) is None

    # 4. Symbolic ref cycle terminates and returns None.
    (heads / "alias").write_text("ref: refs/heads/loop\n", encoding="utf-8")
    (heads / "loop").write_text("ref: refs/heads/alias\n", encoding="utf-8")
    assert resolve_build_sha(repo_dir=repo, env={}) is None

    # 5. Depth-exceeded symbolic ref chain terminates and returns None.
    repo_deep = tmp_path / "deep"
    deep_heads = repo_deep / ".git" / "refs" / "heads"
    deep_heads.mkdir(parents=True)
    (repo_deep / ".git" / "HEAD").write_text("ref: refs/heads/r0\n", encoding="utf-8")
    for idx in range(15):
        (deep_heads / f"r{idx}").write_text(f"ref: refs/heads/r{idx + 1}\n", encoding="utf-8")
    (deep_heads / "r15").write_text(f"{target_sha}\n", encoding="utf-8")
    assert resolve_build_sha(repo_dir=repo_deep, env={}) is None


def test_resolve_build_sha_handles_filesystem_symlink_loops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _no_git(*_args: object, **_kwargs: object) -> object:
        raise FileNotFoundError("git not found")

    monkeypatch.setattr(worker_daemon.subprocess, "run", _no_git)

    # 1. Loose ref symlinked to itself (Python 3.12 Path.resolve raises RuntimeError).
    # Must return None cleanly without raising or falling back to packed-refs.
    repo_ref_loop = tmp_path / "ref_loop"
    heads = repo_ref_loop / ".git" / "refs" / "heads"
    heads.mkdir(parents=True)
    (repo_ref_loop / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (heads / "main").symlink_to(heads / "main")
    (repo_ref_loop / ".git" / "packed-refs").write_text(
        f"{'a' * 40} refs/heads/main\n", encoding="utf-8"
    )
    assert resolve_build_sha(repo_dir=repo_ref_loop, env={}) is None

    # 2. .git entry symlinked to itself.
    repo_dotgit_loop = tmp_path / "dotgit_loop"
    repo_dotgit_loop.mkdir()
    (repo_dotgit_loop / ".git").symlink_to(repo_dotgit_loop / ".git")
    assert resolve_build_sha(repo_dir=repo_dotgit_loop, env={}) is None

    # 3. .git file gitdir pointer targeting a symlink loop.
    repo_gitdir_loop = tmp_path / "gitdir_loop"
    repo_gitdir_loop.mkdir()
    (repo_gitdir_loop / "loop_dir").symlink_to(repo_gitdir_loop / "loop_dir")
    (repo_gitdir_loop / ".git").write_text("gitdir: loop_dir\n", encoding="utf-8")
    assert resolve_build_sha(repo_dir=repo_gitdir_loop, env={}) is None

    # 4. commondir pointing to a symlink loop (even with a decoy local packed-refs).
    repo_common_loop = tmp_path / "common_loop"
    (repo_common_loop / ".git").mkdir(parents=True)
    (repo_common_loop / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (repo_common_loop / ".git" / "packed-refs").write_text(
        f"{'b' * 40} refs/heads/main\n", encoding="utf-8"
    )
    (repo_common_loop / ".git" / "loop_common").symlink_to(
        repo_common_loop / ".git" / "loop_common"
    )
    (repo_common_loop / ".git" / "commondir").write_text("loop_common\n", encoding="utf-8")
    assert resolve_build_sha(repo_dir=repo_common_loop, env={}) is None

    # 5. repo_dir itself is a symlink loop.
    repo_root_loop = tmp_path / "root_loop"
    repo_root_loop.symlink_to(repo_root_loop)
    assert resolve_build_sha(repo_dir=repo_root_loop, env={}) is None


# ---------------------------------------------------------------------------
# 5. R2 registry semantics: transition-only warnings & stale SHA clearing
# ---------------------------------------------------------------------------


def test_registry_drift_warning_emitted_only_on_transitions_or_sha_change(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING, logger="swarmlab.cluster.registry")
    reg = WorkerRegistry(expected_build_sha="c4cd10e")
    reg.register(
        WorkerRecord(
            worker_id="w1",
            url="http://10.0.0.1:18910",
            hardware="cpu_firecracker",
            max_slots=2,
        ),
        now=100.0,
    )
    assert not caplog.records

    # First mismatched heartbeat emits one WARNING.
    assert reg.heartbeat("w1", build_sha="ebf9589", now=101.0) is True
    assert len(caplog.records) == 1
    assert "ebf9589" in caplog.records[0].message

    # Repeated identical mismatched heartbeats do NOT spam additional WARNINGs.
    assert reg.heartbeat("w1", build_sha="ebf9589", now=102.0) is True
    assert reg.heartbeat("w1", build_sha="ebf9589", now=103.0) is True
    assert reg.heartbeat("w1", active_slots=1, now=104.0) is True
    assert len(caplog.records) == 1

    # Change to a different mismatched SHA emits a new WARNING.
    assert reg.heartbeat("w1", build_sha="deadbee", now=105.0) is True
    assert len(caplog.records) == 2
    assert "deadbee" in caplog.records[1].message

    # Repeated identical new mismatched SHA stays quiet.
    assert reg.heartbeat("w1", build_sha="deadbee", now=106.0) is True
    assert len(caplog.records) == 2

    # Recovering to matching SHA does not warn; drifting back later warns again.
    assert reg.heartbeat("w1", build_sha="c4cd10e", now=107.0) is True
    assert len(caplog.records) == 2
    assert reg.heartbeat("w1", build_sha="ebf9589", now=108.0) is True
    assert len(caplog.records) == 3


def test_registry_clears_stale_build_sha_on_explicit_none_or_daemon_replacement() -> None:
    reg = WorkerRegistry(expected_build_sha="c4cd10e")
    reg.register(
        WorkerRecord(
            worker_id="w1",
            url="http://10.0.0.1:18910",
            hardware="cpu_firecracker",
            max_slots=2,
            build_sha="c4cd10e",
            metadata={"daemon_id": "daemon-v1"},
        ),
        now=100.0,
    )

    # (c) Omitted build_sha on same daemon_id preserves known SHA.
    assert reg.heartbeat("w1", daemon_id="daemon-v1", active_slots=1, now=105.0) is True
    rec = reg.get("w1")
    assert rec is not None and rec.build_sha == "c4cd10e"
    assert reg.mismatched_workers(include_missing=True) == []

    # (a1) Matching worker replaced by legacy worker (daemon_id changes, build_sha omitted)
    # clears stale build_sha and triggers mismatch under include_missing=True.
    assert reg.heartbeat("w1", daemon_id="daemon-legacy-2", now=110.0) is True
    rec = reg.get("w1")
    assert rec is not None and rec.build_sha is None
    assert [w.worker_id for w in reg.mismatched_workers(include_missing=True)] == ["w1"]

    # Restore matching SHA on daemon-legacy-2, then test (b) explicit build_sha=None
    # clears known SHA even on the same daemon_id.
    assert reg.heartbeat("w1", daemon_id="daemon-legacy-2", build_sha="c4cd10e", now=115.0) is True
    rec = reg.get("w1")
    assert rec is not None and rec.build_sha == "c4cd10e"
    assert reg.heartbeat("w1", daemon_id="daemon-legacy-2", build_sha=None, now=120.0) is True
    rec = reg.get("w1")
    assert rec is not None and rec.build_sha is None
    assert [w.worker_id for w in reg.mismatched_workers(include_missing=True)] == ["w1"]

    # (a2) Matching worker replaced by legacy worker with explicit build_sha=None also clears.
    assert reg.heartbeat("w1", daemon_id="daemon-v3", build_sha="c4cd10e", now=125.0) is True
    assert reg.heartbeat("w1", daemon_id="daemon-v4", build_sha=None, now=130.0) is True
    rec = reg.get("w1")
    assert rec is not None and rec.build_sha is None
    assert [w.worker_id for w in reg.mismatched_workers(include_missing=True)] == ["w1"]


# ---------------------------------------------------------------------------
# 6. R2 end-to-end production wiring: WorkerHealthPoller, /v1/status, live_agent
# ---------------------------------------------------------------------------


def test_worker_health_poller_wires_build_sha_and_keeps_worker_alive_on_malformed() -> None:
    reg = WorkerRegistry(expected_build_sha="c4cd10e")
    reg.register(
        WorkerRecord(
            worker_id="w-drift",
            url="http://10.0.0.1:18910",
            hardware="cpu_firecracker",
            max_slots=2,
        ),
        now=0.0,
    )
    reg.register(
        WorkerRecord(
            worker_id="w-bad-sha",
            url="http://10.0.0.2:18910",
            hardware="cpu_firecracker",
            max_slots=2,
            build_sha="c4cd10e",
        ),
        now=0.0,
    )

    payloads: dict[str, dict[str, object]] = {
        "w-drift": {"ok": True, "active_sessions": 0, "max_sessions": 2, "build_sha": "ebf9589"},
        "w-bad-sha": {"ok": True, "active_sessions": 1, "max_sessions": 2, "build_sha": 12345},
    }
    poller = WorkerHealthPoller(reg, probe=lambda w: payloads[w.worker_id], timeout_s=2.0)

    assert poller.poll(now=100.0) == 2
    snaps = {s.record.worker_id: s for s in reg.snapshot(now=105.0, ttl_s=60.0)}
    assert snaps["w-drift"].capability.healthy is True
    assert snaps["w-drift"].record.build_sha == "ebf9589"
    assert snaps["w-drift"].sha_mismatch is True

    # Malformed build_sha degrades to None and NEVER breaks worker liveness.
    assert snaps["w-bad-sha"].capability.healthy is True
    assert snaps["w-bad-sha"].record.active_slots == 1
    assert snaps["w-bad-sha"].record.build_sha is None
    assert snaps["w-bad-sha"].sha_mismatch is False

    # Legacy probe omitting build_sha clears a previously drifted SHA.
    payloads["w-drift"] = {"ok": True, "active_sessions": 0, "max_sessions": 2}
    assert poller.poll(now=110.0) == 2
    cleared = reg.get("w-drift")
    assert cleared is not None and cleared.build_sha is None


def test_portfolio_cli_configures_expected_build_sha_and_exposes_status_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(portfolio_cli, "resolve_build_sha", lambda: "c4cd10e")
    manifest = PortfolioManifest(
        hills=(
            HillConfig(
                hill_id="h1",
                problem_id="p1",
                required_hardware="cpu_firecracker",
            ),
        ),
        workers=(
            WorkerBootstrap(
                worker_id="w-match",
                url="http://127.0.0.1:18911",
                hardware="cpu_firecracker",
                max_slots=2,
            ),
            WorkerBootstrap(
                worker_id="w-drift",
                url="http://127.0.0.1:18912",
                hardware="cpu_firecracker",
                max_slots=2,
            ),
        ),
    )

    health_by_worker: dict[str, dict[str, object]] = {
        "w-match": {"ok": True, "active_sessions": 0, "max_sessions": 2, "build_sha": "c4cd10e"},
        "w-drift": {"ok": True, "active_sessions": 0, "max_sessions": 2, "build_sha": "ebf9589"},
    }
    clock_now = 1000.0
    app = PortfolioDaemonApp(
        manifest,
        dry_run=True,
        control_port=0,
        control_token=TEST_TOKEN,
        clock=lambda: clock_now,
    )
    assert app.registry.expected_build_sha == "c4cd10e"
    app.poller = WorkerHealthPoller(
        app.registry,
        probe=lambda w: health_by_worker[w.worker_id],
        timeout_s=2.0,
    )
    assert app.poller.poll(now=clock_now) == 2

    app.start()
    try:
        assert app.control_server is not None
        host = app.control_server.host
        port = app.control_server.port
        req = urllib.request.Request(
            f"http://{host}:{port}/v1/status",
            headers={"X-Swarmlab-Control-Token": TEST_TOKEN},
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=2.0) as resp:
            assert resp.status == 200
            body = json.loads(resp.read().decode("utf-8"))
        workers_by_id = {w["worker_id"]: w for w in body["workers"]}
        assert workers_by_id["w-match"]["build_sha"] == "c4cd10e"
        assert workers_by_id["w-match"]["sha_mismatch"] is False
        assert workers_by_id["w-drift"]["build_sha"] == "ebf9589"
        assert workers_by_id["w-drift"]["sha_mismatch"] is True
    finally:
        app.close()


def test_remote_worker_client_health_parses_and_degrades_build_sha() -> None:
    payload: dict[str, object] = {
        "ok": True,
        "node": "n1",
        "daemon_id": "d1",
        "vcpus": 4,
        "ram_free_mib": 2048,
        "ramdisk_free_mib": 1024,
        "active_sessions": 0,
        "max_sessions": 2,
        "snapshots_cached": [],
        "build_sha": "ebf9589",
    }

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format: str, *args: object) -> None:
            del format, args

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        host = "127.0.0.1"
        port = int(srv.server_address[1])
        client = RemoteWorkerClient(f"http://{host}:{port}", timeout_s=2.0)

        h_valid = client.health()
        assert isinstance(h_valid, WorkerHealth)
        assert h_valid.build_sha == "ebf9589"
        node = NodeState(url=f"http://{host}:{port}", client=client, health=h_valid)
        assert node.build_sha == "ebf9589"

        # Malformed build_sha degrades to None rather than failing health().
        payload["build_sha"] = "bad sha\n"
        h_malformed = client.health()
        assert h_malformed.ok is True
        assert h_malformed.build_sha is None

        # Legacy worker omitting build_sha returns None.
        payload.pop("build_sha")
        h_legacy = client.health()
        assert h_legacy.ok is True
        assert h_legacy.build_sha is None
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=2.0)
