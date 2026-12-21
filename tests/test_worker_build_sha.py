"""Tests for worker build_sha resolution, /v1/health reporting, and registry drift detection."""

from __future__ import annotations

import json
import logging
import subprocess
from pathlib import Path

import pytest

from swarmlab.cluster import worker_daemon
from swarmlab.cluster.registry import (
    WorkerRecord,
    WorkerRegistry,
    is_build_sha_mismatch,
    parse_worker_build_sha,
)
from swarmlab.cluster.worker_daemon import ClusterWorkerDaemon, resolve_build_sha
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
