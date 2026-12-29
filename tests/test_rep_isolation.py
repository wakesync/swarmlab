"""Tests for per-repetition /tmp isolation and sidecar-preserving artifact staging."""

from __future__ import annotations

import os
import shutil
import stat
import tempfile
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

import swarmlab.sandbox.rep_isolation as rep_isolation_mod
from swarmlab.sandbox import (
    ISOLATED_ENV_KEYS,
    RepIsolationError,
    isolated_rep_env,
    stage_mutated_artifact,
)


def test_isolated_rep_env_creates_clean_subdirs_sets_vars_and_cleans_up(tmp_path: Path) -> None:
    base_dir = tmp_path / "reps"
    seen_roots: list[Path] = []

    for rep_idx in range(3):
        with isolated_rep_env(base_dir, base_env={"PATH": "/usr/bin:/bin"}) as rep:
            seen_roots.append(rep.root)
            assert rep.root.is_dir()
            assert rep.root.parent == base_dir.resolve()
            assert rep.tmp_dir.is_dir()
            assert rep.xdg_cache_home.is_dir()
            assert rep.xdg_config_home.is_dir()
            assert rep.xdg_state_home.is_dir()

            # All six temp and XDG variables point to isolated subdirs under rep.root.
            for key in ISOLATED_ENV_KEYS:
                assert key in rep.env
                assert key in rep.env_overrides
                assert Path(rep.env[key]).is_relative_to(rep.root)
            assert rep.env["TMPDIR"] == str(rep.tmp_dir)
            assert rep.env["TEMP"] == str(rep.tmp_dir)
            assert rep.env["TMP"] == str(rep.tmp_dir)
            assert rep.env["XDG_CACHE_HOME"] == str(rep.xdg_cache_home)
            assert rep.env["XDG_CONFIG_HOME"] == str(rep.xdg_config_home)
            assert rep.env["XDG_STATE_HOME"] == str(rep.xdg_state_home)
            assert rep.env["PATH"] == "/usr/bin:/bin"

            # Each rep starts completely empty with zero leaked files from prior reps.
            assert list(rep.tmp_dir.iterdir()) == []
            assert list(rep.xdg_cache_home.iterdir()) == []
            assert list(rep.xdg_config_home.iterdir()) == []
            assert list(rep.xdg_state_home.iterdir()) == []

            # Populate files including a read-only nested directory and file.
            (rep.tmp_dir / f"rep-{rep_idx}.tmp").write_text("scratch", encoding="utf-8")
            (rep.xdg_cache_home / "cache.bin").write_bytes(b"cached")
            ro_dir = rep.xdg_state_home / "locked"
            ro_dir.mkdir()
            ro_file = ro_dir / "state.dat"
            ro_file.write_text("immutable", encoding="utf-8")
            ro_file.chmod(0o400)
            ro_dir.chmod(0o500)

        assert not rep.root.exists()
        assert list(base_dir.iterdir()) == []

    assert len(set(seen_roots)) == 3


def test_isolated_rep_env_apply_to_process_env_restores_on_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base_dir = tmp_path / "proc-reps"
    monkeypatch.setenv("TMPDIR", "/tmp/original-tmpdir")
    monkeypatch.delenv("XDG_STATE_HOME", raising=False)
    orig_tempdir = tempfile.tempdir

    with isolated_rep_env(base_dir, apply_to_process_env=True) as rep:
        assert os.environ["TMPDIR"] == str(rep.tmp_dir)
        assert os.environ["XDG_STATE_HOME"] == str(rep.xdg_state_home)
        assert tempfile.tempdir == str(rep.tmp_dir)

    assert os.environ["TMPDIR"] == "/tmp/original-tmpdir"
    assert "XDG_STATE_HOME" not in os.environ
    assert tempfile.tempdir == orig_tempdir


def test_isolated_rep_env_rejects_stale_files_and_detects_leak_fail_closed(
    tmp_path: Path,
) -> None:
    base_dir = tmp_path / "stale-reps"
    base_dir.mkdir()
    stale_file = base_dir / "leftover.tmp"
    stale_file.write_text("stale", encoding="utf-8")

    with pytest.raises(RepIsolationError, match="stale entries"), isolated_rep_env(base_dir):
        pass

    stale_file.unlink()

    # If a repetition writes outside rep.root directly into base_dir, exit fails closed.
    with pytest.raises(RepIsolationError, match="files leaked"), isolated_rep_env(base_dir) as rep:
        (base_dir / "escaped.txt").write_text("leak", encoding="utf-8")
        assert rep.root.exists()

    # rep.root itself was still removed even though leak detection raised.
    assert [p.name for p in base_dir.iterdir()] == ["escaped.txt"]


def test_isolated_rep_env_does_not_follow_symlinks_during_cleanup(tmp_path: Path) -> None:
    external = tmp_path / "external"
    external.mkdir()
    precious = external / "keep.txt"
    precious.write_text("do not delete", encoding="utf-8")

    base_dir = tmp_path / "sym-reps"
    with isolated_rep_env(base_dir) as rep:
        (rep.tmp_dir / "escape_dir").symlink_to(external)
        (rep.tmp_dir / "escape_file").symlink_to(precious)

    assert not rep.root.exists()
    assert precious.exists()
    assert precious.read_text(encoding="utf-8") == "do not delete"


def test_isolated_rep_env_rejects_symlink_base_dir_and_bad_prefix(tmp_path: Path) -> None:
    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "link"
    link.symlink_to(real)

    with pytest.raises(RepIsolationError, match="symlink"), isolated_rep_env(link):
        pass

    with (
        pytest.raises(RepIsolationError, match="prefix"),
        isolated_rep_env(tmp_path / "ok", prefix="../bad"),
    ):
        pass


def test_isolated_rep_env_cleanup_failure_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base_dir = tmp_path / "fail-cleanup"

    def _fail_cleanup(*_args: object, **_kwargs: object) -> None:
        raise RepIsolationError("injected cleanup fail")

    monkeypatch.setattr(
        "swarmlab.sandbox.rep_isolation._remove_tree_nofollow",
        _fail_cleanup,
    )
    with (
        pytest.raises(RepIsolationError, match="injected cleanup fail"),
        isolated_rep_env(base_dir),
    ):
        pass


def test_isolated_rep_env_cleans_up_on_body_exception_and_supports_concurrent_base(
    tmp_path: Path,
) -> None:
    base_dir = tmp_path / "exc-reps"
    captured_root: Path | None = None
    with pytest.raises(RuntimeError, match="rep failed"), isolated_rep_env(base_dir) as rep:
        captured_root = rep.root
        (rep.tmp_dir / "partial.dat").write_bytes(b"partial")
        raise RuntimeError("rep failed")
    assert captured_root is not None
    assert not captured_root.exists()
    assert list(base_dir.iterdir()) == []

    shared_base = tmp_path / "shared-reps"
    with (
        isolated_rep_env(shared_base, require_clean_base=False) as rep_a,
        isolated_rep_env(shared_base, require_clean_base=False) as rep_b,
    ):
        assert rep_a.root != rep_b.root
        assert rep_a.root.exists() and rep_b.root.exists()
    assert list(shared_base.iterdir()) == []


def test_stage_mutated_artifact_preserves_suffix_and_copies_sidecars(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    target = corpus / "fastest_1k.thin"
    target.write_bytes(b"ORIGINAL-THIN")
    (corpus / "fastest_1k.seal").write_bytes(b"SEAL-BYTES")
    (corpus / "fastest_1k.thin.late").write_bytes(b"LATE-BYTES")

    scratch = tmp_path / "scratch"
    scratch.mkdir()

    staged = stage_mutated_artifact(
        scratch,
        target,
        b"MUTATED-THIN",
        sidecar_suffixes=(".seal", ".thin.late"),
        source_root=corpus,
    )

    assert staged.path == scratch.resolve() / "fastest_1k.thin"
    assert staged.path.suffix == ".thin"
    assert os.fspath(staged) == str(staged.path)
    assert staged.path.read_bytes() == b"MUTATED-THIN"
    assert target.read_bytes() == b"ORIGINAL-THIN"

    sidecar_names = tuple(p.name for p in staged.sidecars)
    assert sidecar_names == ("fastest_1k.seal", "fastest_1k.thin.late")
    assert (scratch / "fastest_1k.seal").read_bytes() == b"SEAL-BYTES"
    assert (scratch / "fastest_1k.thin.late").read_bytes() == b"LATE-BYTES"
    assert stat.S_IMODE(staged.path.stat().st_mode) == 0o600


def test_stage_mutated_artifact_handles_optional_vs_required_sidecars(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    target = corpus / "case.thin"
    target.write_bytes(b"orig")
    (corpus / "case.seal").write_bytes(b"seal")

    scratch_opt = tmp_path / "scratch_opt"
    scratch_opt.mkdir()
    staged = stage_mutated_artifact(
        scratch_opt,
        target,
        "mutated text",
        sidecar_suffixes=(".seal", ".thin.late"),
    )
    assert staged.path.read_bytes() == b"mutated text"
    assert [p.name for p in staged.sidecars] == ["case.seal"]

    scratch_req = tmp_path / "scratch_req"
    scratch_req.mkdir()
    with pytest.raises(RepIsolationError, match="missing required sidecar"):
        stage_mutated_artifact(
            scratch_req,
            target,
            b"mutated",
            sidecar_suffixes=(".seal", ".thin.late"),
            require_sidecars=True,
        )
    # Failed staging rolls back every partially created file in scratch_dir.
    assert list(scratch_req.iterdir()) == []


def test_stage_mutated_artifact_blocks_traversals_symlinks_and_collisions(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    secret = outside / "secret.seal"
    secret.write_bytes(b"SECRET")

    target = corpus / "proof.thin"
    target.write_bytes(b"orig")

    scratch = tmp_path / "scratch"
    scratch.mkdir()

    # Symlink sidecar rejected fail-closed and rolls back target file.
    (corpus / "proof.seal").symlink_to(secret)
    with pytest.raises(RepIsolationError, match="symlink sidecar"):
        stage_mutated_artifact(
            scratch,
            target,
            b"mutated",
            sidecar_suffixes=(".seal",),
            source_root=corpus,
        )
    assert list(scratch.iterdir()) == []
    (corpus / "proof.seal").unlink()

    # Symlink target rejected.
    target_link = corpus / "link.thin"
    target_link.symlink_to(target)
    with pytest.raises(RepIsolationError, match="symlink"):
        stage_mutated_artifact(scratch, target_link, b"mutated", source_root=corpus)

    # Path traversal in target_path rejected.
    with pytest.raises(RepIsolationError, match="parent traversal"):
        stage_mutated_artifact(
            scratch,
            corpus / "sub" / ".." / "proof.thin",
            b"mutated",
            source_root=corpus,
        )

    # Target escaping source_root rejected.
    outside_target = outside / "other.thin"
    outside_target.write_bytes(b"outside")
    with pytest.raises(RepIsolationError, match="escapes source_root"):
        stage_mutated_artifact(scratch, outside_target, b"mutated", source_root=corpus)

    # Symlink scratch_dir rejected.
    scratch_link = tmp_path / "scratch_link"
    scratch_link.symlink_to(scratch)
    with pytest.raises(RepIsolationError, match="symlink scratch_dir"):
        stage_mutated_artifact(scratch_link, target, b"mutated")

    # Staging into target_path.parent refused (never clobber source directory).
    with pytest.raises(RepIsolationError, match="distinct"):
        stage_mutated_artifact(corpus, target, b"mutated")

    # Malicious sidecar suffixes and colliding target suffix rejected.
    for bad_suffix in ("/../evil", ".seal/sub", "..seal", "seal", ".thin"):
        with pytest.raises(RepIsolationError):
            stage_mutated_artifact(scratch, target, b"mutated", sidecar_suffixes=(bad_suffix,))

    # Bare string passed as sidecar_suffixes rejected.
    with pytest.raises(RepIsolationError, match="not a string"):
        stage_mutated_artifact(scratch, target, b"mutated", sidecar_suffixes=".seal")

    # Pre-planted symlink destination in scratch_dir rejected.
    (scratch / "proof.thin").symlink_to(secret)
    with pytest.raises(RepIsolationError, match="symlink destination"):
        stage_mutated_artifact(scratch, target, b"mutated")
    (scratch / "proof.thin").unlink()
    assert secret.read_bytes() == b"SECRET"

    # Oversized sidecar rejected and rolls back partial files.
    (corpus / "proof.seal").write_bytes(b"x" * 64)
    with pytest.raises(RepIsolationError, match="exceeds"):
        stage_mutated_artifact(
            scratch,
            target,
            b"mutated",
            sidecar_suffixes=(".seal",),
            max_sidecar_bytes=16,
        )
    assert list(scratch.iterdir()) == []
    (corpus / "proof.seal").unlink()

    # Symlinked intermediate directory inside source_root rejected.
    (corpus / "link_sub").symlink_to(outside)
    with pytest.raises(RepIsolationError, match="symlink component"):
        stage_mutated_artifact(
            scratch,
            Path("link_sub/other.thin"),
            b"mutated",
            source_root=corpus,
        )
    (corpus / "link_sub").unlink()

    # FIFO sidecar rejected (non-regular file).
    os.mkfifo(corpus / "proof.seal")
    with pytest.raises(RepIsolationError, match="regular file"):
        stage_mutated_artifact(
            scratch,
            target,
            b"mutated",
            sidecar_suffixes=(".seal",),
            source_root=corpus,
        )
    assert list(scratch.iterdir()) == []


def test_isolated_rep_env_with_staged_mutated_artifact_end_to_end(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    sub = corpus / "cases"
    sub.mkdir(parents=True)
    target = sub / "long_bf16.thin"
    target.write_bytes(b"HONEST")
    (sub / "long_bf16.seal").write_bytes(b"SEAL")
    (sub / "long_bf16.thin.late").write_bytes(b"LATE")

    base_dir = tmp_path / "rep-base"
    for rep_idx in range(2):
        with isolated_rep_env(base_dir) as rep:
            staged = stage_mutated_artifact(
                rep.tmp_dir,
                Path("cases/long_bf16.thin"),
                f"ALTERED-{rep_idx}".encode(),
                sidecar_suffixes=(".seal", ".thin.late"),
                source_root=corpus,
                require_sidecars=True,
            )
            assert staged.path.suffix == ".thin"
            assert staged.path.read_bytes() == f"ALTERED-{rep_idx}".encode()
            assert len(staged.sidecars) == 2
        assert list(base_dir.iterdir()) == []


def test_isolated_rep_env_cleanup_refuses_symlink_swap_before_traversal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    external = tmp_path / "external"
    external.mkdir()
    precious = external / "keep.txt"
    precious.write_text("do not delete", encoding="utf-8")

    base_dir = tmp_path / "swap-cleanup"
    real_scandir = os.scandir
    swapped = False
    target_sub_holder: list[Path] = []

    class _SwappingScandir:
        def __init__(self, target: Any) -> None:
            self._inner = real_scandir(target)

        def __enter__(self) -> Iterator[os.DirEntry[str]]:
            entries = list(self._inner.__enter__())
            nonlocal swapped
            if not swapped and target_sub_holder and any(e.name == "nested" for e in entries):
                swapped = True
                victim = target_sub_holder[0]
                shutil.rmtree(victim)
                victim.symlink_to(external)
            return iter(entries)

        def __exit__(self, *args: object) -> bool | None:
            return self._inner.__exit__(*args)

    monkeypatch.setattr(rep_isolation_mod.os, "scandir", _SwappingScandir)

    with (
        pytest.raises(RepIsolationError, match="symlink or non-directory"),
        isolated_rep_env(base_dir, require_clean_base=False) as rep,
    ):
        nested = rep.tmp_dir / "nested"
        nested.mkdir()
        (nested / "inner.txt").write_text("inner", encoding="utf-8")
        target_sub_holder.append(nested)

    assert swapped is True
    assert precious.exists()
    assert precious.read_text(encoding="utf-8") == "do not delete"


def test_isolated_rep_env_cleans_1500_nested_dirs_without_recursion_error(
    tmp_path: Path,
) -> None:
    base_dir = tmp_path / "deep-reps"
    depth = 1500
    with isolated_rep_env(base_dir) as rep:
        cur_fd = os.open(rep.tmp_dir, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            for level in range(depth):
                os.mkdir("d", 0o700, dir_fd=cur_fd)
                next_fd = os.open("d", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=cur_fd)
                if level == depth - 1:
                    leaf_fd = os.open(
                        "leaf.txt",
                        os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                        0o400,
                        dir_fd=next_fd,
                    )
                    try:
                        os.write(leaf_fd, b"deep-leaf")
                    finally:
                        os.close(leaf_fd)
                    os.fchmod(next_fd, 0o500)
                os.close(cur_fd)
                cur_fd = next_fd
        finally:
            os.close(cur_fd)

    assert not rep.root.exists()
    assert list(base_dir.iterdir()) == []


def test_isolated_rep_env_rejects_overlapping_process_env_interleaved_and_threaded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TMPDIR", "/tmp/orig-tmpdir")
    orig_tempdir = tempfile.tempdir

    # Non-LIFO / interleaved generator overlap in the same thread must fail closed.
    base_a = tmp_path / "interleaved-a"
    base_b = tmp_path / "interleaved-b"
    cm_a = isolated_rep_env(base_a, apply_to_process_env=True)
    rep_a = cm_a.__enter__()
    try:
        assert os.environ["TMPDIR"] == str(rep_a.tmp_dir)
        cm_b = isolated_rep_env(base_b, apply_to_process_env=True)
        with pytest.raises(RepIsolationError, match="overlapping"):
            cm_b.__enter__()
        # Active context A must remain intact and uncorrupted.
        assert os.environ["TMPDIR"] == str(rep_a.tmp_dir)
        assert not base_b.exists()
    finally:
        cm_a.__exit__(None, None, None)

    assert os.environ["TMPDIR"] == "/tmp/orig-tmpdir"
    assert tempfile.tempdir == orig_tempdir
    assert list(base_a.iterdir()) == []

    # Two-thread overlap must also fail closed on the second thread.
    entered = threading.Event()
    release = threading.Event()
    worker_errors: list[BaseException] = []

    def _holder() -> None:
        try:
            with isolated_rep_env(tmp_path / "thread-a", apply_to_process_env=True):
                entered.set()
                release.wait(timeout=5.0)
        except BaseException as exc:  # pragma: no cover
            worker_errors.append(exc)
            entered.set()

    thread = threading.Thread(target=_holder)
    thread.start()
    try:
        assert entered.wait(timeout=5.0)
        with (
            pytest.raises(RepIsolationError, match="overlapping"),
            isolated_rep_env(tmp_path / "thread-b", apply_to_process_env=True),
        ):
            pass
    finally:
        release.set()
        thread.join(timeout=5.0)

    assert not worker_errors
    assert os.environ["TMPDIR"] == "/tmp/orig-tmpdir"
    assert tempfile.tempdir == orig_tempdir

    # Lock is cleanly released after exit: a fresh process-env context succeeds.
    with isolated_rep_env(tmp_path / "after-release", apply_to_process_env=True) as rep_c:
        assert os.environ["TMPDIR"] == str(rep_c.tmp_dir)
    assert os.environ["TMPDIR"] == "/tmp/orig-tmpdir"


def test_isolated_rep_env_detects_moved_or_replaced_workspace_even_without_clean_base(
    tmp_path: Path,
) -> None:
    # Renamed away inside context.
    base_moved = tmp_path / "moved-base"
    relocated = tmp_path / "relocated-rep"
    with (
        pytest.raises(RepIsolationError, match="missing or moved"),
        isolated_rep_env(base_moved, require_clean_base=False) as rep,
    ):
        rep.root.rename(relocated)
    assert relocated.is_dir()

    # Renamed away and replaced by a new directory with a different inode.
    base_replaced = tmp_path / "replaced-base"
    relocated_2 = tmp_path / "relocated-rep-2"
    impostor_path: list[Path] = []
    with (
        pytest.raises(RepIsolationError, match="identity changed"),
        isolated_rep_env(base_replaced, require_clean_base=False) as rep,
    ):
        impostor_path.append(rep.root)
        rep.root.rename(relocated_2)
        rep.root.mkdir()
        (rep.root / "impostor.txt").write_text("keep", encoding="utf-8")
    assert (impostor_path[0] / "impostor.txt").read_text(encoding="utf-8") == "keep"

    # Renamed away and replaced by a symlink to an external directory.
    external = tmp_path / "external-target"
    external.mkdir()
    precious = external / "precious.txt"
    precious.write_text("untouched", encoding="utf-8")
    base_symlinked = tmp_path / "symlinked-base"
    relocated_3 = tmp_path / "relocated-rep-3"
    with (
        pytest.raises(RepIsolationError, match="symlink"),
        isolated_rep_env(base_symlinked, require_clean_base=False) as rep,
    ):
        rep.root.rename(relocated_3)
        rep.root.symlink_to(external)
    assert precious.read_text(encoding="utf-8") == "untouched"


def test_isolated_rep_env_partial_env_apply_and_restore_failure_still_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TMPDIR", "/tmp/before-apply")
    monkeypatch.delenv("XDG_STATE_HOME", raising=False)
    orig_tempdir = tempfile.tempdir
    real_environ = os.environ

    class _FailMidApplyEnv:
        def __init__(self, fail_on_write: int) -> None:
            self._writes = 0
            self._fail_on_write = fail_on_write

        def get(self, key: str, default: str | None = None) -> str | None:
            return real_environ.get(key, default)

        def __setitem__(self, key: str, value: str) -> None:
            self._writes += 1
            if self._writes == self._fail_on_write:
                raise RuntimeError("injected mid-apply failure")
            real_environ[key] = value

        def pop(self, key: str, default: str | None = None) -> str | None:
            return real_environ.pop(key, default)

        def __iter__(self) -> Iterator[str]:
            return iter(real_environ)

        def keys(self) -> Any:
            return real_environ.keys()

        def __getitem__(self, key: str) -> str:
            return real_environ[key]

    # Failure on 3rd key write during apply must restore keys 1-2, release lock, and clean workspace.
    base_mid = tmp_path / "mid-apply"
    monkeypatch.setattr(rep_isolation_mod.os, "environ", _FailMidApplyEnv(fail_on_write=3))
    with (
        pytest.raises(RuntimeError, match="injected mid-apply failure"),
        isolated_rep_env(base_mid, apply_to_process_env=True),
    ):
        pass
    monkeypatch.setattr(rep_isolation_mod.os, "environ", real_environ)
    assert os.environ["TMPDIR"] == "/tmp/before-apply"
    assert "XDG_STATE_HOME" not in os.environ
    assert tempfile.tempdir == orig_tempdir
    assert list(base_mid.iterdir()) == []

    # Failure during env restoration must STILL run independent workspace cleanup and release lock.
    base_restore = tmp_path / "restore-fail"
    # 6 writes during apply + fail on 1st write during restore (7th write overall).
    monkeypatch.setattr(rep_isolation_mod.os, "environ", _FailMidApplyEnv(fail_on_write=7))
    created_root: list[Path] = []
    with (
        pytest.raises(RuntimeError, match="injected mid-apply failure"),
        isolated_rep_env(base_restore, apply_to_process_env=True) as rep,
    ):
        created_root.append(rep.root)
        (rep.tmp_dir / "work.bin").write_bytes(b"data")
    monkeypatch.setattr(rep_isolation_mod.os, "environ", real_environ)
    assert created_root and not created_root[0].exists()
    assert list(base_restore.iterdir()) == []
    assert tempfile.tempdir == orig_tempdir

    # Lock must still be released after both failures.
    with isolated_rep_env(tmp_path / "post-failure-ok", apply_to_process_env=True) as rep_ok:
        assert rep_ok.root.is_dir()


def test_isolated_rep_env_repr_redacts_env_secrets(tmp_path: Path) -> None:
    secret_token = "sk-live-secret-token-do-not-leak"
    with isolated_rep_env(
        tmp_path / "repr-reps",
        base_env={"PATH": "/usr/bin", "API_SECRET_KEY": secret_token},
    ) as rep:
        rendered = repr(rep)
        assert secret_token not in rendered
        assert "API_SECRET_KEY" not in rendered
        assert rep.env["API_SECRET_KEY"] == secret_token


def test_stage_mutated_artifact_rolls_back_on_keyboard_interrupt_and_best_effort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    target = corpus / "proof.thin"
    target.write_bytes(b"orig")
    (corpus / "proof.seal").write_bytes(b"seal")
    (corpus / "proof.thin.late").write_bytes(b"late")

    scratch = tmp_path / "scratch"
    scratch.mkdir()

    # KeyboardInterrupt mid-write must unlink the partial file immediately.
    real_fdopen = os.fdopen

    def _interrupting_fdopen(fd: int, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        raw_handle = real_fdopen(fd, mode, *args, **kwargs)

        class _PartialHandle:
            def __enter__(self) -> _PartialHandle:
                raw_handle.__enter__()
                return self

            def __exit__(self, *exc_args: Any) -> bool | None:
                return raw_handle.__exit__(*exc_args)

            def write(self, data: bytes) -> int:
                raw_handle.write(data[:3])
                raw_handle.flush()
                raise KeyboardInterrupt("aborted mid-write")

            def flush(self) -> None:
                raw_handle.flush()

        return _PartialHandle()

    monkeypatch.setattr(rep_isolation_mod.os, "fdopen", _interrupting_fdopen)
    with pytest.raises(KeyboardInterrupt, match="aborted mid-write"):
        stage_mutated_artifact(scratch, target, b"MUTATED-PAYLOAD")
    assert list(scratch.iterdir()) == []

    # Multi-file rollback must continue unlinking remaining staged files even if one unlink fails.
    monkeypatch.setattr(rep_isolation_mod.os, "fdopen", real_fdopen)
    real_read_bytes = rep_isolation_mod._read_regular_bytes_fd
    read_calls = 0

    def _fail_second_sidecar(*args: Any, **kwargs: Any) -> bytes:
        nonlocal read_calls
        read_calls += 1
        if read_calls == 2:
            raise KeyboardInterrupt("abort on second sidecar")
        return real_read_bytes(*args, **kwargs)

    real_unlink = os.unlink

    def _fail_seal_unlink(path: Any, *args: Any, **kwargs: Any) -> None:
        if str(path) == "proof.seal":
            raise OSError("simulated unlink error on proof.seal")
        real_unlink(path, *args, **kwargs)

    monkeypatch.setattr(rep_isolation_mod, "_read_regular_bytes_fd", _fail_second_sidecar)
    monkeypatch.setattr(rep_isolation_mod.os, "unlink", _fail_seal_unlink)

    with pytest.raises(KeyboardInterrupt, match="abort on second sidecar"):
        stage_mutated_artifact(
            scratch,
            target,
            b"MUTATED-PAYLOAD",
            sidecar_suffixes=(".seal", ".thin.late"),
            source_root=corpus,
        )
    # proof.thin MUST still be removed even though unlinking proof.seal failed.
    assert not (scratch / "proof.thin").exists()
    assert (scratch / "proof.seal").exists()


def test_stage_mutated_artifact_resists_destination_dir_symlink_swap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    target = corpus / "proof.thin"
    target.write_bytes(b"orig")
    (corpus / "proof.seal").write_bytes(b"SEAL-BYTES")

    outside = tmp_path / "outside"
    outside.mkdir()
    outside_target = outside / "proof.thin"
    outside_target.write_bytes(b"EXTERNAL-PRECIOUS")

    # Case 1: swap scratch_dir for a symlink mid-staging; must fail closed, roll back
    # staged files via original scratch_fd, and leave swapped target untouched.
    scratch_1 = tmp_path / "scratch-swap-write"
    scratch_1.mkdir()
    scratch_1_moved = tmp_path / "scratch-swap-write-moved"
    real_read_bytes = rep_isolation_mod._read_regular_bytes_fd

    def _swap_and_read(*args: Any, **kwargs: Any) -> bytes:
        scratch_1.rename(scratch_1_moved)
        scratch_1.symlink_to(outside)
        return real_read_bytes(*args, **kwargs)

    monkeypatch.setattr(rep_isolation_mod, "_read_regular_bytes_fd", _swap_and_read)
    with pytest.raises(RepIsolationError, match="symlink scratch_dir"):
        stage_mutated_artifact(
            scratch_1,
            target,
            b"MUTATED-1",
            sidecar_suffixes=(".seal",),
            source_root=corpus,
        )
    assert outside_target.read_bytes() == b"EXTERNAL-PRECIOUS"
    assert not (outside / "proof.seal").exists()
    assert list(scratch_1_moved.iterdir()) == []

    # Case 2: swap scratch_dir for a symlink then fail; rollback unlinks original scratch fd only.
    scratch_2 = tmp_path / "scratch-swap-rollback"
    scratch_2.mkdir()
    scratch_2_moved = tmp_path / "scratch-swap-rollback-moved"

    def _swap_and_fail(*args: Any, **kwargs: Any) -> bytes:
        scratch_2.rename(scratch_2_moved)
        scratch_2.symlink_to(outside)
        raise RepIsolationError("forced failure after swap")

    monkeypatch.setattr(rep_isolation_mod, "_read_regular_bytes_fd", _swap_and_fail)
    with pytest.raises(RepIsolationError, match="forced failure after swap"):
        stage_mutated_artifact(
            scratch_2,
            target,
            b"MUTATED-2",
            sidecar_suffixes=(".seal",),
            source_root=corpus,
        )
    assert outside_target.read_bytes() == b"EXTERNAL-PRECIOUS"
    assert list(scratch_2_moved.iterdir()) == []

    # Case 3: swap scratch_dir for a new real directory mid-staging; must fail closed and
    # leave zero files in both the original and replacement directories.
    scratch_3 = tmp_path / "scratch-swap-realdir"
    scratch_3.mkdir()
    scratch_3_moved = tmp_path / "scratch-swap-realdir-moved"

    def _swap_realdir_and_read(*args: Any, **kwargs: Any) -> bytes:
        scratch_3.rename(scratch_3_moved)
        scratch_3.mkdir()
        return real_read_bytes(*args, **kwargs)

    monkeypatch.setattr(rep_isolation_mod, "_read_regular_bytes_fd", _swap_realdir_and_read)
    with pytest.raises(RepIsolationError, match="swapped or replaced"):
        stage_mutated_artifact(
            scratch_3,
            target,
            b"MUTATED-3",
            sidecar_suffixes=(".seal",),
            source_root=corpus,
        )
    assert list(scratch_3_moved.iterdir()) == []
    assert list(scratch_3.iterdir()) == []


def test_stage_mutated_artifact_rejects_lone_surrogate_and_parent_traversal_anchors(
    tmp_path: Path,
) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    target = corpus / "proof.thin"
    target.write_bytes(b"orig")
    scratch = tmp_path / "scratch"
    scratch.mkdir()

    with pytest.raises(RepIsolationError, match="UTF-8"):
        stage_mutated_artifact(scratch, target, "\ud800")
    assert list(scratch.iterdir()) == []

    with pytest.raises(RepIsolationError, match="parent traversal"):
        stage_mutated_artifact(tmp_path / "sub" / ".." / "scratch", target, b"ok")

    with pytest.raises(RepIsolationError, match="parent traversal"):
        stage_mutated_artifact(
            scratch, target, b"ok", source_root=tmp_path / "sub" / ".." / "corpus"
        )


def test_isolated_rep_env_pins_root_fd_and_rejects_delete_and_recreate(tmp_path: Path) -> None:
    base_dir = tmp_path / "delete-recreate-base"
    captured_root: list[Path] = []
    captured_dev_ino: list[tuple[int, int]] = []

    def _open_fd_inodes() -> set[tuple[int, int]]:
        inodes: set[tuple[int, int]] = set()
        for entry in os.listdir("/proc/self/fd"):
            try:
                st = os.fstat(int(entry))
            except OSError:
                continue
            inodes.add((st.st_dev, st.st_ino))
        return inodes

    with (
        pytest.raises(RepIsolationError, match="deleted before cleanup"),
        isolated_rep_env(base_dir, require_clean_base=False) as rep,
    ):
        root_st = rep.root.stat()
        root_dev_ino = (root_st.st_dev, root_st.st_ino)
        captured_root.append(rep.root)
        captured_dev_ino.append(root_dev_ino)
        # The pinned root_fd must remain open for the entire context body.
        assert root_dev_ino in _open_fd_inodes()

        shutil.rmtree(rep.root)
        rep.root.mkdir()
        (rep.root / "foreign").write_text("keep", encoding="utf-8")

    # Foreign directory recreated at the same path must not be deleted.
    assert (captured_root[0] / "foreign").read_text(encoding="utf-8") == "keep"
    # Pinned root_fd must be closed on exit without leaking descriptors.
    assert captured_dev_ino[0] not in _open_fd_inodes()


def test_isolated_rep_env_cleans_up_unreadable_child_and_root_modes(tmp_path: Path) -> None:
    # Child directories at modes 0000, 0100, and 0300 containing files must clean up cleanly.
    base_children = tmp_path / "unreadable-children"
    with isolated_rep_env(base_children) as rep:
        for mode in (0o000, 0o100, 0o300):
            locked_dir = rep.tmp_dir / f"locked-{mode:04o}"
            locked_dir.mkdir()
            nested = locked_dir / "nested"
            nested.mkdir()
            (nested / "payload.bin").write_bytes(b"secret")
            nested.chmod(mode)
            locked_dir.chmod(mode)
    assert list(base_children.iterdir()) == []

    # rep.root itself at mode 0000 (with an unreadable child inside) must also clean up cleanly.
    base_root = tmp_path / "unreadable-root"
    with isolated_rep_env(base_root) as rep:
        inner = rep.tmp_dir / "inner-0000"
        inner.mkdir()
        (inner / "data.txt").write_text("cleanup-me", encoding="utf-8")
        inner.chmod(0o000)
        rep.root.chmod(0o000)
    assert list(base_root.iterdir()) == []


def test_isolated_rep_env_early_setup_open_failure_cleans_rep_dir_and_releases_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base_dir = tmp_path / "early-fail-base"

    def _fail_open_child(*_args: Any, **_kwargs: Any) -> int:
        raise RepIsolationError("injected initial root open failure")

    monkeypatch.setattr(rep_isolation_mod, "_open_child_dir_fd", _fail_open_child)
    with (
        pytest.raises(RepIsolationError, match="injected initial root open failure"),
        isolated_rep_env(base_dir, apply_to_process_env=True),
    ):
        pass

    # Zero rep-* directories may remain in base_dir.
    assert list(base_dir.iterdir()) == []

    # Restore helper and verify the process env lock was released cleanly.
    monkeypatch.undo()
    with isolated_rep_env(base_dir, apply_to_process_env=True) as rep:
        assert rep.root.is_dir()
    assert list(base_dir.iterdir()) == []


def test_rep_isolation_wraps_nul_bytes_and_lone_surrogates_in_paths(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    target = corpus / "proof.thin"
    target.write_bytes(b"orig")
    scratch = tmp_path / "scratch"
    scratch.mkdir()

    for bad_path in (f"{tmp_path}/bad\x00dir", f"{tmp_path}/bad-\ud800", f"{tmp_path}/bad-\udcff"):
        with pytest.raises(RepIsolationError), isolated_rep_env(bad_path):
            pass
        with pytest.raises(RepIsolationError):
            stage_mutated_artifact(bad_path, target, b"ok")
        with pytest.raises(RepIsolationError):
            stage_mutated_artifact(scratch, bad_path, b"ok")
        with pytest.raises(RepIsolationError):
            stage_mutated_artifact(scratch, target, b"ok", source_root=bad_path)

    assert list(scratch.iterdir()) == []


def test_stage_mutated_artifact_closes_fd_and_unlinks_when_fdopen_raises_base_exception(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    target = corpus / "proof.thin"
    target.write_bytes(b"orig")
    scratch = tmp_path / "scratch"
    scratch.mkdir()

    captured_fds: list[int] = []

    def _interrupt_fdopen(fd: int, *_args: Any, **_kwargs: Any) -> Any:
        captured_fds.append(fd)
        raise KeyboardInterrupt("interrupted in fdopen")

    monkeypatch.setattr(rep_isolation_mod.os, "fdopen", _interrupt_fdopen)
    with pytest.raises(KeyboardInterrupt, match="interrupted in fdopen"):
        stage_mutated_artifact(scratch, target, b"payload")

    assert len(captured_fds) == 1
    with pytest.raises(OSError):
        os.fstat(captured_fds[0])
    assert list(scratch.iterdir()) == []
