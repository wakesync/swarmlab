"""Tests for per-repetition /tmp isolation and sidecar-preserving artifact staging."""

from __future__ import annotations

import os
import stat
import tempfile
from pathlib import Path

import pytest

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
