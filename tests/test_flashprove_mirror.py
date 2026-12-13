from __future__ import annotations

import json
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from swarmlab.adapters.flashprove import DEFAULT_VERIFIER_COMMAND
from swarmlab.adapters.flashprove_mirror import (
    REQUIRED,
    SCRIPT,
    FlashProveMirrorError,
    MirrorBudget,
    build_narrow_mirror,
    normalize_metrics,
    verify_narrow_mirror,
)

METRICS = dict(
    verify_wall_s=2.1,
    verify_wall_min_s=2,
    verify_wall_max_s=3,
    verify_cpu_s=2,
    build_wall_s=5,
    stored_proofs_verified=4,
    differential_identical=9,
    altered_rejected=10,
    bench_reps=5,
    pinned=1,
    heldout_used=0,
    heldout_pool_size=0,
)


def git(repo: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-c", "user.name=Test", "-c", "user.email=test@example.org", *args],
        cwd=repo,
        text=True,
    ).strip()


def commit(repo: Path) -> str:
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "fixture")
    return git(repo, "rev-parse", "HEAD")


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    repo = tmp_path / "source"
    repo.mkdir()
    git(repo, "init", "-q")
    for name in (
        *REQUIRED,
        "blocks/base.h",
        "prover/x/plan_rounds.h",
        "verifier/build/out.o",
        "lean/blob",
        "scripts/unrelated.py",
        "research/results.yaml",
        "scales/x",
        "problems/x",
    ):
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"fixture\x00")
    (repo / "lean/blob").write_bytes(b"x" * (3 << 20))
    (repo / "verifier/build.sh").chmod(0o755)
    (repo / SCRIPT).write_text(f"print({json.dumps(METRICS)!r})")
    commit(repo)
    return repo


def test_export(repo: Path, tmp_path: Path) -> None:
    sha = git(repo, "rev-parse", "HEAD")
    (repo / SCRIPT).write_text("raise Exception")
    commit(repo)
    (repo / "verifier/junk").touch()
    root = tmp_path / "pack"
    receipt = build_narrow_mirror(repo, root, base_sha=sha)
    other = build_narrow_mirror(repo, tmp_path / "other", base_sha=sha)
    assert replace(other, stage_seconds=receipt.stage_seconds).to_json() == receipt.to_json()
    assert receipt.total_bytes < 10000 and receipt.stage_seconds <= 10
    assert (root / "verifier/build.sh").stat().st_mode & 0o111
    assert (root / "blocks/base.h").read_bytes() == b"fixture\x00"
    for name in ("lean", ".git", "verifier/build", "verifier/junk", "scripts/unrelated.py"):
        assert not (root / name).exists()
    verify_narrow_mirror(root, receipt, base_sha=sha)
    stdout = subprocess.check_output(DEFAULT_VERIFIER_COMMAND, cwd=root)
    assert normalize_metrics(stdout, {"ops": 2, "instructions": 42}) == {
        "verify_wall_s": 2.1,
        "proxy_ops": 2,
        "proxy_instructions": 42,
    }
    with pytest.raises(ValueError):
        normalize_metrics(b"{}", {"ops": 1})
    with pytest.raises(FlashProveMirrorError):
        normalize_metrics(stdout, {"verify_wall_s": 1})


@pytest.mark.parametrize("attack", ["digest", "lean", "mode", "link", "content", "missing", "pin"])
def test_audit(repo: Path, tmp_path: Path, attack: str) -> None:
    sha = git(repo, "rev-parse", "HEAD")
    root = tmp_path / "pack"
    receipt = build_narrow_mirror(repo, root, base_sha=sha)
    if attack == "digest":
        receipt = replace(receipt, tree_sha256="0" * 64)
    if attack == "lean":
        (root / "lean").mkdir()
        (root / "lean/file").touch()
    if attack == "link":
        (root / "prover/link").symlink_to(repo)
    if attack == "mode":
        (root / "verifier/build.sh").chmod(0o644)
    if attack == "content":
        (root / "blocks/base.h").write_bytes(b"changed!")
    if attack == "missing":
        (root / SCRIPT).unlink()
    if attack == "pin":
        sha = "a" * 40
    with pytest.raises(FlashProveMirrorError):
        verify_narrow_mirror(root, receipt, base_sha=sha)


@pytest.mark.parametrize(
    "budget",
    [
        MirrorBudget(max_file_count=1),
        MirrorBudget(max_total_bytes=1),
        MirrorBudget(max_stage_seconds=0),
        MirrorBudget(forbidden_prefixes=("prover/",)),
    ],
)
def test_limits(repo: Path, tmp_path: Path, budget: MirrorBudget) -> None:
    sha = git(repo, "rev-parse", "HEAD")
    root = tmp_path / "pack"
    with pytest.raises(FlashProveMirrorError):
        build_narrow_mirror(repo, root, base_sha=sha, budget=budget)
    assert not root.exists()
    receipt = build_narrow_mirror(repo, root, base_sha=sha)
    with pytest.raises(FlashProveMirrorError):
        verify_narrow_mirror(root, receipt, base_sha=sha, budget=budget)


@pytest.mark.parametrize("bad", ["link", "gitlink", "traversal", "missing", "branch"])
def test_invalid_source(repo: Path, tmp_path: Path, bad: str) -> None:
    if bad == "gitlink":
        git(
            repo,
            "update-index",
            "--add",
            "--cacheinfo",
            "160000",
            git(repo, "rev-parse", "HEAD"),
            "prover/sub",
        )
        git(repo, "commit", "-qm", "sub")
        sha = git(repo, "rev-parse", "HEAD")
    elif bad == "branch":
        sha = "HEAD"
    else:
        if bad == "link":
            (repo / "prover/link").symlink_to("../../escape")
        if bad == "traversal":
            (repo / "prover/..\\escape").touch()
        if bad == "missing":
            (repo / "verifier/build.sh").unlink()
        sha = commit(repo)
    with pytest.raises(FlashProveMirrorError):
        build_narrow_mirror(repo, tmp_path / "pack", base_sha=sha)
    assert not (tmp_path / "pack").exists()
