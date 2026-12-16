from __future__ import annotations

import json
import os
import stat
import subprocess
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from swarmlab.adapters import flashprove_mirror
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
def repo(tmp_path: Path, request: pytest.FixtureRequest) -> Path:
    repo = tmp_path / "source"
    repo.mkdir()
    if getattr(request, "param", None) == "sha256":
        probe = subprocess.run(
            ["git", "init", "-q", "--object-format=sha256"], cwd=repo, capture_output=True
        )
        if probe.returncode == 129 or (
            probe.returncode and b"unknown hash algorithm" in probe.stderr.lower()
        ):
            pytest.skip("Git lacks init --object-format=sha256 support (requires Git 2.29+)")
        probe.check_returncode()
    else:
        git(repo, "init", "-q", "--object-format=sha1")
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


@pytest.mark.parametrize(
    ("code", "stderr", "message"),
    [
        (
            128,
            b"warning: earlier warning\nfatal: detected dubious ownership in repository at '/private'",
            "dubious ownership.*same UID",
        ),
        (
            128,
            b"fatal: detected dubious ownership in repository at '/private'",
            "dubious ownership.*same UID",
        ),
        (
            128,
            b"warning: earlier warning\nfatal: unsafe repository ('/private' is owned by someone else)",
            "dubious ownership.*same UID",
        ),
        (
            128,
            b"fatal: unsafe repository ('/private' is owned by someone else)",
            "dubious ownership.*same UID",
        ),
        (
            128,
            b"fatal: cannot open /private/end-of-options",
            "^git export failed or exceeded deadline$",
        ),
        (
            128,
            b"fatal: cannot open /private/dubious ownership",
            "^git export failed or exceeded deadline$",
        ),
        (
            128,
            b"fatal: cannot open /private/unsafe repository",
            "^git export failed or exceeded deadline$",
        ),
        (None, b"fatal: timeout /private", "^git export failed or exceeded deadline$"),
        (1, b"", r"^pinned commit not found in source.*Git < 2\.30.*--end-of-options"),
    ],
)
def test_git_diagnostics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: int | None, stderr: bytes, message: str
) -> None:
    def refuse(args: list[str], **kwargs: Any) -> None:
        if code is None:
            raise subprocess.TimeoutExpired(args, 1, stderr=stderr)
        raise subprocess.CalledProcessError(code, args, stderr=stderr)

    monkeypatch.setattr(subprocess, "run", refuse)
    root = tmp_path / "pack"
    with pytest.raises(FlashProveMirrorError, match=message) as error:
        build_narrow_mirror(tmp_path, root, base_sha="a" * 40)
    assert "/private" not in str(error.value)
    assert not root.exists()


def test_real_git_ownership_refusal(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sha = git(repo, "rev-parse", "HEAD")
    real_run = subprocess.run

    def assume_different_owner(
        args: list[str], **kwargs: Any
    ) -> subprocess.CompletedProcess[bytes]:
        kwargs["env"]["GIT_TEST_ASSUME_DIFFERENT_OWNER"] = "1"
        result = cast(subprocess.CompletedProcess[bytes], real_run(args, **kwargs))
        if result.returncode == 0 and "rev-parse" in args:
            pytest.skip("Git accepted the source despite GIT_TEST_ASSUME_DIFFERENT_OWNER=1")
        return result

    monkeypatch.setattr(subprocess, "run", assume_different_owner)
    root = tmp_path / "pack"
    with pytest.raises(FlashProveMirrorError, match=r"dubious ownership.*same UID") as error:
        build_narrow_mirror(repo, root, base_sha=sha)
    assert str(repo) not in str(error.value)
    assert not root.exists()


def test_absent_pin(repo: Path, tmp_path: Path) -> None:
    assert len(git(repo, "rev-parse", "HEAD")) == 40
    root = tmp_path / "pack"
    with pytest.raises(FlashProveMirrorError, match=r"^pinned commit not found in source"):
        build_narrow_mirror(repo, root, base_sha="a" * 40)
    assert not root.exists()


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


@pytest.mark.parametrize(
    "attack",
    ["digest", "lean", "mode", "link", "content", "missing", "pin", "hardlink", "extra", "nan"],
)
def test_audit(repo: Path, tmp_path: Path, attack: str) -> None:
    sha = git(repo, "rev-parse", "HEAD")
    root = tmp_path / "pack"
    receipt = build_narrow_mirror(repo, root, base_sha=sha)
    if attack == "hardlink":
        os.link(root / SCRIPT, tmp_path / "outside")
    if attack == "extra":
        (root / "verifier/extra.cpp").touch()
    if attack == "nan":
        receipt = replace(receipt, stage_seconds=float("nan"))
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
        MirrorBudget(max_stage_seconds=1e-9),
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


@pytest.mark.parametrize(
    "prefixes",
    ["", "/", "lean/", ("",), ("/",), ("../lean",), ("/lean",), ("a\\b",), ("a\0b",), ("a/../b",)],
)
def test_bad_prefixes(prefixes: Any) -> None:
    with pytest.raises(FlashProveMirrorError):
        MirrorBudget(forbidden_prefixes=prefixes)


@pytest.mark.parametrize("field", ["max_file_count", "max_total_bytes", "max_stage_seconds"])
@pytest.mark.parametrize("value", [True, -1, 0, float("nan"), float("inf")])
def test_bad_budget(field: str, value: Any) -> None:
    kwargs: dict[str, Any] = {field: value}
    with pytest.raises(FlashProveMirrorError):
        MirrorBudget(**kwargs)


@pytest.mark.parametrize("value", [True, -1, 1.0, float("nan"), float("inf")])
def test_bad_counter(value: Any) -> None:
    counters: dict[str, Any] = {"ops": value}
    with pytest.raises(FlashProveMirrorError, match="proxy counter"):
        normalize_metrics(json.dumps(METRICS).encode() + b"\n", counters)


@pytest.mark.parametrize("directory", [".", "examples/accepted-proof/ivk"])
def test_modes(repo: Path, tmp_path: Path, directory: str) -> None:
    root = tmp_path / "pack"
    sha = git(repo, "rev-parse", "HEAD")
    old = os.umask(0o002)
    try:
        receipt = build_narrow_mirror(repo, root, base_sha=sha)
    finally:
        os.umask(old)
    for path in (root, *root.rglob("*")):
        if path.is_dir():
            assert stat.S_IMODE(path.stat().st_mode) == 0o755
    verify_narrow_mirror(root, receipt, base_sha=sha)
    (root / directory).chmod(0o775)
    with pytest.raises(FlashProveMirrorError, match="directory mode"):
        verify_narrow_mirror(root, receipt, base_sha=sha)


@pytest.mark.parametrize("repo", ["sha256"], indirect=True)
def test_sha256(repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sha = git(repo, "rev-parse", "HEAD")
    assert len(sha) == 64
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "missing"))
    root = tmp_path / "pack"
    with pytest.raises(FlashProveMirrorError):
        build_narrow_mirror(repo, root, base_sha=sha[:40])
    receipt = build_narrow_mirror(repo, root, base_sha=sha)
    verify_narrow_mirror(root, receipt, base_sha=sha)


@pytest.mark.parametrize("seconds", [9, 11])
def test_publication_clock(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, seconds: int
) -> None:
    root = tmp_path / "pack"
    sha = git(repo, "rev-parse", "HEAD")

    def fake_monotonic() -> int:
        return seconds if (root / SCRIPT).exists() else 0

    clock = SimpleNamespace(monotonic=fake_monotonic)
    monkeypatch.setattr(flashprove_mirror, "time", clock)
    if seconds <= 10:
        assert build_narrow_mirror(repo, root, base_sha=sha).stage_seconds == seconds
    else:
        with pytest.raises(FlashProveMirrorError, match="budget"):
            build_narrow_mirror(repo, root, base_sha=sha)
        assert not root.exists()


def test_pack_contract() -> None:
    ref = "research/performance/real/results/differential-final"
    cases = (
        "honest key-middle leaf-middle policy-invalid proof-middle proof-truncated "
        "reply-token request-token wrong-id"
    )
    examples = "accepted-proof accepted-proof-clipped-gap full-size full-size-clipped-gap"
    files = (
        "SHA256SUMS example.proof example.req example.y ID.txt config/policy.txt "
        "config/KL.bin config/layout.txt ivk/key.bin ivk/leaf/0.bin"
    )
    assert set(REQUIRED) == {
        "scripts/verify_cpu_hotpath.py",
        "verifier/build.sh",
        "verifier/src/cp_verify.cpp",
        "prover/hiding/token_plan.h",
        "examples/rejected-proofs/altered_copies.tsv",
        "examples/rejected-proofs/try_altered_copies.py",
        f"{ref}/results.json",
        *(f"{ref}/{case}-stock.stdout" for case in cases.split()),
        *(f"examples/{case}/{name}" for case in examples.split() for name in files.split()),
    }


@pytest.mark.skipif(not os.getenv("FLASHPROVE_REPO"), reason="set FLASHPROVE_REPO to local clone")
def test_real_pack(tmp_path: Path) -> None:
    sha = "55c9c0dd892d41b34d6a92bac29ca11c002a817b"
    root = tmp_path / "pack"
    receipt = build_narrow_mirror(Path(os.environ["FLASHPROVE_REPO"]), root, base_sha=sha)
    assert receipt.stage_seconds <= 10
    verify_narrow_mirror(root, receipt, base_sha=sha)
