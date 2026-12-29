"""Real Git integration tests for the local merge queue."""

import errno
import importlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    train: Any = importlib.import_module("scripts.swarm_merge_train")
    metal: Any = train.metal
finally:
    sys.path.pop(0)


def git(root: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-c", "user.name=test", "-c", "user.email=test@example.org", *args],
        cwd=root,
        text=True,
    ).strip()


def branch(root: Path, name: str, **changes: str) -> str:
    git(root, "checkout", "-qb", name, "start")
    for file, text in changes.items():
        path = root / file
        path.parent.mkdir(exist_ok=True)
        path.write_text(text)
    git(root, "add", ".")
    git(root, "commit", "-qm", name)
    return git(root, "rev-parse", "HEAD")


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    git(root, "init", "-qb", "start")
    (root / "f").write_text("1\n2\n3\n")
    git(root, "add", ".")
    git(root, "commit", "-qm", "start")
    branch(root, "a", f="A\n2\n3\n")
    branch(root, "b", f="1\n2\nB\n")
    branch(root, "c", f="C\n2\n3\n")
    branch(root, "d", d="new")
    return root


def run(root: Path, names: str, *extra: str, code: int = 0, base: str = "start") -> dict[str, Any]:
    out = root.parent / "plan"
    args = ["plan", "--repo", str(root), "--base", base, "--out", str(out), *extra]
    for name in names:
        args += ["--candidate", f"{name}={name}"]
    assert train.main(args) == code
    if code:
        assert not out.exists()
        return {}
    assert out.stat().st_mode & 0o777 == 0o644
    return json.loads(out.read_bytes())


def verify(repo: Path) -> int:
    return train.main(["verify-plan", "--repo", str(repo), "--plan", str(repo.parent / "plan")])


def test_batches(repo: Path) -> None:
    report = run(repo, "dcba")
    assert report == run(repo, "abcd")
    assert report["batches"] == [["a", "d"], ["b"], ["c"]]
    assert report["pairwise"][1]["conflict"]
    assert run(repo, "ab", "--no-require-disjoint-files")["batches"] == [["a", "b"]]
    assert run(repo, "ad", "--max-batch-size", "1")["batches"] == [["a"], ["d"]]
    run(repo, "ac", "--fail-on-conflicts", code=1)
    assert run(repo, "c", base="a")["held_conflicts"] == ["c"]


def test_cumulative(repo: Path) -> None:
    # Both halves of a directory move are needed for Git to infer a rename.
    git(repo, "checkout", "-q", "start")
    (repo / "old").mkdir()
    for file in ("x", "y"):
        (repo / "old" / file).write_text(file)
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "directory")
    for file in ("x", "y"):
        git(repo, "checkout", "-qb", file, "start")
        (repo / "new").mkdir()
        git(repo, "mv", "old/" + file, "new/" + file)
        git(repo, "commit", "-qm", file)
    branch(repo, "z", **{"old/z": "added"})

    def snapshot() -> dict[Path, bytes]:
        return {p: p.read_bytes() for p in repo.rglob("*") if p.is_file()}

    before = snapshot()
    report = run(repo, "xyz")
    assert before == snapshot()
    assert not any(row["conflict"] for row in report["pairwise"])
    assert report["cumulative_conflicts"] == [{"prefix": ["x", "y"], "candidate": "z"}]
    assert report["batches"] == [["x", "y"], ["z"]]


def test_freeze(repo: Path) -> None:
    flags = ["--freeze-glob", "f*"]
    assert run(repo, "ad", *flags)["held_frozen"]["a"]["paths"] == ["f"]
    assert run(repo, "ad", *flags, "--allow-frozen-candidate", "a")["batches"] == [["a", "d"]]
    run(repo, "ad", *flags, "--fail-on-held", code=1)


def test_receipts(repo: Path) -> None:
    path = repo.parent / "a.json"
    flags = ["--receipts-dir", str(repo.parent)]
    assert run(repo, "a", *flags)["held_unverified"]
    for ref, exit_code in [("d", 0), ("a", 1), ("a", 0)]:
        receipt = metal.build_receipt(
            head_sha=git(repo, "rev-parse", ref),
            base_sha=git(repo, "rev-parse", "start"),
            tree_dirty=False,
            mode="fast",
            host="test",
            started_at="2025-01-01T00:00:00Z",
            finished_at="2025-01-01T00:00:01Z",
            duration_s=1,
            shards=1,
            stages={
                s: metal.StageResult(exit_code, 0.1, "0" * 64) for s in metal.SWARMLAB_STATIC_STAGES
            },
        )
        metal.write_receipt_atomic(path, receipt)
        assert bool(run(repo, "a", *flags)["batches"]) == (ref == "a" and not exit_code)
    assert verify(repo) == 0
    path.write_text("{}")
    assert verify(repo) == 1
    assert run(repo, "a", "--receipt", f"a={path}")["held_unverified"]


@pytest.mark.parametrize("ref", ["a", "start"])
def test_moved(repo: Path, ref: str) -> None:
    run(repo, "a")
    assert verify(repo) == 0
    git(repo, "branch", "-f", ref, "d")
    assert verify(repo) == 1


@pytest.mark.parametrize("data", ["NaN", "Infinity", '{"x":1,"x":2}', "fifo", "link", "large"])
def test_bad_input(repo: Path, data: str) -> None:
    path = repo.parent / "plan"
    if data == "fifo":
        os.mkfifo(path)
    elif data == "link":
        path.symlink_to(repo / "f")
    elif data == "large":
        path.write_bytes(b" " * (train.MAX_PLAN + 1))
    else:
        path.write_text(data)
    assert verify(repo) == 1
    if data in ("link", "fifo"):
        assert (
            train.main(
                [
                    "plan",
                    "--repo",
                    str(repo),
                    "--out",
                    str(path),
                    "--base",
                    "start",
                    "--candidate",
                    "a=a",
                ]
            )
            == 1
        )


def test_bounds(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fds = Path("/proc/self/fd")
    before = len(list(fds.iterdir()))
    with pytest.raises(ValueError, match="limit"):
        train.git(repo, "ls-files", "-z", entries=0)
    with pytest.raises(ValueError, match="limit"):
        train.git(repo, "ls-files", limit=1)
    with pytest.raises(TimeoutError):
        train.git(repo, "ls-files", timeout=0)
    read = os.read

    def fail(fd: int, size: int) -> bytes:
        if size == 65536:
            raise OSError(errno.EIO, "read failed")
        return read(fd, size)

    monkeypatch.setattr(os, "read", fail)
    with pytest.raises(ValueError, match="git read failed"):
        train.git(repo, "ls-files")
    assert len(list(fds.iterdir())) == before


def test_invalid(repo: Path) -> None:
    run(repo, "a")
    run(repo, "aa", code=1)
    run(repo, "a", "--candidate", "b=a", code=1)
    run(repo, "a", "--max-batch-size", "0", code=1)
    sub = repo / "sub"
    sub.mkdir()
    run(sub, "a", code=1)


def test_policy_replay(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    flags = ["--repo", str(repo), "--base", "start", "--candidate", "a=a", "--freeze-glob", "f"]
    assert train.main(["analyze", "--json", *flags]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["held_frozen"] and not report["batches"]
    report["batches"] = [["a"]]
    (repo.parent / "plan").write_text(json.dumps(report))
    assert verify(repo) == 1
    before = (repo / "f").read_bytes()
    assert train.main(["plan", *flags, "--out", str(repo / "f")]) == 1
    assert before == (repo / "f").read_bytes()


@pytest.mark.parametrize("kind", ["large", "fifo", "link"])
def test_receipt_boundaries(repo: Path, kind: str) -> None:
    path = repo.parent / "a.json"
    if kind == "large":
        path.write_bytes(b" " * (metal.MAX_RECEIPT_BYTES + 1))
    elif kind == "link":
        path.symlink_to(repo / "f")
    else:
        os.mkfifo(path)
    report = run(repo, "ad", "--receipt", f"a={path}")
    assert set(report["held_unverified"]) == {"a", "d"}
    assert not report["batches"]
