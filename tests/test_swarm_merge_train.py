"""Real Git integration tests for the local merge queue."""

import errno
import gc
import importlib
import importlib.util
import json
import os
import signal
import subprocess
import sys
import warnings
import weakref
from contextlib import suppress
from pathlib import Path
from types import SimpleNamespace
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


def test_output_boundaries(repo: Path) -> None:
    branch(repo, "docs", **{"README.md": "keep"})
    sub = repo / "sub"
    sub.mkdir()
    other = repo.parent / "other"
    git(repo, "worktree", "add", "--detach", str(other), "docs")
    arbitrary = repo.parent / "note"
    arbitrary.write_text("keep")
    for root, target in [
        (sub, repo / "README.md"),
        (repo, other / "README.md"),
        (repo, arbitrary),
        (other, repo / ".git" / "HEAD"),
    ]:
        before = target.read_bytes()
        for base in ("start", "bad..ref"):
            assert (
                train.main(
                    [
                        "plan",
                        "--repo",
                        str(root),
                        "--base",
                        base,
                        "--candidate",
                        "a=a",
                        "--out",
                        str(target),
                    ]
                )
                == 1
            )
            assert target.read_bytes() == before
    plan = run(repo, "a")
    (other / "README.md").write_text(json.dumps(plan))
    assert (
        train.main(
            [
                "plan",
                "--repo",
                str(repo),
                "--base",
                "start",
                "--candidate",
                "d=d",
                "--out",
                str(other / "README.md"),
            ]
        )
        == 1
    )
    assert json.loads((other / "README.md").read_text()) == plan


def test_renamed_base(repo: Path) -> None:
    git(repo, "checkout", "-qb", "moved", "start")
    (repo / "frozen").mkdir()
    git(repo, "mv", "f", "frozen/x.py")
    git(repo, "commit", "-qm", "move")
    git(repo, "checkout", "-qb", "x")
    (repo / "frozen/x.py").write_text("1\n2\nX\n")
    git(repo, "commit", "-qam", "edit")
    report = run(repo, "ax", base="moved")
    assert report["pairwise"][0]["overlap"] == ["frozen/x.py"]
    assert report["batches"] == [["a"], ["x"]]
    for pattern in ("./frozen/", "frozen/**/*.py", "**/x.py"):
        assert run(repo, "a", "--freeze-glob", pattern, base="moved")["held_frozen"]["a"][
            "paths"
        ] == ["frozen/x.py"]
    assert run(repo, "a", "--freeze-glob", "*.py", base="moved")["batches"] == [["a"]]


def test_recursive_delete_rename(repo: Path) -> None:
    git(repo, "checkout", "-qb", "r", "start")
    (repo / "dir/x/y").mkdir(parents=True)
    git(repo, "mv", "f", "dir/x/y/a.py")
    git(repo, "commit", "-qm", "rename")
    git(repo, "checkout", "-qb", "s")
    git(repo, "rm", "dir/x/y/a.py")
    git(repo, "commit", "-qm", "delete")
    assert run(repo, "r", "--freeze-glob", "**/f", "--freeze-glob", "dir/**/*.py")["held_frozen"][
        "r"
    ]["paths"] == ["dir/x/y/a.py", "f"]
    assert run(repo, "s", "--freeze-glob", "dir/", base="r")["held_frozen"]
    for pattern in (" f", "f ", "../f", "a/../b", "a\\b", "/f", "x\0", "x" * 4097):
        run(repo, "a", "--freeze-glob", pattern, code=1)
    for path in ("x\0", "x" * 4097):
        run(repo, "a", "--receipts-dir", path, code=1)
    for ref in ("--help", "HEAD^", "a..b", "@{1}", "a:b"):
        run(repo, "a", "--candidate", "z=" + ref, code=1)


def test_pinned_policy(repo: Path) -> None:
    path = repo.parent / "plan"
    args = ["verify-plan", "--repo", str(repo), "--plan", str(path)]
    flags = ["--freeze-glob", "f", "--freeze-glob", "d", "--allow-overlapping-files"]
    report = run(repo, "ad", *flags)
    assert train.main([*args, *flags, "--policy-digest", report["policy_digest"]]) == 0
    for mismatch in (
        ["--base", "d"],
        ["--freeze-glob", "f"],
        ["--allow-frozen-candidate", "a"],
        ["--receipt", "a=test"],
        ["--receipts-dir", "test"],
        ["--max-batch-size", "2"],
        ["--require-disjoint-files"],
        ["--policy-digest", "bad"],
    ):
        assert train.main([*args, *mismatch]) == 1
    report["policy"]["freeze_glob"].reverse()
    path.write_text(json.dumps(report))
    assert verify(repo) == 1
    report["policy"]["freeze_glob"].reverse()
    path.write_text(json.dumps(report).replace('"max_batch_size": 6', '"max_batch_size": 1e999'))
    assert verify(repo) == 1
    path.unlink()
    run(repo, "ad", "--allow-frozen-candidate", "a", *flags)
    assert train.main([*args, *flags]) == 1
    run(repo, "ad")
    assert train.main([*args, *flags]) == 1
    receipt = ["--receipt", "a=test"]
    run(repo, "ad", *receipt, "--receipts-dir", "unexpected")
    assert verify(repo) == 0
    assert train.main([*args, *receipt]) == 1


def test_advanced_pair(repo: Path) -> None:
    git(repo, "checkout", "-qb", "advanced", "a")
    git(repo, "revert", "--no-edit", "a")
    assert run(repo, "ac", base="advanced")["batches"] == [["a", "c"]]


def test_attrs(repo: Path) -> None:
    for name, rule in [("x", "-merge"), ("y", "merge=custom"), ("z", "binary")]:
        branch(repo, name, **{".gitattributes": f"f {rule}\n", "f": "1\n2\nX\n"})
        run(repo, "a", base=name, code=1)
        run(repo, name, base="a", code=1)
    branch(repo, "u", **{".gitattributes": "*.jpg binary\n"})
    assert run(repo, "a", base="u")["batches"]


@pytest.mark.parametrize("kind", ["blob", "link", "mode"])
def test_file_types(repo: Path, kind: str) -> None:
    for name in ("x", "y"):
        git(repo, "checkout", "-qb", name, "start")
        if kind == "blob":
            (repo / "blob").write_bytes(b"\0" + name.encode())
        elif kind == "link":
            (repo / "link").symlink_to(name)
        else:
            (repo / "mode").write_text("same")
            if name == "x":
                (repo / "mode").chmod(0o755)
        git(repo, "add", ".")
        git(repo, "commit", "-qm", name)
    assert run(repo, "xy", "--allow-overlapping-files")["pairwise"][0]["conflict"]


def test_source_only(repo: Path) -> None:
    import py_compile
    import shutil

    script = Path(train.__file__)
    source = repo.parent / "metal_receipt.py"
    shutil.copy(script, repo.parent / script.name)
    shutil.copy(script.with_name(source.name), source)
    dummy = repo.parent / "dummy.py"
    dummy.write_text('raise RuntimeError("unexpected cache")')
    py_compile.compile(
        str(dummy),
        cfile=importlib.util.cache_from_source(str(source)),
        invalidation_mode=py_compile.PycInvalidationMode.UNCHECKED_HASH,
        doraise=True,
    )
    subprocess.run([sys.executable, "-B", str(repo.parent / script.name), "--help"], check=True)


def test_timeout_child(repo: Path) -> None:
    import time

    with pytest.raises(TimeoutError):
        train.git(
            repo,
            "-c",
            "alias.waitchild=!sleep 60 & echo $! > child; exit 0",
            "waitchild",
            timeout=0.4,
        )
    status = Path("/proc") / (repo / "child").read_text().strip() / "stat"
    for _ in range(100):
        try:
            if status.read_text().split()[2] == "Z":
                return
        except (FileNotFoundError, ProcessLookupError):
            return
        time.sleep(0.01)
    pytest.fail("child still running")


@pytest.mark.parametrize("fail", [False, True])
def test_unread_plan(repo: Path, fail: bool) -> None:
    out = repo.parent / "plan"
    args = ["plan", "--repo", str(repo), "--base", "start", "--out", str(out), "--candidate"]
    assert train.main([*args, "a=a"]) == 0
    assert out.exists()
    if fail:
        assert train.main([*args, "b=missing"]) == 1
        assert not out.exists()
    else:
        assert train.main([*args, "b=b"]) == 0
        assert json.loads(out.read_bytes())["batches"] == [["b"]]


def test_combined_attributes(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    git(repo, "checkout", "start")
    (repo / "sub").mkdir()
    git(repo, "mv", "f", "sub/f")
    git(repo, "commit", "-qm", "nest")
    branch(repo, "x", **{".gitattributes": "[attr]foo -merge\n"})
    branch(repo, "y", **{"sub/.gitattributes": "f foo\n", "sub/f": "Y\n2\n3\n"})
    branch(repo, "z", **{"sub/f": "1\n2\nZ\n"})
    run(repo, "xyz", "--allow-overlapping-files", code=1)
    assert "unsupported .gitattributes merge rule" in capsys.readouterr().err


@pytest.mark.parametrize("move,edit", [("a", "b"), ("b", "a")])
def test_frozen_batch_rename(repo: Path, move: str, edit: str) -> None:
    git(repo, "checkout", "-B", move, "start")
    git(repo, "mv", "f", "frozen")
    git(repo, "commit", "-qm", "rename")
    flags = ["--allow-overlapping-files", "--allow-frozen-candidate", move]
    assert run(repo, move + edit, *flags)["batches"] == [["a", "b"]]
    assert run(repo, move + edit, *flags, "--freeze-glob", "frozen")["batches"] == [["a"], ["b"]]


@pytest.mark.parametrize("present", [False, True])
def test_failed_module_restore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, present: bool
) -> None:
    name = train.__name__ + "._metal_receipt"
    monkeypatch.setattr(train, "__file__", str(tmp_path / "train.py"))
    (tmp_path / "metal_receipt.py").write_text("raise SystemExit(1)")
    monkeypatch.delitem(sys.modules, name)
    if present:
        modules: dict[str, Any] = sys.modules
        modules[name] = None
    with pytest.raises(SystemExit):
        train.load_metal()
    assert (name in sys.modules) == present
    assert sys.modules.get(name) is None


class FakeGit:
    """Stands in for Popen: canned stdout and exit status over pipes, without a child."""

    pid = -1
    returncode: int | None = None

    def __init__(self, output: bytes, code: int) -> None:
        self.output = output
        self.code = code
        self.commands: list[list[str]] = []

    def __call__(self, cmd: list[str], **_: Any) -> "FakeGit":
        self.commands.append(cmd)
        self.returncode = None
        pipes: list[Any] = []
        for data in (self.output, b""):
            reader, writer = os.pipe()
            os.write(writer, data)
            os.close(writer)
            pipes.append(os.fdopen(reader, "rb"))
        self.stdout, self.stderr = pipes
        return self

    def __enter__(self) -> "FakeGit":
        return self

    def __exit__(self, *_: object) -> None:
        self.stdout.close()
        self.stderr.close()

    def waitpid(self, pid: int, options: int) -> tuple[int, int]:
        assert (pid, options) == (self.pid, os.WNOHANG)
        return pid, self.code << 8


def fake_git(
    monkeypatch: pytest.MonkeyPatch, disposition: object, output: bytes, code: int
) -> FakeGit:
    fake = FakeGit(output, code)

    def getsignal(signum: int) -> object:
        assert signum == signal.SIGCHLD
        return disposition

    def forbidden(*_: object) -> None:
        pytest.fail("changed a signal disposition or sent a signal")

    monkeypatch.setattr(train.subprocess, "Popen", fake)
    monkeypatch.setattr(train.signal, "getsignal", getsignal)
    monkeypatch.setattr(train.signal, "signal", forbidden)
    monkeypatch.setattr(train.os, "killpg", forbidden)
    monkeypatch.setattr(train.os, "waitpid", fake.waitpid)
    return fake


def simulation(tmp_path: Path) -> Any:
    sim = object.__new__(train.Simulation)
    sim.tmp = tmp_path
    sim.objects = str(tmp_path / "objects")
    return sim


@pytest.mark.parametrize(
    "disposition",
    [signal.SIG_IGN, None, signal.default_int_handler],
    ids=["ignored", "unknown", "custom"],
)
def test_nondefault_sigchld_refuses_before_launch(
    disposition: object,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake = fake_git(monkeypatch, disposition, b"a" * 40 + b"\n", 0)
    with pytest.raises(ValueError, match="SIGCHLD must be SIG_DFL"):
        simulation(tmp_path).merge("a", "b")
    args = ["plan", "--repo", str(tmp_path), "--base", "start", "--candidate", "a=a"]
    assert train.main(args) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "error: SIGCHLD must be SIG_DFL" in captured.err
    assert fake.commands == []


def test_real_sigchld_reaper_is_preserved() -> None:
    # Install a real reaper only in a separate interpreter, never in pytest.
    code = """
import os
import signal
from pathlib import Path
from scripts import swarm_merge_train as train

def reap(*_):
    try:
        while os.waitpid(-1, os.WNOHANG)[0]:
            pass
    except ChildProcessError:
        pass

signal.signal(signal.SIGCHLD, reap)
try:
    train.git(Path.cwd(), "--version")
except ValueError as exc:
    assert "SIGCHLD must be SIG_DFL" in str(exc)
else:
    raise AssertionError("Git ran with a custom child reaper")
assert signal.getsignal(signal.SIGCHLD) is reap
"""
    subprocess.run(
        [sys.executable, "-B", "-c", code],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
        timeout=10,
    )


def test_default_sigchld_reports_conflict(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = fake_git(monkeypatch, signal.SIG_DFL, b"a" * 40 + b"\n", 1)
    assert simulation(tmp_path).merge("a", "b") is None
    assert len(fake.commands) == 1
    assert "merge-tree" in fake.commands[0]
    with pytest.raises(ValueError, match="git merge-tree exited 1"):
        train.git(tmp_path, "merge-tree")


def lose_status(proc: subprocess.Popen[bytes]) -> None:
    """Discard the exit status, with SIGCHLD back at its old disposition on return."""
    previous = signal.signal(signal.SIGCHLD, signal.SIG_IGN)
    try:
        # Raises if the kernel reaped the child, returns if it had already exited.
        with suppress(ChildProcessError):
            os.waitpid(proc.pid, 0)
    finally:
        signal.signal(signal.SIGCHLD, previous)


@pytest.mark.parametrize("lose", [False, True], ids=["control", "lost"])
def test_transient_sigchld_ignore_never_hides_conflict(
    repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], lose: bool
) -> None:
    popen: Any = subprocess.Popen
    merges: list[subprocess.Popen[bytes]] = []

    def spawn(cmd: list[str], **kwargs: Any) -> Any:
        proc = popen(cmd, **kwargs)
        if "merge-tree" in cmd:
            merges.append(proc)
            # Lose only the a/c conflict. The base merges before it are clean.
            if lose and len(merges) == 3:
                lose_status(proc)
        return proc

    monkeypatch.setattr(train.subprocess, "Popen", spawn)
    if lose:
        run(repo, "ac", code=1)
        assert "error: git merge-tree exit status was lost" in capsys.readouterr().err
        assert len(merges) == 3
        assert merges[2].returncode == train.LOST_STATUS
    else:
        report = run(repo, "ac")
        assert report["pairwise"][0]["conflict"]
        assert report["batches"] == [["a"], ["c"]]
        assert merges[2].returncode == 1
    assert signal.getsignal(signal.SIGCHLD) is signal.SIG_DFL
    assert all(p.stdout and p.stdout.closed and p.stderr and p.stderr.closed for p in merges)


@pytest.mark.parametrize("lose", [False, True], ids=["control", "lost"])
@pytest.mark.parametrize("code", [0, 1])
def test_status_lost_between_polls(monkeypatch: pytest.MonkeyPatch, code: int, lose: bool) -> None:
    sleep = train.time.sleep
    polls: list[float] = []
    script = f"import sys; sys.stdin.read(); sys.exit({code})"
    with subprocess.Popen([sys.executable, "-B", "-c", script], stdin=subprocess.PIPE) as proc:

        def pause(delay: float) -> None:
            # The first poll saw a live child. Only now let it exit.
            if not polls:
                assert proc.stdin
                proc.stdin.close()
                if lose:
                    lose_status(proc)
            polls.append(delay)
            sleep(delay)

        monkeypatch.setattr(train.time, "sleep", pause)
        assert train.wait_status(proc, 10) == (None if lose else code)
    assert polls
    assert proc.returncode == (train.LOST_STATUS if lose else code)


def test_lost_status_is_never_waited_for_or_signaled_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    popen: Any = subprocess.Popen
    waitpid = os.waitpid
    spawned: list[weakref.ref[subprocess.Popen[bytes]]] = []
    waits: list[tuple[int, int]] = []
    pids: list[int] = []

    def record(pid: int, options: int) -> tuple[int, int]:
        waits.append((pid, options))
        return waitpid(pid, options)

    def forbidden(*_: object) -> None:
        pytest.fail("signaled a PID whose status was lost")

    def spawn(_: list[str], **kwargs: Any) -> Any:
        proc = popen([sys.executable, "-B", "-c", ""], **kwargs)
        lose_status(proc)
        spawned.append(weakref.ref(proc))
        pids.append(proc.pid)
        monkeypatch.setattr(train.os, "waitpid", record)
        return proc

    monkeypatch.setattr(train.subprocess, "Popen", spawn)
    monkeypatch.setattr(train.os, "killpg", forbidden)
    gc.collect()  # Leave no garbage from other tests to warn below.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match="git status exit status was lost"):
            train.git(tmp_path, "status")
        gc.collect()
        assert [ref() for ref in spawned] == [None]
    # Popen.__del__ warns before it polls, so no warning also means no wait there.
    assert [str(w.message) for w in caught if issubclass(w.category, ResourceWarning)] == []
    assert waits == [(pids[0], os.WNOHANG)]


@pytest.mark.parametrize("code", [0, 1, -signal.SIGKILL, None])
def test_wait_status_keeps_a_known_result(
    monkeypatch: pytest.MonkeyPatch, code: int | None
) -> None:
    def forbidden(*_: object) -> None:
        pytest.fail("waited again for a finished child")

    monkeypatch.setattr(train.os, "waitpid", forbidden)
    proc = SimpleNamespace(pid=-1, returncode=train.LOST_STATUS if code is None else code)
    assert train.wait_status(proc, 0) == code
    assert train.wait_status(proc, 0) == code


def test_signaled_child_is_an_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    script = "import os, signal; os.kill(os.getpid(), signal.SIGKILL)"
    popen: Any = subprocess.Popen
    spawned: list[subprocess.Popen[bytes]] = []

    def spawn(_: list[str], **kwargs: Any) -> Any:
        spawned.append(popen([sys.executable, "-B", "-c", script], **kwargs))
        return spawned[-1]

    monkeypatch.setattr(train.subprocess, "Popen", spawn)
    with pytest.raises(ValueError, match="git status exited -9"):
        train.git(tmp_path, "status", conflict=True)
    assert [proc.returncode for proc in spawned] == [-signal.SIGKILL]


def test_interrupt_after_reaping_sends_no_signal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wait_status = train.wait_status

    def interrupted(proc: subprocess.Popen[bytes], timeout: float) -> None:
        assert wait_status(proc, timeout) == 0
        raise KeyboardInterrupt

    def forbidden(*_: object) -> None:
        pytest.fail("signaled a reaped PID")

    monkeypatch.setattr(train, "wait_status", interrupted)
    monkeypatch.setattr(train.os, "killpg", forbidden)
    with pytest.raises(KeyboardInterrupt):
        train.git(tmp_path, "--version")


def test_interrupt_during_status_conversion_never_touches_reaped_pid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    popen: Any = subprocess.Popen
    waitpid = os.waitpid
    spawned: list[subprocess.Popen[bytes]] = []
    reaped: list[int] = []
    conversions: list[int] = []

    def record(pid: int, options: int) -> tuple[int, int]:
        assert not reaped, "waited again for a reaped PID"
        result = waitpid(pid, options)
        if result[0]:
            reaped.append(result[0])
        return result

    def interrupted(status: int) -> int:
        conversions.append(status)
        raise KeyboardInterrupt

    def forbidden(*_: object) -> None:
        pytest.fail("signaled a reaped PID")

    def spawn(_: list[str], **kwargs: Any) -> Any:
        spawned.append(popen([sys.executable, "-B", "-c", ""], **kwargs))
        monkeypatch.setattr(train.os, "waitpid", record)
        return spawned[-1]

    monkeypatch.setattr(train.subprocess, "Popen", spawn)
    monkeypatch.setattr(train.os, "waitstatus_to_exitcode", interrupted)
    monkeypatch.setattr(train.os, "killpg", forbidden)
    gc.collect()  # Leave no garbage from other tests to warn below.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(KeyboardInterrupt):
            train.git(tmp_path, "status")
        assert reaped == [proc.pid for proc in spawned]
        assert conversions == [0]
        assert [proc.returncode for proc in spawned] == [train.LOST_STATUS]
        ref = weakref.ref(spawned.pop())
        gc.collect()
        assert ref() is None
    assert [str(w.message) for w in caught if issubclass(w.category, ResourceWarning)] == []


def test_denied_kill_still_reaps_child(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # The child outlives the deadline, then exits by itself shortly after the denied kill.
    script = (
        "import os, time; os.close(1); os.close(2); os.read(0, 1); time.sleep(0.2); os._exit(7)"
    )
    popen: Any = subprocess.Popen
    spawned: list[subprocess.Popen[bytes]] = []
    kills: list[tuple[int, int]] = []

    def spawn(_: list[str], **kwargs: Any) -> Any:
        kwargs["stdin"] = subprocess.PIPE
        spawned.append(popen([sys.executable, "-B", "-c", script], **kwargs))
        return spawned[-1]

    def denied(pgid: int, signum: int) -> None:
        kills.append((pgid, signum))
        stdin = spawned[0].stdin
        assert stdin
        stdin.close()
        raise PermissionError  # Must not replace the timeout.

    monkeypatch.setattr(train.os, "killpg", denied)
    monkeypatch.setattr(train.subprocess, "Popen", spawn)
    with pytest.raises(subprocess.TimeoutExpired):
        train.git(tmp_path, "status", timeout=2)
    assert kills == [(spawned[0].pid, signal.SIGKILL)]
    # Its own exit code, not -SIGKILL: the cleanup wait reaped a child nobody killed.
    assert [proc.returncode for proc in spawned] == [7]


@pytest.mark.parametrize("error", [None, ProcessLookupError])
def test_wait_timeout_kills_child(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: type[OSError] | None
) -> None:
    # The child closes its pipes, so the deadline expires in the wait, not in the read loop.
    script = "import os, time; os.close(1); os.close(2); time.sleep(60)"
    popen: Any = subprocess.Popen
    killpg = os.killpg
    spawned: list[subprocess.Popen[bytes]] = []
    kills: list[tuple[int, int]] = []

    def spawn(_: list[str], **kwargs: Any) -> Any:
        spawned.append(popen([sys.executable, "-B", "-c", script], **kwargs))
        return spawned[-1]

    def kill(pgid: int, signum: int) -> None:
        kills.append((pgid, signum))
        killpg(pgid, signum)
        if error:
            raise error  # Must not replace the timeout.

    monkeypatch.setattr(train.os, "killpg", kill)
    monkeypatch.setattr(train.subprocess, "Popen", spawn)
    with pytest.raises(subprocess.TimeoutExpired):
        train.git(tmp_path, "status", timeout=2)
    assert kills == [(spawned[0].pid, signal.SIGKILL)]
    assert [proc.returncode for proc in spawned] == [-signal.SIGKILL]


def test_symmetric_base_conflict(repo: Path) -> None:
    git(repo, "checkout", "-qb", "z", "a")
    git(repo, "revert", "--no-edit", "a")
    git(repo, "branch", "-f", "b", "z")
    for names in ("bc", "cz"):
        report = run(repo, names, base="a")
        assert report["held_conflicts"] == ["c"]
        assert report["pairwise"][0]["conflict"]
