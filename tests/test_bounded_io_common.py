import errno
import os
import stat
from pathlib import Path
from unittest.mock import Mock

import pytest

from swarmlab.adapters import _eval_bounded as adapters
from swarmlab.common import bounded_io as io
from swarmlab.contracts import _bounded as contracts
from swarmlab.contracts.work_ticket import is_frozen_path
from swarmlab.dashboard import bounded_io as dashboard
from swarmlab.harness import _bounded as harness
from swarmlab.mcp import _mcp_bounded as mcp
from swarmlab.rlvr import _bounded as rlvr
from swarmlab.rsi import _bounded as rsi
from swarmlab.science import _science_bounded as science


def test_frozen() -> None:
    assert is_frozen_path("src/swarmlab/common/bounded_io.py")
    assert is_frozen_path("src/swarmlab/common/__init__.py")
    assert not is_frozen_path("src/swarmlab/commonplace/x.py")


def test_files(tmp_path: Path) -> None:
    p = tmp_path / "data"
    p.write_bytes(b"a\r\nb\r")
    assert io.read_regular_text(p, max_bytes=5) == "a\nb\n"
    assert io.read_regular_text(p, max_bytes=5, normalize_newlines=False) == "a\r\nb\r"
    with pytest.raises(io.FileSizeLimitError):
        io.read_regular_bytes(p, max_bytes=4)
    link = tmp_path / "link"
    link.symlink_to(p)
    with pytest.raises(OSError):
        io.read_regular_bytes(link, max_bytes=5)
    with pytest.raises(io.UnsafeFileError):
        io.atomic_write_bytes(link, b"x")
    (tmp_path / "alias").symlink_to(tmp_path)
    with pytest.raises(OSError):
        io.read_regular_bytes(tmp_path / "alias/data", max_bytes=5)
    os.mkfifo(tmp_path / "fifo")
    with pytest.raises(io.UnsafeFileError):
        io.read_regular_bytes(tmp_path / "fifo", max_bytes=1)
    with dashboard.open_directory(tmp_path) as fd:
        for name, code in [("data", errno.EFBIG), ("fifo", errno.EINVAL)]:
            with pytest.raises(OSError) as error:
                dashboard.read_at(fd, [name], 1)
            assert error.value.errno == code


def test_walk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with io.open_directory_walk(tmp_path, Path("a/b"), create=True):
        pass
    monkeypatch.setattr(os, "mkdir", Mock(side_effect=AssertionError))
    with io.open_directory_walk(tmp_path, Path("a/b"), create=True) as fd:
        assert os.fstat(fd).st_ino == (tmp_path / "a/b").stat().st_ino
        if hasattr(os, "O_PATH"):
            with pytest.raises(OSError):
                os.fsync(fd)
        io.sync_directory_fd(fd)


@pytest.mark.parametrize("durable", [False, True])
def test_modes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, durable: bool) -> None:
    sync = Mock()
    monkeypatch.setattr(os, "fsync", sync)
    p = tmp_path / "output"
    p.touch()
    p.chmod(0o640)
    io.atomic_write_bytes(p, b"a", durable=durable, mode=0o644)
    assert sync.call_count == (2 if durable else 0)
    assert p.stat().st_mode & 0o777 == 0o640
    rsi.publish(p, b"b")
    assert p.stat().st_mode & 0o777 == 0o644
    assert p.read_bytes() == b"b"


def test_late_winner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p = tmp_path / "out"

    def race(
        src: str, dst: str, *, src_dir_fd: int, dst_dir_fd: int, follow_symlinks: bool
    ) -> None:
        assert src_dir_fd == dst_dir_fd and not follow_symlinks
        assert (tmp_path / src).read_bytes() == b"complete"
        assert not p.exists() and dst == p.name
        p.write_bytes(b"winner")
        raise FileExistsError

    monkeypatch.setattr(os, "link", race)
    with pytest.raises(FileExistsError):
        io.atomic_write_bytes(p, b"complete", exclusive=True)
    assert list(tmp_path.iterdir()) == [p] and p.read_bytes() == b"winner"


def test_interrupt_after_link(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    link = os.link

    def interrupt(
        src: str, dst: str, *, src_dir_fd: int, dst_dir_fd: int, follow_symlinks: bool
    ) -> None:
        link(
            src, dst, src_dir_fd=src_dir_fd, dst_dir_fd=dst_dir_fd, follow_symlinks=follow_symlinks
        )
        raise KeyboardInterrupt

    monkeypatch.setattr(os, "link", interrupt)
    p = tmp_path / "out"
    with pytest.raises(KeyboardInterrupt):
        io.atomic_write_bytes(p, b"ok", exclusive=True)
    assert list(tmp_path.iterdir()) == [p] and p.read_bytes() == b"ok"


def test_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p = tmp_path / "out"
    io.atomic_write_bytes(p, b"first", exclusive=True)
    monkeypatch.setattr(os, "replace", Mock(side_effect=OSError))
    with pytest.raises(OSError):
        io.atomic_write_bytes(p, b"second")
    assert list(tmp_path.iterdir()) == [p] and p.read_bytes() == b"first"


@pytest.mark.parametrize("text", ["\0", "\ud800"])
def test_bad_text(text: str) -> None:
    with pytest.raises(ValueError):
        io.require_clean_text(text)
    with pytest.raises(ValueError):
        science.check_tree(text, nodes=1, size=10)


@pytest.mark.parametrize("source", ["NaN", "1e999", '{"a":1,"a":2}'])
def test_strict(source: str) -> None:
    with pytest.raises(ValueError):
        io.loads_strict_json(source)


def test_depth() -> None:
    raw = "[" * 10000 + "]" * 10000
    with pytest.raises(RecursionError):
        harness.loads(raw)
    with pytest.raises(io.JSONNestingError):
        io.loads_strict_json(raw)
    with pytest.raises(io.JSONNestingError):
        adapters.check_json_depth("]", max_depth=1)
    io.scan_json_shape('["[[[]"]', max_depth=1)
    with pytest.raises(io.JSONNestingError):
        io.scan_json_shape("[[]]", max_depth=1)
    with pytest.raises(io.JSONNestingError):
        io.check_json_tree([list[object]()], max_depth=1)
    io.check_json_tree([list[object]()], max_depth=1, depth_mode="all_nodes_zero_based")
    for limit in (16, 48):
        empty: object = []
        scalar: object = [0]
        for _ in range(limit):
            empty, scalar = [empty], [scalar]
        if limit == 16:
            science.check_tree(empty, nodes=100, size=10)
            with pytest.raises(ValueError):
                science.check_tree(scalar, nodes=100, size=10)
        else:
            mcp.validate_tree(empty)
            with pytest.raises(ValueError):
                mcp.validate_tree(scalar)


def test_operator_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    child = tmp_path / "child"
    child.mkdir()
    monkeypatch.chdir(child)
    p = Path("../out.jsonl")
    rlvr.write_file_atomic(p, b"ok")
    assert rlvr.read_bounded_bytes(p, max_bytes=2) == b"ok"
    with rlvr.open_bounded_regular_stream(p, max_bytes=2) as stream:
        assert stream.read() == b"ok"
    with pytest.raises(io.UnsafeFileError):
        io.atomic_write_bytes(p, b"bad")
    Path("alias").symlink_to(child)
    with pytest.raises((OSError, ValueError)):
        rlvr.write_file_atomic(Path("alias/../out.jsonl"), b"bad")
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    with pytest.raises(OSError):
        rlvr.read_bounded_bytes(child / p, max_bytes=2)


@pytest.mark.parametrize("code", [errno.EPERM, errno.EOPNOTSUPP, errno.ENOSYS])
def test_no_links(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: int) -> None:
    monkeypatch.setattr(os, "link", Mock(side_effect=OSError(code, "unsupported")))
    contracts.write_new(tmp_path / "a", b"a", durable=True)
    rlvr.write_new_file_nofollow(tmp_path, "b", b"b")
    with pytest.raises(FileExistsError):
        contracts.write_new(tmp_path / "a", b"x", durable=False)
    with pytest.raises(FileExistsError):
        rlvr.write_new_file_nofollow(tmp_path, "b", b"x")
    for name in ("a", "b"):
        assert (tmp_path / name).read_bytes() == name.encode()


def test_directory_alias(tmp_path: Path) -> None:
    alias = tmp_path / "alias"
    alias.symlink_to(tmp_path)
    contracts.write_new(alias / "data", b"ok", durable=False)
    (alias / "leaf").symlink_to(tmp_path / "data")
    with pytest.raises(FileExistsError):
        contracts.write_new(alias / "leaf", b"bad", durable=False)
    assert (tmp_path / "data").read_bytes() == b"ok"
    with pytest.raises(OSError):
        rlvr.write_new_file_nofollow(alias, "other", b"x")
    with (
        pytest.raises(io.UnsafeFileError),
        io.open_directory_nofollow(alias, symlink_error="value_error"),
    ):
        pass
    with pytest.raises(io.UnsafeFileError):
        io.atomic_write_bytes(alias / "other", b"x")
    with pytest.raises(NotADirectoryError):
        io.atomic_write_bytes(tmp_path / "data/other", b"x")


@pytest.mark.skipif(
    os.geteuid() == 0 or not hasattr(os, "O_PATH"), reason="requires unprivileged O_PATH"
)
def test_search_only(tmp_path: Path) -> None:
    p = tmp_path / "out"
    tmp_path.chmod(0o311)
    try:
        with pytest.raises(PermissionError):
            io.atomic_write_bytes(p, b"x", durable=True, best_effort_dir_sync=False)
        assert not p.exists()
        io.atomic_write_bytes(p, b"non-durable")
        io.atomic_write_bytes(p, b"ok", durable=True, best_effort_dir_sync=True)
        assert p.read_bytes() == b"ok"
    finally:
        tmp_path.chmod(0o700)


def test_post_commit_sync(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def sync(fd: int) -> None:
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            raise OSError(errno.EIO, "directory sync failed")

    monkeypatch.setattr(os, "fsync", sync)
    with io.open_directory_nofollow(tmp_path) as fd:
        harness.publish(fd, "a", b"ok")
    rlvr.write_file_atomic(tmp_path / "b", b"ok")
    with pytest.raises(OSError, match="directory sync failed"):
        rsi.publish(tmp_path / "c", b"ok")
    for name in ("a", "b", "c"):
        assert (tmp_path / name).read_bytes() == b"ok"


def test_json_limits() -> None:
    for encoding in ("utf-8-sig", "utf-16", "utf-32"):
        assert harness.loads("[1]".encode(encoding)) == [1]
    with pytest.raises(io.JSONNestingError):
        io.check_json_tree(1, max_depth=2, unwrap_node=lambda value: (True, value), max_nodes=6)
    with pytest.raises(io.BoundedIOError, match="node limit"):
        io.check_json_tree([[1] * 8] * 4, max_nodes=10)
    with pytest.raises(ValueError, match="max_bytes"):
        io.dumps_strict_json(float("nan"), max_bytes=0)
