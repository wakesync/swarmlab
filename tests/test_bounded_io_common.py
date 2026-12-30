import errno
import os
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


@pytest.mark.parametrize("package", ["contracts", "rlvr"])
def test_late_winner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, package: str) -> None:
    p = tmp_path / "out"

    def race(
        src: str, dst: str, *, src_dir_fd: int, dst_dir_fd: int, follow_symlinks: bool
    ) -> None:
        assert src_dir_fd == dst_dir_fd and not follow_symlinks
        assert (tmp_path / src).read_bytes() == b"complete"
        assert not p.exists() and dst == p.name
        p.write_bytes(b"winner")
        raise FileExistsError

    monkeypatch.setattr(io, "link", race)
    with pytest.raises(FileExistsError):
        if package == "contracts":
            contracts.write_new(p, b"complete", durable=False)
        else:
            rlvr.write_new_file_nofollow(tmp_path, p.name, b"complete")
    assert list(tmp_path.iterdir()) == [p] and p.read_bytes() == b"winner"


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
