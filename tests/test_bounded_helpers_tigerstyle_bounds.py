"""Compatibility of the sandbox, cluster and telemetry helpers built on ``common.bounded_io``."""

from __future__ import annotations

import errno
import os
import stat
from collections.abc import Callable, Iterator
from enum import StrEnum
from itertools import count
from pathlib import Path
from typing import Any

import pytest

from swarmlab.cluster import _ops_bounded as ops
from swarmlab.cluster import _ticket_bounded as ticket
from swarmlab.common import bounded_io as io
from swarmlab.contracts import _bounded as contracts
from swarmlab.contracts.work_ticket import FROZEN_PATHS, is_frozen_path
from swarmlab.sandbox import _bounded as sandbox
from swarmlab.sandbox.patch_guard import inspect_unified_diff
from swarmlab.telemetry import _support_bounded as support

type Write = Callable[[Path, bytes], object]
type Read = Callable[[Path, int], bytes]


def _ops_write(path: Path, data: bytes) -> object:
    return ops.write_file(path, data, max_bytes=64, what="test")


def _ticket_new(path: Path, data: bytes) -> object:
    return ticket.atomic_write_bytes(path, data, exclusive=True)


def _support_new(path: Path, data: bytes) -> object:
    with support.open_directory(path.parent, Path()) as parent:
        return support.write_new_at(parent, path.name, data, 0o600)


def _ops_read(path: Path, limit: int) -> bytes:
    return ops.read_file(path, max_bytes=limit, what="test")


def _ticket_read(path: Path, limit: int) -> bytes:
    return ticket.read_regular_bytes(path, max_bytes=limit)


def _support_read(path: Path, limit: int) -> bytes:
    root, relative = support.split_trusted(path)
    return support.read_file(root, relative, limit)


REPLACING: list[Write] = [_ops_write, ticket.atomic_write_bytes]
LINKING: list[Write] = [sandbox.publish, _ticket_new]
EXCLUSIVE: list[Write] = [*LINKING, _support_new]
READS: list[Read] = [sandbox.read, _ops_read, _ticket_read, _support_read]


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


@pytest.fixture
def search_only(tmp_path: Path) -> Iterator[Path]:
    folder = tmp_path / "search"
    folder.mkdir()
    folder.chmod(0o311)
    yield folder
    folder.chmod(0o755)


# Modes


@pytest.mark.parametrize("write", REPLACING)
def test_cluster_replacement_forces_a_private_mode(tmp_path: Path, write: Write) -> None:
    path = tmp_path / "f"
    path.write_bytes(b"old")
    path.chmod(0o644)
    write(path, b"new")
    assert path.read_bytes() == b"new" and _mode(path) == 0o600


def test_shared_default_preserves_the_old_mode(tmp_path: Path) -> None:
    path = tmp_path / "f"
    path.write_bytes(b"old")
    path.chmod(0o640)
    io.atomic_write_bytes(path, b"new")
    assert _mode(path) == 0o640


def test_new_file_modes_and_the_umask(tmp_path: Path) -> None:
    old = os.umask(0o077)
    try:
        sandbox.publish(tmp_path / "sandbox", b"", 0o755)
        ticket.atomic_write_bytes(tmp_path / "ticket", b"", mode=0o644)
        ops.write_file(tmp_path / "ops", b"", max_bytes=0, what="test", mode=0o644)
        with support.open_directory(tmp_path, Path()) as parent:
            support.write_new_at(parent, "support", b"", 0o644)
    finally:
        os.umask(old)
    # The first two set the exact mode. For the others the umask still applies.
    modes = {name: _mode(tmp_path / name) for name in ("sandbox", "ticket", "ops", "support")}
    assert modes == {"sandbox": 0o755, "ticket": 0o644, "ops": 0o600, "support": 0o600}


# Exclusive writes


@pytest.mark.parametrize("write", EXCLUSIVE)
def test_exclusive_write_never_replaces(tmp_path: Path, write: Write) -> None:
    (tmp_path / "file").write_bytes(b"old")
    (tmp_path / "dangling").symlink_to(tmp_path / "absent")
    for name in ("file", "dangling"):
        with pytest.raises(FileExistsError):
            write(tmp_path / name, b"new")
    assert (tmp_path / "file").read_bytes() == b"old"
    assert sorted(os.listdir(tmp_path)) == ["dangling", "file"]


@pytest.mark.parametrize("write", LINKING)
def test_late_winner_is_kept(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, write: Write) -> None:
    path, link = tmp_path / "f", os.link

    def race(src: str, dst: str, **kwargs: Any) -> None:
        assert (tmp_path / src).read_bytes() == b"loser"
        path.write_bytes(b"winner")
        link(src, dst, **kwargs)

    monkeypatch.setattr(os, "link", race)
    with pytest.raises(FileExistsError):
        write(path, b"loser")
    assert os.listdir(tmp_path) == ["f"] and path.read_bytes() == b"winner"


@pytest.mark.parametrize("write", LINKING)
@pytest.mark.parametrize("code", [errno.EPERM, errno.EOPNOTSUPP, errno.EXDEV])
def test_missing_hardlink_support_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, write: Write, code: int
) -> None:
    def refuse(*_args: object, **_kwargs: object) -> None:
        raise OSError(code, "no hardlinks")

    monkeypatch.setattr(os, "link", refuse)
    with pytest.raises(OSError) as error:
        write(tmp_path / "f", b"x")
    assert error.value.errno == code and not os.listdir(tmp_path)


def test_writers_without_hardlinks_do_not_need_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("hardlink")

    monkeypatch.setattr(os, "link", refuse)
    writers: list[Write] = [*REPLACING, _support_new]
    for index, write in enumerate(writers):
        write(tmp_path / str(index), b"x")
    assert len(os.listdir(tmp_path)) == len(writers)


# Cleanup and durability


def test_ticket_replacement_releases_staging_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    replace = os.replace
    reused: list[Path] = []

    def reuse(src: str, dst: str, **kwargs: Any) -> None:
        replace(src, dst, **kwargs)
        reused.append(tmp_path / src)
        reused[-1].write_bytes(b"other writer")

    monkeypatch.setattr(os, "replace", reuse)
    ticket.atomic_write_bytes(tmp_path / "target", b"new")
    assert reused[0].read_bytes() == b"other writer"


@pytest.mark.parametrize("write", LINKING)
def test_failed_cleanup_does_not_hide_the_outcome(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, write: Write
) -> None:
    def stuck(*_args: object, **_kwargs: object) -> None:
        raise OSError(errno.EIO, "unlink")

    def refuse(*_args: object, **_kwargs: object) -> None:
        raise OSError(errno.EPERM, "link")

    monkeypatch.setattr(os, "unlink", stuck)
    write(tmp_path / "f", b"x")
    assert (tmp_path / "f").read_bytes() == b"x"
    monkeypatch.setattr(os, "link", refuse)
    with pytest.raises(OSError, match="link") as error:
        write(tmp_path / "g", b"x")
    assert error.value.errno == errno.EPERM


def test_directory_sync_policies(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    code = errno.EIO
    synced: list[bool] = []

    def fsync(fd: int) -> None:
        synced.append(stat.S_ISDIR(os.fstat(fd).st_mode))
        if synced[-1]:
            raise OSError(code, "directory sync")

    monkeypatch.setattr(os, "fsync", fsync)
    sandbox.publish(tmp_path / "fast", b"x")
    assert not synced
    sandbox.publish(tmp_path / "sandbox", b"x", durable=True)
    _ops_write(tmp_path / "ops", b"x")
    assert synced == [False, True] * 2
    with pytest.raises(OSError, match="directory sync"):
        ticket.atomic_write_bytes(tmp_path / "ticket", b"x")
    with (
        io.open_directory_nofollow(tmp_path) as fd,
        pytest.raises(OSError, match="directory sync"),
    ):
        io.sync_directory_fd(fd, best_effort=True)
    code = errno.EINVAL
    ticket.atomic_write_bytes(tmp_path / "ticket", b"y")
    assert (tmp_path / "ticket").read_bytes() == b"y"


# Paths


@pytest.mark.parametrize("read", READS)
def test_reads_are_bounded_and_refuse_odd_files(tmp_path: Path, read: Read) -> None:
    (tmp_path / "f").write_bytes(b"1234")
    (tmp_path / "link").symlink_to(tmp_path / "f")
    os.mkfifo(tmp_path / "fifo")
    before = len(os.listdir("/proc/self/fd"))
    assert read(tmp_path / "f", 4) == b"1234"
    for name, limit in (("f", 3), ("fifo", 9)):
        with pytest.raises(ValueError):
            read(tmp_path / name, limit)
    with pytest.raises((OSError, ValueError)):
        read(tmp_path / "link", 9)
    assert len(os.listdir("/proc/self/fd")) == before


def test_symlinked_parents(tmp_path: Path) -> None:
    real, alias = tmp_path / "real", tmp_path / "alias"
    real.mkdir()
    alias.symlink_to(real)
    # The cluster readers and the ops writer accept an operator-chosen symlinked parent.
    _ops_write(alias / "f", b"x")
    assert _ops_read(alias / "f", 1) == _ticket_read(alias / "f", 1) == b"x"
    for read in (sandbox.read, _support_read):
        with pytest.raises((OSError, ValueError)):
            read(alias / "f", 1)
    refusing: list[Write] = [sandbox.publish, _ticket_new, ticket.atomic_write_bytes, _support_new]
    for write in refusing:
        with pytest.raises(OSError):
            write(alias / "g", b"x")
    assert os.listdir(real) == ["f"]


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory permissions")
def test_search_only_directories(search_only: Path) -> None:
    sandbox.publish(search_only / "f", b"x")
    for read in READS:
        assert read(search_only / "f", 1) == b"x"
    with pytest.raises(PermissionError):
        sandbox.publish(search_only / "g", b"x", durable=True)
    for write in REPLACING:
        with pytest.raises(PermissionError):
            write(search_only / "g", b"x")
    with pytest.raises(PermissionError):
        sandbox.entries(search_only)
    assert not (search_only / "g").exists()


def test_directory_scans_are_bounded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in "ab":
        (tmp_path / name).touch()
    monkeypatch.setattr(sandbox, "MAX_ENTRIES", 2)
    assert set(sandbox.entries(tmp_path)) == {tmp_path / "a", tmp_path / "b"}
    assert set(ticket.scan_directory_bounded(tmp_path, max_entries=2)) == {"a", "b"}
    monkeypatch.setattr(sandbox, "MAX_ENTRIES", 1)
    with pytest.raises(ValueError):
        sandbox.entries(tmp_path)
    with pytest.raises(ValueError, match="exceeds 1 entries"):
        ticket.scan_directory_bounded(tmp_path, max_entries=1)


def test_contract_write_reports_a_symlink_loop_as_oserror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def python_312(self: Path, strict: bool = False) -> Path:
        raise RuntimeError("Symlink loop")

    (tmp_path / "loop").symlink_to(tmp_path / "loop")
    for _ in range(2):
        with pytest.raises(OSError) as error:
            contracts.write_new(tmp_path / "loop" / "f", b"x", durable=False)
        assert error.value.errno == errno.ELOOP
        # Newer versions already raise OSError, so the second round imitates the old one.
        monkeypatch.setattr(Path, "resolve", python_312)


def test_stable_read_compares_the_modification_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, read, ticks = tmp_path / "f", os.read, count(1)
    path.write_bytes(b"12")

    def touch(fd: int, size: int) -> bytes:
        block = read(fd, size)
        os.utime(path, ns=(0, next(ticks) * 10**9))
        return block

    with support.open_directory(tmp_path, Path()) as parent:
        monkeypatch.setattr(os, "read", touch)
        assert support.read_at(parent, "f", 2) == b"12"
        with pytest.raises(support.UnstableFileError, match="artifact changed while reading"):
            support.read_at(parent, "f", 2, stable=True)
        with pytest.raises(support.UnsafeFileError, match="artifact byte budget exceeded"):
            support.read_at(parent, "f", 1)
    assert support.UnstableFileError is io.UnstableFileError
    assert support.UnsafeFileError is io.UnsafeFileError


def test_support_read_file_wraps_oserror(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="missing or inaccessible"):
        support.read_file(tmp_path, Path("absent"), 1)
    with (
        support.open_directory(tmp_path, Path()) as parent,
        pytest.raises(FileNotFoundError),
    ):
        support.read_at(parent, "absent", 1)


# JSON and values


def test_sandbox_json_depth_cannot_go_negative() -> None:
    depth = sandbox.MAX_JSON_DEPTH
    # Unmatched closers used to buy extra depth and reach the recursive decoder.
    for text in ("]", "}", "]" * depth + "[" * (2 * depth)):
        with pytest.raises(io.JSONNestingError):
            sandbox.loads(text)
    assert sandbox.loads('"]]}"') == "]]}"
    assert sandbox.loads(b'{"a": [1, 2.5]}') == {"a": [1, 2.5]}


def test_ops_json_accepts_only_utf8() -> None:
    # Untyped, because a bytearray is not declared but has always worked.
    good: Any = bytearray(b"[1]")
    assert ops.loads_json(good) == [1]
    bad: list[Any] = ["[1]".encode("utf-16"), bytearray("[1]".encode("utf-16"))]
    for raw in bad:
        with pytest.raises(ValueError):
            ops.loads_json(raw)


def test_sandbox_json_byte_limit_counts_utf8(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sandbox, "MAX_JSON_BYTES", 4)
    assert sandbox.loads('"\u00e9"') == "\u00e9"
    for text in ('"\u00e9a"', '"\u00e9a"'.encode()):
        with pytest.raises(ValueError):
            sandbox.loads(text)


@pytest.mark.parametrize("load", [sandbox.loads, ticket.strict_json_loads])
def test_lone_surrogates_keep_their_exception(load: Callable[[str], object]) -> None:
    with pytest.raises(UnicodeEncodeError):
        load('"\ud800"')


def test_tree_depth_modes_differ_only_for_empty_containers() -> None:
    empty: list[Any] = [[]]
    support.check_tree(empty, depth=1, nodes=2, chars=0)
    with pytest.raises(ValueError, match="nesting depth"):
        support.check_tree([[0]], depth=1, nodes=9, chars=0)
    with pytest.raises(ValueError, match="nesting depth"):
        ops.check_tree(empty, max_depth=1)
    with pytest.raises(ValueError, match="nesting depth exceeds 1"):
        ticket.check_json_depth(empty, 1)


def test_tree_node_limits_keep_their_meaning() -> None:
    # Telemetry counts the root, the ops helper does not.
    support.check_tree([1, 2], depth=1, nodes=3, chars=0)
    with pytest.raises(ValueError, match="element limit"):
        support.check_tree([1, 2], depth=1, nodes=2, chars=0)
    ops.check_tree([[1], 2], max_nodes=3)
    with pytest.raises(ValueError, match="too many values"):
        ops.check_tree([[1], 2], max_nodes=2)
    with pytest.raises(ValueError, match="non-finite"):
        ops.check_tree([float("inf")])


def test_ticket_text_accepts_string_subclasses() -> None:
    class Kind(StrEnum):
        A = "a\0"

    assert ticket.sanitize_bounded_text(Kind.A, "kind", max_bytes=5) == "a\\x00"
    with pytest.raises(ValueError, match="NUL"):
        ticket.require_bounded_str(Kind.A, "kind", max_bytes=5)
    with pytest.raises(ValueError, match="must be a string"):
        ticket.sanitize_bounded_text(1, "kind", max_bytes=5)


def test_jsonl_line_limit_includes_the_newline(tmp_path: Path) -> None:
    path = tmp_path / "rows"
    path.write_bytes(b"123\n")
    assert ticket.read_jsonl_bounded(path, max_line_bytes=4) == [123]
    with pytest.raises(ValueError, match="line exceeds"):
        ticket.read_jsonl_bounded(path, max_line_bytes=3)


# Frozen paths


@pytest.mark.parametrize(
    "path",
    [
        "src/swarmlab/common/bounded_io.py",
        "src/swarmlab/sandbox/_bounded.py",
        "src/swarmlab/cluster/_ticket_bounded.py",
        "src/swarmlab/telemetry/_support_bounded.py",
    ],
)
def test_helpers_of_frozen_modules_are_frozen(path: str) -> None:
    assert is_frozen_path(path)
    patch = f"diff --git a/{path} b/{path}\n--- a/{path}\n+++ b/{path}\n@@ -1 +1 @@\n-old\n+new\n"
    result = inspect_unified_diff(patch, (path,), FROZEN_PATHS)
    assert not result.ok and result.reason == "frozen path"
