"""Harness input and resource boundaries."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from swarmlab.harness import reasoning, reference_bench, stale_patch, turn0_brief
from swarmlab.harness._bounded import GUEST_IO, loads
from swarmlab.harness.freehand import ProgressNotebook


@pytest.mark.parametrize("bad", ["NaN", "Infinity", "-Infinity", "1e999", '{"a":0,"a":1}'])
def test_strict_nested_json(bad: str) -> None:
    with pytest.raises(ValueError):
        loads('{"rows":[' + bad + "]}")
    assert loads('{"median_s":1.2e-5}') == {"median_s": 0.000012}


def test_journal(tmp_path: Path) -> None:
    path = tmp_path / "log"
    path.write_text(
        '{"status":"fail","reason":"bad","reason":"duplicate"}\n{"status":"fail","reason":"real"}\n{"status":"fail","reason":"unfinished"}'
    )
    result = turn0_brief.extract_dead_ends(path)
    assert result.lines == ("1x Do not repeat: `real`",)
    assert len(result.warnings) == 2


def test_invalid_files_close(tmp_path: Path) -> None:
    fifo = tmp_path / "fifo"
    os.mkfifo(fifo)
    link = tmp_path / "link"
    link.symlink_to(fifo)
    directory = tmp_path / "directory"
    directory.mkdir()
    large = tmp_path / "large"
    large.write_bytes(b"x" * 65537)
    count = len(os.listdir("/proc/self/fd"))
    for path in (fifo, link, directory, large):
        for _ in range(5):
            with pytest.raises((ValueError, OSError)):
                ProgressNotebook(tmp_path, path.name)
            turn0_brief.extract_dead_ends(path)
    assert len(os.listdir("/proc/self/fd")) == count


def test_publish_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    book = ProgressNotebook(tmp_path)
    book.write("committed")
    path = tmp_path / "progress.txt"
    assert path.stat().st_mode & 0o777 == 0o644

    def fail(fd: int) -> None:
        raise OSError("disk error")

    monkeypatch.setattr(os, "fsync", fail)
    with pytest.raises(OSError):
        book.write("pending")
    assert book.read() == "committed" and list(tmp_path.iterdir()) == [path]


def test_limits(tmp_path: Path) -> None:
    for n in (True, 10000000):
        with pytest.raises(ValueError):
            reference_bench.bench_command("a" * 40, 1, n)
        with pytest.raises(ValueError):
            turn0_brief.summarize_workspace_map(tmp_path, max_files=n)
    with pytest.raises(ValueError):
        stale_patch.command("a" * 40, None, "x" * 70000, "", None)
    with pytest.raises(ValueError):
        reasoning.parse_message({"content": ["x"] * 9000}, ())
    assert reasoning.parse_message({"content": [{"type": "text", "text": "done"}]}, ()) == (
        "done",
        None,
    )


def test_guest_capture() -> None:
    script = (
        GUEST_IO
        + """\nimport sys
before=len(os.listdir('/proc/self/fd'))
assert bounded_run(['cat'],input='x'*100000).stdout=='x'*100000
try:
    bounded_run([sys.executable,'-c','import sys;sys.stderr.write("x"*5000000)'])
except ValueError:
    pass
else:
    raise AssertionError('oversized stderr accepted')
assert len(os.listdir('/proc/self/fd'))==before
try:
    os.waitpid(-1,os.WNOHANG)
except ChildProcessError:
    pass
else:
    raise AssertionError('child not reaped')
"""
    )
    subprocess.run([sys.executable, "-IB", "-c", script], check=True, timeout=10)
