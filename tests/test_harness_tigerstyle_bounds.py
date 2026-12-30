"""Harness input and resource boundaries."""

import ast
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from swarmlab.harness import reasoning, referee_adapter, reference_bench, stale_patch, turn0_brief
from swarmlab.harness._bounded import GUEST_IO, loads, publish
from swarmlab.harness.freehand import ProgressNotebook
from swarmlab.harness.live_agent import OpenAICompatibleLLMClient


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
    synced: list[bool] = []
    sync = os.fsync

    def record(fd: int) -> None:
        synced.append(stat.S_ISDIR(os.fstat(fd).st_mode))
        sync(fd)

    monkeypatch.setattr(os, "fsync", record)
    book = ProgressNotebook(tmp_path)
    book.write("committed")
    assert synced[-2:] == [False, True]
    path = tmp_path / "progress.txt"
    assert path.stat().st_mode & 0o777 == 0o600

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
import tempfile, pathlib
with tempfile.TemporaryDirectory() as d:
    path=pathlib.Path(d)/"script"
    path.touch(0o755)
    path.chmod(0o755)
    path.write_bytes(b'one\\r\\ntwo\\rthree')
    assert read_file(path) == 'one\\ntwo\\nthree'
    write_file(path,"updated")
    assert path.stat().st_mode & 0o777 == 0o755
p=bounded_run([sys.executable,"-c","import os,sys;os.close(0);print(42);sys.exit(7)"],input="x"*4000000,check=False,timeout=5)
assert p.returncode==7 and p.stdout.strip()=="42"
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


def test_optional_metadata(tmp_path: Path) -> None:
    deep: object = "thought"
    for _ in range(14):
        deep = [deep]
    for value in (deep, ["x"] * 9000, "x" * 4194305):
        assert reasoning.parse_message({"content": "answer", "reasoning_details": value}, ()) == (
            "answer",
            None,
        )
    with pytest.raises(OSError):
        stale_patch.archive(tmp_path, "HEAD", None, "x" * 4194305)
    for base in ("-flag", "bad ref", "bad\0ref", "a..b", "HEAD:foo", "a\nb"):
        with pytest.raises(ValueError):
            stale_patch.command(base, None, "", "", None)
    parse = referee_adapter._parse_bench_output
    assert parse("compiler: fn main() {\ndelta_pct 10", fallback_baseline=10) == (11, 10)
    assert parse('{"a":NaN}\ndelta_pct 10', fallback_baseline=10) is None


def test_abandoned_sweep(tmp_path: Path) -> None:
    for i in range(16385):
        (tmp_path / str(i)).touch()
    prefix = "reference-bench-run-"
    deep, denied, stale = (tmp_path / (prefix + s) for s in ("deep", "denied", "stale"))
    deep.joinpath(*(["d"] * 34)).mkdir(parents=True)
    denied.mkdir()
    stale.mkdir()
    guest = ast.parse(reference_bench._GUEST)
    functions = "\n".join(
        ast.unparse(node)
        for node in guest.body
        if isinstance(node, ast.FunctionDef)
        and node.name in {"entries", "make_writable", "sweep_abandoned"}
    )
    script = (
        functions
        + """
import os, pathlib, shutil, sys
base=pathlib.Path(sys.argv[1])/'cache'
RUN='reference-bench-run-'
scan=os.scandir
def guarded(path):
    if path == base.parent/(RUN+'denied'): raise PermissionError
    return scan(path)
os.scandir=guarded
sweep_abandoned()
"""
    )
    subprocess.run([sys.executable, "-IB", "-c", script, tmp_path], check=True, timeout=10)
    assert deep.exists() and denied.exists() and not stale.exists()


def test_completion_keeps_answer_after_excess_thinking() -> None:
    client = OpenAICompatibleLLMClient.local_gateway("test")
    blocks = [{"type": "thinking", "thinking": "x"}] * 8193
    blocks.append({"type": "text", "text": "answer"})
    result = client._parse_completion({"choices": [{"message": {"content": blocks}}]}, 0)
    assert result.content == "answer"
    assert result.reasoning_content is None


def test_completion_accepts_large_visible_answer() -> None:
    client = OpenAICompatibleLLMClient.local_gateway("test")
    answer = "x" * (5 * 1024 * 1024)
    result = client._parse_completion({"choices": [{"message": {"content": answer}}]}, 0)
    assert result.content == answer


def test_move_aside_oversized_checkout(tmp_path: Path) -> None:
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    (tmp_path / "stale").mkdir()
    for i in range(16385):
        (checkout / str(i)).touch()
    functions = "\n".join(
        ast.unparse(node)
        for node in ast.parse(reference_bench._GUEST).body
        if isinstance(node, ast.FunctionDef)
        and node.name in {"entries", "make_writable", "move_aside"}
    )
    script = (
        functions
        + "\nimport os, pathlib\nmove_aside(pathlib.Path('checkout'), pathlib.Path('stale'))"
    )
    subprocess.run([sys.executable, "-IB", "-c", script], cwd=tmp_path, check=True, timeout=10)
    assert not checkout.exists()
    assert (tmp_path / "stale" / "checkout" / "16384").exists()


def test_publish_private(tmp_path: Path) -> None:
    fd = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        old = os.umask(0o077)
        try:
            publish(fd, "private", b"old", durable=False)
        finally:
            os.umask(old)
        assert stat.S_IMODE((tmp_path / "private").stat().st_mode) == 0o600
        publish(fd, "private", b"new")
        assert stat.S_IMODE((tmp_path / "private").stat().st_mode) == 0o600
    finally:
        os.close(fd)


def test_archive_temp_prefix(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    alias = tmp_path / "alias"
    alias.symlink_to(tmp_path, target_is_directory=True)
    monkeypatch.setenv("TMPDIR", str(alias))
    stale_patch.archive(alias, "HEAD", None, "patch")
    assert len(list((tmp_path / "submitted-patches").iterdir())) == 1
    with pytest.raises(OSError):
        stale_patch.archive(alias / "alias", "HEAD", None, "patch")


def test_cli_resolves_operator_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    alias = tmp_path / "link"
    alias.symlink_to(tmp_path, target_is_directory=True)

    def capture(
        config: turn0_brief.Turn0BriefConfig, *, json_budget: bool
    ) -> turn0_brief.Turn0Brief:
        assert config.workspace == tmp_path
        assert config.journal == tmp_path / "journal"
        assert config.ledger_db == tmp_path / "ledger-db"
        assert config.hotspots == tmp_path / "hotspots"
        return turn0_brief.Turn0Brief("ok")

    monkeypatch.setattr(turn0_brief, "build_turn0_brief", capture)
    args = ["--workspace", str(alias)]
    for option in ("journal", "ledger-db", "hotspots"):
        args.extend(["--" + option, str(alias / option)])
    assert turn0_brief.main(args) == 0


def test_archive_missing_temp_and_traversal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "missing"
    monkeypatch.setenv("TMPDIR", str(root))
    stale_patch.archive(root, "HEAD", None, "patch")
    assert (root / "submitted-patches").is_dir()
    with pytest.raises(OSError, match="traversal"):
        stale_patch.archive(root / "..", "HEAD", None, "patch")


def test_cli_journal_leaf_link(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    alias = tmp_path / "alias"
    alias.symlink_to(tmp_path, target_is_directory=True)
    journal = tmp_path / "journal"
    journal.write_text('{"status":"fail","reason":"unique_reason"}\n')
    args = ["--workspace", str(alias), "--journal"]
    assert turn0_brief.main([*args, str(alias / "journal")]) == 0
    assert "unique_reason" in capsys.readouterr().out
    (tmp_path / "leaf").symlink_to(journal)
    assert turn0_brief.main([*args, str(alias / "leaf")]) == 0
    output = capsys.readouterr().out
    assert "unique_reason" not in output
    assert "Journal: unreadable" in output
