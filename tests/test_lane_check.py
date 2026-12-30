"""scripts/lane_check.py runs every check, fails closed and leaves nothing behind."""

from __future__ import annotations

import importlib.util
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

import swarmlab

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "lane_check.py"
STEPS = [
    "shadow-stack hygiene",
    "shadow-stack drift",
    "python -B scripts/check_spec_drift.py",
    "python -B scripts/arch_lint.py",
    "ruff check --no-cache a.py",
    "ruff format --check --no-cache a.py",
    "pyright --pythonpath {venv}/python a.py",
    "python -B -m pytest -q -o pythonpath=src -p no:cacheprovider test_a.py::test_x",
]
ARGS = ["--files", "a.py", "notes.md", "--tests", "test_a.py::test_x"]


def _load() -> Any:
    spec = importlib.util.spec_from_file_location("lane_check", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # dataclasses looks the module up by name.
    sys.modules["lane_check"] = module
    spec.loader.exec_module(module)
    return module


lane_check = _load()


class Lane:
    """A fake checkout whose tools log how they were called."""

    def __init__(self, base: Path) -> None:
        self.root = base / "repo"
        self.venv = base / "venv"
        self.log = base / "log"
        self.storage = base / "storage"
        self.root.mkdir()
        self.venv.mkdir()
        for name in ("a.py", "test_a.py", "notes.md"):
            (self.root / name).touch()
        for name in ("python", "ruff", "pyright", "shadow-stack"):
            self.tool(name)

    def tool(self, name: str, then: str = "") -> None:
        path = self.venv / name
        path.write_text(
            "#!/bin/sh\n"
            f'echo "{name} $*" >> "{self.log}"\n'
            f'echo "$PYTHONDONTWRITEBYTECODE $HYPOTHESIS_STORAGE_DIRECTORY" >> "{self.storage}"\n'
            f'[ -d "$HYPOTHESIS_STORAGE_DIRECTORY" ] || exit 9\n'
            f'touch "$HYPOTHESIS_STORAGE_DIRECTORY/example"\n{then}\n'
        )
        path.chmod(0o755)

    def run(self, *args: str) -> int:
        return lane_check.main(["--venv", str(self.venv), *args], root=self.root)

    def calls(self) -> list[str]:
        return self.log.read_text().splitlines()


@pytest.fixture
def lane(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Lane:
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    return Lane(tmp_path)


def test_pytest_imports_this_checkout() -> None:
    """An editable install of another checkout must not shadow this worktree's src/."""
    assert Path(swarmlab.__file__).resolve().is_relative_to(ROOT / "src")


def test_runs_every_step_in_order_and_cleans_up(
    lane: Lane, capsys: pytest.CaptureFixture[str]
) -> None:
    before = signal.getsignal(signal.SIGTERM)
    assert lane.run(*ARGS) == 0
    assert lane.calls() == [step.format(venv=lane.venv) for step in STEPS]
    assert "lane check: PASSED" in capsys.readouterr().out
    assert signal.getsignal(signal.SIGTERM) == before

    (seen,) = set(lane.storage.read_text().splitlines())
    flag, storage = seen.split(" ", 1)
    assert flag == "1"
    assert not Path(storage).exists()
    assert not Path(storage).is_relative_to(lane.root)
    assert sorted(p.name for p in lane.root.iterdir()) == ["a.py", "notes.md", "test_a.py"]


def test_defaults_check_everything_but_run_no_tests(
    lane: Lane, capsys: pytest.CaptureFixture[str]
) -> None:
    assert lane.run("--skip-shadow-stack") == 0
    assert lane.calls() == [
        "python -B scripts/check_spec_drift.py",
        "python -B scripts/arch_lint.py",
        "ruff check --no-cache .",
        "ruff format --check --no-cache .",
        f"pyright --pythonpath {lane.venv}/python",
    ]
    out = capsys.readouterr().out
    assert out.count("SKIPPED (--skip-shadow-stack)") == 2
    assert "SKIPPED (no --tests)" in out


def test_other_file_types_never_widen_the_check(lane: Lane) -> None:
    assert lane.run("--skip-shadow-stack", "--files", "notes.md") == 0
    assert not [call for call in lane.calls() if call.startswith(("ruff", "pyright"))]


def test_missing_shadow_stack_is_reported_as_skipped(
    lane: Lane, capsys: pytest.CaptureFixture[str]
) -> None:
    (lane.venv / "shadow-stack").unlink()
    assert lane.run() == 0
    assert capsys.readouterr().out.count("SKIPPED (shadow-stack not found)") == 2


@pytest.mark.parametrize("name", ["python", "ruff", "pyright", "shadow-stack"])
def test_any_failure_fails_the_run_but_later_steps_still_run(
    lane: Lane, capsys: pytest.CaptureFixture[str], name: str
) -> None:
    lane.tool(name, "exit 3")
    assert lane.run(*ARGS) == 1
    assert len(lane.calls()) == len(STEPS)
    out = capsys.readouterr().out
    assert "FAILED (exit 3)" in out and "lane check: FAILED" in out


def test_missing_tool_fails(lane: Lane, capsys: pytest.CaptureFixture[str]) -> None:
    (lane.venv / "pyright").unlink()
    assert lane.run(*ARGS) == 1
    assert "FAILED (cannot start" in capsys.readouterr().out


def test_timeout_fails_and_kills_descendants(
    lane: Lane,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pid_file = tmp_path / "pid"
    lane.tool("pyright", f'sleep 60 &\necho $! > "{pid_file}"\nwait')
    monkeypatch.setattr(lane_check, "PYRIGHT_TIMEOUT_SECONDS", 1.0)
    assert lane.run(*ARGS) == 1
    assert "FAILED (timed out after 1s)" in capsys.readouterr().out
    _assert_gone(int(pid_file.read_text()))


def _assert_gone(pid: int) -> None:
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        # A container without an init process may never reap the killed orphan.
        stat = Path(f"/proc/{pid}/stat")
        if stat.exists() and ") Z " in stat.read_text():
            return
        time.sleep(0.02)
    pytest.fail(f"process {pid} is still running")


def test_sigterm_still_cleans_up(lane: Lane, tmp_path: Path) -> None:
    pid_file = tmp_path / "pid"
    lane.tool("ruff", f'echo $$ > "{pid_file}.new"\nmv "{pid_file}.new" "{pid_file}"\nsleep 60')
    # The real script and root: only the tools are fake.
    proc = subprocess.Popen(
        [sys.executable, "-B", str(SCRIPT), "--venv", str(lane.venv), "--skip-shadow-stack"],
        stdout=subprocess.DEVNULL,
    )
    try:
        deadline = time.monotonic() + 30
        while not pid_file.exists():
            assert proc.poll() is None and time.monotonic() < deadline
            time.sleep(0.02)
        proc.terminate()
        assert proc.wait(timeout=30) == 128 + signal.SIGTERM
    finally:
        proc.kill()
        proc.wait()
    _assert_gone(int(pid_file.read_text()))
    storage = lane.storage.read_text().splitlines()[0].split(" ", 1)[1]
    assert not Path(storage).exists()


@pytest.mark.parametrize(
    "args",
    [["--files", "gone.py"], ["--tests", "gone.py::test_x"], ["--files"], ["--venv", "gone"]],
)
def test_bad_arguments_are_rejected_before_anything_runs(lane: Lane, args: list[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        lane.run(*args)
    assert exc.value.code == 2
    assert not lane.log.exists()


def test_worktree_falls_back_to_the_main_checkouts_environment(tmp_path: Path) -> None:
    main, worktree = tmp_path / "main", tmp_path / "worktree"
    git = ["git", "-C", str(main), "-c", "user.name=t", "-c", "user.email=t@example.com"]
    subprocess.run(["git", "init", "-q", str(main)], check=True)
    subprocess.run([*git, "commit", "-q", "--allow-empty", "-m", "x"], check=True)
    subprocess.run([*git, "worktree", "add", "-q", str(worktree)], check=True, capture_output=True)
    assert lane_check._default_venv(worktree) == main.resolve() / ".venv" / "bin"
    (worktree / ".venv" / "bin").mkdir(parents=True)
    assert lane_check._default_venv(worktree) == worktree / ".venv" / "bin"
