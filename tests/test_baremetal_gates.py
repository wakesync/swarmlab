"""Exercise release policy without invoking any integration tests."""

import importlib.util
import json
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Protocol, cast
from unittest.mock import patch

import pytest


class Runner(Protocol):
    ROOT: Path
    SUITES: dict[str, tuple[str, ...]]
    TIMEOUT: int

    def main(self, argv: list[str]) -> int: ...
    def parse_report(self, path: Path) -> dict[str, int]: ...


def load_runner() -> Runner:
    path = Path(__file__).resolve().parents[1] / "scripts/run_baremetal_gates.py"
    spec = importlib.util.spec_from_file_location("run_baremetal_gates", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return cast(Runner, module)


gates = load_runner()


def test_catalog() -> None:
    assert gates.SUITES == {
        "kvm": (
            "tests/test_firecracker_cluster.py",
            "tests/test_openswarm_runner.py",
            "tests/test_run1_staging.py",
        ),
        "hibernation": ("tests/test_hibernation_guest_helper.py",),
        "network": ("tests/test_network_pep.py", "tests/test_authz_dns_pep.py"),
        "fp2-mirror": ("tests/test_fp2_packs.py", "tests/test_flashprove_mirror.py"),
        "noble": ("tests/test_public_witness_receipt.py",),
    }
    for files in gates.SUITES.values():
        assert files
        for file in files:
            assert file.startswith("tests/test_") and (gates.ROOT / file).is_file()


@pytest.mark.parametrize("mode", ["--list", "--dry-run"])
def test_preview(mode: str, capsys: pytest.CaptureFixture[str]) -> None:
    with patch.object(subprocess, "Popen") as run:
        assert gates.main([mode]) == 0
        assert "tests/test_network_pep.py" in capsys.readouterr().out
        assert gates.main([mode, "noble", "--json"]) == 0
        assert json.loads(capsys.readouterr().out) == {
            "mode": mode[2:],
            "suites": {"noble": list(gates.SUITES["noble"])},
        }
        run.assert_not_called()


@pytest.mark.parametrize(
    ("argv", "message"),
    [([], "select a suite or all"), (["all", "bogus"], "unknown suite; use --list")],
)
def test_preflight(argv: list[str], message: str, capsys: pytest.CaptureFixture[str]) -> None:
    with patch.object(subprocess, "Popen") as run, pytest.raises(SystemExit) as exc:
        gates.main(argv)
    assert exc.value.code == 2
    assert message in capsys.readouterr().err
    run.assert_not_called()


def test_missing_file(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setitem(gates.SUITES, "noble", ("tests/missing.py",))
    with patch.object(subprocess, "Popen") as run, pytest.raises(SystemExit) as exc:
        gates.main(["kvm", "noble"])
    assert exc.value.code == 2
    assert "missing test file: tests/missing.py" in capsys.readouterr().err
    run.assert_not_called()


def report(outcome: str) -> str:
    case = "" if outcome == "empty" else f"<testcase>{outcome}</testcase>"
    return (
        f'<testsuites><testsuite tests="{int(bool(case))}" failures="{int(outcome == "<failure/>")}" '
        f'skipped="{int(outcome == "<skipped/>")}" errors="{int(outcome == "<error/>")}">'
        f"{case}</testsuite></testsuites>"
    )


@pytest.mark.parametrize(
    ("outcome", "code", "field", "expected"),
    [
        ("", 0, "passed", 0),
        ("", 3, "passed", 1),
        ("<skipped/>", 0, "skipped", 1),
        ("<failure/>", 0, "failed", 1),
        ("<error/>", 0, "errors", 1),
        ("empty", 0, "tests", 1),
    ],
)
def test_policy(
    outcome: str, code: int, field: str, expected: int, capsys: pytest.CaptureFixture[str]
) -> None:
    def fake(cmd: list[str], **kwargs: object) -> object:
        assert kwargs["start_new_session"] is True
        assert kwargs["stdout"] is sys.stderr
        env = cast(dict[str, str], kwargs["env"])
        assert env["PYTEST_ADDOPTS"] == ""
        assert env["PYTHONDONTWRITEBYTECODE"] == "1"
        assert cmd[:6] == [sys.executable, "-B", "-m", "pytest", "-p", "no:cacheprovider"]
        assert kwargs["cwd"] == gates.ROOT
        assert cmd[-1] == gates.SUITES["noble"][0]
        Path(cmd[cmd.index("--junitxml") + 1]).write_text(report(outcome))
        return proc

    with patch.object(subprocess, "Popen", side_effect=fake) as run:
        proc = run.return_value
        proc.wait.return_value = proc.returncode = code
        assert gates.main(["noble", "noble", "--json"]) == expected
        run.assert_called_once()
        proc.wait.assert_called_once_with(timeout=gates.TIMEOUT)
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["ok"] == (expected == 0)
    item = receipt["suites"][0]
    assert item["exit_code"] == code and item["duration_seconds"] >= 0
    assert item[field] == int(outcome != "empty")


@pytest.mark.parametrize(
    "xml",
    [
        "<broken",
        report("").replace('tests="1"', 'tests="-1"'),
        report("").replace('tests="1"', 'tests="one"'),
        report("").replace("</testsuites>", "<testsuite/></testsuites>"),
        report("").replace("</testsuite>", "<testsuite/></testsuite>"),
        '<!DOCTYPE testsuites [<!ENTITY x "text">]>' + report("&x;"),
        "<testsuite/>",
        report("").replace('tests="1"', 'tests="2"'),
        report("<skipped/>").replace('skipped="1"', 'skipped="0"'),
    ],
)
def test_bad_report(tmp_path: Path, xml: str) -> None:
    path = tmp_path / "report.xml"
    path.write_text(xml)
    with pytest.raises((ValueError, LookupError, ET.ParseError)):
        gates.parse_report(path)


def test_bare_suite(tmp_path: Path) -> None:
    path = tmp_path / "report.xml"
    path.write_text(report("").removeprefix("<testsuites>").removesuffix("</testsuites>"))
    assert gates.parse_report(path)["passed"] == 1


def test_failure_and_teardown_error(tmp_path: Path) -> None:
    path = tmp_path / "report.xml"
    path.write_text(
        report("<failure/>")
        .replace("<failure/>", "<failure/><error/>")
        .replace('errors="0"', 'errors="1"')
    )
    assert gates.parse_report(path) == dict(tests=1, passed=0, failed=1, errors=1, skipped=0)


def test_oversized_report(tmp_path: Path) -> None:
    path = tmp_path / "report.xml"
    with path.open("wb") as file:
        file.truncate(16 * 1024 * 1024 + 1)
    with pytest.raises(ValueError, match="oversized report"):
        gates.parse_report(path)


def test_missing_reports() -> None:
    with patch.object(subprocess, "Popen") as run:
        assert gates.main(["all"]) == 1
        assert run.call_count == len(gates.SUITES)


@pytest.mark.skipif(sys.platform != "linux", reason="requires Linux procfs")
def test_timeout_stops_group_and_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(gates, "ROOT", tmp_path)
    monkeypatch.setattr(gates, "TIMEOUT", 2)
    monkeypatch.setattr(gates, "SUITES", {"first": ("pytest.py",), "later": ("later.py",)})
    (tmp_path / "later.py").touch()
    (tmp_path / "pytest.py").write_text("""
import os, signal, sys, time
from pathlib import Path
if sys.argv[-1] == "later.py":
    Path("later").touch()
elif os.fork() == 0:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    Path("pid").write_text(str(os.getpid()))
    time.sleep(30)
else:
    time.sleep(30)
""")
    assert gates.main(["all", "--json"]) == 1
    items = json.loads(capfd.readouterr().out)["suites"]
    assert len(items) == 1 and items[0]["reason"] == "timeout"
    assert not (tmp_path / "later").exists()
    stat = Path("/proc") / (tmp_path / "pid").read_text() / "stat"
    for _ in range(100):
        try:
            if stat.read_text().split()[2] == "Z":
                return  # Dead, awaiting reaping by init.
        except FileNotFoundError:
            return
        time.sleep(0.01)
    pytest.fail("grandchild survived timeout")
