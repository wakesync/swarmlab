"""Exercise release policy without invoking any integration tests."""

import importlib.util
import json
import subprocess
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
    assert {"network", "kvm", "fp2-mirror", "noble", "hibernation"} == set(gates.SUITES)
    for files in gates.SUITES.values():
        assert files
        for file in files:
            assert file.startswith("tests/test_") and (gates.ROOT / file).is_file()


@pytest.mark.parametrize("mode", ["--list", "--dry-run"])
def test_preview(mode: str, capsys: pytest.CaptureFixture[str]) -> None:
    with patch.object(subprocess, "run") as run:
        assert gates.main([mode]) == 0
        assert "tests/test_network_pep.py" in capsys.readouterr().out
        assert gates.main([mode, "noble", "--json"]) == 0
        assert json.loads(capsys.readouterr().out) == {
            "mode": mode[2:],
            "suites": {"noble": list(gates.SUITES["noble"])},
        }
        run.assert_not_called()


@pytest.mark.parametrize("argv", [[], ["all", "bogus"], ["kvm", "noble"]])
def test_preflight(argv: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(gates.SUITES, "noble", ("tests/missing.py",))
    with patch.object(subprocess, "run") as run, pytest.raises(SystemExit) as exc:
        gates.main(argv)
    assert exc.value.code == 2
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
    def fake(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        assert kwargs["timeout"] == gates.TIMEOUT
        assert kwargs["cwd"] == gates.ROOT
        assert cmd[-1] == gates.SUITES["noble"][0]
        Path(cmd[cmd.index("--junitxml") + 1]).write_text(report(outcome))
        return subprocess.CompletedProcess(cmd, code)

    with patch.object(subprocess, "run", side_effect=fake) as run:
        assert gates.main(["noble", "noble", "--json"]) == expected
        run.assert_called_once()
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["ok"] == (expected == 0)
    item = receipt["suites"][0]
    assert item["exit_code"] == code and item["duration_seconds"] >= 0
    assert item[field] == int(outcome != "empty")


@pytest.mark.parametrize(
    "xml",
    [
        "<broken",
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


def test_missing_reports_and_timeout() -> None:
    with patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 0)) as run:
        assert gates.main(["all"]) == 1
        assert run.call_count == len(gates.SUITES)
    with patch.object(subprocess, "run", side_effect=subprocess.TimeoutExpired("pytest", 1)):
        assert gates.main(["network"]) == 1
