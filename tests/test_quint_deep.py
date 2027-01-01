"""Unit and smoke tests for scripts/check_quint_deep.py (formal audit P2-5)."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/check_quint_deep.py"
MODEL = "task_ownership"
SRPS = "srps_harness_rsi_lifecycle"
PINNED_SEED = 177136367101044
REPORT_KEYS = {
    "schema",
    "mode",
    "status",
    "exit_code",
    "error",
    "quint_version",
    "apalache_version",
    "base_seed",
    "seeds",
    "max_samples",
    "max_steps",
    "timeout_seconds",
    "models",
    "runs",
    "unwitnessed",
}
RUN_KEYS = {
    "model",
    "seed",
    "command",
    "status",
    "returncode",
    "duration_seconds",
    "violated",
    "witnesses",
    "output",
}


def _load() -> Any:
    spec = importlib.util.spec_from_file_location("check_quint_deep", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["check_quint_deep"] = module
    sys.path.insert(0, str(SCRIPT.parent))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(SCRIPT.parent))
    return module


deep = _load()
WITNESSES: tuple[str, ...] = deep.FIXED[MODEL][1]
OK = "[ok] No violation found (1ms at 1 traces/second).\n"
VERIFY_OK = "[ok] No violation found (1ms).\n"
SMALL = ("--model", MODEL, "--seeds", "2", "--max-samples", "3", "--max-steps", "4")


def _covered(samples: int = 3, count: int = 1) -> str:
    return OK + "".join(
        f"{name} was witnessed in {count} trace(s) out of {samples} explored (9.00%)\n"
        for name in WITNESSES
    )


@pytest.fixture
def fake_quint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[..., Path]:
    """Install a fake ``quint`` binary whose runs execute the given Python body."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    monkeypatch.setenv("PATH", str(bin_dir))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("QUINT_HOME", raising=False)

    def install(body: str, version: str = deep.QUINT_VERSION) -> Path:
        path = bin_dir / "quint"
        path.write_text(
            f"#!{sys.executable}\nimport os, sys, time\n"
            f"if sys.argv[1:] == ['--version']:\n    print({version!r})\n    sys.exit(0)\n{body}\n",
            encoding="utf-8",
        )
        path.chmod(0o755)
        return bin_dir

    return install


def _say(text: str, code: int = 0) -> str:
    return f"sys.stdout.reconfigure(encoding='utf-8')\nprint({text!r})\nsys.exit({code})"


def _report(capsys: pytest.CaptureFixture[str], *args: str) -> tuple[int, dict[str, Any]]:
    code = int(deep.main([*args, "--json"]))
    report = json.loads(capsys.readouterr().out)
    assert set(report) == REPORT_KEYS
    assert all(set(run) == RUN_KEYS for run in report["runs"])
    assert report["schema"] == "swarmlab.quint_deep.v1"
    assert report["exit_code"] == code
    return code, report


@pytest.mark.parametrize(
    "args",
    [
        ["--seeds", "0"],
        ["--seeds", "1001"],
        ["--seeds", "two"],
        ["--base-seed", "-1"],
        ["--max-samples", "0"],
        ["--max-samples", "1000001"],
        ["--max-steps", "0"],
        ["--max-steps", "1001"],
        ["--timeout", "0"],
        ["--timeout", "nan"],
        ["--timeout", "inf"],
        ["--timeout", "7201"],
        ["--model", "unknown"],
        ["--mode", "prove"],
        ["--dry-run", "--list-models"],
        ["--seed", "3"],
        ["--mode", "verify", "--seeds", "2"],
        ["--mode", "verify", "--base-seed", "0"],
        ["--mode", "verify", "--max-samples", "2"],
        ["--mode", "verify", "--allow-unwitnessed"],
        ["--mode", "verify", "--max-steps", "51"],
        ["--mode", "verify", "--model", SRPS],
    ],
)
def test_bad_arguments_are_usage_errors(args: list[str]) -> None:
    with pytest.raises(SystemExit) as caught:
        deep.main(args)
    assert caught.value.code == 2


def test_dry_run_plans_every_model_and_seed(capsys: pytest.CaptureFixture[str]) -> None:
    code, report = _report(capsys, "--dry-run")
    assert code == 0
    assert report["status"] == "planned"
    assert report["models"] == list(deep.FIXED)
    assert len(report["runs"]) == 5 * len(deep.FIXED)
    assert len({run["seed"] for run in report["runs"]}) == len(report["runs"])
    for run in report["runs"]:
        invariants, witnesses = deep.FIXED[run["model"]]
        assert run["command"] == [
            "quint",
            "run",
            f"specs/quint/{run['model']}.qnt",
            "--backend=rust",
            "--n-threads=1",
            f"--seed={run['seed']}",
            "--verbosity=1",
            "--max-samples=2000",
            "--max-steps=80",
            "--invariants",
            *invariants,
            "--witnesses",
            *witnesses,
        ]


def test_dry_run_plans_verify_for_safety_critical_models(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code, report = _report(capsys, "--dry-run", "--mode", "verify", "--max-steps", "7")
    assert code == 0
    assert report["models"] == [
        "witness_attempt",
        "worker_witness_pool",
        "gateway_lease_lifecycle",
        "multi_host_witness_quorum",
    ]
    assert report["seeds"] is None
    assert report["base_seed"] is None
    assert report["max_samples"] is None
    assert report["apalache_version"] == deep.APALACHE_VERSION
    for run in report["runs"]:
        assert run["command"] == [
            "quint",
            "verify",
            f"specs/quint/{run['model']}.qnt",
            "--backend=apalache",
            f"--apalache-version={deep.APALACHE_VERSION}",
            "--server-endpoint=localhost:PORT",
            "--max-steps=7",
            "--verbosity=1",
            "--invariants",
            *deep.FIXED[run["model"]][0],
        ]


def test_text_dry_run_and_model_dedup(capsys: pytest.CaptureFixture[str]) -> None:
    assert deep.main([*SMALL, "--model", MODEL, "--dry-run"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 2
    assert all(line.startswith(f"quint run specs/quint/{MODEL}.qnt ") for line in lines)


def test_list_models(capsys: pytest.CaptureFixture[str]) -> None:
    assert deep.main(["--list-models"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert [line.split()[0] for line in lines] == list(deep.FIXED)
    assert deep.main(["--list-models", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["schema"] == "swarmlab.quint_deep.v1"
    rows = {row["model"]: row for row in payload["models"]}
    assert not rows[SRPS]["verify_supported"] and rows[SRPS]["verify_note"]
    assert rows["witness_attempt"]["verify_default"]
    assert rows[MODEL]["verify_supported"] and not rows[MODEL]["verify_default"]


def test_seeds_are_pinned_and_stable_when_count_grows() -> None:
    assert deep.derive_seed(35, MODEL, 0) == PINNED_SEED
    seeds = [deep.derive_seed(35, MODEL, index) for index in range(1000)]
    assert len(set(seeds)) == 1000
    assert all(0 <= seed < 2**48 for seed in seeds)
    assert deep.derive_seed(36, MODEL, 0) != seeds[0]
    assert deep.derive_seed(35, "harness_turns", 0) != seeds[0]


def test_pinned_version_matches_pr_gate() -> None:
    assert f'"{deep.QUINT_VERSION}"' in (ROOT / "scripts/check_quint.py").read_text("utf-8")


def test_passing_runs(fake_quint: Callable[..., Path], capsys: pytest.CaptureFixture[str]) -> None:
    fake_quint(_say(_covered()))
    code, report = _report(capsys, *SMALL)
    assert code == 0
    assert report["status"] == "passed"
    assert [run["status"] for run in report["runs"]] == ["passed", "passed"]
    assert report["runs"][0]["witnesses"] == dict.fromkeys(WITNESSES, 1)
    assert report["unwitnessed"] == {}


def test_violation_in_one_seed_fails_and_later_seeds_still_run(
    fake_quint: Callable[..., Path], capsys: pytest.CaptureFixture[str]
) -> None:
    first = deep.derive_seed(35, MODEL, 0)
    violation = "[violation] Found an issue (1ms).\n  \N{CROSS MARK} inv_claim\n"
    fake_quint(
        f"if '--seed={first}' in sys.argv:\n    "
        + _say(violation, 1).replace("\n", "\n    ")
        + "\n"
        + _say(_covered())
    )
    code, report = _report(capsys, *SMALL)
    assert code == 1
    assert report["status"] == "violated"
    assert [run["status"] for run in report["runs"]] == ["violated", "passed"]
    assert report["runs"][0]["violated"] == ["inv_claim"]


@pytest.mark.parametrize(
    ("output", "exit_code"),
    [
        ("", 0),
        (_covered(), 1),
        (OK, 0),
        (_covered(samples=2), 0),
        ("error: [QNT404] Name not found", 1),
        (_covered().replace(OK, "garbage [ok] No violation foundXYZ\n"), 0),
        (_covered().replace(OK, "garbage " + OK), 0),
        (_covered().replace(OK, OK.strip() + "XYZ\n"), 0),
        (_covered().replace(OK, VERIFY_OK), 0),
        (OK + _covered(), 0),
        (_covered() + _covered().removeprefix(OK), 0),
        (_covered(count=4), 0),
        (_covered(count=-1), 0),
        (_covered(samples=4), 0),
        (_covered() + f"note: {WITNESSES[0]} was witnessed in 1 trace(s)", 0),
    ],
    ids=[
        "silent",
        "bad-exit",
        "no-witness-lines",
        "too-few-samples",
        "quint-error",
        "malformed-ok",
        "ok-prefix",
        "ok-suffix",
        "verify-ok-in-simulate",
        "duplicate-ok",
        "duplicate-witnesses",
        "count-above-samples",
        "negative-count",
        "too-many-samples",
        "malformed-witness",
    ],
)
def test_unclear_results_fail_closed(
    fake_quint: Callable[..., Path],
    capsys: pytest.CaptureFixture[str],
    output: str,
    exit_code: int,
) -> None:
    fake_quint(_say(output, exit_code))
    code, report = _report(capsys, *SMALL, "--allow-unwitnessed")
    assert code == 1
    assert report["status"] == "failed"
    assert {run["status"] for run in report["runs"]} == {"error"}


def test_ok_on_stderr_fails_closed(
    fake_quint: Callable[..., Path], capsys: pytest.CaptureFixture[str]
) -> None:
    fake_quint(f"sys.stderr.write({OK!r})\n{_say(_covered().removeprefix(OK))}")
    code, report = _report(capsys, *SMALL)
    assert (code, report["status"]) == (1, "failed")
    assert {run["status"] for run in report["runs"]} == {"error"}
    assert OK.strip() in report["runs"][0]["output"]


def test_violation_on_stderr_fails_closed(
    fake_quint: Callable[..., Path], capsys: pytest.CaptureFixture[str]
) -> None:
    fake_quint(f"sys.stderr.write('[violation] Found an issue')\n{_say(_covered())}")
    code, report = _report(capsys, *SMALL)
    assert (code, report["status"]) == (1, "violated")


def test_zero_millisecond_rate_passes(
    fake_quint: Callable[..., Path], capsys: pytest.CaptureFixture[str]
) -> None:
    fake_quint(_say(_covered().replace("1ms at 1 ", "0ms at Infinity ")))
    code, report = _report(capsys, *SMALL)
    assert (code, report["status"]) == (0, "passed")


def test_violation_text_wins_over_exit_zero(
    fake_quint: Callable[..., Path], capsys: pytest.CaptureFixture[str]
) -> None:
    fake_quint(_say(_covered() + "[violation] Found an issue"))
    code, report = _report(capsys, *SMALL)
    assert (code, report["status"]) == (1, "violated")


def test_unwitnessed_coverage_fails_unless_allowed(
    fake_quint: Callable[..., Path], capsys: pytest.CaptureFixture[str]
) -> None:
    fake_quint(_say(_covered(count=0)))
    code, report = _report(capsys, *SMALL)
    assert (code, report["status"]) == (1, "failed")
    assert report["unwitnessed"] == {MODEL: list(WITNESSES)}
    code, report = _report(capsys, *SMALL, "--allow-unwitnessed")
    assert (code, report["status"]) == (0, "passed")
    assert report["unwitnessed"] == {MODEL: list(WITNESSES)}


@pytest.mark.parametrize("mode", ["simulate", "verify"])
def test_missing_quint_fails_closed(
    mode: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    code, report = _report(capsys, "--mode", mode, "--model", MODEL)
    assert (code, report["status"]) == (127, "tool_missing")
    assert "npm install" in report["error"]
    assert {run["status"] for run in report["runs"]} == {"planned"}


def test_wrong_quint_version_fails_closed(
    fake_quint: Callable[..., Path], capsys: pytest.CaptureFixture[str]
) -> None:
    fake_quint(_say(_covered()), version="0.1.0")
    code, report = _report(capsys, *SMALL)
    assert (code, report["status"]) == (1, "failed")
    assert "expected Quint" in report["error"]


def test_changed_invariant_inventory_fails_closed(
    fake_quint: Callable[..., Path],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_quint(_say(_covered()))
    monkeypatch.setitem(deep.FIXED, MODEL, (("inv_create",), WITNESSES))
    code, report = _report(capsys, *SMALL)
    assert code == 1
    assert "inventory mismatch" in report["error"]


def test_verify_requires_java_then_apalache_then_runs(
    fake_quint: Callable[..., Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = ("--mode", "verify", "--model", MODEL)
    bin_dir = fake_quint(_say(VERIFY_OK))
    code, report = _report(capsys, *args)
    assert (code, report["status"]) == (127, "tool_missing")
    assert "Java not found" in report["error"]

    (bin_dir / "java").write_text("#!/bin/sh\n", encoding="utf-8")
    (bin_dir / "java").chmod(0o755)
    code, report = _report(capsys, *args)
    assert (code, report["status"]) == (127, "tool_missing")
    assert "Apalache" in report["error"] and "Run: quint verify" in report["error"]

    binary = tmp_path / f".quint/apalache-dist-{deep.APALACHE_VERSION}/apalache/bin/apalache-mc"
    binary.parent.mkdir(parents=True)
    binary.touch()
    code, report = _report(capsys, *args)
    assert (code, report["status"]) == (0, "passed")
    assert "PORT" not in " ".join(report["runs"][0]["command"])


def test_output_redacts_home_path(
    fake_quint: Callable[..., Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_quint(_say(f"failed at {tmp_path}/secret/spec.qnt", 1))
    code, report = _report(capsys, *SMALL[:2], "--seeds", "1", "--max-samples", "3")
    assert code == 1
    assert str(tmp_path) not in report["runs"][0]["output"]
    assert "~/secret/spec.qnt" in report["runs"][0]["output"]


def test_scratch_directories_stay_outside_repo(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TMPDIR", raising=False)
    monkeypatch.delenv("OUT_DIR", raising=False)
    body = (
        "import os; d = os.environ['TMPDIR']; assert os.path.isdir(d); "
        "print(d); print(os.environ['OUT_DIR'])"
    )
    result = deep.execute([sys.executable, "-c", body], 30)
    assert result.returncode == 0, result.stderr
    tmpdir, out_dir = result.stdout.splitlines()
    assert tmpdir == out_dir
    assert Path(tmpdir).name.startswith("quint-deep-")
    assert not Path(tmpdir).is_relative_to(ROOT)
    assert not Path(tmpdir).exists()


def test_empty_quint_home_does_not_fall_back(
    fake_quint: Callable[..., Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    bin_dir = fake_quint(_say(VERIFY_OK))
    (bin_dir / "java").write_text("#!/bin/sh\n", encoding="utf-8")
    (bin_dir / "java").chmod(0o755)
    binary = tmp_path / f".quint/apalache-dist-{deep.APALACHE_VERSION}/apalache/bin/apalache-mc"
    binary.parent.mkdir(parents=True)
    binary.touch()
    args = ("--mode", "verify", "--model", MODEL)
    assert _report(capsys, *args)[0] == 0
    monkeypatch.setenv("QUINT_HOME", "")
    code, report = _report(capsys, *args)
    assert (code, report["status"]) == (127, "tool_missing")
    assert "Apalache" in report["error"]


def test_error_redacts_home_path(
    fake_quint: Callable[..., Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_quint(_say(_covered()), version=f"{tmp_path}/secret")
    code = deep.main([*SMALL, "--json"])
    captured = capsys.readouterr()
    assert code == 1
    assert "~/secret" in json.loads(captured.out)["error"]
    assert str(tmp_path) not in captured.out + captured.err


def test_os_error_redacts_home_path(
    fake_quint: Callable[..., Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = fake_quint("") / "quint"
    path.write_text("#!/nonexistent/interpreter\n", encoding="utf-8")
    code, report = _report(capsys, *SMALL)
    assert (code, report["status"]) == (1, "failed")
    assert "~/bin/quint" in report["error"]
    assert str(tmp_path) not in report["error"]


def test_redaction_precedes_output_tail(
    fake_quint: Callable[..., Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Without redaction first, the tail would start inside the home path.
    suffix = "x" * (deep.OUTPUT_TAIL - len(tmp_path.name) - 1)
    fake_quint(_say(f"{tmp_path}{suffix}", 1))
    _, report = _report(capsys, *SMALL)
    assert tmp_path.name not in report["runs"][0]["output"]


def test_oversized_output_is_bounded_and_fails_closed(
    fake_quint: Callable[..., Path],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(deep, "CAPTURE_LIMIT", 10_000)
    # Each stream far exceeds the pipe buffer, so an undrained pipe would block the child.
    flood = (
        "for stream in (sys.stderr, sys.stdout):\n"
        "    for _ in range(64):\n"
        "        stream.write('x' * 65535 + '\\n')\n"
        "    stream.flush()\n"
    )
    quint = fake_quint(flood + _say(_covered())) / "quint"
    result = deep.execute([str(quint)], 30)
    assert result.returncode == 0
    assert result.truncated
    assert len(result.stdout) == len(result.stderr) == 10_000
    assert result.stdout.endswith(_covered() + "\n")
    code, report = _report(capsys, *SMALL)
    assert (code, report["status"]) == (1, "failed")
    assert {run["status"] for run in report["runs"]} == {"error"}


def test_truncated_version_output_fails_closed(
    fake_quint: Callable[..., Path],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(deep, "CAPTURE_LIMIT", 10_000)
    padded_version = (" " * 12_000) + deep.QUINT_VERSION
    fake_quint(_say(_covered()), version=padded_version)
    code, report = _report(capsys, *SMALL)
    assert (code, report["status"]) == (1, "failed")
    assert "truncated" in report["error"]


def _wait_gone(pid: int) -> None:
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        stat = Path(f"/proc/{pid}/stat")
        if stat.exists() and stat.read_text().rpartition(")")[2].split()[0] == "Z":
            return
        time.sleep(0.02)
    os.kill(pid, signal.SIGKILL)
    pytest.fail("the grandchild survived")


HANG = """
import subprocess
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
with open({path!r} + ".tmp", "w") as out:
    out.write(str(child.pid))
os.rename({path!r} + ".tmp", {path!r})
print("partial", flush=True)
time.sleep(60)
"""


@pytest.mark.slow
def test_timeout_fails_closed_and_kills_process_group(
    fake_quint: Callable[..., Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pid_file = tmp_path / "pid"
    fake_quint(HANG.format(path=str(pid_file)))
    code, report = _report(capsys, *SMALL[:2], "--seeds", "1", "--timeout", "1.5")
    assert (code, report["status"]) == (1, "failed")
    run = report["runs"][0]
    assert (run["status"], run["returncode"]) == ("timeout", None)
    assert "partial" in run["output"]
    _wait_gone(int(pid_file.read_text()))


@pytest.mark.slow
@pytest.mark.parametrize("flood", [False, True], ids=["silent", "flooding"])
def test_cleanup_is_bounded_when_processes_survive(
    flood: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pid_file = tmp_path / "pid"
    body = f"import os, time\nopen({str(pid_file)!r}, 'w').write(str(os.getpid()))\n"
    body += "while True:\n    " + ("os.write(1, b'x' * 65536)" if flood else "time.sleep(60)")
    killpg = os.killpg
    attempts: list[int] = []

    def ignore_kill(pid: int, signum: int) -> None:
        assert signum == signal.SIGKILL
        attempts.append(pid)

    monkeypatch.setattr(deep, "CLEANUP_TIMEOUT", 0.5)
    monkeypatch.setattr(os, "killpg", ignore_kill)
    started = time.monotonic()
    try:
        result = deep.execute([sys.executable, "-c", body], 1.5)
        elapsed = time.monotonic() - started
    finally:
        for pid in attempts:
            killpg(pid, signal.SIGKILL)
    assert result.returncode is None
    assert attempts == [int(pid_file.read_text())]
    assert 2.0 <= elapsed < 10
    assert len(result.stdout) <= deep.CAPTURE_LIMIT
    _wait_gone(attempts[0])


@pytest.mark.slow
def test_sigterm_stops_running_command(fake_quint: Callable[..., Path], tmp_path: Path) -> None:
    pid_file = tmp_path / "pid"
    fake_quint(HANG.format(path=str(pid_file)))
    with subprocess.Popen(
        [sys.executable, "-B", str(SCRIPT), *SMALL],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    ) as proc:
        deadline = time.monotonic() + 30
        while not pid_file.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        proc.terminate()
        assert proc.wait(timeout=30) == 143
    _wait_gone(int(pid_file.read_text()))


def _real_quint() -> bool:
    fallback = str(Path.home() / ".npm-global/bin/quint")
    return bool(shutil.which("quint") or shutil.which(fallback))


@pytest.mark.slow
@pytest.mark.skipif(not _real_quint(), reason="quint is not installed")
def test_real_quint_smoke() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            str(SCRIPT),
            "--model",
            MODEL,
            "--seeds",
            "2",
            "--max-samples",
            "50",
            "--max-steps",
            "20",
            "--timeout",
            "90",
            "--json",
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(result.stdout)
    assert report["status"] == "passed"
    assert [run["status"] for run in report["runs"]] == ["passed", "passed"]
    assert all(set(run["witnesses"]) == set(WITNESSES) for run in report["runs"])
