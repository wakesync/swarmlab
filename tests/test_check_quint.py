"""Exercise the runner without starting Quint."""

import importlib
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event, Lock
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
try:
    q = importlib.import_module("check_quint")
finally:
    sys.path.pop(0)

SPECS = sorted((q.ROOT / q.SPECS).glob("*.qnt"))
TARGETS = {
    (model, f"--step={step}", f"--seed={seed}"): target for model, step, seed, target in q.CONTROLS
}


def success(quint: str, *args: str) -> subprocess.CompletedProcess[str]:
    output = "0.33.1"
    code = 0
    if args[0] == "run":
        assert "--n-threads=1" in args
        model = Path(args[1]).stem
        if "--witnesses" in args:
            output = "[ok] No violation found\n" + "\n".join(
                f"{name} was witnessed in 1 trace(s) out of {q.SAMPLES} explored"
                for name in q.FIXED[model][1]
            )
        else:
            step = next(arg for arg in args if arg.startswith("--step="))
            seed = next(arg for arg in args if arg.startswith("--seed="))
            output = f"[violation]\n❌ {TARGETS[model, step, seed]}\nerror: Invariant violated"
            code = 1
    return subprocess.CompletedProcess([quint, *args], code, output)


def test_order_and_count(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    models = list(q.FIXED)
    second_typecheck = Event()
    warmed = Event()
    second_fixed = Event()
    second_control = Event()
    control_0 = (q.CONTROLS[0][0], f"--step={q.CONTROLS[0][1]}", f"--seed={q.CONTROLS[0][2]}")
    control_1 = (q.CONTROLS[1][0], f"--step={q.CONTROLS[1][1]}", f"--seed={q.CONTROLS[1][2]}")

    # Mock.call_count is not thread-safe.
    lock = Lock()
    calls = 0

    def reordered(quint: str, *args: str) -> subprocess.CompletedProcess[str]:
        nonlocal calls
        with lock:
            calls += 1
        if args[0] == "typecheck":
            if Path(args[1]).name == SPECS[0].name:
                assert second_typecheck.wait(5)
            elif Path(args[1]).name == SPECS[1].name:
                second_typecheck.set()
        elif args[0] == "run" and "--witnesses" in args:
            model = Path(args[1]).stem
            if model == models[0]:
                result = success(quint, *args)
                warmed.set()
                return result
            assert warmed.is_set()
            if model == models[1]:
                assert second_fixed.wait(5)
            elif model == models[2]:
                second_fixed.set()
        elif args[0] == "run":
            key = (
                Path(args[1]).stem,
                next(arg for arg in args if arg.startswith("--step=")),
                next(arg for arg in args if arg.startswith("--seed=")),
            )
            if key == control_0:
                assert second_control.wait(5)
            elif key == control_1:
                second_control.set()
        return success(quint, *args)

    monkeypatch.setattr(q, "invoke", reordered)
    assert q.check("quint", 2) == 0
    parallel = capsys.readouterr().out
    assert parallel.startswith("Quint 0.33.1\n")
    assert calls == 1 + len(SPECS) + len(q.FIXED) + len(q.CONTROLS)
    monkeypatch.setattr(q, "invoke", success)
    assert q.check("quint", 1) == 0
    assert capsys.readouterr().out == parallel


@pytest.mark.parametrize("stage", ["typecheck", "warmup", "fixed", "control"])
@pytest.mark.parametrize("fault", ["exit", "timeout", "exception"])
def test_failure(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], stage: str, fault: str
) -> None:
    models = list(q.FIXED)
    lock = Lock()
    started: list[str] = []

    def fail(quint: str, *args: str) -> subprocess.CompletedProcess[str]:
        kind = args[0]
        if kind == "run":
            kind = "control"
            if "--witnesses" in args:
                model = Path(args[1]).stem
                with lock:
                    started.append(model)
                if model not in models[:2]:
                    return success(quint, *args)
                kind = "warmup" if model == models[0] else "fixed"
        if stage != kind:
            return success(quint, *args)
        if fault == "timeout":
            raise subprocess.TimeoutExpired(args, 90)
        if fault == "exception":
            raise OSError("cannot launch")
        return subprocess.CompletedProcess([quint, *args], 0 if stage == "control" else 1, "")

    monkeypatch.setattr(q, "invoke", fail)
    assert q.check("quint", 2) == 1
    err = capsys.readouterr().err
    assert "FAIL" in err and ".qnt" in err
    if stage == "warmup":
        assert started == [models[0]]
    elif stage == "fixed":
        assert f"{models[1]}.qnt" in err
    elif stage == "control":
        assert "--step=" in err


def test_bad_version(monkeypatch: pytest.MonkeyPatch) -> None:
    invoke = Mock(return_value=subprocess.CompletedProcess(["quint", "--version"], 1, "0.33.1"))
    monkeypatch.setattr(q, "invoke", invoke)
    assert q.check("quint", 2) == 1
    invoke.assert_called_once_with("quint", "--version")


def test_cancel_queued_typechecks(monkeypatch: pytest.MonkeyPatch) -> None:
    release = Event()
    lock = Lock()
    calls = 0

    class Pool(ThreadPoolExecutor):
        def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
            # Keep both workers occupied until the real executor handles its queue.
            super().shutdown(wait=False, cancel_futures=cancel_futures)
            release.set()
            if wait:
                super().shutdown(wait=True)

    def fail_first(quint: str, *args: str) -> subprocess.CompletedProcess[str]:
        nonlocal calls
        with lock:
            calls += 1
        if args[0] == "typecheck":
            if Path(args[1]).name == SPECS[0].name:
                return subprocess.CompletedProcess([quint, *args], 1, "")
            assert release.wait(5)
        return success(quint, *args)

    monkeypatch.setattr(q, "ThreadPoolExecutor", Pool)
    monkeypatch.setattr(q, "invoke", fail_first)
    assert q.check("quint", 2) == 1
    assert 2 <= calls <= 4 < 1 + len(SPECS)


@pytest.mark.parametrize("value", ["0", "-1", "bad", "", "999999", "65", "   "])
@pytest.mark.parametrize("cli", [True, False])
def test_invalid_jobs(monkeypatch: pytest.MonkeyPatch, value: str, cli: bool) -> None:
    monkeypatch.setenv("SWARMLAB_QUINT_JOBS", "2" if cli else value)
    monkeypatch.setattr(sys, "argv", ["check", "--jobs", value] if cli else ["check"])
    monkeypatch.setattr(q, "check", Mock(side_effect=AssertionError("check should not run")))
    with pytest.raises(SystemExit) as exc:
        q.main()
    assert exc.value.code == 2


@pytest.mark.parametrize(
    "env_value,args,expected",
    [
        (None, [], q.DEFAULT_JOBS),
        ("3", [], 3),
        ("3", ["--jobs", "1"], 1),
        ("64", [], 64),
        (None, ["--jobs", "64"], 64),
    ],
)
def test_jobs(
    monkeypatch: pytest.MonkeyPatch, env_value: str | None, args: list[str], expected: int
) -> None:
    if env_value is None:
        monkeypatch.delenv("SWARMLAB_QUINT_JOBS", raising=False)
    else:
        monkeypatch.setenv("SWARMLAB_QUINT_JOBS", env_value)
    monkeypatch.setattr(sys, "argv", ["check", *args])
    monkeypatch.setattr(q.shutil, "which", Mock(return_value="quint"))
    check = Mock(return_value=0)
    monkeypatch.setattr(q, "check", check)
    assert q.main() == 0
    check.assert_called_once_with("quint", expected)
