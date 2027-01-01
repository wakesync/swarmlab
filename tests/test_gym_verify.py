"""Exercise the real locked registry, materializers and signed output parser."""

import importlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

import test_signed_receipts as signed
from swarmlab.cluster.live_gate import PatchGuardGate
from swarmlab.contracts import Verdict
from swarmlab.contracts.witness_output import observe_verifier_output
from swarmlab.rlvr import gym_fleet
from swarmlab.rlvr import gym_verify as gv
from swarmlab.rlvr.heldout_eval_packs import OSS, PACKS, GymTask, load_gym_tasks
from test_run1_staging import jailed_env  # noqa: F401  # pyright: ignore[reportUnusedImport]

TASKS = load_gym_tasks()


def task_for(pack: str) -> GymTask:
    return next(t for t in TASKS if t.pack == pack and t.held_out)


@pytest.mark.parametrize("pack", list(PACKS))
@pytest.mark.parametrize("case", ["pass", "wrong", "infra", "exception"])
def test_contract(
    pack: str,
    case: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    task = task_for(pack)
    binding = gym_fleet._binding(task, "held_out", tmp_path, "", "")
    source = task.source + "# edit\n"
    (tmp_path / task.filename).write_text(source)
    (tmp_path / ".task").write_text("train")
    (tmp_path / ".git").mkdir()
    monkeypatch.setenv("TASK_ID", "train")
    adapter = importlib.import_module(PACKS[pack].adapter)
    if pack == OSS:
        result = adapter.TicketResult(
            case != "wrong", infra_error="secret" if case == "infra" else None
        )
    else:
        result = adapter.Result(
            verdict="fail" if case == "wrong" else "pass",
            improved=True,
            speedup=2.0,
            **(
                {"conclusive": case != "infra"}
                if pack == gv.ALGO
                else {"infra_error": "secret" if case == "infra" else None}
            ),
        )
    clean: list[bool] = []

    def check(path: Path | str, *args: object, **kwargs: object) -> object:
        print("secret")
        print("secret", file=sys.stderr)
        if isinstance(path, Path):
            clean.append(
                path != tmp_path
                and not (path / ".git").exists()
                and (path / task.filename).read_text() == task.source
            )
        if case == "exception":
            raise RuntimeError("secret")
        if pack == gv.ALGO and kwargs.get("reps") == 1 and args[0] == task.source:
            return adapter.Result(verdict="pass", conclusive=True)
        return result

    verify = Mock(side_effect=check)
    monkeypatch.setattr(adapter, PACKS[pack].verifier, verify)
    code = gv.main([binding.problem_id, "--workspace", str(tmp_path)])
    out, err = capsys.readouterr()
    assert "secret" not in out + err
    if pack == OSS:
        verify.assert_called_once_with(task.name, gv.ticket_diff(task, source), allow_held_out=True)
    else:
        probes = pack == gv.ALGO and case == "wrong"
        assert clean == [True] * (3 if probes else 1)
        dest = verify.call_args.args[0]
        assert not dest.exists()
        if pack == gv.ALGO:
            verify.assert_any_call(
                dest,
                source,
                expected_task_id=task.name,
                allow_held_out=True,
                replay_seeds=binding.replay_seeds,
            )
        else:
            verify.assert_any_call(dest, source, expected_task_id=task.name, reps=9, paired=True)
    obs = observe_verifier_output(
        out,
        exit_code=code,
        timed_out=False,
        command=binding.command,
        problem_id=binding.problem_id,
        metric_key=binding.metric_key,
        parse_mode="json_stdout",
    )
    if case == "pass":
        assert code == 0 and obs.outcome == "pass"
        assert obs.metric_value == (1 if pack == OSS else 2)
        if pack == OSS:
            assert type(json.loads(out)["passed"]) is int
    elif case == "wrong":
        assert code == 1 and not out and err and obs.outcome == "fail"
    else:
        # WitnessOutcome has no error variant. live_agent raises on missing metric at rc=0.
        assert code == 0 and json.loads(out) == {"error": "inconclusive"}
        assert obs.outcome == "fail" and obs.metric_value is None


@pytest.mark.parametrize("pack", [gv.ALGO, gv.CPU])
@pytest.mark.parametrize(
    ("speed", "improved"), [(1.01, False), (float("nan"), True), (0.0, True), (True, True)]
)
def test_measurement(
    pack: str,
    speed: float,
    improved: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    task = task_for(pack)
    (tmp_path / task.filename).write_text(task.source)
    adapter = importlib.import_module(PACKS[pack].adapter)
    result = Mock(
        verdict="pass", conclusive=True, infra_error=None, speedup=speed, improved=improved
    )
    monkeypatch.setattr(adapter, "verify_candidate", Mock(return_value=result))
    monkeypatch.chdir(tmp_path)
    code = gv.main([gym_fleet._problem_id(task.problem_id)])
    out = capsys.readouterr().out
    assert code == (0 if improved else 1) and "speedup" not in out


@pytest.mark.parametrize("kind", ["symlink", "fifo", "directory", "large", "missing", "traversal"])
def test_reject(tmp_path: Path, kind: str) -> None:
    path = tmp_path / "target.py"
    if kind == "symlink":
        path.symlink_to(__file__)
    if kind == "fifo":
        os.mkfifo(path)
    if kind == "directory":
        path.mkdir()
    if kind == "large":
        path.write_bytes(b"x" * 101)
    with pytest.raises(gv.Rejected):
        gv.read_candidate(tmp_path, "../target.py" if kind == "traversal" else path.name, 100)


@pytest.mark.parametrize("ending", ["", "\n", "\r\n"])
def test_ticket_round_trip(tmp_path: Path, ending: str) -> None:
    task = task_for(OSS)
    path = tmp_path / task.filename
    path.write_bytes(task.source.encode())
    source = "# change\n" + task.source.rstrip() + ending
    subprocess.run(
        ["git", "apply", "-"], input=gv.ticket_diff(task, source).encode(), cwd=tmp_path, check=True
    )
    assert path.read_bytes() == source.encode()


def test_unknown(tmp_path: Path) -> None:
    run = subprocess.run(
        [sys.executable, "-B", "-I", "-m", "swarmlab.rlvr.gym_verify", "gym-" + "0" * 64],
        cwd=tmp_path,
        capture_output=True,
        timeout=30,
        check=True,
    )
    assert json.loads(run.stdout) == {"error": "inconclusive"}


@pytest.mark.parametrize(
    ("code", "stdout", "expected"),
    [
        (0, '{"error":"inconclusive"}', Verdict.ERROR),
        (1, "", Verdict.FAIL),
        (0, '{"speedup":2.0}', Verdict.PASS),
    ],
)
def test_signed_remote_mapping(jailed_env: Any, code: int, stdout: str, expected: Verdict) -> None:  # noqa: F811
    # Local fake VM, real daemon signature and remote receipt logic.
    def exit_code(cmd: str) -> int:
        return signed._exit(cmd) or code

    def output(cmd: str) -> str:
        return signed.REJECT_LINE if signed._exit(cmd) else stdout

    daemon, _, bare, sha = jailed_env(verify_exit=exit_code, verify_stdout=output)
    problem = signed._problem(str(bare), sha)
    verifier = problem.verifier.model_copy(
        update={"parse_mode": "json_stdout", "metric_key": "speedup"}
    )
    problem = problem.model_copy(update={"verifier": verifier})
    live = signed.live
    receipt, _ = live.verify_with_remote_witness(
        problem,
        signed._attempt(problem),
        gate=PatchGuardGate(
            signed.AntiVacuityConfig(hostile_commands=(("hostile", "--swarmlab-hostile-v1"),))
        ),
        witness=live.RemoteWorkerClient(f"http://127.0.0.1:{daemon.port}", token=signed.TEST_TOKEN),
        source=live.RepoSource(repo_path=str(bare)),
        session_daemon_id="work",
        session_base_sha=sha,
        shape=live.VMShape(vcpus=1, mem_mib=256),
        require_signed_witness=True,
    )
    assert receipt.verdict is expected, receipt.failure_reason
    if expected == Verdict.ERROR:
        assert receipt.failure_reason == "replay error: ValueError"


def test_real_public_failure_and_baseline(tmp_path: Path) -> None:
    task = task_for(gv.ALGO)
    (tmp_path / task.filename).write_text("def solve(seq):\n    return []\n")
    # Rejection requires two public failures and a measured, passing pinned baseline.
    with pytest.raises(gv.Rejected):
        gv.grade(task, tmp_path)


@pytest.mark.parametrize("transient", [True, False])
def test_public_launch_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    transient: bool,
) -> None:
    task = task_for(gv.ALGO)
    source = task.source + "# valid edit\n"
    (tmp_path / task.filename).write_text(source)
    adapter = importlib.import_module(PACKS[gv.ALGO].adapter)
    failed = adapter.Result(conclusive=True)
    passed = adapter.Result(verdict="pass", public_passed=True, conclusive=True)
    verify = Mock(side_effect=[failed, passed] if transient else [failed, failed, failed])
    monkeypatch.setattr(adapter, "verify_candidate", verify)
    assert gv.main([gym_fleet._problem_id(task.problem_id), "--workspace", str(tmp_path)]) == 0
    assert json.loads(capsys.readouterr().out) == {"error": "inconclusive"}
    probes = verify.call_args_list[1:]
    assert [call.args[1] for call in probes] == ([source] if transient else [source, task.source])
    for call in probes:
        assert call.kwargs["reps"] == 1 and len(call.kwargs["replay_seeds"]) == 2
