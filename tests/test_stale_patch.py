import json
import shlex
import subprocess
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace as Obj
from typing import Any, cast
from unittest.mock import Mock

import pytest

from swarmlab.cluster.fleet_runner import FleetRunner
from swarmlab.cluster.live_gate import PatchGuardGate
from swarmlab.cluster.worker_daemon import _Exec
from swarmlab.harness import live_agent as live
from swarmlab.harness import stale_patch as stale
from swarmlab.rlvr.trace_harvester import _MutableCounters, _verify_transcript
from swarmlab.rsi.ab_report_verifier import _reconcile_turns
from test_live_agent_and_rlvr import _git
from test_map_elites_fleet import _make_config, _make_outcome
from test_two_stage_witness import (
    ScriptedChatClient,
    StubWorker,
    _make_problem,
    _sample_patch,
    _tool_turn,
)


def test_archive(tmp_path: Path) -> None:
    tmp_path.chmod(0o2700)
    digest = ""
    for _ in range(2):
        digest = stale.archive(tmp_path, "base", "parent", "content")
    files = list((tmp_path / "submitted-patches").glob("*.json"))
    assert len(files) == 2
    for f in files:
        assert not f.stat().st_mode & 0o077
        assert json.loads(f.read_text()) == dict(
            base_sha="base", parent_attempt_id="parent", sha256=digest, patch_diff="content"
        )


@pytest.mark.parametrize(
    "bad",
    ["", "current core 0 n 3 median_s nan spread_s 0", "current core 0 n 3 median_s -1 spread_s 1"],
)
def test_metric_invalid(bad: str) -> None:
    with pytest.raises(ValueError):
        stale.median(bad)


def test_guest_three_way(tmp_path: Path) -> None:
    def git(*args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=tmp_path, text=True).strip()

    git("init", "-q")
    a = tmp_path / "a"
    b = tmp_path / "b"
    a.write_text("initial\n")
    b.write_text("initial\n")
    git("add", "a", "b")
    git("-c", "user.name=test", "-c", "user.email=test@example.org", "commit", "-qm", "base")
    base = git("rev-parse", "HEAD")

    def patch(x: str, y: str) -> str:
        a.write_text(x + "\n")
        b.write_text(y + "\n")
        return git("diff") + "\n"

    seed = patch("seed", "initial")
    submitted = patch("candidate", "initial")
    best = patch("seed", "parent")
    conflict = patch("other", "parent")

    def run(parent: str, edits: list[object] | None = None) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            shlex.split(stale.command(base, seed, submitted, parent, edits)),
            cwd=tmp_path,
            text=True,
            capture_output=True,
        )

    assert run(best).stdout == "OK\n"
    assert (a.read_text(), b.read_text()) == ("candidate\n", "parent\n")
    assert run(submitted).stdout.strip() == "DROP"
    assert "<<<<<<<" in json.loads(run(conflict).stdout)["conflicts"]
    assert run(conflict, [dict(path="a", old="other", new="ported")]).stdout == "OK\n"
    assert a.read_text() == "ported\n" and b.read_text() == "parent\n"
    assert run(conflict, [dict(path="a", old="missing", new="ported")]).returncode != 0
    (tmp_path / "added").write_text("new\n")
    git("add", "-N", "added")
    submitted = git("diff") + "\n"
    assert run(best).returncode == 2
    with pytest.raises(ValueError, match="too large"):
        stale.command(base, seed, "x" * 120000, best, None)
    assert git("rev-parse", "HEAD") == base


@pytest.mark.parametrize(
    "direction,policy,original,merge,reply,final,success,counter",
    [
        ("maximize", "rebase", 1.01, "{}", "", 1, True, None),
        ("maximize", "rebase", 0.99, "{}", "", 1, False, None),
        ("maximize", "rebase", 1, "{}", "", 1, False, None),
        ("minimize", "rebase", 1, "OK", "", 0.9, True, "stale_rebase_merged"),
        ("minimize", "rebase", 1, "{}", "", 0.9, False, None),
        ("minimize", "port", 1.2, "{}", "DROP", 0.9, False, "stale_skipped_dominated"),
        ("minimize", "port", 1.01, "{}", "DROP", 0.9, False, "stale_port_attempted"),
        ("minimize", "port", 1.01, "{}", "[{}]", 0.9, True, "stale_port_succeeded"),
        ("minimize", "port", 1.01, "{}", "[{}]", 1, False, "stale_skipped_dominated"),
    ],
)
def test_screen_gate(
    direction: str,
    policy: str,
    original: float,
    merge: str,
    reply: str,
    final: float,
    success: bool,
    counter: str | None,
) -> None:
    agent = Mock()
    agent._problem = Obj(
        problem_id=live.FP2_INDEX,
        base_sha="a" * 40,
        allowed_paths=(),
        frozen_paths=(),
        verifier=Obj(direction=Obj(value=direction)),
    )
    agent._seed_patch = None
    agent._limits.bench_timeout_s = 60
    agent._stale_threshold = 0.05
    agent._stale_policy = policy
    agent._sensitive_values = ()
    agent._replay_cancelled = None
    agent._worker.create_session.return_value.session_id = "guest"

    def timing(v: float) -> str:
        return f"current core 0 n 3 median_s {v} spread_s 0"

    agent._worker.exec.side_effect = [
        live.ExecResult(0, x, "", 1)
        for x in [
            timing(original),
            "OK",
            timing(1),
            merge,
            *(["OK"] if merge != "OK" else []),
            timing(final),
        ]
    ]
    agent._worker.diff.return_value = live.DiffResult("new", (), agent._problem.base_sha)
    port = Mock(return_value=reply)
    outcome = live.LiveRunOutcome("submitted", 1, 0, 0, 0)
    result = live.LiveMicroVMAgent._salvage(
        cast(Any, agent),
        live.DiffResult("submitted", (), agent._problem.base_sha),
        live.FrontierHint(1, "best", seed_patch="patch", seed_attempt_id="best"),
        outcome,
        port,
    )
    if direction == "maximize" and success:
        assert result == "original"
    assert (result is not None) == success
    if counter:
        assert outcome.stale_counts[counter] == 1
    assert port.call_count == outcome.stale_counts["stale_port_attempted"] <= 1
    agent._worker.delete_session.assert_called_once_with("guest")


@pytest.mark.parametrize("where", ["parent", "leaf", "mode"])
def test_archive_unsafe(tmp_path: Path, where: str) -> None:
    root = tmp_path / "ledger"
    if where == "parent":
        root.symlink_to(tmp_path)
    else:
        root.mkdir()
        leaf = root / "submitted-patches"
        if where == "leaf":
            leaf.symlink_to(tmp_path)
        else:
            leaf.mkdir()
            leaf.chmod(0o755)
    with pytest.raises(OSError):
        stale.archive(root, "base", None, "patch")
    assert not list(tmp_path.rglob("*.json"))


class RecordingRunner(FleetRunner):
    def _emit(self, kind: str, payload: dict[str, object], **identity: str | None) -> None:
        if kind == "leg.completed":
            self.completed = payload


class TestAgentStub(live.LiveMicroVMAgent):
    __test__ = False

    def _verified_niche_seed_patch(self, attempt_id: str, expected_patch: str) -> str:
        return expected_patch


@pytest.mark.parametrize(
    "case",
    [
        "success",
        "fallback",
        "cancel_fallback",
        "seed_busy",
        "cancel_seed",
        "corrupt_seed",
        "seed_io",
        "gate_rejected",
        "gate_error",
        "comparison_worker",
        "slower",
        "advance",
        "prose",
        "budget",
        "edit",
        "added",
        "best_added",
        "unverified",
        "missing_seed",
        "reference_failure",
        "cancel_comparison",
        "empty_delta",
        "niche",
        "build",
        "llm",
        "nested",
        "medium",
        "large",
    ],
)
def test_episode(tmp_path: Path, case: str) -> None:
    cfg = _make_config(tmp_path / "fleet", niche_archive=False)
    problem = _make_problem().model_copy(update={"problem_id": live.FP2_INDEX})
    original, best = _sample_patch(), _sample_patch(value="3")
    if case in ("added", "best_added", "empty_delta"):
        _git(tmp_path, "init", "-q")
        (tmp_path / "app.py").write_text("VALUE = 1\n")
        _git(tmp_path, "add", "app.py")
        _git(tmp_path, "commit", "-qm", "base")
        problem = problem.model_copy(
            update={"base_sha": _git(tmp_path, "rev-parse", "HEAD").strip()}
        )
        (tmp_path / "added.py").write_text("added\n")
        _git(tmp_path, "add", "-N", "added.py")
        added = _git(tmp_path, "diff")
        if case == "added":
            original += added
        elif case == "best_added":
            best += added
        else:
            original = "--- a/app.py\n+++ b/app.py\n@@ -1 +1 @@\n-VALUE = 1\n+VALUE = 1\n"
    cfg = replace(cfg, tasks=(replace(cfg.tasks[0], problem=problem),))
    seed = _make_outcome(cfg, patch_diff=_sample_patch(value="3"))
    assert seed.attempt
    parent = seed.attempt.attempt_id
    latest = live.FrontierHint(
        1,
        parent,
        seed_patch=best.replace(
            "+VALUE = 3", "+VALUE = " + "3" * {"medium": 69000, "large": 130000}.get(case, 1)
        ),
        seed_attempt_id=parent,
        seed_niche_key="app.py",
        seed_parent_metric=1,
    )
    if case == "missing_seed":
        latest = replace(latest, seed_patch=None)
    frontier = [latest]
    comparison_failed = False
    first = {"fallback": "0.8", "cancel_fallback": "0.8", "slower": "1.01"}.get(case, "1")
    outputs = iter([first, "OK", "1", "{}", "OK", "0.8"])

    class Guest(StubWorker):
        def exec(self, session_id: str, cmd: str, *, timeout_s: int = 120) -> live.ExecResult:
            _Exec(cmd=cmd, timeout_s=timeout_s)
            nonlocal comparison_failed
            self.exec_calls.append(cmd)
            val = next(outputs)
            if val == "OK" and case in ("added", "best_added", "empty_delta"):
                proc = subprocess.run(
                    shlex.split(cmd), cwd=tmp_path, capture_output=True, text=True
                )
                expected = (0, "DROP") if case == "empty_delta" else (2, "")
                assert (proc.returncode, proc.stdout.strip()) == expected, proc.stderr
                return live.ExecResult(proc.returncode, proc.stdout, proc.stderr, 1)
            if len(self.exec_calls) == 3 and case == "comparison_worker":
                raise live.WorkerError("comparison failed")
            if len(self.exec_calls) == 3 and case in ("reference_failure", "cancel_comparison"):
                comparison_failed = True
                return live.ExecResult(1, "", "reference failed", 1)
            fail = case == "build" or (case == "edit" and val == "OK" and "missing" in cmd)
            if val == "OK":
                self.diff_text = _sample_patch(value="4")
            if val in ("1", "0.8", "1.01"):
                val = f"current core 0 n 3 median_s {val} spread_s 0"
            return live.ExecResult(int(fail), val, "", 1)

    class Chat(ScriptedChatClient):
        def complete(self, *args: Any, **kwargs: Any) -> live.ChatCompletion:
            if self.calls:
                if case == "budget":
                    raise live.BudgetExceededError("cap")
                if case == "llm":
                    raise live.LLMClientError("error")
            return super().complete(*args, **kwargs)

    finish = _tool_turn("finish", {"summary": "done"})
    reply = "prose" if case == "prose" else '[{"path":"app.py","old":"missing","new":"ok"}]'
    if case in ("fallback", "slower", "cancel_fallback"):
        reply = "DROP"
    if case == "nested":
        reply = "[" * 23000
    model = "qwen/qwen3-coder"
    chat = Chat(
        [
            finish,
            replace(
                finish,
                content=reply,
                tool_calls=(),
                served_model=model,
                provider_model=model,
                rights_class="open_weight_oss",
            ),
        ]
    )
    events: list[dict[str, Any]] = []
    witness = StubWorker(
        "w", "wid", problem.base_sha, verify_handler=lambda cmd, patch: (1, "", False, True)
    )

    if case == "gate_rejected":
        original = _sample_patch(path="forbidden.py")

    class FixtureGate(PatchGuardGate):
        def inspect(self, problem: Any, patch_diff: str) -> Any:
            if case == "gate_error":
                return live.GateDecision(False, live.Verdict.ERROR, "scan timeout")
            return PatchGuardGate().inspect(
                _make_problem().model_copy(update={"allowed_paths": ("app.py", "added.py")}),
                patch_diff,
            )

    guest = Guest("g", "gid", problem.base_sha, original)
    agent_class = live.LiveMicroVMAgent if case == "unverified" else TestAgentStub
    if case == "unverified":
        frontier[0] = replace(latest, seed_patch=_sample_patch(value="9"))
    agent = agent_class(
        problem=problem,
        llm=chat,
        worker=cast(Any, guest),
        witness=cast(Any, witness),
        gate=FixtureGate(),
        ledger_root=cfg.ledger_root,
        limits=live.AgentLimits(max_turns=1),
        witness_screen=live.WitnessScreenPolicy(
            command=tuple(
                [
                    "python3",
                    "-B",
                    "scripts/bench_fp2_verifier.py",
                    "--profile",
                    "verifier-indexer",
                    "--reps",
                    "2",
                    "--warmup",
                    "0",
                    "--json",
                ]
            )
        ),
        stale_policy="port",
        stale_threshold=0.05 if case in ("fallback", "slower") else 0,
        replay_cancelled=lambda: (
            (case == "cancel_fallback" and chat.calls == 2)
            or (case in ("cancel_comparison", "cancel_seed") and comparison_failed)
        ),
        current_frontier=lambda: frontier[0],
        on_event=lambda kind, payload: events.append(dict(kind=kind, payload=payload)),
        parent_attempt_id=parent if case == "niche" else None,
    )
    agent.defer_submission = True
    if case in ("seed_busy", "cancel_seed", "corrupt_seed", "seed_io"):

        def fail_seed(attempt_id: str, expected_patch: str) -> str:
            nonlocal comparison_failed
            comparison_failed = True
            if case == "corrupt_seed":
                raise live.LedgerIntegrityError("damaged")
            if case == "seed_io":
                raise OSError("other I/O")
            raise live.LedgerUnavailableError("busy")

        agent._verified_niche_seed_patch = fail_seed
    if case == "corrupt_seed":
        with pytest.raises(live.LedgerIntegrityError):
            agent.run()
        return
    out = agent.run(replace(latest, best_attempt_id="other") if case == "niche" else None)
    if case in (
        "gate_rejected",
        "comparison_worker",
        "seed_io",
        "cancel_seed",
        "gate_error",
        "seed_busy",
    ):
        assert out.stale_counts == dict(dict.fromkeys(stale.COUNTERS, 0), stale_patches_saved=1)
        if case in ("seed_busy", "gate_error"):
            assert not guest.exec_calls and agent.pending_submission
            agent.pending_submission()
            assert (
                out.attempt
                and out.attempt.patch_diff == original
                and out.attempt.parent_attempt_id is None
            )
        else:
            assert not agent.pending_submission
            assert out.status == ("worker_error" if case == "comparison_worker" else "no_patch")
        return
    if case in ("medium", "large", "nested"):
        runner = RecordingRunner(_make_config(tmp_path / "account", niche_archive=False))
        runner._account(problem, out)
        assert runner._consecutive_errors == 0
        assert chat.calls == (2 if case == "nested" else 1)
    if case in (
        "added",
        "best_added",
        "medium",
        "large",
        "unverified",
        "missing_seed",
        "reference_failure",
        "cancel_comparison",
        "empty_delta",
    ):
        assert out.stale_counts == dict(dict.fromkeys(stale.COUNTERS, 0), stale_patches_saved=1)
        assert chat.calls == 1
        assert len(guest.exec_calls) == {
            "unverified": 0,
            "missing_seed": 0,
            "medium": 1,
            "large": 1,
            "reference_failure": 3,
            "cancel_comparison": 3,
        }.get(case, 2)
        if case in ("cancel_comparison", "empty_delta"):
            assert out.status == "no_patch" and not agent.pending_submission
        else:
            assert agent.pending_submission
            agent.pending_submission()
            assert (
                out.attempt
                and out.attempt.patch_diff == original
                and out.attempt.parent_attempt_id is None
            )
        return
    if case in ("fallback", "slower", "cancel_fallback"):
        assert out.stale_counts == dict(
            dict.fromkeys(stale.COUNTERS, 0), stale_patches_saved=1, stale_port_attempted=1
        )
        if case in ("slower", "cancel_fallback"):
            assert out.status == "no_patch" and not agent.pending_submission
        else:
            assert agent.pending_submission
            agent.pending_submission()
            assert any(event["kind"] == "oracle.started" for event in events)
            assert out.attempt and out.attempt.patch_diff == _sample_patch()
            assert out.attempt.parent_attempt_id is None
        return
    if case not in ("success", "advance", "niche"):
        assert out.status == {"budget": "budget_exhausted", "llm": "llm_error"}.get(
            case, "no_patch"
        ), out.error
        return
    assert agent.pending_submission, (out.status, out.stale_counts, list(outputs), chat.calls)
    if case == "advance":
        frontier[0] = replace(latest, best_attempt_id="new")
    agent.pending_submission()
    if case == "advance":
        assert out.status == "no_patch" and not witness.verify_cmds
        return
    assert out.attempt and out.attempt.parent_attempt_id == parent
    if case == "niche":
        return
    assert out.leg_hint == latest and out.port_messages[-1]["content"] == reply
    assert out.trajectory and out.transcript_path
    assert (
        json.loads(out.transcript_path.read_text())["transcript"]["port_messages"]
        == out.port_messages
    )
    steps = [dict(step.model_dump(), tool=step.tool_name) for step in out.trajectory.steps]
    assert (
        _verify_transcript(cfg.ledger_root, out.trajectory.model_dump(), steps, _MutableCounters())
        == "verified"
    )
    out.leg_id = out.attempt.attempt_id
    runner = RecordingRunner(_make_config(tmp_path / "account", niche_archive=False))
    runner._account(cfg.tasks[0].problem, out)
    assert len(runner.summary.legs) == 1
    assert (
        runner.summary.stale_port_succeeded == runner.summary.to_dict()["stale_port_succeeded"] == 1
    )
    leg = runner.completed
    assert leg["seed_attempt_id"] == parent and leg["seed_score"] == 1
    turns = [e for e in events if e["kind"] == "llm.turn"]
    assert turns[-1]["payload"]["turn"] == 1 and turns[-1]["payload"]["served_model"] == model
    rows = json.loads(
        json.dumps([*turns, dict(kind="leg.completed", payload=leg)]), parse_float=Fraction
    )
    assert _reconcile_turns(rows, [rows[-1]["payload"]], True, set(), set()) == (0, 0)


def test_reject_still_screens_when_archive_unavailable(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    problem = _make_problem()
    (tmp_path / "submitted-patches").symlink_to(tmp_path)
    witness = StubWorker(
        "w", "wid", problem.base_sha, verify_handler=lambda cmd, patch: (1, "", False, True)
    )
    agent = live.LiveMicroVMAgent(
        problem=problem,
        llm=ScriptedChatClient([_tool_turn("finish", {"summary": "done"})]),
        worker=cast(Any, StubWorker("g", "gid", problem.base_sha, _sample_patch())),
        witness=cast(Any, witness),
        gate=PatchGuardGate(),
        ledger_root=tmp_path,
        witness_screen=live.WitnessScreenPolicy(command=("python3", "verify_screen.py")),
    )
    outcome = agent.run()
    assert outcome.status == "screen_rejected" and len(witness.verify_cmds) == 1
    assert "submission archive unavailable" in caplog.text
    assert outcome.stale_counts["stale_patches_saved"] == 0
