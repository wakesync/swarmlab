"""Live patch protocol: full finite relation, counterexamples and runtime boundaries."""

import io
import json
import os
import queue
import signal
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import pytest

from swarmlab.cluster import fleet_runner as fleet
from swarmlab.cluster import live_gate as gate
from swarmlab.contracts import EvidenceLevel, LedgerStore, ModelInfo, Verdict
from swarmlab.contracts.fp2 import FP2_CORE, FP2_INDEX, FP2_PLAN
from swarmlab.core import live_gate as core
from swarmlab.core.itf import replay_itf_trace
from swarmlab.harness import live_agent as live
from swarmlab.rlvr.env_server import RLVREnvError, RLVREnvServer
from swarmlab.sandbox.anti_vacuity import AntiVacuityConfig, AntiVacuityReport
from swarmlab.sandbox.patch_guard import PatchGuardResult
from test_ledger_transactions import batches, hook_statements, republish
from test_map_elites_fleet import _make_config, _make_outcome
from test_signed_receipts import _pool
from test_two_stage_witness import StubWorker, _make_problem, _sample_patch

SPEC = Path(__file__).resolve().parents[1] / "specs/quint/live_gate_lifecycle.qnt"
FAULTS = (
    ("admitInvalid", "inv_preflight"),
    ("permanentIO", "inv_preflight"),
    ("skipBase", "inv_order"),
    ("lengthHostile", "inv_verdict"),
    ("applyError", "inv_verdict"),
    ("baseVacuous", "inv_verdict"),
    ("ignoreRead", "inv_read"),
    ("ignoreScan", "inv_read"),
    ("earlyOutput", "inv_output"),
    ("ignoreTarget", "inv_output"),
    ("nodeOverride", "inv_jail"),
    ("hostOverride", "inv_jail"),
    ("earlyForce", "inv_signal"),
    ("noForce", "inv_signal"),
)


def simulate(*args: str, spec: Path = SPEC) -> int:
    return subprocess.run(
        [
            "quint",
            "run",
            str(spec),
            "--backend=rust",
            "--n-threads=1",
            "--seed=35",
            "--verbosity=0",
            *args,
        ],
        timeout=90,
        check=False,
    ).returncode


def test_relation(tmp_path: Path) -> None:
    machine = core.Lifecycle()
    pending = [machine.initial()]
    sources: list[str] = []
    expected: dict[core.State, dict[str, object]] = {}
    while pending:
        s = pending.pop()
        if s in expected:
            continue
        sources.append("{" + ",".join(f"{k}:{json.dumps(v)}" for k, v in asdict(s).items()) + "}")
        edges: dict[str, object] = {}
        for event in machine.actions(s):
            post = machine.step(s, event)
            assert event not in edges
            edges[event] = {"accepted": post is not s, "post": asdict(post)}
            pending.append(post)
        expected[s] = edges
    # Check every invariant at every reachable state, not just on sampled paths.
    text = SPEC.read_text()
    checks = sorted({inv.removeprefix("inv_") for _, inv in FAULTS})
    oracle = tmp_path / SPEC.name
    oracle.write_text(
        text.rsplit("}", 1)[0]
        + """
      pure def valid(x: Gate): bool = {
        val predicates = safety(x)
        CHECKS
      }
      pure val sources = SOURCES
      var rows: List[Set[{event:str, result:{accepted:bool, post:Gate}}]]
      action exportRows = all {
        s' = empty,
        sources.foldl(true, (ok,x) => ok and valid(x)),
        rows' = sources.foldl([], (acc,x) => acc.append(relation(x,"none")))
      }
      action hold = all {s' = s, rows' = rows}
    }
    """.replace("CHECKS", " and ".join("predicates." + name for name in checks)).replace(
            "SOURCES", "[" + ",".join(sources) + "]"
        )
    )
    path = tmp_path / "rows.json"
    assert (
        simulate(
            "--init=exportRows",
            "--step=hold",
            "--max-steps=1",
            "--max-samples=1",
            f"--out-itf={path}",
            spec=oracle,
        )
        == 0
    )
    initial = json.loads(
        path.read_text(), object_hook=lambda d: int(d["#bigint"]) if "#bigint" in d else d
    )["states"][0]
    assert initial["s"] == asdict(machine.initial())
    for (source, edges), row in zip(expected.items(), initial["rows"], strict=True):
        actual = {r["event"]: r["result"] for r in row["#set"]}
        assert len(actual) == len(row["#set"])
        assert actual == edges, source
    assert {s.passed for s in expected if s.phase == "primary"} == {
        prefix + suffix for prefix in (1, 7, 15) for suffix in (0, 16, 48, 112)
    }
    print(f"{len(expected)} states, {sum(map(len, expected.values()))} edges")


def test_replay(tmp_path: Path) -> None:
    assert (
        simulate(
            "--max-steps=40",
            "--max-samples=100",
            "--n-traces=100",
            f"--out-itf={tmp_path}/trace_{{seq}}.json",
        )
        == 0
    )
    seen: list[core.State] = []
    for path in tmp_path.glob("trace_*.json"):
        replay_itf_trace(core.Lifecycle(), path.read_text(), visit=seen.append)
    assert len(seen) == 4100
    assert {"guard", "primary", "dispatch", "preflight", "done"} <= {s.phase for s in seen}


@pytest.mark.parametrize(("fault", "inv"), FAULTS)
def test_fault(tmp_path: Path, fault: str, inv: str) -> None:
    path = tmp_path / "bad.json"
    assert (
        simulate(
            "--max-steps=40",
            "--max-samples=2000",
            f"--step={fault}",
            f"--invariant={inv}",
            f"--out-itf={path}",
        )
        == 1
    )
    text = path.read_text()
    last = len(json.loads(text)["states"]) - 1
    assert last > 0
    prefix: list[core.State] = []
    with pytest.raises(ValueError, match=rf"^step {last}: "):
        replay_itf_trace(core.Lifecycle(), text, visit=prefix.append)
    assert len(prefix) == last


# The following tests use the host interfaces, not Lifecycle or its projection.
def test_host_preflight(tmp_path: Path) -> None:
    problem = _make_problem()
    plain = gate.PatchGuardGate()
    policy = gate.PatchGuardGate(AntiVacuityConfig())
    required = gate.PatchGuardGate(AntiVacuityConfig(required_ensures=("ensures x",)))
    with patch.object(gate, "_patched_index_files") as read:
        plain.preflight(problem)
        read.assert_not_called()
        plain.preflight(problem, require_pin=True)
        assert read.call_args.kwargs == dict(preflight=True, skip_if_no_dafny=True, pin_only=True)
        policy.preflight(problem)
        assert read.call_args.kwargs == dict(preflight=True, skip_if_no_dafny=True, pin_only=False)
        required.preflight(problem)
        assert read.call_args.kwargs == dict(preflight=True, skip_if_no_dafny=False, pin_only=False)
        for pid in (FP2_PLAN, FP2_INDEX):
            task = fleet.FleetTask(
                problem.model_copy(update={"problem_id": pid}),
                live.RepoSource.from_problem(problem),
                plain,
            )
            task.preflight()
            assert read.call_args.kwargs["pin_only"]
        assert read.call_count == 5
        plain.preflight(problem.model_copy(update={"problem_id": FP2_INDEX}))
        assert read.call_count == 6
        declared = problem.model_copy(update={"allowed_paths": ("*.dfy",)})
        gate.PatchGuardGate(AntiVacuityConfig(forbid_dafny_cheats=False)).preflight(declared)
        assert read.call_args.kwargs == dict(preflight=True, skip_if_no_dafny=False, pin_only=True)
        policy.preflight(declared)
        assert read.call_args.kwargs == dict(preflight=True, skip_if_no_dafny=False, pin_only=False)
    cfg = _make_config(tmp_path)
    checked = replace(cfg.tasks[0], gate=policy)
    env = RLVREnvServer({"task": checked}, _pool(["a:1", "b:1"]), tmp_path, port=0)
    try:
        for error, status, raised in (
            (OSError(), 503, gate.TransientPreflightError),
            (io.UnsupportedOperation(), 503, gate.TransientPreflightError),
            (subprocess.SubprocessError(), 503, gate.TransientPreflightError),
            (ValueError(), 422, ValueError),
        ):
            with (
                patch.object(gate, "_patched_index_files", side_effect=error),
                patch.object(env, "_reserve_slot") as reserve,
                patch.object(fleet, "NodePool") as create,
            ):
                with pytest.raises(RLVREnvError) as caught:
                    env.reset("task")
                assert caught.value.status == status
                with pytest.raises(raised):
                    fleet.FleetRunner(replace(cfg, tasks=(checked,)))
                reserve.assert_not_called()
                create.assert_not_called()
    finally:
        env._httpd.server_close()


def test_host_real_spawn_failure(tmp_path: Path) -> None:
    missing = str(tmp_path / "missing")
    with patch.object(sys, "executable", missing):
        result = gate.PatchGuardGate().inspect(_make_problem(), _sample_patch())
    assert not result.ok and result.verdict is Verdict.ERROR and result.reason == live.SCAN_FAILED
    with (
        patch.object(os, "defpath", missing),
        pytest.raises(gate.TransientPreflightError) as caught,
    ):
        gate.PatchGuardGate(mirror=tmp_path).preflight(_make_problem(), require_pin=True)
    assert isinstance(caught.value.__cause__, FileNotFoundError)


_FULL = ["guard", "inline", "builtin", "rust", "configured", "base", "patched"]
_DEFAULT = AntiVacuityConfig()
_STATIC = AntiVacuityConfig(forbid_dafny_cheats=False)
_ENSURES = AntiVacuityConfig(required_ensures=("ensures x",))


@pytest.mark.parametrize(
    ("pid", "paths", "policy", "fault", "decision", "expected"),
    [
        (FP2_INDEX, ("a.rs", "a.dfy"), _DEFAULT, fault, verdict, _FULL[:count])
        for fault, verdict, count in (
            ("length", Verdict.ERROR, 1),
            ("guard", Verdict.REJECTED_HOSTILE, 1),
            ("inline", Verdict.REJECTED_HOSTILE, 2),
            ("builtin", Verdict.REJECTED_VACUOUS, 3),
            ("apply", Verdict.REJECTED_HOSTILE, 4),
            ("protected", Verdict.REJECTED_HOSTILE, 4),
            ("rust", Verdict.REJECTED_VACUOUS, 4),
            ("read", Verdict.ERROR, 4),
            ("long", Verdict.ERROR, 4),
            ("configured", Verdict.REJECTED_VACUOUS, 5),
            ("base", Verdict.ERROR, 6),
            ("patched", Verdict.REJECTED_VACUOUS, 7),
            ("success", None, 7),
        )
    ]
    + [
        pytest.param(FP2_CORE, ("a.lean",), None, "success", None, _FULL[:3], id="rust-plain"),
        pytest.param(
            FP2_PLAN,
            ("a.py",),
            _STATIC,
            "configured",
            Verdict.REJECTED_VACUOUS,
            [*_FULL[:3], "configured"],
            id="planner-configured",
        ),
        pytest.param(
            FP2_PLAN,
            ("a.py",),
            None,
            "builtin",
            Verdict.REJECTED_VACUOUS,
            _FULL[:3],
            id="planner-builtin",
        ),
        pytest.param("plain", ("a.py",), None, "success", None, ["guard"], id="plain"),
        pytest.param(
            "plain", ("a.py",), _STATIC, "success", None, ["guard", "configured"], id="static"
        ),
        pytest.param(
            "plain",
            ("a.py",),
            _DEFAULT,
            "success",
            None,
            ["guard", "configured", "base"],
            id="base-only",
        ),
        pytest.param(
            "plain",
            ("a.py",),
            _ENSURES,
            "success",
            None,
            ["guard", "configured", "base", "patched"],
            id="ensures",
        ),
        pytest.param(
            "plain",
            ("a.py",),
            None,
            "length",
            Verdict.REJECTED_HOSTILE,
            ["guard"],
            id="ordinary-length",
        ),
    ],
)
def test_host_inspection(
    pid: str,
    paths: tuple[str, ...],
    policy: AntiVacuityConfig | None,
    fault: str,
    decision: Verdict | None,
    expected: list[str],
) -> None:
    problem = _make_problem().model_copy(update={"problem_id": pid, "allowed_paths": paths})
    checker = gate.PatchGuardGate(policy)
    reads: list[str] = []
    seen: list[str] = []

    def observe(stage: str) -> bool:
        seen.append(stage)
        # Later checks would also fail; they must never be reached.
        return fault != "success" and (stage == fault or len(seen) > len(expected))

    def guard(*args: Any, **kwargs: Any) -> PatchGuardResult:
        bad = observe("guard")
        return PatchGuardResult(
            not bad and fault != "length", paths, gate.PATH_TOO_LONG if fault == "length" else "bad"
        )

    def index(repo: Path, sha: str, diff: str | None, **kwargs: Any) -> dict[str, str]:
        reads.append("rust" if kwargs.get("protected") else "base" if diff is None else "patched")
        if kwargs.get("protected"):
            if observe("rust"):
                raise gate._RustPolicyViolation
            if fault == "apply":
                raise gate._PatchApplyViolation
            if fault == "protected":
                raise gate._ProtectedTestViolation
            if fault == "long":
                raise gate._PathTooLong("length")
            if fault == "read":
                raise OSError
        return {"stage": "base" if diff is None else "patched"}

    def report(data: str | dict[str, str], policy: AntiVacuityConfig) -> AntiVacuityReport:
        stage = (
            data["stage"]
            if isinstance(data, dict)
            else "builtin"
            if policy.fp2_problem
            else "configured"
        )
        return AntiVacuityReport(not observe(stage), (), "diagnostic")

    def inline(problem: str, diff: str) -> bool:
        return observe("inline")

    with patch.multiple(
        gate,
        inspect_unified_diff=guard,
        inline_tests_changed=inline,
        check_static_anti_vacuity=report,
        check_workspace_anti_vacuity=report,
        _patched_index_files=index,
    ):
        result = checker._inspect(problem, "patch")
    assert seen == expected
    assert reads == [stage for stage in expected if stage in ("rust", "base", "patched")]
    assert result.ok == (decision is None) and result.verdict is decision
    assert result.touched_paths == (
        () if fault == "length" and decision is Verdict.ERROR else paths
    )


def test_host_incomplete_inspection() -> None:
    with patch.object(core, "transition", return_value=core.State("guard")):
        result = gate.PatchGuardGate()._inspect(_make_problem(), _sample_patch())
    assert not result.ok and result.verdict is Verdict.ERROR


def test_host_refused_event() -> None:
    """A core that decides nothing must neither pass a bad patch nor clear an output."""
    problem, hostile = _make_problem(), _sample_patch("verify_full.py")
    passing = '{"targets":{"x":"passed"}}'
    checker = gate.PatchGuardGate(AntiVacuityConfig(expected_targets=("x",)))
    assert checker._inspect(problem, hostile).verdict is Verdict.REJECTED_HOSTILE
    assert checker.check_verifier_output(passing) is None

    def refuse(state: core.State, event: str) -> core.State:
        return state

    # inspect() runs in a child process, which would not see this patch.
    with patch.object(core, "transition", refuse):
        result = checker._inspect(problem, hostile)
        output = checker.check_verifier_output(passing)
    assert not result.ok and result.verdict is Verdict.ERROR
    assert result.reason == "incomplete patch inspection"
    assert output is not None


def test_host_result_windows() -> None:
    checker = gate.PatchGuardGate(AntiVacuityConfig(expected_targets=("x",)))
    with patch.object(core, "transition", wraps=core.transition) as advance:
        with (
            patch.object(gate, "_patched_index_files", side_effect=io.UnsupportedOperation),
            pytest.raises(gate.TransientPreflightError),
        ):
            checker.preflight(_make_problem())
        assert gate.PatchGuardGate().check_verifier_output("") is None
        assert checker.check_verifier_output("{}") == "expected target x missing"
        assert checker.check_verifier_output('{"targets":{"x":"passed"}}') is None
    assert [(c.args[0].phase, c.args[1]) for c in advance.call_args_list] == [
        ("preflight", "io"),
        ("output", "absent"),
        ("output", "missing"),
        ("output", "matched"),
    ]


def test_host_dispatch_window() -> None:
    stops: queue.Queue[bool] = queue.Queue()
    runner = Mock()

    def stop(reason: str, *, cancel_replays: bool) -> None:
        stops.put(cancel_replays)

    runner.stop.side_effect = stop
    with (
        patch.object(core, "transition", wraps=core.transition) as advance,
        fleet._dispatch_signals(runner),
    ):
        handler = signal.getsignal(signal.SIGTERM)
        assert callable(handler)
        for force in (False, True, True):
            handler(signal.SIGTERM, None)
            assert stops.get(timeout=5) is force
    assert [(c.args[0].phase, c.args[0].passed, c.args[1]) for c in advance.call_args_list] == [
        ("dispatch", n, "byte") for n in range(3)
    ]


def test_host_base_on_plain_edit() -> None:
    checker = gate.PatchGuardGate(AntiVacuityConfig())
    with patch.object(gate, "_patched_index_files", side_effect=OSError) as read:
        result = checker._inspect(_make_problem(), _sample_patch())
    assert result.verdict is Verdict.ERROR and result.touched_paths == ("app.py",)
    assert read.call_count == 1 and read.call_args.args[2] is None
    assert read.call_args.kwargs == {"skip_if_no_dafny": True}


def test_host_output_order() -> None:
    problem = _make_problem()
    checker = gate.PatchGuardGate(AntiVacuityConfig(expected_targets=("x",)))
    assert checker.check_verifier_output("{}") == "expected target x missing"
    assert checker.check_verifier_output('{"targets":{"x":"passed"}}') is None
    attempt = live.build_live_attempt(
        problem,
        contributor_id="one",
        model=ModelInfo(family="a", model_name="b"),
        hypothesis="test",
        diff=live.DiffResult(_sample_patch(), ("app.py",), problem.base_sha),
        metadata={},
    )
    for reject, code in ((True, 0), (False, 1), (False, 0)):
        worker = StubWorker(
            "witness",
            "other",
            problem.base_sha,
            verify_handler=lambda _cmd, _diff, rc=code: (rc, '{"score":1}', False, True),
        )
        spy = Mock(spec=live.SubmissionGate, hostile_commands=())
        spy.inspect.return_value = live.GateDecision(ok=not reject)
        spy.check_verifier_output.return_value = None
        args: dict[str, Any] = dict(
            gate=spy,
            witness=lambda w=worker: w,
            source=live.RepoSource.from_problem(problem),
            session_daemon_id="work",
            session_base_sha=problem.base_sha,
            session_host="work",
        )
        screen = live.screen_with_remote_witness(
            problem, attempt, policy=live.WitnessScreenPolicy(command=("screen",)), **args
        )
        assert screen.passed == (not reject and not code)
        receipt, _ = live.verify_with_remote_witness(problem, attempt, **args)
        assert (receipt.verdict is Verdict.PASS) == screen.passed
        assert spy.check_verifier_output.call_count == (2 if screen.passed else 0)
        assert len(worker.verify_cmds) == (0 if reject else 2)


def test_host_fallback() -> None:
    for strict in (True, False):
        for opted in (True, False):
            host = _pool(["a:1", "a:2"], allow_same_host_witness=opted)
            node = _pool(["a:1"])
            expected = opted and not strict
            assert (host.acquire_pair(timeout_s=0, require_jailed=strict) is not None) == expected
            assert (
                node.acquire_pair(timeout_s=0, require_jailed=strict, allow_same_node_witness=opted)
                is not None
            ) == expected
    dedicated = _pool(["a:1"], witness_host="b")
    assert dedicated.acquire_pair(timeout_s=0, allow_same_node_witness=True) is None


def test_host_writer_race(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _make_config(tmp_path, evidence_floor=EvidenceLevel.LIMITED)
    template = _make_outcome(_make_config(tmp_path / "other", evidence_floor=EvidenceLevel.LIMITED))
    fleet.FleetRunner(cfg)
    barrier = threading.Barrier(2, timeout=5)
    writers: set[int] = set()
    lock = threading.Lock()

    def hook(when: str, sql: str) -> None:
        if when == "before" and sql == "BEGIN IMMEDIATE":
            with lock:
                if threading.get_ident() in writers:
                    return
                writers.add(threading.get_ident())
            barrier.wait()

    hook_statements(monkeypatch, hook)
    with ThreadPoolExecutor(2) as pool:
        jobs = [pool.submit(republish, cfg, template, publication_id="same") for _ in range(2)]
        assert all(job.result(timeout=10).promoted for job in jobs)
    assert len(writers) == 2 and len(batches(cfg)) == 1
    assert len(LedgerStore(tmp_path).list_receipts()) == 1


def test_host_failed_agent_start(tmp_path: Path) -> None:
    runner = fleet.FleetRunner(_make_config(tmp_path, concurrency=1), pool=_pool(["a:1", "b:1"]))
    start = threading.Thread.start

    def refuse(thread: threading.Thread) -> None:
        if thread.name.startswith("fleet-agent"):
            raise RuntimeError("agent thread refused")
        start(thread)

    with (
        patch.object(threading.Thread, "start", refuse),
        patch.object(runner, "_worker_loop") as loop,
        pytest.raises(RuntimeError, match="agent thread refused"),
    ):
        runner.run()
    loop.assert_not_called()
    assert runner._phase == "stopped" and not runner._pending
    assert runner.summary.stop_reason == "agent submission failed"


def _signal_child(root: Path) -> None:
    cfg = _make_config(root, evidence_floor=EvidenceLevel.LIMITED)
    runner = fleet.FleetRunner(cfg)
    problem = cfg.tasks[0].problem
    template = _make_outcome(_make_config(root / "other", evidence_floor=EvidenceLevel.LIMITED))
    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    blocked, release, inserted = (threading.Event() for _ in range(3))
    real = fleet.guarded_frontier

    def hold(*args: Any, **kwargs: Any) -> Any:
        snapshot = real(*args, **kwargs)
        blocked.set()
        assert release.wait(5)
        return snapshot

    def pause_commit(when: str, sql: str) -> None:
        if when == "after" and sql.startswith("INSERT INTO batches"):
            inserted.set()
            assert release.wait(5)

    # Exercise the transaction boundary here. test_sync_stop_during_verify in
    # test_live_agent_and_rlvr.py checks the real runner-to-agent callback.
    def check() -> None:
        if runner._cancel_replay.is_set():
            raise live.ReplayDeferred

    with (
        fleet._dispatch_signals(runner),
        ThreadPoolExecutor(2) as pool,
        pytest.MonkeyPatch.context() as hooks,
        patch.object(fleet, "guarded_frontier", hold),
    ):
        refresh = pool.submit(runner._refresh_frontier, problem)
        try:
            assert blocked.wait(5)
            hook_statements(hooks, pause_commit)
            late = pool.submit(republish, cfg, template, check=check)
            assert inserted.wait(5)
            os.kill(os.getpid(), signal.SIGINT)
            assert runner._stop.wait(5)
            with runner._lock:
                assert runner.summary.stop_reason == f"signal {signal.SIGINT.value}"
                assert not runner._cancel_replay.is_set()
            os.kill(os.getpid(), signal.SIGTERM)
            assert runner._cancel_replay.wait(5)
        finally:
            release.set()
        with pytest.raises(live.ReplayDeferred):
            late.result(timeout=5)
        assert refresh.result(timeout=5).seed is None
    assert runner._phase == "escalated" and not batches(cfg)
    assert all(signal.getsignal(sig) == handler for sig, handler in previous.items())


def test_host_real_signals(tmp_path: Path) -> None:
    subprocess.run(
        [sys.executable, "-B", str(Path(__file__).resolve()), str(tmp_path)], timeout=25, check=True
    )


if __name__ == "__main__":
    _signal_child(Path(sys.argv[1]))
