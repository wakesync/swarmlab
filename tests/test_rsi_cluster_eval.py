"""Firecracker cluster evaluator: node admission, retries, grading parity and firewall."""

from __future__ import annotations

import base64
import contextlib
import hashlib
import importlib.util
import json
import subprocess
import sys
import threading
import time
import zlib
from collections.abc import Callable, Generator
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from swarmlab.contracts import DEFAULT_HARNESS_POLICY
from swarmlab.rsi import cluster_eval
from swarmlab.rsi.cluster_eval import (
    GUEST_DRIVER,
    ClusterError,
    FirecrackerEvaluator,
    WorkerClient,
    WorkerFault,
    check_worker_url,
    parse_cpu_verdict,
    parse_ticket_outputs,
)
from swarmlab.rsi.harness_rsi import CPU_PACK, TICKET_PACK, RSIArchive

ROOT = Path(__file__).resolve().parents[1]
TOKEN = "worker-token-" + "x" * 32


def _load_cli() -> Any:
    name = "run_harness_rsi_cluster"
    spec = importlib.util.spec_from_file_location(name, ROOT / f"scripts/{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    previous, path = sys.dont_write_bytecode, list(sys.path)
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode, sys.path[:] = previous, path
    return module


cli = _load_cli()


def _no_sleep(_seconds: float) -> None:
    return None


def _evaluator(*workers: Any, **options: Any) -> FirecrackerEvaluator:
    options.setdefault("sleep", _no_sleep)
    return FirecrackerEvaluator([WorkerClient(w.url, TOKEN) for w in workers], **options)


def _cpu(evaluator: FirecrackerEvaluator, level: int = 4) -> Any:
    return evaluator.run_cpu({}, "task", f"LEVEL = {level}\n", reps=9)


def _posts(worker: Any) -> list[tuple[str, str]]:
    return [r for r in worker.requests if r[0] != "GET"]


@pytest.fixture
def worker() -> Generator[Any]:
    with cli.MockWorker(TOKEN) as mock:
        yield mock


# ---------------------------------------------------------------------------
# Node admission
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "health",
    [
        {"witness_only": True},
        {"witness_only": None},
        {"exclusive_verify": True},
        {"exclusive_verify": None},
        {"hardware": "process"},
        {"hardware": "gpu_l4"},
        {"hardware": None},
        {"ok": False},
        {"ok": 1},
        {"draining": True},
    ],
)
def test_ineligible_node_never_gets_a_session(health: dict[str, object]) -> None:
    with cli.MockWorker(TOKEN, "bad", health) as bad:
        evaluator = _evaluator(bad)
        with pytest.raises(ClusterError, match="no eligible Firecracker node"):
            evaluator.check_nodes()
        with pytest.raises(ClusterError):
            _cpu(evaluator)
        assert _posts(bad) == []


def _status(evaluator: FirecrackerEvaluator) -> dict[str, Any]:
    return evaluator.status()


def test_witness_and_unsandboxed_nodes_are_skipped(worker: Any) -> None:
    with (
        cli.MockWorker(TOKEN, "witness", {"witness_only": True}) as witness,
        cli.MockWorker(TOKEN, "process", {"hardware": "process"}) as process,
    ):
        evaluator = _evaluator(witness, process, worker)
        evaluator.check_nodes(probe_guest=True)
        for _ in range(4):
            assert _cpu(evaluator).speedup == 4.0
        assert _posts(witness) == _posts(process) == []
        status = _status(evaluator)
        assert status["nodes"] == ["mock-node"] and len(status["excluded_nodes"]) == 2


def test_node_that_becomes_a_witness_is_dropped(worker: Any) -> None:
    evaluator = _evaluator(worker)
    evaluator.check_nodes()
    worker.health["witness_only"] = True
    with pytest.raises(ClusterError):
        _cpu(evaluator)
    assert _posts(worker) == []


def test_two_urls_for_one_daemon_are_refused(worker: Any) -> None:
    with cli.MockWorker(TOKEN, "alias") as alias:
        alias.daemon_id = worker.daemon_id
        evaluator = _evaluator(worker, alias)
        evaluator.check_nodes()
        assert len(_status(evaluator)["nodes"]) == 1


def test_guest_without_python_is_excluded_by_the_probe(
    worker: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    def missing(_session_id: str, _cmd: str) -> dict[str, object]:
        assert all(module in _cmd for module in ("sqlite3", "ctypes", "resource"))
        return {"exit_code": 127, "stdout": ""}

    monkeypatch.setattr(worker, "_exec", missing)
    with pytest.raises(ClusterError, match=r"no Python 3\.12"):
        _evaluator(worker).check_nodes(probe_guest=True)
    assert worker.sessions == {}


@pytest.mark.parametrize(
    "url",
    [
        "http://example.com:18910",
        "http://169.254.169.254",
        "http://[fe80::1]",
        "http://240.0.0.1",
        "http://192.0.2.1",
        "http://8.8.8.8:18910",
        "http://0.0.0.0:18910",
        "http://u:p@10.0.0.1",
        "http://10.0.0.1/path",
        "ftp://10.0.0.1",
        "10.0.0.1:18910",
    ],
)
def test_unsafe_worker_urls(url: str) -> None:
    with pytest.raises(ValueError, match="worker URL"):
        check_worker_url(url)


def test_worker_url_and_token_rules() -> None:
    assert check_worker_url("http://10.77.0.1:18910/") == "http://10.77.0.1:18910"
    with pytest.raises(ValueError, match="worker token"):
        WorkerClient("http://10.77.0.1:18910", "short")
    client = WorkerClient("http://10.77.0.1:18910", TOKEN)
    assert TOKEN not in repr(client)
    with pytest.raises(ValueError, match="unique"):
        FirecrackerEvaluator([client, client])


# ---------------------------------------------------------------------------
# VM lifecycle and retries
# ---------------------------------------------------------------------------


def _fail_first(method: str, suffix: str, status: int, count: int) -> Callable[..., int | None]:
    left = [count]

    def fault(got: str, path: str) -> int | None:
        if got == method and path.endswith(suffix) and left[0]:
            left[0] -= 1
            return status
        return None

    return fault


def test_every_grade_uses_a_fresh_vm_and_deletes_it(worker: Any) -> None:
    evaluator = _evaluator(worker)
    # Hex digests barely compress, so this needs several upload chunks.
    noise = "".join(hashlib.sha256(str(i).encode()).hexdigest() for i in range(2000))
    evaluator.run_cpu({"pad": noise}, "task", "LEVEL = 4\n", reps=9)
    assert sum(path.endswith("/exec") for _, path in worker.requests) > 2
    _cpu(evaluator)
    assert worker.jobs[0]["files"]["pad"] == noise
    assert sum(r == ("POST", "/v1/sessions") for r in worker.requests) == 2
    assert worker.sessions == {}


def test_transient_failure_is_retried_on_another_node(worker: Any) -> None:
    with cli.MockWorker(TOKEN, "second") as second:
        worker.fault = _fail_first("POST", "/v1/sessions", 503, 99)
        evaluator = _evaluator(worker, second)
        assert _cpu(evaluator).speedup == 4.0
        assert len(second.jobs) == 1 and _status(evaluator)["vm_retries"] == 1


@pytest.mark.parametrize("suffix", ["/exec", "/v1/sessions"])
def test_persistent_failure_is_unmeasured_not_wrong(worker: Any, suffix: str) -> None:
    worker.fault = _fail_first("POST", suffix, 502, 99)
    with pytest.raises(ClusterError, match="gave up after 3 VMs") as caught:
        _cpu(_evaluator(worker, attempts=3))
    assert TOKEN not in str(caught.value) and worker.sessions == {}


def test_busy_worker_is_waited_for_without_using_attempts(worker: Any) -> None:
    worker.fault = _fail_first("POST", "/v1/sessions", 429, 5)
    assert _cpu(_evaluator(worker, attempts=1)).speedup == 4.0
    worker.fault = _fail_first("POST", "/v1/sessions", 429, 99)
    with pytest.raises(ClusterError, match="capacity"):
        _cpu(_evaluator(worker, busy_wait_s=0.0))


def test_refused_request_is_not_retried(worker: Any) -> None:
    evaluator = FirecrackerEvaluator([WorkerClient(worker.url, "y" * 40)], sleep=_no_sleep)
    with pytest.raises(ClusterError, match="HTTP 401"):
        _cpu(evaluator)
    assert len(worker.requests) == 1


def test_unreachable_node_is_unmeasured() -> None:
    evaluator = FirecrackerEvaluator(
        [WorkerClient("http://127.0.0.1:1", TOKEN)], attempts=2, sleep=_no_sleep
    )
    with pytest.raises(ClusterError, match="unreachable"):
        _cpu(evaluator)


def test_failed_delete_keeps_the_result(worker: Any) -> None:
    worker.fault = _fail_first("DELETE", "", 503, 99)
    evaluator = _evaluator(worker)
    assert _cpu(evaluator).passed
    assert _status(evaluator)["vms_left_to_idle_reaper"] == 1


def test_per_node_concurrency_is_bounded(worker: Any) -> None:
    def slow(job: dict[str, Any]) -> object:
        time.sleep(0.05)
        return cli.mock_result(job)

    worker.result = slow
    evaluator = _evaluator(worker, per_node=2)
    threads = [threading.Thread(target=_cpu, args=(evaluator,)) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(worker.jobs) == 8 and worker.peak == 2


def test_stopping_ends_the_wait_for_a_slot(worker: Any) -> None:
    evaluator = _evaluator(worker)
    evaluator.stopping = lambda: True
    with pytest.raises(ClusterError, match="stopping"):
        _cpu(evaluator)


# ---------------------------------------------------------------------------
# Guest replies
# ---------------------------------------------------------------------------


def _report(**changes: Any) -> str:
    good = cli.mock_result({"kind": "cpu", "source": "LEVEL = 4", "reps": 9})
    return json.dumps({**good, **changes})


def test_cpu_report_is_recomputed() -> None:
    assert parse_cpu_verdict(_report(), 9).speedup == 4.0
    failed = _report(
        verdict="fail", hidden_passed=False, speedup=None, improved=False, abba_ns=[], error="x"
    )
    assert parse_cpu_verdict(failed, 9).passed is False


@pytest.mark.parametrize(
    "changes",
    [
        {"speedup": 900.0},
        {"speedup": float("nan")},
        {"speedup": None},
        {"hidden_passed": False},
        {"public_passed": False},
        {"abba_ns": []},
        {"abba_ns": [[1, 1, 1, 1]] * 9},
        {"abba_ns": [[4_000_000, True, 1_000_000, 4_000_000]] * 9},
        {"abba_ns": [[1_000_000] * 4] * 9, "speedup": 1.0},
        {"verdict": "fail"},
        {"verdict": "maybe"},
        {"infra_error": "worker failed"},
        {"improved": 1},
        {"extra": 1},
    ],
)
def test_inconsistent_cpu_report_is_unmeasured(changes: dict[str, Any]) -> None:
    with pytest.raises(WorkerFault):
        parse_cpu_verdict(_report(**changes), 9)


@pytest.mark.parametrize("code", [400, 401, 403])
@pytest.mark.parametrize("probe", [True, False])
def test_refused_session_excluded(worker: Any, code: int, probe: bool) -> None:
    with cli.MockWorker(TOKEN, "healthy") as healthy:
        worker.fault = _fail_first("POST", "/v1/sessions", code, 99)
        evaluator = _evaluator(worker, healthy, attempts=1)
        evaluator.check_nodes(probe_guest=probe)
        assert _cpu(evaluator).speedup == 4.0
        assert _status(evaluator)["nodes"] == ["healthy"]
        assert len(_posts(worker)) == 1


@pytest.mark.parametrize("code", [400, 401, 403])
@pytest.mark.parametrize("preflight", [True, False])
def test_refused_health_excluded(worker: Any, code: int, preflight: bool) -> None:
    with cli.MockWorker(TOKEN, "healthy") as healthy:
        worker.fault = _fail_first("GET", "/v1/health", code, 99)
        evaluator = _evaluator(worker, healthy, attempts=1)
        if preflight:
            evaluator.check_nodes()
            assert _status(evaluator)["nodes"] == ["healthy"]
        assert _cpu(evaluator).speedup == 4.0
        assert _status(evaluator)["nodes"] == ["healthy"]
        assert worker.requests == [("GET", "/v1/health")]


@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
def test_strict_numbers(constant: str) -> None:
    with pytest.raises(WorkerFault):
        parse_ticket_outputs('[{"value":' + constant + "}]", 1, 1)
    assert not cli.case_matches({"expected": float(constant)}, (float(constant),))


def test_deep_answer() -> None:
    value: object = 0
    for _ in range(sys.getrecursionlimit() + 10):
        value = [value]
    assert not cli.case_matches({"expected": 0}, (value,))


def test_shutdown_not_verifier_error(worker: Any, tmp_path: Path) -> None:
    evaluator = _evaluator(worker)
    evaluator.stopping = lambda: True
    task = cli.ClusterSmokeTasks(evaluator).open(TICKET_PACK, "query", tmp_path)
    with pytest.raises(cli.Stopping):
        task.grade(task.base)
    assert not worker.jobs


def test_shutdown_leaves_no_error_episodes(tmp_path: Path) -> None:
    with _loop(tmp_path) as (loop, mock):
        loop._evaluator.stopping = lambda: True
        loop.run(1)
        status = json.loads((tmp_path / "state/status.json").read_text())
        assert status["train_errors"] == 0 and not mock.jobs
        episodes = tmp_path / "state/episodes.jsonl"
        assert not episodes.exists() or not episodes.read_text()


def test_incumbent_ticket_child_outage(tmp_path: Path) -> None:
    with _loop(tmp_path) as (loop, mock):

        def result(job: dict[str, Any]) -> object:
            if job["kind"] == "ticket" and job["source"].strip() in ("LEVEL = 2", "LEVEL = 0"):
                return [None] * len(job["inputs"])
            return cli.mock_result(job)

        mock.result = result
        loop.run(1)
        record = loop.archive.records()[0]
        assert record.train_gate.incumbent_error_rate > 0
        assert not record.promoted and record.holdout_gate is None
        assert loop.archive.load_incumbent() == DEFAULT_HARNESS_POLICY


def test_ticket_outputs() -> None:
    assert parse_ticket_outputs('[{"value": 1}, null]', 2, 1) == [(1,), None]
    assert parse_ticket_outputs('[{"value": 1}, null]', 4, 1) == [(1,), None, None, None]
    for bad in ("", "{}", "[1]", '[{"value": 1}]', "[null]", '[{"value": 1, "x": 2}, null]'):
        with pytest.raises(WorkerFault):
            parse_ticket_outputs(bad, 2, 1)


# ---------------------------------------------------------------------------
# Real packs. The guest driver runs as a local process on trusted sources only.
# ---------------------------------------------------------------------------


def _drive(tmp_path: Path) -> Callable[[dict[str, Any]], object]:
    def result(job: dict[str, Any]) -> object:
        packed = zlib.compress(json.dumps(job).encode())
        path = tmp_path / "job"
        path.write_bytes(base64.b64encode(packed))
        argv = [str(path), hashlib.sha256(packed).hexdigest()]
        proc = subprocess.run(
            [sys.executable, "-I", "-B", "-S", "-c", GUEST_DRIVER, *argv],
            capture_output=True,
            text=True,
            timeout=90,
            check=True,
        )
        return json.loads(proc.stdout)

    return result


def test_held_out_tasks_stay_sealed(worker: Any, tmp_path: Path) -> None:
    tasks = cli.ClusterPackTasks(_evaluator(worker))
    assert (len(tasks.keys("train")), len(tasks.keys("held_out"))) == (16, 8)
    for index, (pack, task_id) in enumerate(tasks.keys("held_out")):
        with pytest.raises(ValueError, match="held"):
            tasks.open(pack, task_id, tmp_path / str(index))
    assert worker.requests == []


def _missing_child(job: dict[str, Any]) -> list[None]:
    return [None] * len(job["inputs"])


def test_local_grader_is_never_used(
    worker: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("candidate code would run on the coordinator")

    monkeypatch.setattr(cli.cpu_pack, "verify_candidate", refuse)
    monkeypatch.setattr(cli.ticket_pack, "verify_visible_cases", refuse)
    monkeypatch.setattr(cli.ticket_pack, "verify_ticket_patch", refuse)
    tasks = cli.ClusterPackTasks(_evaluator(worker))
    for index, (pack, task_id) in enumerate(tasks.keys("train")):
        if pack != CPU_PACK:
            worker.result = _missing_child
            with pytest.raises(cli.VerifierError, match="baseline"):
                tasks.open(pack, task_id, tmp_path / str(index)).grade("LEVEL = 4\n")
            continue
        grade = tasks.open(pack, task_id, tmp_path / str(index)).grade("LEVEL = 4\n")
        assert grade.passed is (pack == CPU_PACK)


def test_ticket_job_carries_no_expected_values(worker: Any, tmp_path: Path) -> None:
    task = cli.ClusterPackTasks(_evaluator(worker)).open(TICKET_PACK, "query", tmp_path)
    worker.result = _missing_child
    with pytest.raises(cli.VerifierError, match="baseline"):
        task.grade("broken")
    job, reference = worker.jobs[:2]
    assert reference["source"] == task.base
    assert reference["inputs"] == job["inputs"][: reference["visible"]]
    assert reference["visible"] < job["visible"] and "expected" not in reference
    assert job["files"] == {} and "expected" not in json.dumps(job["inputs"])
    assert set(job) == {
        *("kind", "files", "child", "task_id", "source"),
        *("inputs", "visible", "case_timeout_s"),
    }


@pytest.mark.slow
def test_ticket_grades_match_the_local_verifier(worker: Any, tmp_path: Path) -> None:
    worker.result = _drive(tmp_path)
    remote = cli.ClusterPackTasks(_evaluator(worker)).open(TICKET_PACK, "query", tmp_path / "a")
    local = cli.PackTasks(cli.VerifyLanes(1)).open(TICKET_PACK, "query", tmp_path / "b")
    assert remote.prompt == local.prompt
    base = local.base
    sources = [
        base,
        base.replace("parse_qs(raw)", "parse_qs(raw, keep_blank_values=True)"),
        base.replace(
            "return parse_qs(raw)", "return {'x': ['']} if raw == 'x=' else parse_qs(raw)"
        ),
        "def (",
    ]
    grades = [remote.grade(source) for source in sources]
    assert grades == [local.grade(source) for source in sources]
    assert [g.passed for g in grades] == [False, True, False, False]


@pytest.mark.slow
def test_cpu_grades_with_the_real_driver(worker: Any, tmp_path: Path) -> None:
    worker.result = _drive(tmp_path)
    tasks = cli.ClusterPackTasks(_evaluator(worker))
    task = tasks.open(CPU_PACK, "dedup", tmp_path / "cpu", allow_held_out=True)
    good = task.grade("def solve(keys):\n    return list(dict.fromkeys(reversed(keys)))[::-1]\n")
    assert good.passed and good.speedup > 1.15
    bad = task.grade("def solve(keys):\n    return []\n")
    assert not bad.passed and bad.summary == "public tests failed"


def test_oversized_source_is_wrong_not_unmeasured(worker: Any) -> None:
    task = cli.ClusterSmokeTasks(_evaluator(worker)).open(CPU_PACK, "smoke-train-0", Path())
    assert not task.grade("#" * (cluster_eval.MAX_SOURCE_BYTES + 1)).passed
    assert worker.requests == []


# ---------------------------------------------------------------------------
# Loop
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def _loop(tmp_path: Path, chat: Any = None, *, mode: str = "smoke") -> Generator[tuple[Any, Any]]:
    with cli.MockWorker(TOKEN) as mock:
        evaluator = _evaluator(mock, per_node=4, attempts=2)
        settings = cli.LoopSettings(
            eval_tier="eval",
            escalate_tier="strong",
            proposer_tiers=("a",),
            seeds=1,
            candidates=2,
            concurrency=4,
            mode=mode,
        )
        loop = cli.ClusterRSILoop(
            evaluator,
            RSIArchive(tmp_path / "state"),
            cli.ClusterSmokeTasks(evaluator),
            chat or cli.smoke_chat,
            cli.Budget(1.0),
            settings,
        )
        yield loop, mock


def test_live_cluster_status(tmp_path: Path) -> None:
    with _loop(tmp_path, mode="live") as (_, mock):
        status = json.loads((tmp_path / "state/status.json").read_text())
        assert status["security_acceptance"] is False
        assert status["cluster"]["isolation"] == "cpu_firecracker"
        assert status["witness_verified"] is False
        assert not mock.requests


@pytest.mark.parametrize("timeout", [0, -1, 1801, True])
def test_invalid_command_timeout_never_sent(worker: Any, timeout: int) -> None:
    with pytest.raises(ValueError, match="timeout"):
        WorkerClient(worker.url, TOKEN).exec("a" * 32, "true", timeout_s=timeout)
    assert not worker.requests


def test_incumbent_outage_is_never_a_candidate_win(tmp_path: Path) -> None:
    with _loop(tmp_path) as (loop, mock):

        def result(job: dict[str, Any]) -> object:
            # The default policy always writes LEVEL = 2. Its reports are all unusable.
            return "broken" if "LEVEL = 2" in job["source"] else cli.mock_result(job)

        mock.result = result
        loop.run(1)
        records = loop.archive.records()
        assert records and not any(r.promoted for r in records)
        gate = records[0].train_gate
        assert gate.incumbent_error_rate == 1.0 and gate.mean_delta == 0.0
        assert gate.verdict != "PROMOTE" and records[0].holdout_gate is None
        assert loop.archive.load_incumbent() == DEFAULT_HARNESS_POLICY


def test_held_out_evidence_stays_sealed(tmp_path: Path) -> None:
    prompts: list[str] = []

    def chat(tier: str, messages: Any, **kwargs: Any) -> Any:
        if kwargs["affinity"].startswith("hrsi-proposer-"):
            prompts.append(json.dumps(messages))
        return cli.smoke_chat(tier, messages, **kwargs)

    with _loop(tmp_path, chat) as (loop, mock):

        def result(job: dict[str, Any]) -> object:
            return "held-out-detail" if "held_out" in job["task_id"] else cli.mock_result(job)

        mock.result = result
        loop.run(2)
        assert any("held_out" in job["task_id"] for job in mock.jobs)
        record = loop.archive.records()[0]
        assert record.train_gate.verdict == "PROMOTE" and record.holdout_verdict == "FAIL"
        assert not record.promoted
    assert len(prompts) == 2 and "FAIL" in prompts[1]
    texts = prompts + [p.read_text() for p in (tmp_path / "state").iterdir()]
    assert not any("smoke-held_out" in t or "held-out-detail" in t for t in texts)
    rows = (tmp_path / "state/episodes.jsonl").read_text().splitlines()
    assert rows and all(json.loads(row)["split"] == "train" for row in rows)


def test_outage_before_a_generation_costs_no_model_calls(tmp_path: Path) -> None:
    calls: list[str] = []

    def chat(tier: str, messages: Any, **kwargs: Any) -> Any:
        calls.append(tier)
        return cli.smoke_chat(tier, messages, **kwargs)

    with _loop(tmp_path, chat) as (loop, mock):
        mock.health["ok"] = False
        with pytest.raises(ClusterError):
            loop.run(1)
    assert calls == []


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def test_mock_cluster_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    state = tmp_path / "state"
    args = ["--dry-run-mock-cluster", "--state-dir", str(state), "--generations", "2"]
    assert cli.main([*args, "--live-policy-out", str(state / "live.json")]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert (summary["promoted"], summary["records"], summary["mode"]) == (1, 3, "smoke")
    assert sorted(summary["cluster"]["nodes"]) == ["mock-1", "mock-2"]
    assert len(summary["cluster"]["excluded_nodes"]) == 2
    status = json.loads((state / "status.json").read_text())
    assert status["cluster"]["isolation"] == "cpu_firecracker"
    assert status["allow_unsandboxed_reason"] == ""
    assert status["security_acceptance"] is False
    assert status["witness_verified"] is False
    for path in state.iterdir():
        assert "smoke-held_out" not in path.read_text(), path.name


def test_cli_refusals(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(cli.TOKEN_ENV, "router-secret")
    token = tmp_path / "worker.token"
    token.write_text(TOKEN + "\n")
    base = ["--state-dir", str(tmp_path / "state")]
    nodes = ["--nodes", "http://127.0.0.1:1"]
    live = [*base, "--worker-token-file", str(token)]
    mock = [*base, "--dry-run-mock-cluster"]
    cases = [
        (base, "--nodes is required"),
        ([*base, *nodes], "--worker-token-file is required"),
        ([*live, "--nodes", "http://example.com"], "private IP"),
        ([*live, *nodes], "no eligible Firecracker node"),
        ([*mock, *nodes], "takes no nodes"),
        ([*mock, "--live-policy-out", str(tmp_path / "x")], "inside --state-dir"),
    ]
    for argv, message in cases:
        assert cli.main(argv) == 2
        err = capsys.readouterr().err
        assert message in err and TOKEN not in err and "router-secret" not in err
    with pytest.raises(SystemExit):
        cli.main([*live, *nodes, "--allow-unsandboxed-reason", "x"])


def test_delete_session_allows_for_cgroup_drain() -> None:
    client = WorkerClient("http://127.0.0.1:1", TOKEN)
    with patch.object(client._opener, "open") as request:
        request.return_value.__enter__.return_value.read.return_value = b'{"ok":true}'
        client.delete_session("a" * 32)
    assert request.call_args.args[0].get_method() == "DELETE"
    assert request.call_args.kwargs["timeout"] == 90.0
