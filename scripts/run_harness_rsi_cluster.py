#!/usr/bin/env python3
"""Outer harness RSI loop with every verification inside a Firecracker worker VM.

This is ``run_harness_rsi.py`` with another grader. The loop, scoring, gates, held-out
firewall and budget are the same code. Model calls leave from this host. Model-written
code runs only in disposable VMs on ``--nodes``, and there is no local fallback.

``--dry-run-mock-cluster`` runs the loop over HTTP against mock workers on loopback.
The mock executes nothing.
"""

from __future__ import annotations

import argparse
import base64
import binascii
import contextlib
import hmac
import json
import re
import secrets
import signal
import sys
import threading
import uuid
import zlib
from collections.abc import Callable, Generator, Sequence
from dataclasses import dataclass, field, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Literal, cast

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_harness_rsi import (
    CPU_REPS,
    DEFAULT_ROUTER_URL,
    TOKEN_ENV,
    Budget,
    Chat,
    Grade,
    HarnessRSILoop,
    LoopSettings,
    PackTasks,
    RouterChat,
    SmokeTasks,
    Stopping,
    Task,
    Tasks,
    VerifierError,
    VerifyLanes,
    _check_mode,  # pyright: ignore[reportPrivateUsage]
    _exclusive,  # pyright: ignore[reportPrivateUsage]
    _load_token,  # pyright: ignore[reportPrivateUsage]
    _positive_int,  # pyright: ignore[reportPrivateUsage]
    _price,  # pyright: ignore[reportPrivateUsage]
    _tiers,  # pyright: ignore[reportPrivateUsage]
    _usd,  # pyright: ignore[reportPrivateUsage]
    smoke_chat,
)
from swarmlab.adapters import cpu_perf_regression as cpu_pack
from swarmlab.adapters import oss_ticket_pack as ticket_pack
from swarmlab.contracts.harness_policy import read_regular_file
from swarmlab.rsi.cluster_eval import (
    MAX_SOURCE_BYTES,
    TOKEN_HEADER,
    ClusterError,
    EvaluationStopping,
    FirecrackerEvaluator,
    WorkerClient,
)
from swarmlab.rsi.harness_rsi import CPU_PACK, RSIArchive

# ---------------------------------------------------------------------------
# Remote grading
# ---------------------------------------------------------------------------


def _bounded(grade: Callable[[str], Grade]) -> Callable[[str], Grade]:
    def checked(source: str) -> Grade:
        if len(source.encode()) > MAX_SOURCE_BYTES:
            return Grade(False, "the submission is too large")
        try:
            return grade(source)
        except EvaluationStopping as exc:
            raise Stopping from exc
        except ClusterError as exc:
            raise VerifierError(str(exc)) from exc

    return checked


def cpu_grader(
    evaluator: FirecrackerEvaluator, files: dict[str, str], task_id: str, allow_held_out: bool
) -> Callable[[str], Grade]:
    """The grades and feedback of ``PackTasks``, measured in a VM."""

    def grade(source: str) -> Grade:
        result = evaluator.run_cpu(
            files, task_id, source, reps=CPU_REPS, allow_held_out=allow_held_out
        )
        if result.passed and result.speedup is not None:
            if result.improved:
                return Grade(True, f"accepted, speedup {result.speedup:.3f}x", result.speedup)
            return Grade(
                False,
                f"correct, but the speedup of {result.speedup:.3f}x is not a reliable "
                "improvement (need a median of 1.15x and a lower quartile above 1.05x)",
                result.speedup,
            )
        stage = "hidden checks" if result.public_passed else "public tests"
        detail = f" ({result.error})" if result.error else ""
        return Grade(False, f"{stage} failed{detail}")

    return _bounded(grade)


def case_matches(case: dict[str, Any], output: tuple[object] | None) -> bool:
    """The comparison of ``oss_ticket_pack._matches``."""
    if output is None:
        return False
    (actual,) = output
    if case.get("result_only"):
        if not isinstance(actual, list) or len(cast(list[object], actual)) != 2:
            return False
        actual = cast(list[object], actual)[0]
    try:
        return json.dumps(actual, sort_keys=True, allow_nan=False) == json.dumps(
            case["expected"], sort_keys=True, allow_nan=False
        )
    except (ValueError, RecursionError):
        return False


def ticket_grader(
    evaluator: FirecrackerEvaluator, child: str, task_id: str, suites: dict[str, Any], baseline: str
) -> Callable[[str], Grade]:
    """Send case inputs to a VM and compare the answers here."""
    visible = [(s, c) for s in ("public", "regression") for c in suites[s]]
    hidden: list[dict[str, Any]] = suites["hidden"]
    cases = [c for _, c in visible] + hidden
    inputs = [c["inputs"] for c in cases]
    if not all(suites[s] for s in ("public", "regression", "hidden")):
        raise ValueError("every suite needs a case")

    def grade(source: str) -> Grade:
        outputs = evaluator.run_ticket(
            child,
            task_id,
            source,
            inputs,
            visible=len(visible),
            baseline=baseline,
            public=len(suites["public"]),
            matches=lambda i, output: case_matches(cases[i], output),
        )
        failures: tuple[dict[str, object], ...] = tuple(
            {"suite": suite, "inputs": case["inputs"], "expected": case["expected"]}
            for (suite, case), output in zip(visible, outputs, strict=False)
            if not case_matches(case, output)
        )
        if failures:
            names = ", ".join(sorted({str(f["suite"]) for f in failures}))
            return Grade(False, f"visible {names} cases failed", None, failures)
        if all(map(case_matches, hidden, outputs[len(visible) :])):
            return Grade(True, "accepted")
        return Grade(False, "visible cases passed, but hidden edge cases failed")

    return _bounded(grade)


def cpu_files(task_id: str) -> dict[str, str]:
    """The unmodified adapter and the pinned files of one task, by repository path."""
    root = cpu_pack.PACK.parents[1]
    paths = [Path(cpu_pack.__file__), cpu_pack.PACK / "bench.py", cpu_pack.PACK / "manifest.json"]
    paths += [cpu_pack.PACK / task_id / name for name in cpu_pack.load_task(task_id).sha256]
    return {str(p.relative_to(root)): p.read_bytes().decode("utf-8") for p in paths}


class ClusterPackTasks(PackTasks):
    """The real packs. The base class builds the prompts and guards held-out tasks."""

    def __init__(self, evaluator: FirecrackerEvaluator) -> None:
        super().__init__(VerifyLanes(1))
        self._evaluator = evaluator

    def open(self, pack: str, task_id: str, root: Path, *, allow_held_out: bool = False) -> Task:
        # The base task carries a local grader. It must never leave this function.
        task = super().open(pack, task_id, root, allow_held_out=allow_held_out)
        if pack == CPU_PACK:
            grade = cpu_grader(self._evaluator, cpu_files(task_id), task_id, allow_held_out)
        else:
            files = ticket_pack._load(task_id)  # pyright: ignore[reportPrivateUsage]
            child = ticket_pack._CHILD  # pyright: ignore[reportPrivateUsage]
            grade = ticket_grader(
                self._evaluator, child, task_id, json.loads(files["cases.json"]), task.base
            )
        return replace(task, grade=grade)


class ClusterSmokeTasks(SmokeTasks):
    """Synthetic tasks graded through the worker API."""

    def __init__(self, evaluator: FirecrackerEvaluator) -> None:
        self._evaluator = evaluator

    def open(self, pack: str, task_id: str, root: Path, *, allow_held_out: bool = False) -> Task:
        task = super().open(pack, task_id, root, allow_held_out=allow_held_out)
        if pack == CPU_PACK:
            return replace(task, grade=cpu_grader(self._evaluator, {}, task_id, allow_held_out))
        suites = {
            suite: [{"inputs": [suite], "expected": [suite]}]
            for suite in ("public", "regression", "hidden")
        }
        return replace(task, grade=ticket_grader(self._evaluator, "", task_id, suites, task.base))


class ClusterRSILoop(HarnessRSILoop):
    """Check the nodes before each generation, so an outage costs no model calls."""

    def __init__(self, evaluator: FirecrackerEvaluator, *args: Any, **kwargs: Any) -> None:
        self._evaluator = evaluator
        super().__init__(*args, **kwargs)
        evaluator.stopping = lambda: self.stopping
        # Interactive sessions provide neither signed Witness receipts nor teardown attestation.
        self.update_status(
            cluster=evaluator.status(), security_acceptance=False, witness_verified=False
        )

    def run_generation(self, generation: int) -> bool:
        self._evaluator.check_nodes()
        try:
            return super().run_generation(generation)
        finally:
            self.update_status(cluster=self._evaluator.status())


# ---------------------------------------------------------------------------
# Mock cluster
# ---------------------------------------------------------------------------

_UPLOAD = re.compile(r"printf %s ([A-Za-z0-9+/=]+) >> /tmp/harness-rsi-job")


def mock_result(job: dict[str, Any]) -> object:
    """Score a ``LEVEL = n`` submission. Nothing is executed."""
    match = re.search(r"LEVEL = (\d+)", str(job["source"]))
    level = int(match[1]) if match else 0
    if job["kind"] == "ticket":
        return [
            {"value": inputs} if level or inputs == ["public"] else None for inputs in job["inputs"]
        ]
    slow, fast = max(1, level) * 1_000_000, 1_000_000
    return {
        "verdict": "pass" if level else "fail",
        "public_passed": True,
        "hidden_passed": level > 0,
        "speedup": float(level) if level else None,
        "improved": level > 1,
        "abba_ns": [[slow, fast, fast, slow]] * job["reps"] if level else [],
        "error": "",
        "infra_error": None,
    }


@dataclass
class MockWorker:
    """A loopback server with the worker daemon's session API and a scripted guest."""

    token: str
    node: str = "mock-node"
    health: dict[str, object] = field(default_factory=dict[str, object])
    result: Callable[[dict[str, Any]], object] = mock_result
    # Called before each request. Return a status to fail the request with it.
    fault: Callable[[str, str], int | None] = lambda method, path: None
    requests: list[tuple[str, str]] = field(default_factory=list[tuple[str, str]])
    jobs: list[dict[str, Any]] = field(default_factory=list[dict[str, Any]])
    sessions: dict[str, str] = field(default_factory=dict[str, str])
    peak: int = 0

    def __post_init__(self) -> None:
        self.daemon_id = uuid.uuid4().hex
        self._lock = threading.Lock()
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        self._server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self._server.server_port}"
        self._thread = threading.Thread(
            target=self._server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
        )

    def __enter__(self) -> MockWorker:
        self._thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join()

    def _exec(self, session_id: str, cmd: str) -> dict[str, object]:
        upload = _UPLOAD.fullmatch(cmd)
        if upload:
            with self._lock:
                self.sessions[session_id] += upload[1]
            return {"exit_code": 0, "stdout": "", "stderr": "", "elapsed_ms": 1.0}
        stdout = "ready\n"
        if self.sessions[session_id]:
            job = json.loads(zlib.decompress(base64.b64decode(self.sessions[session_id])))
            with self._lock:
                self.jobs.append(job)
            stdout = json.dumps(self.result(job)) + "\n"
        return {"exit_code": 0, "stdout": stdout, "stderr": "", "elapsed_ms": 1.0}

    def route(self, method: str, path: str, body: dict[str, Any]) -> tuple[int, dict[str, object]]:
        if (method, path) == ("GET", "/v1/health"):
            return 200, {
                "ok": True,
                "node": self.node,
                "daemon_id": self.daemon_id,
                "hardware": "cpu_firecracker",
                "witness_only": False,
                "exclusive_verify": False,
                "draining": False,
                **self.health,
            }
        if (method, path) == ("POST", "/v1/sessions"):
            session_id = uuid.uuid4().hex
            with self._lock:
                self.sessions[session_id] = ""
                self.peak = max(self.peak, len(self.sessions))
            return 200, {"session_id": session_id, "daemon_id": self.daemon_id}
        match = re.fullmatch(r"/v1/sessions/([0-9a-f]{32})(/exec)?", path)
        if not match or match[1] not in self.sessions:
            return 404, {"error": "unknown session"}
        if method == "POST" and match[2]:
            return 200, self._exec(match[1], str(body["cmd"]))
        if method == "DELETE" and not match[2]:
            with self._lock:
                del self.sessions[match[1]]
            return 200, {"ok": True}
        return 404, {"error": "unknown endpoint"}

    def _handler(self) -> type[BaseHTTPRequestHandler]:
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                pass

            def respond(self) -> None:
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                with owner._lock:
                    owner.requests.append((self.command, self.path))
                code: int | None = owner.fault(self.command, self.path)
                payload: dict[str, object] = {"error": "injected"}
                if not hmac.compare_digest(self.headers.get(TOKEN_HEADER, ""), owner.token):
                    code, payload = 401, {"error": "unauthorized"}
                elif code is None:
                    try:
                        code, payload = owner.route(
                            self.command, self.path, json.loads(raw) if raw else {}
                        )
                    except (ValueError, KeyError, binascii.Error, zlib.error):
                        code, payload = 400, {"error": "invalid request"}
                data = json.dumps(payload).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            do_GET = do_POST = do_DELETE = respond

        return Handler


@contextlib.contextmanager
def mock_cluster(token: str) -> Generator[list[MockWorker]]:
    """Two usable workers, plus a Witness and an unsandboxed one that must stay unused."""
    with (
        MockWorker(token, "mock-1") as first,
        MockWorker(token, "mock-2") as second,
        MockWorker(
            token, "mock-witness", {"witness_only": True, "exclusive_verify": True}
        ) as witness,
        MockWorker(token, "mock-process", {"hardware": "process"}) as process,
    ):
        yield [first, second, witness, process]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _nodes(text: str) -> tuple[str, ...]:
    nodes = tuple(part.strip() for part in text.split(",") if part.strip())
    if not nodes:
        raise argparse.ArgumentTypeError("expected at least one worker URL")
    return nodes


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--nodes", type=_nodes, help="Worker URLs, e.g. http://10.77.0.1:18910,http://..."
    )
    parser.add_argument("--worker-token-file", type=Path)
    parser.add_argument(
        "--per-node-concurrency", type=_positive_int, default=2, help="VMs at once on each node."
    )
    parser.add_argument("--state-dir", type=Path, required=True)
    parser.add_argument("--live-policy-out", type=Path, help="Written only on promotion.")
    parser.add_argument("--router-url", default=DEFAULT_ROUTER_URL)
    parser.add_argument("--token-file", type=Path, help=f"Router token. Defaults to ${TOKEN_ENV}.")
    parser.add_argument("--eval-tier", default="tier:frontier-anth")
    parser.add_argument("--escalate-tier", default="tier:frontier-oai")
    parser.add_argument(
        "--proposer-tiers", type=_tiers, default=("tier:frontier-anth", "tier:frontier-oai")
    )
    length = parser.add_mutually_exclusive_group()
    length.add_argument("--generations", type=_positive_int, default=1)
    length.add_argument("--daemon", action="store_true", help="Run until stopped or out of budget.")
    parser.add_argument("--max-budget-usd", type=_usd, default=25.0, help="Cap per invocation.")
    parser.add_argument(
        "--price-ceiling",
        type=_price,
        default=(8.0, 40.0),
        metavar="IN,OUT",
        help="USD per 1M prompt,completion tokens, applied to every call (default: 8,40).",
    )
    parser.add_argument(
        "--concurrency", type=_positive_int, default=16, help="Episodes at once, on all nodes."
    )
    parser.add_argument(
        "--seeds", type=_positive_int, default=1, help="Paired repeats of every task."
    )
    parser.add_argument("--candidates-per-gen", type=_positive_int, default=2)
    parser.add_argument(
        "--dry-run-mock-cluster",
        action="store_true",
        help="Offline run with a scripted model against mock workers on loopback.",
    )
    return parser


def load_worker_token(path: Path | None) -> str:
    if path is None:
        raise ValueError("--worker-token-file is required")
    return read_regular_file(path.absolute(), max_bytes=4096).decode("ascii").strip()


def run(args: argparse.Namespace, urls: Sequence[str], worker_token: str, *, mock: bool) -> int:
    mode: Literal["live", "smoke"] = "smoke" if mock else "live"
    state_dir = cast(Path, args.state_dir).absolute()
    live_out = cast(Path | None, args.live_policy_out)
    live_out = live_out.absolute() if live_out is not None else None
    if mock and live_out and not live_out.resolve().is_relative_to(state_dir.resolve()):
        raise ValueError("a mock run may write --live-policy-out only inside --state-dir")
    budget = Budget(args.max_budget_usd)
    token = "" if mock else _load_token(args.token_file)
    chat: Chat = (
        smoke_chat if mock else RouterChat(args.router_url, token, budget, args.price_ceiling)
    )
    evaluator = FirecrackerEvaluator(
        [WorkerClient(url, worker_token) for url in urls], per_node=args.per_node_concurrency
    )
    tasks: Tasks = ClusterSmokeTasks(evaluator) if mock else ClusterPackTasks(evaluator)
    archive = RSIArchive(state_dir, live_policy_out=live_out)
    with _exclusive(state_dir):
        _check_mode(state_dir, mode)
        evaluator.check_nodes(probe_guest=True)
        loop = ClusterRSILoop(
            evaluator,
            archive,
            tasks,
            chat,
            budget,
            LoopSettings(
                eval_tier=args.eval_tier,
                escalate_tier=args.escalate_tier,
                proposer_tiers=args.proposer_tiers,
                seeds=args.seeds,
                candidates=args.candidates_per_gen,
                concurrency=args.concurrency,
                mode=mode,
            ),
            secret=token,
        )
        if threading.current_thread() is threading.main_thread():
            signal.signal(signal.SIGTERM, signal.default_int_handler)
        stop_reason = loop.run(None if args.daemon else args.generations)
        records = archive.records()
        summary = {
            "mode": mode,
            "stop_reason": stop_reason,
            "incumbent_policy_id": archive.load_incumbent().policy_id,
            "records": len(records),
            "promoted": sum(r.promoted for r in records),
            "spent_usd": round(budget.spent_usd, 6),
            "cluster": evaluator.status(),
        }
        print(json.dumps(summary, sort_keys=True))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.dry_run_mock_cluster:
            if args.nodes or args.worker_token_file or args.token_file:
                raise ValueError("--dry-run-mock-cluster takes no nodes and no tokens")
            token = secrets.token_hex(32)
            with mock_cluster(token) as workers:
                return run(args, [w.url for w in workers], token, mock=True)
        if not args.nodes:
            raise ValueError("--nodes is required")
        return run(args, args.nodes, load_worker_token(args.worker_token_file), mock=False)
    except (OSError, ValueError, ClusterError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
