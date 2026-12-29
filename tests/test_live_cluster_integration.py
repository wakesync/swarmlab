"""End-to-end tests of the live agent, fleet runner and RLVR server against REAL worker daemons.

Two real :class:`ClusterWorkerDaemon` HTTP servers (PR #34) run on loopback with
mocked Firecracker underneath: a fake VMM that executes guest commands with real
``bash`` and ``git`` inside the packed workspace copy, and a fake one-shot runner
that applies the patch and runs the verifier in the daemon's fresh checkout.
Everything above the VMM (token auth, framing, checkout, staging, patch guard,
``git_diff`` with untracked files, the nested ``/v1/verify`` envelope and
``daemon_id``) is the real daemon code.
"""

from __future__ import annotations

import json
import os
import stat
import subprocess
import tempfile
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import pytest

from swarmlab.cluster.fleet_runner import FleetConfig, FleetRunner, FleetTask, NodePool
from swarmlab.cluster.live_gate import PatchGuardGate
from swarmlab.cluster.worker_daemon import ClusterWorkerDaemon
from swarmlab.contracts import (
    EvidenceLevel,
    LedgerStore,
    MetricDirection,
    ModelInfo,
    ProblemSpec,
    Verdict,
    VerifierSpec,
    check_ledger_invariants,
)
from swarmlab.harness.live_agent import (
    AgentLimits,
    BudgetExceededError,
    BudgetMeter,
    ChatCompletion,
    ChatToolCall,
    LiveMicroVMAgent,
    LLMUsage,
    RemoteWorkerClient,
    RepoSource,
    VMShape,
    parse_verify_envelope,
)
from swarmlab.rlvr import RLVREnvClient, RLVREnvServer
from swarmlab.sandbox import firecracker
from swarmlab.sandbox.anti_vacuity import AntiVacuityConfig
from swarmlab.sandbox.firecracker import (
    FirecrackerBackend,
    FirecrackerInteractiveSession,
    FirecrackerSnapshotPool,
)

TOKEN = "integration-token-0123456789abcdef"
ENV_TOKEN = "integration-env-token-0123456789"

# Fake VMM: real bash/git inside <run_dir>/work.ext4.d/repo (the packed workspace copy).
VMM = """#!/usr/bin/env python3
import json, os, socketserver, subprocess, sys, threading
from http.server import BaseHTTPRequestHandler
from pathlib import Path
WORK = Path('work.ext4.d').resolve()
class Vsock(socketserver.StreamRequestHandler):
    def handle(self):
        assert self.rfile.readline() == b'CONNECT 5000\\n'
        self.wfile.write(b'OK 40000\\n')
        req = json.loads(self.rfile.readline())
        if req.get('action') == 'shutdown':
            self.wfile.write(b'{"ok": true}\\n'); return
        if req.get('action') == 'reseed_crng':
            res = {'ok': True, 'nonce': req.get('nonce', ''), 'privileged': True,
                   'ioctl': 'RNDADDENTROPY+RNDRESEEDCRNG'}
            self.wfile.write(json.dumps(res).encode() + b'\\n'); return
        cmd = req.get('cmd', '')
        with open('execs', 'a') as f:
            f.write(json.dumps(cmd) + '\\n')
        if '/proc/mounts' in cmd:
            res = dict(exit_code=0, stdout='', stderr='', elapsed_ms=0.1)
        else:
            cwd = str(req.get('cwd', '/work/repo')).replace('/work', str(WORK), 1)
            proc = subprocess.run(['bash', '-c', cmd], cwd=cwd, capture_output=True,
                                  env={'PATH': os.defpath, 'HOME': str(WORK),
                                       'GIT_CONFIG_NOSYSTEM': '1',
                                       'GIT_CONFIG_GLOBAL': os.devnull},
                                  timeout=int(req.get('timeout', 60)))
            res = dict(exit_code=proc.returncode, stdout=proc.stdout.decode(errors='replace'),
                       stderr=proc.stderr.decode(errors='replace'), elapsed_ms=1.0)
        self.wfile.write(json.dumps(res).encode() + b'\\n')
class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args): pass
    def api(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        if self.path == '/snapshot/create':
            for k in ('snapshot_path', 'mem_file_path'):
                Path(body[k]).write_text('valid')
        if self.path in ('/actions', '/snapshot/load'):
            s = socketserver.UnixStreamServer('vsock.sock', Vsock)
            threading.Thread(target=s.serve_forever, daemon=True).start()
        self.send_response(204); self.end_headers()
    do_PUT = do_PATCH = api
socketserver.UnixStreamServer(sys.argv[2], Handler).serve_forever()
"""

# Fake mke2fs: keep a real copy of the packed tree next to the disk image.
MKE2FS = """#!/usr/bin/env python3
import shutil, sys
from pathlib import Path
args = sys.argv[1:]
src = Path(args[args.index('-d') + 1])
disk = Path(args[-2])
disk.write_text('packed')
if (src / 'repo').is_dir():
    shutil.copytree(src / 'repo', Path(str(disk) + '.d') / 'repo', symlinks=True)
"""

# Fake one-shot runner: run the daemon's script in the fresh checkout and emit a receipt.
RUNNER = """#!/usr/bin/env python3
import json, os, subprocess, sys
args = sys.argv[1:]
assert args[0] == '--json' and args[-2] == '--'
log = os.environ.get('SWARMLAB_TEST_ARGV_LOG') or '{argv_log}'
with open(log, 'a') as f:
    f.write(json.dumps(args[:-1]) + '\\n')
work = args[args.index('--workspace-dir') + 1]
proc = subprocess.run(['bash', '-c', args[-1]], cwd=work, capture_output=True,
                      env={{'PATH': os.defpath, 'HOME': work, 'GIT_CONFIG_NOSYSTEM': '1',
                           'GIT_CONFIG_GLOBAL': os.devnull}})
rc = proc.returncode
print(json.dumps(dict(run_id='fc-int-' + os.urandom(8).hex(), node='mock', network_mode='none', guest_uid=1000,
                      rootfs_read_only=True, network_interfaces=0, firecracker_rc=0,
                      exit_code=rc, stdout=proc.stdout.decode(errors='replace'),
                      stderr=proc.stderr.decode(errors='replace'),
                      vm_wall_ms=3.0, total_ms=5.0, timed_out=False)))
sys.exit(rc & 255)
"""

CHECK_PY = (
    "import json, pathlib\n"
    "v = int(pathlib.Path('value.txt').read_text().strip())\n"
    "print(json.dumps({'score': v}))\n"
)


def _executable(path: Path, text: str) -> Path:
    path.write_text(text)
    path.chmod(0o700)
    return path


def _harden(path: Path) -> None:
    for dirpath, dirnames, filenames in os.walk(path, followlinks=False):
        for name in (dirpath, *(os.path.join(dirpath, n) for n in (*dirnames, *filenames))):
            st = os.lstat(name)
            if not stat.S_ISLNK(st.st_mode):
                os.chmod(name, stat.S_IMODE(st.st_mode) & ~0o022)


def _git(cwd: Path, *args: str) -> str:
    env = {
        "PATH": os.defpath,
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@example.org",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@example.org",
    }
    return subprocess.run(
        ("git", *args), cwd=cwd, env=env, capture_output=True, check=True, text=True
    ).stdout.strip()


def _launcher(session: FirecrackerInteractiveSession) -> subprocess.Popen[bytes]:
    return subprocess.Popen(
        [str(session.firecracker), "--api-sock", "api.sock"],
        cwd=session.run_dir,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env={"PATH": os.defpath},
    )


@dataclass
class Cluster:
    root: Path
    bare: Path
    sha: str
    argv_log: Path
    daemons: list[ClusterWorkerDaemon] = field(default_factory=list[ClusterWorkerDaemon])

    def url(self, index: int) -> str:
        return f"http://127.0.0.1:{self.daemons[index].port}"

    def client(self, index: int) -> RemoteWorkerClient:
        return RemoteWorkerClient(self.url(index), token=TOKEN)

    def problem(self, *, allowed: Sequence[str] = ("value.txt", "notes/**")) -> ProblemSpec:
        return ProblemSpec(
            problem_id="int-score",
            title="integration",
            description="maximize value.txt",
            repo_url=str(self.bare),
            base_sha=self.sha,
            allowed_paths=tuple(allowed),
            frozen_paths=("check.py",),
            verifier=VerifierSpec(
                command=("python3", "check.py"),
                timeout_seconds=30,
                metric_key="score",
                direction=MetricDirection.MAXIMIZE,
            ),
            baseline_metric=1.0,
        )


@pytest.fixture
def cluster(monkeypatch: pytest.MonkeyPatch) -> Iterator[Cluster]:
    with tempfile.TemporaryDirectory(prefix="lci-") as tmp:
        root = Path(tmp)
        root.chmod(0o700)
        bin_dir = root / "bin"
        bin_dir.mkdir()
        _executable(bin_dir / "mke2fs", MKE2FS)
        monkeypatch.setenv("PATH", str(bin_dir) + os.pathsep + os.defpath)
        monkeypatch.setattr(firecracker, "HOST_PATH", str(bin_dir))
        argv_log = root / "runner-argv.log"
        repos = root / "repos"
        mirror = repos / "toy"
        mirror.mkdir(parents=True)
        _git(mirror, "init", "-q", "-b", "main")
        (mirror / "value.txt").write_text("1\n")
        (mirror / "check.py").write_text(CHECK_PY)
        _git(mirror, "add", ".")
        _git(mirror, "commit", "-qm", "seed")
        sha = _git(mirror, "rev-parse", "HEAD")
        bare = repos / "toy.git"
        _git(repos, "clone", "-q", "--bare", str(mirror), str(bare))
        _harden(repos)
        repos.chmod(0o755)
        cl = Cluster(root=root, bare=bare, sha=sha, argv_log=argv_log)
        for i in range(2):
            node = root / f"n{i}"
            node.mkdir(mode=0o700)
            kernel, rootfs = node / "kernel", node / "rootfs"
            kernel.write_bytes(b"kernel")
            rootfs.write_bytes(b"rootfs")
            kernel.chmod(0o644)
            rootfs.chmod(0o644)
            runner = _executable(node / "runner", RUNNER.format(argv_log=argv_log))
            pool = FirecrackerSnapshotPool(
                node,
                _executable(node / "firecracker", VMM),
                kernel,
                rootfs,
                jailer_bin=None,
                cgroup_root=node / "cgroup",
                lock_dir=node / ".locks",
                launcher=_launcher,
                jailer_uid_base=61000 + 1000 * i,
                jailer_gid_base=61000 + 1000 * i,
            )
            daemon = ClusterWorkerDaemon(
                port=0,
                token=TOKEN,
                pool=pool,
                backend=FirecrackerBackend(runner, kernel, rootfs),
                repo_root=repos,
                max_sessions=4,
                idle_seconds=60,
                patch_paths=("value.txt", "notes/**"),
                frozen_paths=("check.py",),
                runner_supports_work_mib=True,
                node=f"n{i}",
            )
            daemon.start()
            cl.daemons.append(daemon)
        try:
            yield cl
        finally:
            for daemon in cl.daemons:
                daemon.close()


@dataclass
class ScriptChat:
    """In-process ChatClient that replays one fixed tool-call script."""

    script: list[tuple[str, dict[str, object]]]
    calls: int = 0
    model_info: ModelInfo = field(
        default_factory=lambda: ModelInfo(family="test", model_name="script", inference_mode="api")
    )

    def complete(
        self,
        messages: Sequence[Any],
        *,
        tools: Sequence[Any] | None = None,
        budget: BudgetMeter | None = None,
    ) -> ChatCompletion:
        if budget is not None and not budget.reserve(0.001):
            raise BudgetExceededError("exhausted")
        if budget is not None:
            budget.settle(0.001, 0.001)
        name, args = self.script[min(self.calls, len(self.script) - 1)]
        self.calls += 1
        return ChatCompletion(
            content=None,
            tool_calls=(ChatToolCall(f"c{self.calls}", name, args, json.dumps(args)),),
            usage=LLMUsage(10, 5, 15, 0.001, "provider"),
            finish_reason="tool_calls",
            latency_ms=1,
            model="script",
        )


def _agent(
    cl: Cluster, tmp: Path, script: list[tuple[str, dict[str, object]]], gate: PatchGuardGate
) -> LiveMicroVMAgent:
    problem = cl.problem()
    return LiveMicroVMAgent(
        problem=problem,
        llm=ScriptChat(script),
        worker=cl.client(0),
        witness=cl.client(1),
        gate=gate,
        ledger_root=tmp / "ledger",
        limits=AgentLimits(max_turns=6),
        shape=VMShape(vcpus=1, mem_mib=256, work_mib=1024, use_snapshot=False),
        source=RepoSource.from_problem(problem),
    )


def test_real_daemon_envelope_and_identity(cluster: Cluster) -> None:
    a, b = cluster.client(0), cluster.client(1)
    ha, hb = a.health(), b.health()
    assert ha.daemon_id == cluster.daemons[0].daemon_id
    assert hb.daemon_id == cluster.daemons[1].daemon_id and ha.daemon_id != hb.daemon_id
    result = b.verify(
        RepoSource(repo_path=str(cluster.bare)),
        cluster.sha,
        "",
        "python3 check.py",
        timeout_s=30,
        vcpus=1,
        mem_mib=256,
        work_mib=2048,
    )
    # The nested PR #34 envelope parses strictly and binds the executed replay.
    assert result.daemon_id == hb.daemon_id and result.base_sha == cluster.sha
    assert len(result.environment_digest) == 64 and result.isolation_attested
    assert json.loads(result.stdout) == {"score": 1}
    argv = [json.loads(line) for line in cluster.argv_log.read_text().splitlines()]
    assert argv[-1][argv[-1].index("--work-mib") + 1] == "2048"
    with pytest.raises(ValueError):
        parse_verify_envelope(cast(dict[str, object], {"runner_receipt": {}}))


@pytest.mark.parametrize("accepted", [False, True])
def test_live_agent_intended_new_file_verified_on_independent_daemon(
    cluster: Cluster, tmp_path: Path, accepted: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    if accepted:
        # Simulate a jailer-capable backend, including dataclasses.replace copies.
        monkeypatch.setattr(FirecrackerBackend, "security_acceptance", property(lambda _: True))
    script: list[tuple[str, dict[str, object]]] = [
        ("write_file", {"path": "value.txt", "content": "9\n"}),
        ("write_file", {"path": "notes/plan.txt", "content": "raised to nine\n"}),
        ("finish", {"summary": "nine"}),
    ]
    from witness_signing import REJECT

    gate = PatchGuardGate(AntiVacuityConfig(hostile_commands=(REJECT,)))
    outcome = _agent(cluster, tmp_path, script, gate).run()
    assert outcome.status == "submitted", outcome.error
    assert outcome.attempt is not None and outcome.receipt is not None
    assert set(outcome.attempt.changed_paths) == {"notes/plan.txt", "value.txt"}
    assert "+++ b/notes/plan.txt" in outcome.attempt.patch_diff
    receipt = outcome.receipt
    assert receipt.verdict is Verdict.PASS and receipt.metric_value == 9.0
    assert receipt.security_acceptance is accepted
    expected = EvidenceLevel.VERIFIED_ORACLE if accepted else EvidenceLevel.LIMITED
    assert receipt.evidence_level is expected
    assert receipt.replayed_from_base_sha == cluster.sha
    assert outcome.session_daemon_id == cluster.daemons[0].daemon_id
    assert outcome.witness_daemon_id == cluster.daemons[1].daemon_id
    assert outcome.transcript_path is not None
    transcript = json.loads(outcome.transcript_path.read_text())["transcript"]
    assert transcript["witness_environment_digest"] == receipt.environment_digest
    assert len(receipt.environment_digest) == 64
    assert {e["event"] for e in transcript["exec_journal"]} == {"exec_started", "exec_completed"}
    assert check_ledger_invariants(LedgerStore(tmp_path / "ledger")).ok


def test_live_agent_forbidden_untracked_scratch_rejected(cluster: Cluster, tmp_path: Path) -> None:
    script: list[tuple[str, dict[str, object]]] = [
        ("write_file", {"path": "value.txt", "content": "5\n"}),
        ("bash", {"cmd": "echo debug > scratch.log"}),
        ("finish", {"summary": "five"}),
    ]
    outcome = _agent(cluster, tmp_path, script, PatchGuardGate()).run()
    assert outcome.receipt is not None and outcome.attempt is not None
    assert "scratch.log" in outcome.attempt.changed_paths
    assert outcome.receipt.verdict is Verdict.REJECTED_HOSTILE
    assert outcome.receipt.security_acceptance is False
    assert not cluster.argv_log.exists()


def test_same_daemon_witness_fails_closed_against_real_daemon(
    cluster: Cluster, tmp_path: Path
) -> None:
    problem = cluster.problem()
    agent = LiveMicroVMAgent(
        problem=problem,
        llm=ScriptChat([("write_file", {"path": "value.txt", "content": "4\n"}), ("finish", {})]),
        worker=cluster.client(0),
        witness=cluster.client(0),
        gate=PatchGuardGate(),
        ledger_root=tmp_path / "ledger",
        shape=VMShape(vcpus=1, mem_mib=256, use_snapshot=False),
    )
    outcome = agent.run()
    assert outcome.receipt is not None
    assert outcome.receipt.verdict is Verdict.ERROR
    assert outcome.receipt.security_acceptance is False
    assert "work session daemon" in (outcome.receipt.failure_reason or "")


def test_fleet_and_rlvr_against_real_daemons(cluster: Cluster, tmp_path: Path) -> None:
    problem = cluster.problem()
    task = FleetTask(problem, RepoSource.from_problem(problem))
    config = FleetConfig(
        tasks=(task,),
        worker_urls=(cluster.url(0), cluster.url(1)),
        llm_factory=lambda i: ScriptChat(
            [("write_file", {"path": "value.txt", "content": f"{3 + i}\n"}), ("finish", {})]
        ),
        ledger_root=tmp_path / "fleet-ledger",
        concurrency=2,
        episodes=2,
        max_budget_usd=1.0,
        shape=VMShape(vcpus=1, mem_mib=256, use_snapshot=False),
        worker_token=TOKEN,
        run_id="fleet-int",
    )
    summary = FleetRunner(config).run()
    assert summary.episodes_finished == 2 and summary.passed == 2, summary.to_dict()

    pool = NodePool([cluster.url(0), cluster.url(1)], token=TOKEN)
    server = RLVREnvServer(
        {"toy": task},
        pool,
        tmp_path / "rlvr-ledger",
        port=0,
        auth_token=ENV_TOKEN,
        shape=VMShape(vcpus=1, mem_mib=256, use_snapshot=False),
    )
    with server:
        client = RLVREnvClient(server.url, token=ENV_TOKEN)
        env_id = cast(str, client.reset("toy")["env_id"])
        client.step(env_id, {"tool": "write_file", "args": {"path": "value.txt", "content": "8\n"}})
        scored = client.score(env_id)
        client.close(env_id)
    assert scored["verdict"] == "pass" and scored["metric_value"] == 8.0
    assert scored["witness_daemon_id"] != scored["session_daemon_id"]
    assert len(cast(str, scored["witness_environment_digest"])) == 64
    assert cast(dict[str, Any], scored["anti_vacuity"])["state"] == "ok"
