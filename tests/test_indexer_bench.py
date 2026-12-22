"""Tiny synthetic guest: no network, Rust toolchain, VM or proof corpus needed."""

import shlex
import subprocess
from pathlib import Path
from typing import cast

from swarmlab.adapters.flashprove2 import build_fp2_problem
from swarmlab.cluster.live_gate import PatchGuardGate
from swarmlab.contracts.fp2 import FP2_FAST, FP2_INDEX, fp2_bound
from swarmlab.harness.live_agent import AgentLimits, LiveMicroVMAgent, RemoteWorkerClient
from swarmlab.harness.reference_bench import bench_command, requests_full_bench
from test_two_stage_witness import ScriptedChatClient, StubWorker, _tool_turn


def test_v2_routes_only_advisory_to_guest(tmp_path: Path) -> None:
    for pack in (FP2_INDEX, FP2_FAST):
        problem = build_fp2_problem(pack)
        work = StubWorker("agent", "rollout", problem.base_sha)
        witness = StubWorker("witness", "independent", problem.base_sha)
        llm = ScriptedChatClient(
            [
                _tool_turn("bash", {"cmd": shlex.join(problem.verifier.command)}, "c1"),
                _tool_turn("bench", {}, "c2"),
            ]
        )
        agent = LiveMicroVMAgent(
            problem=problem,
            worker=cast(RemoteWorkerClient, work),
            witness=cast(RemoteWorkerClient, witness),
            llm=llm,
            gate=PatchGuardGate(),
            ledger_root=tmp_path / pack,
            limits=AgentLimits(harness_profile="v2", max_turns=2, submit_on_exhaustion=False),
        )
        outcome = agent.run()
        assert "bench(reps=1)" in str(llm.seen_messages[0][0])
        assert "Nothing executed" in str(llm.seen_messages[1])
        assert work.exec_calls == [
            bench_command(problem.base_sha, 1, 900, indexer=pack == FP2_INDEX)
        ]
        assert fp2_bound(problem) and outcome.receipt is None and not witness.verify_cmds


def test_manual_bench_guidance() -> None:
    script = "scripts/bench_fp2_verifier.py"
    invocation = f"python3 -B {script} --profile verifier-indexer --reps 5"
    for prefix in ("", "cd /work/repo && time ", "git diff; timeout 900 ", "ls\n"):
        assert requests_full_bench({"cmd": prefix + invocation})
    assert requests_full_bench({"command": f"python {script} --profile=proved-fast"})
    for cmd in (None, f"cat {script}", f"grep -- --profile {script}", f"echo '{invocation}'"):
        assert not requests_full_bench({"cmd": cmd})


_INDEX = """
import shutil, subprocess
from pathlib import Path
INDEX_BATCH = 2
V = Path('verifier/target/release/verifier')

def frozen(tree, index, root):
    assert index
    shutil.copytree(tree / 'verifier/src', root / 'verifier/src')
    shutil.copy(tree / 'build.sh', root)

def prepare(scratch, root):
    fixture = scratch / 'stored'
    fixture.mkdir()
    (fixture / 'ids').write_text('index')
    return fixture

def commands(x, root):
    assert (x / 'ids').read_text() == 'index'
    return [], [V]

class Runner:
    def __init__(self, timeout, scratch, root):
        self.root = root
    def run(self, cmd, budget):
        assert cmd == ['sh', 'advisory.sh', 'verifier'] and budget > 0
        subprocess.run(cmd, cwd=self.root, check=True)

def honest(run, cmd, cores, index=False):
    assert index and len(cores) == 1
    return [], float(subprocess.check_output(cmd, cwd=run.__self__.root))
"""


def test_indexer_guest_uses_current_source_and_separate_cache(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    (repo / "scripts/bench_fp2_verifier.py").write_text(_INDEX)
    (repo / "verifier/src").mkdir(parents=True)
    value = repo / "verifier/src/value"
    value.write_text("4")
    script = r"""set -eu
out=verifier
[ "$out.$$" = verifier.advisory ]
flags="-C opt-level=3 -C codegen-units=1 -C panic=abort"
case "$flags" in *opt-level=1*codegen-units=16*incremental=*) ;; *) exit 1 ;; esac
inc=${flags#*incremental=}
echo "$(cat verifier/src/value)" >> "${inc%% *}/builds"
mkdir -p verifier/target/release
printf '#!/bin/sh\necho %s\n' "$(cat verifier/src/value)" > verifier/target/release/verifier
chmod +x verifier/target/release/verifier
"""
    (repo / "build.sh").write_text(script)

    def git(*args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()

    git("init", "-q")
    git("add", ".")
    git("-c", "user.name=test", "-c", "user.email=test@example.org", "commit", "-qm", "base")
    sha = git("rev-parse", "HEAD")
    args = shlex.split(bench_command(sha, 1, 60, indexer=True))
    args[-4] = args[-4].replace("/tmp/reference-", f"{tmp_path}/reference-")
    fast = tmp_path / f"reference-build-{sha}"
    fast.mkdir()
    (fast / "fv").write_text("untouched")
    for n, hit in ((3, 0), (2, 1), (1, 0)):
        value.write_text(str(n))
        output = subprocess.check_output(args, cwd=repo, text=True, timeout=5)
        assert "median_s 8.0" in output and f"median_s {2 * n}.0" in output
        assert f"baseline_cached {hit}" in output and "Advisory" in output
        builds = tmp_path / f"reference-incremental-v1-{sha}/builds"
        assert builds.read_text().splitlines() == (["4", "3", "2"] if hit else ["4", str(n)])
        if hit:
            (tmp_path / f"reference-index-v1-{sha}/verifier").write_text("corrupt")
    assert (fast / "fv").read_text() == "untouched"
    assert git("status", "--porcelain") == "M verifier/src/value"
