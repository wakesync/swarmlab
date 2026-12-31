"""FP2 Surface C replays through the real worker daemon, signer and coordinator.

Only the guest is scripted. The daemon stages the checkout, computes the mirror digest
and signs, so a missing binding fails here even though stub signers always send one.
"""

# ruff: noqa: F811

from __future__ import annotations

import io
import json
import shlex
import subprocess
import tarfile
from collections.abc import Callable
from pathlib import Path
from runpy import run_path
from typing import Any, cast

import pytest

from swarmlab.adapters.flashprove2 import build_fp2_problem
from swarmlab.cluster import worker_daemon
from swarmlab.cluster.fleet_runner import FleetConfig, FleetTask, _make_gate, build_parser
from swarmlab.cluster.live_gate import PatchGuardGate
from swarmlab.contracts import EvidenceLevel, Verdict, VerificationReceipt
from swarmlab.contracts.fp2 import (
    BASE_SHA,
    FP2_CORE,
    FP2_FAST,
    FP2_GPU,
    FP2_HOSTILE_MUTANTS,
    FP2_INDEX,
    FP2_PLAN,
    fp2_hostile_command_allowed,
)
from swarmlab.contracts.witness_output import HOSTILE_FLAG, hostile_observation
from swarmlab.contracts.worker_limits import MAX_EXEC_CMD_CHARS
from swarmlab.harness import live_agent as live
from swarmlab.sandbox.anti_vacuity import AntiVacuityConfig
from swarmlab.sandbox.firecracker import FirecrackerBackend, RunReceipt
from test_firecracker_cluster import TEST_TOKEN
from test_fp2_packs import PATHS, attempt, patch, pinned_fixture, real_output_text
from test_run1_staging import (
    _fleet_args,
    _verify,
    jailed_env,  # noqa: F401  # pyright: ignore[reportUnusedImport]
)
from test_two_stage_witness import ScriptedChatClient
from witness_signing import ACCEPT_LINE, REJECT_LINE

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
RENDER = cast(Callable[..., str], run_path(str(SCRIPTS / "make_fp2_hostile_command.py"))["render"])
PACKS = (FP2_FAST, FP2_INDEX)
PACK_MUTANTS = tuple((pid, mutant) for pid in PACKS for mutant in FP2_HOSTILE_MUTANTS[pid])
OTHER_PACK = {FP2_FAST: FP2_INDEX, FP2_INDEX: FP2_FAST}
ORACLE = EvidenceLevel.VERIFIED_ORACLE
HOSTILE_SET = "a" * 64
PARENT_NONCE = "p" * 32

type Tamper = Callable[[dict[str, Any]], object]


class Replay:
    """One pinned FP2 fixture behind a real jailed daemon with a scripted guest."""

    def __init__(
        self,
        env: Any,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        pid: str,
        *,
        judge: tuple[int, str] = (42, REJECT_LINE),
        jailed_verify: bool = True,
    ) -> None:
        def reply(cmd: str) -> tuple[int, str]:
            if "git apply" in cmd:
                return 0, ""
            return judge if HOSTILE_FLAG in cmd else (0, real_output_text(pid))

        def exit_code(cmd: str) -> int:
            return reply(cmd)[0]

        def stdout(cmd: str) -> str:
            return reply(cmd)[1]

        self.daemon, self.spy, bare, _ = env(
            jailed_verify=jailed_verify, verify_exit=exit_code, verify_stdout=stdout
        )
        self.tmp_path = tmp_path
        self.problem = pinned_fixture(tmp_path, monkeypatch, pid, "pass")
        monkeypatch.setattr(worker_daemon, "BASE_SHA", self.problem.base_sha)
        self.daemon.patch_paths = self.problem.allowed_paths
        self.daemon.frozen_paths = self.problem.frozen_paths
        self.repo = tmp_path / "repo"
        self.bare = bare.parent / "fp2.git"
        subprocess.run(
            ["git", "clone", "-q", "--bare", "--no-hardlinks", str(self.repo), str(self.bare)],
            check=True,
            umask=0o022,
        )
        self.pins = (self.daemon._witness_keypair.public_key_hex,)

    def run(
        self, hostile: str, tamper: Tamper | None = None
    ) -> tuple[VerificationReceipt, live.WitnessTrace]:
        argv = _fleet_args(self.tmp_path, "--gate-mirror", str(self.repo), "--hostile-cmd", hostile)
        client = live.RemoteWorkerClient(f"http://127.0.0.1:{self.daemon.port}", token=TEST_TOKEN)
        send = client._request

        def request(method: str, path: str, *args: Any, **kwargs: Any) -> dict[str, object]:
            reply = send(method, path, *args, **kwargs)
            # The primary carries timings. Only the hostile reply is altered.
            run = cast(dict[str, Any], reply.get("runner_receipt") or {})
            if tamper is not None and "SWARMLAB-HOSTILE" in str(run.get("stdout")):
                tamper(cast(dict[str, Any], reply))
            return reply

        client._request = request
        return live.verify_with_remote_witness(
            self.problem,
            attempt(self.problem, patch(PATHS[self.problem.problem_id])),
            gate=_make_gate(build_parser().parse_args(argv)),
            witness=client,
            source=live.RepoSource(repo_path=str(self.bare)),
            session_daemon_id="work",
            session_base_sha=self.problem.base_sha,
            shape=live.VMShape(vcpus=1, mem_mib=256),
            trusted_witness_pubkeys=self.pins,
            require_signed_witness=True,
        )

    def eligible(self, receipt: VerificationReceipt) -> bool:
        return live.is_eligible_receipt(
            receipt, ORACLE, trusted_witness_pubkeys=self.pins, require_signed=True
        )


def _refused(replay: Replay, receipt: VerificationReceipt) -> None:
    assert receipt.verdict is Verdict.ERROR, receipt
    assert receipt.evidence_level is EvidenceLevel.UNTESTED
    assert receipt.metric_value is None and receipt.signature_hex is None
    assert not receipt.security_acceptance and not receipt.hostile_attestations
    assert not replay.eligible(receipt)


@pytest.mark.slow
@pytest.mark.parametrize(("pid", "mutant"), PACK_MUTANTS)
def test_reviewed_hostile_replay_reaches_verified_oracle(
    jailed_env: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pid: str, mutant: str
) -> None:
    replay = Replay(jailed_env, tmp_path, monkeypatch, pid)
    receipt, trace = replay.run(RENDER(pid, mutant))
    assert receipt.verdict is Verdict.PASS, (receipt.failure_reason, trace.attestation_error)
    assert receipt.evidence_level is ORACLE and replay.eligible(receipt)
    assert receipt.hostile_attestations and len(receipt.hostile_attestations) == 1
    assert trace.hostile_runs == 1 and len(replay.spy.vms) == 2


UNAPPROVED: dict[str, Callable[[str], str]] = {
    "flag only": lambda pid: f"check {HOSTILE_FLAG}",
    "other pack": lambda pid: RENDER(OTHER_PACK[pid]),
    "edited source": lambda pid: RENDER(pid).replace("REJECTED_VACUOUS", "REJECTED_VACUOUX", 1),
    "dropped isolation": lambda pid: RENDER(pid).replace("python3 -I ", "python3 ", 1),
    "other interpreter": lambda pid: RENDER(pid).replace("python3", "./python3", 1),
    "extra argument": lambda pid: RENDER(pid).replace(HOSTILE_FLAG, f"-- {HOSTILE_FLAG}"),
}


@pytest.mark.slow
@pytest.mark.parametrize("pid", PACKS)
@pytest.mark.parametrize("case", UNAPPROVED)
def test_unapproved_hostile_command_fails_closed(
    jailed_env: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pid: str, case: str
) -> None:
    """The guest claims a perfect rejection each time. The daemon must not vouch for it."""
    command = UNAPPROVED[case](pid)
    assert command != RENDER(pid)
    replay = Replay(jailed_env, tmp_path, monkeypatch, pid)
    receipt, trace = replay.run(command)
    assert trace.hostile_runs == 1
    assert "hostile mutant #0: FP2 mirror mismatch" in (trace.attestation_error or "")
    _refused(replay, receipt)


@pytest.mark.slow
@pytest.mark.parametrize(
    ("approved", "digest", "reason"),
    [
        (False, "pinned", "envelope signature invalid"),
        (True, None, "FP2 mirror mismatch"),
        (True, "0" * 64, "FP2 mirror mismatch"),
    ],
)
def test_tampered_mirror_digest_fails_closed(
    jailed_env: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    approved: bool,
    digest: str | None,
    reason: str,
) -> None:
    replay = Replay(jailed_env, tmp_path, monkeypatch, FP2_INDEX)
    value = replay.problem.tags[-1] if digest == "pinned" else digest

    def tamper(reply: dict[str, Any]) -> None:
        assert (reply.get("mirror_tree_sha256") is not None) == approved
        reply["mirror_tree_sha256"] = value

    command = RENDER(FP2_INDEX) if approved else f"check {HOSTILE_FLAG}"
    receipt, trace = replay.run(command, tamper)
    assert reason in (trace.attestation_error or "")
    _refused(replay, receipt)


@pytest.mark.slow
@pytest.mark.parametrize(
    ("judge", "verdict"),
    [
        ((0, ACCEPT_LINE), Verdict.REJECTED_VACUOUS),
        ((2, ""), Verdict.ERROR),
        ((42, ""), Verdict.ERROR),
        ((1, REJECT_LINE), Verdict.ERROR),
    ],
)
def test_bound_mirror_never_replaces_the_verdict(
    jailed_env: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    judge: tuple[int, str],
    verdict: Verdict,
) -> None:
    replay = Replay(jailed_env, tmp_path, monkeypatch, FP2_INDEX, judge=judge)
    receipt, trace = replay.run(RENDER(FP2_INDEX))
    assert receipt.verdict is verdict and trace.attestation_error is None
    assert receipt.metric_value is None and not replay.eligible(receipt)


@pytest.mark.slow
@pytest.mark.parametrize("jailed", [True, False])
def test_both_verify_paths_bind_only_the_named_pack_in_hostile_mode(
    jailed_env: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, jailed: bool
) -> None:
    replay = Replay(jailed_env, tmp_path, monkeypatch, FP2_FAST, jailed_verify=jailed)

    def legacy(self: object, request: object) -> tuple[RunReceipt, str]:
        receipt = RunReceipt(
            run_id="run",
            node="node",
            exit_code=42,
            stdout=REJECT_LINE,
            stderr="",
            vm_wall_ms=1.0,
            total_ms=1.0,
            timed_out=False,
            network_mode="none",
            rootfs_read_only=True,
            guest_uid=1000,
            network_interfaces=0,
            firecracker_rc=0,
        )
        return receipt, "e" * 64

    monkeypatch.setattr(FirecrackerBackend, "run_verified_receipt", legacy)
    command = shlex.join(("bash", "-c", RENDER(FP2_FAST)))
    primary_cmd = shlex.join(replay.problem.verifier.command)
    pinned = replay.problem.tags[-1]
    cases: tuple[tuple[str, dict[str, object], str | None], ...] = (
        (
            command,
            {
                "problem_id": FP2_FAST,
                "hostile_parent_nonce": PARENT_NONCE,
                "hostile_set_sha256": HOSTILE_SET,
            },
            pinned,
        ),
        # Hostile command sent as primary (no parent nonce) must NOT bind mirror.
        (command, {"problem_id": FP2_FAST}, None),
        # Missing hostile_set_sha256 on hostile request must NOT bind mirror.
        (command, {"problem_id": FP2_FAST, "hostile_parent_nonce": PARENT_NONCE}, None),
        # Primary command sent in hostile mode must NOT bind mirror.
        (
            primary_cmd,
            {
                "problem_id": FP2_FAST,
                "hostile_parent_nonce": PARENT_NONCE,
                "hostile_set_sha256": HOSTILE_SET,
            },
            None,
        ),
        # Cross-pack swap, unknown pack, or missing problem_id must NOT bind mirror.
        (
            command,
            {
                "problem_id": FP2_INDEX,
                "hostile_parent_nonce": PARENT_NONCE,
                "hostile_set_sha256": HOSTILE_SET,
            },
            None,
        ),
        (
            command,
            {
                "problem_id": "toy",
                "hostile_parent_nonce": PARENT_NONCE,
                "hostile_set_sha256": HOSTILE_SET,
            },
            None,
        ),
        (
            command,
            {"hostile_parent_nonce": PARENT_NONCE, "hostile_set_sha256": HOSTILE_SET},
            None,
        ),
    )
    for verify_cmd, extra, expected in cases:
        code, body = _verify(
            replay.daemon, replay.bare, replay.problem.base_sha, verify_cmd=verify_cmd, **extra
        )
        assert code == 200, body
        assert body.get("mirror_tree_sha256") == expected, (verify_cmd[:40], extra)


def test_stage_fp2_refuses_an_unreviewed_base_and_mode_mismatches(tmp_path: Path) -> None:
    dest = tmp_path / "repo"
    dest.mkdir()
    (dest / "keep").write_text("x")
    command = RENDER(FP2_FAST)
    primary = shlex.join(build_fp2_problem(FP2_FAST).verifier.command)
    for sha in (None, "0" * 40):
        with pytest.raises(ValueError, match="unreviewed FP2 base"):
            worker_daemon._stage_fp2(
                dest, sha, command, requested_problem_id=FP2_FAST, hostile=True
            )
    for pid in (None, FP2_INDEX, FP2_CORE, FP2_PLAN, FP2_GPU, "toy"):
        assert (
            worker_daemon._stage_fp2(
                dest, BASE_SHA, command, requested_problem_id=pid, hostile=True
            )
            == {}
        )
    # Hostile command with hostile=False, and primary command with hostile=True or wrong pack.
    assert (
        worker_daemon._stage_fp2(
            dest, BASE_SHA, command, requested_problem_id=FP2_FAST, hostile=False
        )
        == {}
    )
    assert (
        worker_daemon._stage_fp2(
            dest, BASE_SHA, primary, requested_problem_id=FP2_FAST, hostile=True
        )
        == {}
    )
    assert (
        worker_daemon._stage_fp2(
            dest, BASE_SHA, primary, requested_problem_id=FP2_INDEX, hostile=False
        )
        == {}
    )
    assert (dest / "keep").read_text() == "x"


@pytest.mark.parametrize(("pid", "mutant"), PACK_MUTANTS)
def test_hostile_allowlist_is_exact(pid: str, mutant: str) -> None:
    command = RENDER(pid, mutant)
    wrapped = shlex.join(("bash", "-c", command))
    for form in (command, wrapped, tuple(shlex.split(command)), ("bash", "-c", command)):
        assert fp2_hostile_command_allowed(pid, form)
    for other in (None, "toy", FP2_CORE, FP2_PLAN, FP2_GPU, OTHER_PACK[pid]):
        assert not fp2_hostile_command_allowed(other, command)
    for bad in (
        "",
        "'",
        "\ud800",
        HOSTILE_FLAG,
        command + " ",
        command + "\n",
        command + "; true",
        "true; " + command,
        "env " + command,
        wrapped + " x",
        wrapped.replace("bash -c", "bash  -c", 1),
        wrapped.replace("bash -c", "bash -lc", 1),
        wrapped.replace("bash -c", "sh -c", 1),
        shlex.join(("bash", "-c", wrapped)),
        shlex.join(build_fp2_problem(pid).verifier.command),
    ):
        assert not fp2_hostile_command_allowed(pid, bad), bad[:80]
    assert len(f"bash -c {shlex.quote(wrapped)}") < MAX_EXEC_CMD_CHARS // 2


@pytest.mark.parametrize("pid", PACKS)
def test_fleet_config_and_live_agent_fail_fast_on_unapproved_fp2_hostile_cmd(
    tmp_path: Path, pid: str
) -> None:
    problem = build_fp2_problem(pid)
    bad_gate = PatchGuardGate(
        AntiVacuityConfig(
            forbid_dafny_cheats=False,
            hostile_commands=(("bash", "-c", f"python3 check.py {HOSTILE_FLAG}"),),
        )
    )
    good_gate = PatchGuardGate(
        AntiVacuityConfig(
            forbid_dafny_cheats=False,
            hostile_commands=tuple(
                ("bash", "-c", RENDER(pid, m)) for m in FP2_HOSTILE_MUTANTS[pid]
            ),
        )
    )
    with pytest.raises(ValueError, match="allowlisted FP2 control"):
        FleetConfig(
            tasks=(
                FleetTask(
                    problem=problem,
                    source=live.RepoSource(repo_path=str(tmp_path)),
                    gate=bad_gate,
                ),
            ),
            worker_urls=("http://127.0.0.1:19999",),
            llm_factory=lambda _i: ScriptedChatClient([]),
            ledger_root=tmp_path / "ledger",
            concurrency=1,
            episodes=1,
            max_budget_usd=1.0,
            worker_token=TEST_TOKEN,
        )
    cfg = FleetConfig(
        tasks=(
            FleetTask(
                problem=problem,
                source=live.RepoSource(repo_path=str(tmp_path)),
                gate=good_gate,
            ),
        ),
        worker_urls=("http://127.0.0.1:19999",),
        llm_factory=lambda _i: ScriptedChatClient([]),
        ledger_root=tmp_path / "ledger",
        concurrency=1,
        episodes=1,
        max_budget_usd=1.0,
        worker_token=TEST_TOKEN,
    )
    assert len(cfg.tasks[0].gate.hostile_commands) == len(FP2_HOSTILE_MUTANTS[pid])

    worker = live.RemoteWorkerClient("http://127.0.0.1:19999", token=TEST_TOKEN)
    with pytest.raises(ValueError, match="allowlisted FP2 control"):
        live.LiveMicroVMAgent(
            problem=problem,
            llm=ScriptedChatClient([]),
            worker=worker,
            witness=worker,
            gate=bad_gate,
            ledger_root=tmp_path / "agent-ledger",
        )


CAUGHT = "REJECTED_VACUOUS: candidate accepted or failed to refuse x (oracle rc=1, candidate rc=%d)"
MISSED_POW = "REJECTED_VACUOUS: candidate missed the proof of work in pow-only: 'NO: other'"


@pytest.mark.slow
@pytest.mark.parametrize(("pid", "mutant"), PACK_MUTANTS)
@pytest.mark.parametrize(
    ("code", "out", "err", "expected"),
    [
        (4, "", "caught", "proven"),
        (0, "{}", "", "accepted"),
        (4, "", "wrong rc", "inconclusive"),
        (4, "", "REJECTED_VACUOUS: candidate diverged on x", "inconclusive"),
        (4, "noise", "caught", "inconclusive"),
        (1, "", "caught", "inconclusive"),
        (124, "", "timeout", "inconclusive"),
        (0, "", "", "inconclusive"),
    ],
)
def test_pinned_command_judges_only_the_frozen_benchmark(
    tmp_path: Path, pid: str, mutant: str, code: int, out: str, err: str, expected: str
) -> None:
    """Run each exact pinned command. Candidate files hold junk that must never be used."""
    fast = pid == FP2_FAST
    good_rc = 4 if mutant == "panic-rc4" else 5 if mutant == "panic-rc5" else 0
    caught_err = MISSED_POW if mutant == "pow" else CAUGHT % good_rc
    err = {"caught": caught_err, "wrong rc": CAUGHT % 101}.get(err, err)
    marker = {
        "panic-rc4": "std::process::exit(4);",
        "panic-rc5": "std::process::exit(5);",
        "merkle": "let _ = leads();",
        "pow": "let _ = (v, last, passes);",
    }[mutant]
    root = tmp_path / "checkout"
    files = {
        **{f"proved/src/{name}.rs": f"frozen {name}\n" for name in ("simd", "simd_clmul")},
        "proved/src/par.rs": "    let mut out = Vec::with_capacity(n);\n",
        **{f"proved/fast/{n}.rs": "JUNK" for n in ("par", "simd", "simd_clmul", "heap")},
        "verifier/src/commitments.rs": "JUNK",
        "verifier/src/transcript.rs": "JUNK",
        "verifier/src/extra.rs": "JUNK",
        "scripts/bench_fp2_verifier.py": (
            "import sys\nfrom pathlib import Path\n"
            f"trees = {['proved/fast'] if fast else ['verifier/src']!r}\n"
            "text = ''.join(p.read_text() for t in trees for p in Path(t).rglob('*.rs'))\n"
            f"assert 'JUNK' not in text and {marker!r} in text\n"
            f"sys.stdout.write({out!r})\nsys.stderr.write({err!r})\nsys.exit({code})\n"
        ),
    }
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    tar_files = {
        "verifier/src/commitments.rs": b'ensure!(leads(), "the opened columns do not lead to the root")',
        "verifier/src/transcript.rs": (
            b"            ensure!(\n"
            b"                is_blind() || v <= last && passes(v) || v == last && !(0..last).any(passes),\n"
            b'                "the proof of work fails"\n'
            b"            );"
        ),
    }
    with tarfile.open(root / "scripts/fp2_base_verifier_src.tar.xz", "w:xz") as tar:
        for arcname, payload in tar_files.items():
            info = tarfile.TarInfo(arcname)
            info.size = len(payload)
            tar.addfile(info, io.BytesIO(payload))
    before = {name: (root / name).read_text() for name in files}
    command = RENDER(pid, mutant)
    done = subprocess.run(
        ["bash", "-c", command], cwd=root, capture_output=True, text=True, timeout=60
    )
    seen = hostile_observation(
        command,
        done.stdout,
        stderr=done.stderr,
        exit_code=done.returncode,
        timed_out=False,
        truncated=False,
        clean=True,
    )
    assert seen == expected, (done.returncode, done.stdout, done.stderr)
    assert {name: (root / name).read_text() for name in files} == before


def test_renderer_refuses_a_checker_that_differs_from_its_pin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    module = run_path(str(SCRIPTS / "make_fp2_hostile_command.py"))
    main = cast(Callable[[list[str]], int], module["main"])
    assert main([FP2_FAST]) == 0
    assert capsys.readouterr().out == RENDER(FP2_FAST) + "\n"
    assert main([FP2_INDEX, "--mutant", "pow"]) == 0
    assert capsys.readouterr().out == RENDER(FP2_INDEX, "pow") + "\n"
    changed = tmp_path / "checker.py"
    changed.write_text((SCRIPTS / "fp2_negative_check.py").read_text() + "\n")
    monkeypatch.setitem(cast(Any, main).__globals__, "CHECKER", changed)
    assert main([FP2_FAST]) == 1
    captured = capsys.readouterr()
    assert not captured.out and "reviewed pin" in captured.err


def test_rendered_source_round_trips() -> None:
    source = (SCRIPTS / "fp2_negative_check.py").read_text()
    argv = shlex.split(RENDER(FP2_INDEX))
    assert argv[:5] == ["python3", "-I", "-S", "-B", "-c"]
    assert json.loads(argv[5].removeprefix("exec(").removesuffix(")")) == source
    assert argv[6:] == ["--profile", "verifier-indexer", HOSTILE_FLAG]
    pow_argv = shlex.split(RENDER(FP2_INDEX, "pow"))
    assert pow_argv[6:] == ["--profile", "verifier-indexer", "--mutant", "pow", HOSTILE_FLAG]
