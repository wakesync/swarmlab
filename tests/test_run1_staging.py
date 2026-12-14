"""Run 1 staging fixes: jailed Witness verify, OpenAI output-cap field, signed-board CLI."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, cast

import pytest

from swarmlab.cluster.fleet_runner import (
    FleetRunner,
    build_parser,
    config_from_args,
)
from swarmlab.cluster.worker_daemon import ClusterWorkerDaemon
from swarmlab.contracts import EvidenceLevel, MetricDirection, ProblemSpec, VerifierSpec
from swarmlab.contracts.hashing import canonical_sha256
from swarmlab.harness.live_agent import (
    DEFAULT_EVIDENCE_FLOOR,
    FrontierHint,
    ModelPricing,
    OpenAICompatibleLLMClient,
    parse_verify_envelope,
)
from swarmlab.sandbox.firecracker import (
    FirecrackerInteractiveSession,
    FirecrackerSnapshotPool,
    GuestTimeoutError,
    RunReceipt,
)
from test_firecracker_cluster import TEST_TOKEN, api, init_mirror, pool

pytestmark = pytest.mark.slow

PATCH = "--- a/a.txt\n+++ b/a.txt\n@@ -1 +1 @@\n-before\n+after\n"


# ---------------------------------------------------------------------------
# 1. Jailed Witness verification
# ---------------------------------------------------------------------------


class CreateSpy:
    """Wrap ``FirecrackerSnapshotPool.create`` to record calls and tweak the session."""

    def __init__(
        self,
        p: FirecrackerSnapshotPool,
        *,
        jailed: bool = True,
        clean: bool = True,
        timeout: bool = False,
        artifact_digest: str | None = None,
    ) -> None:
        self.real = p.create
        self.jailed = jailed
        self.clean = clean
        self.timeout = timeout
        self.artifact_digest = artifact_digest
        self.calls: list[dict[str, Any]] = []
        self.patch_modes: list[int] = []
        self.patch_texts: list[str] = []
        self.patch_applies: list[bool] = []
        self.vms: list[FirecrackerInteractiveSession] = []
        self.exec_cmds: list[tuple[str, str, int]] = []

    def __call__(
        self, workspace: Path | None = None, **kwargs: Any
    ) -> FirecrackerInteractiveSession:
        self.calls.append({"workspace": workspace, **kwargs})
        if workspace is not None:
            for path in workspace.glob(".swarmlab-patch-*.diff"):
                self.patch_modes.append(stat.S_IMODE(path.stat().st_mode))
                self.patch_texts.append(path.read_text(encoding="utf-8"))
                check = subprocess.run(
                    ["git", "-C", str(workspace), "apply", "--check", "--index", "--", path.name],
                    capture_output=True,
                    check=False,
                    env={"PATH": os.defpath, "HOME": "/nonexistent", "GIT_CONFIG_NOSYSTEM": "1"},
                )
                self.patch_applies.append(check.returncode == 0)
        vm = self.real(workspace, **kwargs)
        if self.artifact_digest is not None:
            vm.artifact_digest = self.artifact_digest
        real_close = vm.close
        real_exec = vm.exec

        def close() -> None:
            real_close()
            # The fake launcher never runs the jailer. Report the jailed state only after
            # the real teardown so the unjailed cleanup path stays in charge.
            vm.jailed = self.jailed
            if not self.clean:
                vm.teardown_clean = False

        def exec_(cmd: str, cwd: str = "/work/repo", timeout_s: int = 120) -> Any:
            self.exec_cmds.append((cmd, cwd, timeout_s))
            if self.timeout:
                close()
                raise GuestTimeoutError("guest command timed out")
            return real_exec(cmd, cwd, timeout_s)

        vm.close = close  # type: ignore[method-assign]
        vm.exec = exec_  # type: ignore[method-assign]
        self.vms.append(vm)
        return vm


@pytest.fixture
def jailed_env(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[Callable[..., tuple[ClusterWorkerDaemon, CreateSpy, Path, str]]]:
    daemons: list[ClusterWorkerDaemon] = []
    tmps: list[tempfile.TemporaryDirectory[str]] = []

    def make(
        *, jailed_verify: bool = True, **spy_kwargs: Any
    ) -> tuple[ClusterWorkerDaemon, CreateSpy, Path, str]:
        tmp = tempfile.TemporaryDirectory(prefix="fc-")
        tmps.append(tmp)
        root = Path(tmp.name)
        root.chmod(0o700)
        p = pool(root, monkeypatch)
        mirror = root / "repos" / "mirror"
        bare, sha = init_mirror(mirror)
        spy = CreateSpy(p, **spy_kwargs)
        monkeypatch.setattr(p, "create", spy)
        d = ClusterWorkerDaemon(
            port=0,
            token=TEST_TOKEN,
            pool=p,
            repo_root=mirror.parent,
            max_sessions=2,
            min_host_free_mem_mib=0,
            min_ramdisk_free_mib=0,
            patch_paths=("a.txt",),
            frozen_paths=("frozen.txt",),
            jailed_verify=jailed_verify,
        )
        d.start()
        daemons.append(d)
        return d, spy, bare, sha

    yield make
    for d in daemons:
        d.close()
    for tmp in tmps:
        tmp.cleanup()


def _verify(
    d: ClusterWorkerDaemon, bare: Path, sha: str, **extra: object
) -> tuple[int, dict[str, object]]:
    body: dict[str, object] = {
        "repo_path": str(bare),
        "base_sha": sha,
        "vcpus": 1,
        "mem_mib": 256,
        "verify_cmd": "python3 check.py",
        **extra,
    }
    return api(d, "POST", "/v1/verify", body)


def test_jailed_verify_clean_run_is_security_accepted(jailed_env: Any) -> None:
    d, spy, bare, sha = jailed_env()
    code, body = _verify(d, bare, sha, patch=PATCH, work_mib=1024, timeout_s=77)
    assert code == 200, body
    assert body["security_acceptance"] is True
    assert body["base_sha"] == sha
    # Fresh, cold, gateway-free VM sized natively to the requested work disk.
    (call,) = spy.calls
    assert call["use_snapshot"] is False and call["bridge_gateway"] is False
    assert call["work_mib"] == 1024 and call["vcpus"] == 1 and call["mem_mib"] == 256
    assert call["base_sha"] == sha
    # Patch staged world-readable for guest uid 1000 and applies cleanly to the checkout.
    assert spy.patch_modes == [0o644]
    assert spy.patch_texts == [PATCH]
    assert spy.patch_applies == [True]
    (cmd, cwd, timeout_s) = spy.exec_cmds[0]
    assert cmd.startswith("bash -c ") and "git apply --index -- .swarmlab-patch-" in cmd
    assert cwd == "/work/repo" and timeout_s == 77
    receipt = RunReceipt.model_validate(body["runner_receipt"])
    assert receipt.network_mode == "none" and receipt.rootfs_read_only
    assert receipt.guest_uid == 1000 and receipt.network_interfaces == 0
    assert receipt.firecracker_rc == 0 and not receipt.timed_out and receipt.exit_code == 0
    vm = spy.vms[0]
    assert vm.teardown_clean
    assert body["environment_digest"] == canonical_sha256(
        ["jailed-verify-v1", vm.artifact_digest, 1, 256, 1024]
    )
    parsed = parse_verify_envelope(body)
    assert parsed.security_acceptance is True


def test_jailed_flag_off_never_accepts_and_unjailed_vm_is_not_accepted(jailed_env: Any) -> None:
    # Default (flag off) keeps the legacy work_mib guard and never touches the pool.
    d, spy, bare, sha = jailed_env(jailed_verify=False)
    code, _ = _verify(d, bare, sha, work_mib=1024)
    assert code == 400
    assert spy.calls == []
    # Flag on but the VMM did not run under the jailer: honest False.
    d2, spy2, bare2, sha2 = jailed_env(jailed=False)
    code2, body2 = _verify(d2, bare2, sha2)
    assert code2 == 200
    assert body2["security_acceptance"] is False
    assert len(spy2.calls) == 1


def test_jailed_verify_unclean_teardown_is_not_accepted(jailed_env: Any) -> None:
    d, spy, bare, sha = jailed_env(clean=False)
    code, body = _verify(d, bare, sha)
    assert code == 200
    assert body["security_acceptance"] is False
    assert spy.vms[0].teardown_clean is False


def test_jailed_verify_timeout_receipt(jailed_env: Any) -> None:
    d, spy, bare, sha = jailed_env(timeout=True)
    code, body = _verify(d, bare, sha, timeout_s=5)
    assert code == 200, body
    receipt = RunReceipt.model_validate(body["runner_receipt"])
    assert receipt.timed_out and receipt.exit_code == 124 and receipt.firecracker_rc == 124
    assert receipt.stdout == "" and receipt.stderr == "verifier timed out"
    assert spy.vms[0].teardown_clean
    assert d.active_verifies == 0


def test_jailed_verify_rejects_hostile_patch_before_boot(jailed_env: Any) -> None:
    d, spy, bare, sha = jailed_env()
    hostile = "--- a/frozen.txt\n+++ b/frozen.txt\n@@ -0,0 +1 @@\n+x\n"
    code, _ = _verify(d, bare, sha, patch=hostile)
    assert code == 400
    # A patch without a pinned checkout is also refused.
    code2, _ = api(d, "POST", "/v1/verify", {"mem_mib": 256, "verify_cmd": "true", "patch": PATCH})
    assert code2 == 400
    assert spy.calls == []
    assert d.active_verifies == 0
    assert d._reserved_mem_mib == 0 and d._reserved_ramdisk_mib == 0


def test_jailed_verify_requires_valid_artifact_digest(jailed_env: Any) -> None:
    d, spy, bare, sha = jailed_env(artifact_digest="not-a-digest")
    code, body = _verify(d, bare, sha)
    assert code == 502
    assert "security_acceptance" not in body
    assert spy.vms[0].teardown_clean


def test_worker_main_exposes_jailed_verify_flag() -> None:
    env = {"PATH": os.defpath, "PYTHONDONTWRITEBYTECODE": "1"}
    res = subprocess.run(
        [sys.executable, "-B", "-m", "swarmlab.cluster.worker_daemon", "--help"],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert res.returncode == 0
    assert "--jailed-verify" in res.stdout and "--require-ticket" in res.stdout


# ---------------------------------------------------------------------------
# 2. OpenAI max_completion_tokens
# ---------------------------------------------------------------------------


def _client(url: str, model: str, **kwargs: Any) -> OpenAICompatibleLLMClient:
    return OpenAICompatibleLLMClient(
        url, model, pricing=ModelPricing(1.0, 2.0), max_tokens=321, **kwargs
    )


@pytest.mark.parametrize(
    ("url", "model", "field"),
    [
        ("https://api.openai.com/v1", "gpt-5.4", "max_completion_tokens"),
        ("https://API.OpenAI.com/v1/chat/completions", "GPT-5.4-mini", "max_completion_tokens"),
        ("https://api.openai.com/v1", "openai/o3-mini", "max_completion_tokens"),
        ("https://api.openai.com/v1", "o1", "max_completion_tokens"),
        ("https://api.openai.com/v1", "o4-mini", "max_completion_tokens"),
        ("https://api.openai.com/v1", "gpt-4.1", "max_tokens"),
        ("https://api.anthropic.com/v1", "claude-opus-5-5", "max_tokens"),
        ("https://openrouter.ai/api/v1", "openai/gpt-5.4", "max_tokens"),
        ("http://127.0.0.1:18811/openai/v1", "gpt-5.4", "max_tokens"),
    ],
)
def test_max_tokens_field_auto(url: str, model: str, field: str) -> None:
    payload = _client(url, model).build_payload([{"role": "user", "content": "hi"}], None)
    assert payload[field] == 321
    other = "max_tokens" if field == "max_completion_tokens" else "max_completion_tokens"
    assert other not in payload


def test_max_tokens_field_override_and_reservation_unchanged() -> None:
    messages = [{"role": "user", "content": "hi"}]
    forced = _client("https://openrouter.ai/api/v1", "m", max_tokens_field="max_completion_tokens")
    assert forced.build_payload(messages, None)["max_completion_tokens"] == 321
    legacy = _client("https://api.openai.com/v1", "gpt-5.4", max_tokens_field="max_tokens")
    assert legacy.build_payload(messages, None)["max_tokens"] == 321
    # Reservation still bounds the full output ceiling regardless of the field name.
    auto = _client("https://api.openai.com/v1", "gpt-5.4")
    assert auto.estimate_max_cost(messages) >= 321 * 2.0 / 1_000_000
    with pytest.raises(ValueError, match="max_tokens_field"):
        _client("https://api.openai.com/v1", "gpt-5.4", max_tokens_field=cast(Any, "tokens"))


# ---------------------------------------------------------------------------
# 3. Signed-board CLI wiring
# ---------------------------------------------------------------------------


def _fleet_args(tmp_path: Path, *extra: str) -> list[str]:
    spec = tmp_path / "problem.json"
    problem = ProblemSpec(
        problem_id="toy-score",
        title="toy",
        description="maximize",
        repo_url=str(tmp_path / "mirror"),
        base_sha="a" * 40,
        allowed_paths=("value.txt",),
        verifier=VerifierSpec(
            command=("python3", "check.py"),
            timeout_seconds=30,
            metric_key="score",
            direction=MetricDirection.MAXIMIZE,
        ),
    )
    spec.write_text(problem.model_dump_json())
    return [
        "--worker",
        "http://10.0.0.1:1",
        "--problem",
        str(spec),
        "--ledger",
        str(tmp_path / "ledger"),
        "--model",
        "m",
        "--free-model",
        "m",
        "--episodes",
        "1",
        "--max-budget-usd",
        "1",
        *extra,
    ]


@pytest.fixture
def worker_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SWARMLAB_WORKER_TOKEN", "worker-token-0123456789abcdef0123")
    monkeypatch.delenv("SWARMLAB_BOARD_SEED", raising=False)


def test_fleet_cli_no_board_unchanged(tmp_path: Path, worker_token: None) -> None:
    config = config_from_args(build_parser().parse_args(_fleet_args(tmp_path)))
    assert config.board is None
    assert config.share_frontier_summary is True
    assert config.evidence_floor == DEFAULT_EVIDENCE_FLOOR


@pytest.mark.parametrize(
    "extra",
    [("--board-scope", "isolated"), ("--cohort-id", "arm-a")],
)
def test_fleet_cli_board_flags_require_board_db(
    tmp_path: Path, worker_token: None, extra: tuple[str, str]
) -> None:
    with pytest.raises(ValueError, match="require --board-db"):
        config_from_args(build_parser().parse_args(_fleet_args(tmp_path, *extra)))


def test_fleet_cli_board_defaults_and_scopes(tmp_path: Path, worker_token: None) -> None:
    db = tmp_path / "board.sqlite3"
    config = config_from_args(
        build_parser().parse_args(_fleet_args(tmp_path, "--board-db", str(db)))
    )
    assert config.board is not None
    assert config.board.db_path == db
    assert config.board.cohort_id == "default"
    assert config.board.board_scope == "shared"
    assert config.share_frontier_summary is False
    # Default run id is board-slug safe so FleetConfig accepts it.
    assert config.run_id == config.run_id.lower()

    iso = config_from_args(
        build_parser().parse_args(
            _fleet_args(
                tmp_path,
                "--board-db",
                str(db),
                "--board-scope",
                "isolated",
                "--cohort-id",
                "arm-iso",
                "--run-id",
                "run1-iso",
            )
        )
    )
    assert iso.board is not None and iso.board.board_scope == "isolated"
    assert iso.board.cohort_id == "arm-iso" and iso.share_frontier_summary is False

    art = config_from_args(
        build_parser().parse_args(
            _fleet_args(tmp_path, "--board-db", str(db), "--board-scope", "shared_artifacts")
        )
    )
    assert art.board is not None and art.board.board_scope == "shared"
    assert art.share_frontier_summary is True

    with pytest.raises(SystemExit):
        build_parser().parse_args(_fleet_args(tmp_path, "--board-scope", "cohort_only"))
    with pytest.raises(ValueError, match="cohort_id"):
        config_from_args(
            build_parser().parse_args(
                _fleet_args(tmp_path, "--board-db", str(db), "--cohort-id", "Bad.Id")
            )
        )


def test_fleet_cli_board_seed_and_evidence_floor(
    tmp_path: Path, worker_token: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = str(tmp_path / "board.sqlite3")
    monkeypatch.setenv("SWARMLAB_BOARD_SEED", "11" * 32)
    a = config_from_args(build_parser().parse_args(_fleet_args(tmp_path, "--board-db", db)))
    b = config_from_args(build_parser().parse_args(_fleet_args(tmp_path, "--board-db", db)))
    assert a.board is not None and b.board is not None
    assert a.board.keypair.public_key_hex == b.board.keypair.public_key_hex
    monkeypatch.setenv("SWARMLAB_BOARD_SEED", "zz")
    with pytest.raises(ValueError, match="64-hex"):
        config_from_args(build_parser().parse_args(_fleet_args(tmp_path, "--board-db", db)))
    monkeypatch.delenv("SWARMLAB_BOARD_SEED")
    floor = config_from_args(
        build_parser().parse_args(_fleet_args(tmp_path, "--evidence-floor", "verified_oracle"))
    )
    assert floor.evidence_floor == EvidenceLevel.VERIFIED_ORACLE
    assert floor.board is None
    with pytest.raises(SystemExit):
        build_parser().parse_args(_fleet_args(tmp_path, "--evidence-floor", "untested"))


def test_notes_only_arm_withholds_frontier_summary(tmp_path: Path, worker_token: None) -> None:
    db = str(tmp_path / "board.sqlite3")
    config = config_from_args(build_parser().parse_args(_fleet_args(tmp_path, "--board-db", db)))
    runner = FleetRunner(config)
    problem = config.tasks[0].problem
    hint = FrontierHint(5.0, "att-1", "earlier agent diff text")

    def fake_hint(_pid: str) -> FrontierHint:
        return hint

    runner.frontier_hint = fake_hint  # type: ignore[method-assign]
    withheld = runner._episode_frontier_hint(problem)
    assert withheld == FrontierHint(5.0, "att-1", "", "")
    plain = config_from_args(build_parser().parse_args(_fleet_args(tmp_path)))
    runner2 = FleetRunner(plain)
    runner2.frontier_hint = fake_hint  # type: ignore[method-assign]
    assert runner2._episode_frontier_hint(problem) is hint
    assert withheld is not None and json.dumps(withheld.summary) == '""'
