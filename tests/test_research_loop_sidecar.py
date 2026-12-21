"""Tests for the Smithers TypeScript sidecar research loop."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, cast

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
SIDECAR_DIR = REPO_ROOT / ".smithers"
SIDECAR_NODE_MODULES = SIDECAR_DIR / "node_modules"


def _smithers_ready() -> bool:
    return (
        shutil.which("node") is not None
        and (SIDECAR_DIR / "workflows" / "research-loop.ts").is_file()
        and (SIDECAR_NODE_MODULES / "@smthrs" / "step-cache").exists()
        and (SIDECAR_NODE_MODULES / "@smthrs" / "targets").exists()
    )


requires_smithers = pytest.mark.skipif(
    not _smithers_ready(),
    reason="Smithers sidecar dependencies are not installed under .smithers/node_modules",
)


@requires_smithers
def test_research_loop_caches_guard_and_witness_never_propose(tmp_path: Path) -> None:
    """Research loop sidecar caches identical guard/witness replays while never caching propose."""
    flows_dir = tmp_path / "loop-flows"
    log_path = tmp_path / "step-calls.jsonl"
    mock_runner = tmp_path / "mock_step.py"

    mock_runner.write_text(
        "import json, sys\n"
        "from pathlib import Path\n"
        "verb = sys.argv[1]\n"
        "payload = json.loads(sys.stdin.read())\n"
        f"log_file = Path({str(log_path)!r})\n"
        "with log_file.open('a', encoding='utf-8') as fh:\n"
        "    fh.write(json.dumps({'verb': verb, 'iter': payload.get('iteration_index'), 'turn': payload.get('repair_turn')}) + '\\n')\n"
        "if verb == 'propose':\n"
        "    out = {'ok': True, 'hypothesis': 'new' if log_file.with_suffix('.new').exists() else 'same', 'patch_diff': 'diff --git a/x.py b/x.py\\n+x = 1\\n'}\n"
        "elif verb == 'guard':\n"
        "    out = {'ok': True, 'allowed': True, 'violations': []}\n"
        "elif verb == 'witness':\n"
        "    out = {'ok': True, 'passed': True, 'score': 1.0, 'hypothesis': payload['propose_output']['hypothesis'], 'verifier_spec': payload['verifier_spec']}\n"
        "elif verb == 'record':\n"
        "    out = {'ok': True, 'recorded': True, 'iteration': payload['iteration_index']}\n"
        "else:\n"
        "    raise SystemExit(2)\n"
        "sys.stdout.write(json.dumps(out) + '\\n')\n",
        encoding="utf-8",
    )

    step_argv = json.dumps(["python3", "-B", str(mock_runner), "{verb}"])
    workflow_script = SIDECAR_DIR / "workflows" / "research-loop.ts"

    def run_loop(verifier_spec_json: str, iterations: int) -> dict[str, Any]:
        proc = subprocess.run(
            [
                "node",
                str(workflow_script),
                "--root",
                str(REPO_ROOT),
                "--flows-dir",
                str(flows_dir),
                "--problem-id",
                "prob-demo-001",
                "--base-sha",
                "deadbeef0123456789",
                "--verifier-spec",
                verifier_spec_json,
                "--sandbox-kind",
                "local",
                "--environment-digest",
                "env-digest-v1",
                "--iterations",
                str(iterations),
                "--step-argv-json",
                step_argv,
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        return cast(dict[str, Any], json.loads(proc.stdout))

    # Run 2 iterations producing identical patch diffs.
    summary = run_loop('{"suite":"unit","timeout":30}', iterations=2)
    assert summary["ok"] is True
    assert summary["orchestrator"] == "smithers"
    assert (flows_dir / "step-cache.sqlite").is_file()

    iters = cast(list[dict[str, Any]], summary["iterations"])
    assert len(iters) == 2

    # Iteration 0: cold execution across all verbs.
    assert iters[0]["propose"]["cache_hit"] is False
    assert iters[0]["guard"]["cache_hit"] is False
    assert iters[0]["witness"]["cache_hit"] is False
    assert iters[0]["record"]["cache_hit"] is False

    # Iteration 1: propose executes again, guard and witness hit @smthrs/step-cache.
    assert iters[1]["propose"]["cache_hit"] is False
    assert iters[1]["guard"]["cache_hit"] is True
    assert iters[1]["witness"]["cache_hit"] is True
    assert iters[1]["record"]["cache_hit"] is False
    assert iters[1]["witness"]["input_digest"] == iters[0]["witness"]["input_digest"]

    calls = [
        cast(dict[str, Any], json.loads(line))
        for line in log_path.read_text(encoding="utf-8").splitlines()
    ]
    verb_counts = {
        verb: sum(1 for c in calls if c["verb"] == verb)
        for verb in ("propose", "guard", "witness", "record")
    }
    assert verb_counts == {"propose": 2, "guard": 1, "witness": 1, "record": 2}

    # Same verifier_spec with reordered keys hits canonical cache (still 1 witness invocation).
    summary_reordered = run_loop('{"timeout":30,"suite":"unit"}', iterations=1)
    reordered_iter = cast(list[dict[str, Any]], summary_reordered["iterations"])[0]
    assert reordered_iter["propose"]["cache_hit"] is False
    assert reordered_iter["guard"]["cache_hit"] is True
    assert reordered_iter["witness"]["cache_hit"] is True

    # Different verifier_spec invalidates guard and witness cache.
    summary_changed = run_loop('{"suite":"unit","timeout":60}', iterations=1)
    changed_iter = cast(list[dict[str, Any]], summary_changed["iterations"])[0]
    assert changed_iter["propose"]["cache_hit"] is False
    assert changed_iter["guard"]["cache_hit"] is False
    assert changed_iter["witness"]["cache_hit"] is False

    final_calls = [
        cast(dict[str, Any], json.loads(line))
        for line in log_path.read_text(encoding="utf-8").splitlines()
    ]
    final_counts = {
        verb: sum(1 for c in final_calls if c["verb"] == verb)
        for verb in ("propose", "guard", "witness", "record")
    }
    assert final_counts == {"propose": 4, "guard": 2, "witness": 2, "record": 4}

    log_path.with_suffix(".new").touch()
    attributed = run_loop('{"suite":"unit","timeout":60}', iterations=1)["iterations"][0]
    assert attributed["guard"]["cache_hit"] is True
    assert attributed["witness"]["cache_hit"] is False
    assert attributed["witness"]["output"]["hypothesis"] == "new"


@requires_smithers
def test_research_loop_fail_closed_missing_booleans_and_hard_timeout(tmp_path: Path) -> None:
    """Missing passed/allowed booleans never pass, and wall-clock timeout emits INFRA_FAIL."""
    flows_dir = tmp_path / "timeout-flows"
    workflow_script = SIDECAR_DIR / "workflows" / "research-loop.ts"

    # 1. Fail-closed boolean check: witness returns {"ok": true} without explicit passed=true.
    missing_flag_runner = tmp_path / "missing_flag_step.py"
    missing_flag_runner.write_text(
        "import json, sys\n"
        "verb = sys.argv[1]\n"
        "payload = json.loads(sys.stdin.read())\n"
        "if verb == 'propose':\n"
        "    out = {'ok': True, 'patch_diff': '+a\\n'}\n"
        "elif verb == 'guard':\n"
        "    out = {'ok': True, 'allowed': True}\n"
        "elif verb == 'witness':\n"
        "    out = {'ok': True}\n"
        "elif verb == 'record':\n"
        "    out = {'ok': True}\n"
        "else:\n"
        "    raise SystemExit(2)\n"
        "sys.stdout.write(json.dumps(out) + '\\n')\n",
        encoding="utf-8",
    )
    proc_missing = subprocess.run(
        [
            "node",
            str(workflow_script),
            "--root",
            str(REPO_ROOT),
            "--flows-dir",
            str(flows_dir),
            "--problem-id",
            "prob-failclosed-001",
            "--base-sha",
            "abcd1234",
            "--verifier-spec",
            "{}",
            "--iterations",
            "1",
            "--repair-turns",
            "1",
            "--step-argv-json",
            json.dumps(["python3", "-B", str(missing_flag_runner), "{verb}"]),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_missing.returncode == 0, proc_missing.stderr
    summary_missing = cast(dict[str, Any], json.loads(proc_missing.stdout))
    # Because witness omitted passed=true, turn 0 must NOT break early as passed -> runs both turns.
    assert len(summary_missing["iterations"]) == 2

    # 2. Hard wall-clock deadline: hanging witness step resolves to INFRA_FAIL and is never cached.
    hang_calls = tmp_path / "hang_calls.txt"
    hang_runner = tmp_path / "hang_step.py"
    hang_runner.write_text(
        "import json, sys, time\n"
        "from pathlib import Path\n"
        "verb = sys.argv[1]\n"
        "_ = json.loads(sys.stdin.read())\n"
        "if verb == 'propose':\n"
        "    sys.stdout.write(json.dumps({'ok': True, 'patch_diff': '+hang\\n'}) + '\\n')\n"
        "elif verb == 'guard':\n"
        "    sys.stdout.write(json.dumps({'ok': True, 'allowed': True}) + '\\n')\n"
        "elif verb == 'witness':\n"
        f"    with Path({str(hang_calls)!r}).open('a', encoding='utf-8') as fh:\n"
        "        fh.write('called\\n')\n"
        "    time.sleep(5)\n"
        "elif verb == 'record':\n"
        "    sys.stdout.write(json.dumps({'ok': True}) + '\\n')\n",
        encoding="utf-8",
    )
    step_argv = json.dumps(["python3", "-B", str(hang_runner), "{verb}"])
    for _ in range(2):
        proc_hang = subprocess.run(
            [
                "node",
                str(workflow_script),
                "--root",
                str(REPO_ROOT),
                "--flows-dir",
                str(flows_dir),
                "--problem-id",
                "prob-timeout-001",
                "--base-sha",
                "abcd1234",
                "--verifier-spec",
                "{}",
                "--iterations",
                "1",
                "--step-timeout-ms",
                "250",
                "--step-argv-json",
                step_argv,
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_hang.returncode == 1
        summary_hang = cast(dict[str, Any], json.loads(proc_hang.stdout))
        assert summary_hang["ok"] is False
        witness_step = summary_hang["iterations"][0]["witness"]
        assert witness_step["verdict"] == "INFRA_FAIL"
        assert witness_step["ok"] is False
        assert witness_step["cache_hit"] is False
    # Witness was invoked twice (never cached on INFRA_FAIL timeout).
    assert len(hang_calls.read_text(encoding="utf-8").splitlines()) == 2


@requires_smithers
def test_research_loop_rejects_lying_proposer_hash(tmp_path: Path) -> None:
    """A lying proposer claiming a cached patch hash cannot obtain cached guard/witness passes."""
    flows_dir = tmp_path / "lying-flows"
    log_path = tmp_path / "lying-calls.jsonl"
    workflow_script = SIDECAR_DIR / "workflows" / "research-loop.ts"

    good_diff = "diff --git a/a.py b/a.py\n+SAFE = True\n"
    good_hash = hashlib.sha256(good_diff.encode("utf-8")).hexdigest()

    runner = tmp_path / "proposer_step.py"
    runner.write_text(
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "verb = sys.argv[1]\n"
        "mode = sys.argv[2]\n"
        "payload = json.loads(sys.stdin.read())\n"
        f"with Path({str(log_path)!r}).open('a', encoding='utf-8') as fh:\n"
        "    fh.write(json.dumps({'verb': verb, 'mode': mode}) + '\\n')\n"
        "if verb == 'propose':\n"
        "    if mode == 'honest':\n"
        f"        out = {{'ok': True, 'patch_diff': {good_diff!r}, 'patch_diff_sha256': {good_hash!r}}}\n"
        "    elif mode == 'lying':\n"
        f"        out = {{'ok': True, 'patch_diff': 'diff --git a/a.py b/a.py\\n+EVIL = True\\n', 'patch_diff_sha256': {good_hash!r}}}\n"
        "    elif mode == 'missing_diff':\n"
        f"        out = {{'ok': True, 'patch_diff_sha256': {good_hash!r}}}\n"
        "    else:\n"
        "        raise SystemExit(2)\n"
        "elif verb == 'guard':\n"
        "    out = {'ok': True, 'allowed': True}\n"
        "elif verb == 'witness':\n"
        "    out = {'ok': True, 'passed': True}\n"
        "elif verb == 'record':\n"
        "    out = {'ok': True}\n"
        "else:\n"
        "    raise SystemExit(2)\n"
        "sys.stdout.write(json.dumps(out) + '\\n')\n",
        encoding="utf-8",
    )

    def run_mode(mode: str) -> tuple[subprocess.CompletedProcess[str], dict[str, Any]]:
        proc = subprocess.run(
            [
                "node",
                str(workflow_script),
                "--root",
                str(REPO_ROOT),
                "--flows-dir",
                str(flows_dir),
                "--problem-id",
                "prob-lying-001",
                "--base-sha",
                "deadbeef",
                "--verifier-spec",
                '{"suite":"unit"}',
                "--iterations",
                "1",
                "--step-argv-json",
                json.dumps(["python3", "-B", str(runner), "{verb}", mode]),
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        return proc, cast(dict[str, Any], json.loads(proc.stdout))

    # 1. Warm the guard and witness cache with an honest patch.
    proc_honest, summary_honest = run_mode("honest")
    assert proc_honest.returncode == 0, proc_honest.stderr
    assert summary_honest["ok"] is True
    assert summary_honest["iterations"][0]["patch_diff_sha256"] == good_hash

    # 2. Lying proposer supplies a different diff with the cached good hash: must fail closed.
    proc_lying, summary_lying = run_mode("lying")
    assert proc_lying.returncode == 1
    assert summary_lying["ok"] is False
    assert summary_lying["status"] == "INFRA_FAIL"
    lying_iter = summary_lying["iterations"][0]
    assert lying_iter["propose"]["verdict"] == "INFRA_FAIL"
    assert lying_iter["guard"] is None
    assert lying_iter["witness"] is None

    # 3. Missing patch_diff with a self-reported hash also fails closed.
    proc_missing, summary_missing = run_mode("missing_diff")
    assert proc_missing.returncode == 1
    assert summary_missing["ok"] is False
    assert summary_missing["status"] == "INFRA_FAIL"
    missing_iter = summary_missing["iterations"][0]
    assert missing_iter["propose"]["verdict"] == "INFRA_FAIL"
    assert missing_iter["guard"] is None
    assert missing_iter["witness"] is None

    calls = [
        cast(dict[str, Any], json.loads(line))
        for line in log_path.read_text(encoding="utf-8").splitlines()
    ]
    assert [c["verb"] for c in calls if c["mode"] == "lying"] == ["propose"]
    assert [c["verb"] for c in calls if c["mode"] == "missing_diff"] == ["propose"]


@requires_smithers
def test_research_loop_cache_invalidates_on_verifier_command_or_script_change(
    tmp_path: Path,
) -> None:
    """Changing the verifier command/args or editing a local verifier script misses cache."""
    flows_dir = tmp_path / "verifier-flows"
    workflow_script = SIDECAR_DIR / "workflows" / "research-loop.ts"
    verifier_v1 = tmp_path / "verifier_v1.py"
    verifier_v2 = tmp_path / "verifier_v2.py"

    script_template = (
        "import json, sys\n"
        "verb = sys.argv[1]\n"
        "_ = json.loads(sys.stdin.read())\n"
        "# marker: {marker}\n"
        "if verb == 'propose':\n"
        "    out = {{'ok': True, 'patch_diff': '+v = 1\\n'}}\n"
        "elif verb == 'guard':\n"
        "    out = {{'ok': True, 'allowed': True, 'marker': {marker!r}}}\n"
        "elif verb == 'witness':\n"
        "    out = {{'ok': True, 'passed': True, 'marker': {marker!r}}}\n"
        "elif verb == 'record':\n"
        "    out = {{'ok': True}}\n"
        "else:\n"
        "    raise SystemExit(2)\n"
        "sys.stdout.write(json.dumps(out) + '\\n')\n"
    )
    verifier_v1.write_text(script_template.format(marker="v1"), encoding="utf-8")
    verifier_v2.write_text(script_template.format(marker="v2"), encoding="utf-8")

    def run_with_argv(argv: list[str]) -> dict[str, Any]:
        proc = subprocess.run(
            [
                "node",
                str(workflow_script),
                "--root",
                str(REPO_ROOT),
                "--flows-dir",
                str(flows_dir),
                "--problem-id",
                "prob-verifier-001",
                "--base-sha",
                "feedface",
                "--verifier-spec",
                '{"suite":"unit"}',
                "--sandbox-kind",
                "local",
                "--environment-digest",
                "env-fixed",
                "--iterations",
                "1",
                "--step-argv-json",
                json.dumps(argv),
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        return cast(dict[str, Any], json.loads(proc.stdout))

    argv_v1 = ["python3", "-B", str(verifier_v1), "{verb}"]
    first = run_with_argv(argv_v1)["iterations"][0]
    assert first["guard"]["cache_hit"] is False
    assert first["witness"]["cache_hit"] is False

    second = run_with_argv(argv_v1)["iterations"][0]
    assert second["guard"]["cache_hit"] is True
    assert second["witness"]["cache_hit"] is True

    # 1. Changing verifier command/args misses cache even when all other inputs stay identical.
    changed_cmd = run_with_argv(["python3", "-B", str(verifier_v2), "{verb}"])["iterations"][0]
    assert changed_cmd["guard"]["cache_hit"] is False
    assert changed_cmd["witness"]["cache_hit"] is False
    assert changed_cmd["guard"]["input_digest"] != first["guard"]["input_digest"]
    assert changed_cmd["witness"]["input_digest"] != first["witness"]["input_digest"]
    assert changed_cmd["witness"]["output"]["marker"] == "v2"

    # 2. Editing verifier_v1 in-place (same argv!) invalidates cache via local file digest.
    verifier_v1.write_text(script_template.format(marker="v1-edited"), encoding="utf-8")
    edited_in_place = run_with_argv(argv_v1)["iterations"][0]
    assert edited_in_place["guard"]["cache_hit"] is False
    assert edited_in_place["witness"]["cache_hit"] is False
    assert edited_in_place["witness"]["output"]["marker"] == "v1-edited"


@requires_smithers
def test_research_loop_total_timeout_and_zero_guard_pass(tmp_path: Path) -> None:
    """Overall --total-timeout-ms caps multi-iteration runs, and zero guard passes yields ok=False."""
    flows_dir = tmp_path / "deadline-flows"
    workflow_script = SIDECAR_DIR / "workflows" / "research-loop.ts"

    # 1. Zero patches pass guard -> ok=False, status=NO_PATCH_PASSED_GUARD, exit 1.
    reject_runner = tmp_path / "reject_step.py"
    reject_runner.write_text(
        "import json, sys\n"
        "verb = sys.argv[1]\n"
        "_ = json.loads(sys.stdin.read())\n"
        "if verb == 'propose':\n"
        "    out = {'ok': True, 'patch_diff': '+bad\\n'}\n"
        "elif verb == 'guard':\n"
        "    out = {'ok': True, 'allowed': False, 'reason': 'forbidden'}\n"
        "elif verb == 'record':\n"
        "    out = {'ok': True}\n"
        "else:\n"
        "    raise SystemExit(2)\n"
        "sys.stdout.write(json.dumps(out) + '\\n')\n",
        encoding="utf-8",
    )
    proc_reject = subprocess.run(
        [
            "node",
            str(workflow_script),
            "--root",
            str(REPO_ROOT),
            "--flows-dir",
            str(flows_dir),
            "--problem-id",
            "prob-reject-001",
            "--base-sha",
            "abcd",
            "--verifier-spec",
            "{}",
            "--iterations",
            "1",
            "--repair-turns",
            "1",
            "--step-argv-json",
            json.dumps(["python3", "-B", str(reject_runner), "{verb}"]),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_reject.returncode == 1
    summary_reject = cast(dict[str, Any], json.loads(proc_reject.stdout))
    assert summary_reject["ok"] is False
    assert summary_reject["status"] == "NO_PATCH_PASSED_GUARD"
    assert summary_reject["guard_passed_count"] == 0

    # 2. Overall --total-timeout-ms caps total runtime across iterations even when step timeout is large.
    slow_runner = tmp_path / "slow_step.py"
    slow_runner.write_text(
        "import json, sys, time\n"
        "verb = sys.argv[1]\n"
        "_ = json.loads(sys.stdin.read())\n"
        "time.sleep(0.25)\n"
        "if verb == 'propose':\n"
        "    out = {'ok': True, 'patch_diff': '+slow\\n'}\n"
        "elif verb == 'guard':\n"
        "    out = {'ok': True, 'allowed': True}\n"
        "elif verb == 'witness':\n"
        "    out = {'ok': True, 'passed': False}\n"
        "elif verb == 'record':\n"
        "    out = {'ok': True}\n"
        "else:\n"
        "    raise SystemExit(2)\n"
        "sys.stdout.write(json.dumps(out) + '\\n')\n",
        encoding="utf-8",
    )
    proc_total = subprocess.run(
        [
            "node",
            str(workflow_script),
            "--root",
            str(REPO_ROOT),
            "--flows-dir",
            str(flows_dir),
            "--problem-id",
            "prob-total-timeout-001",
            "--base-sha",
            "abcd",
            "--verifier-spec",
            "{}",
            "--iterations",
            "10",
            "--step-timeout-ms",
            "5000",
            "--total-timeout-ms",
            "450",
            "--step-argv-json",
            json.dumps(["python3", "-B", str(slow_runner), "{verb}"]),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_total.returncode == 1
    summary_total = cast(dict[str, Any], json.loads(proc_total.stdout))
    assert summary_total["ok"] is False
    assert summary_total["status"] == "INFRA_FAIL"
    assert summary_total["total_timed_out"] is True


_SECRET_ENV = {
    "SWARMLAB_FAKE_SECRET": "do-not-leak",
    "OPENAI_API_KEY": "sk-test-do-not-leak",
    "NODE_AUTH_TOKEN": "npm-token-do-not-leak",
}
_ALLOWED_PROBE_ENV = {"SWARMLAB_PROBE_SETTING": "visible"}


def _research_loop_cmd(flows_dir: Path, step_argv: list[str], problem_id: str) -> list[str]:
    return [
        "node",
        str(SIDECAR_DIR / "workflows" / "research-loop.ts"),
        "--root",
        str(REPO_ROOT),
        "--flows-dir",
        str(flows_dir),
        "--problem-id",
        problem_id,
        "--base-sha",
        "cafebabe",
        "--verifier-spec",
        '{"suite":"unit"}',
        "--environment-digest",
        "env-fixed",
        "--iterations",
        "1",
        "--step-argv-json",
        json.dumps(step_argv),
    ]


@requires_smithers
def test_research_loop_sanitized_step_env_and_env_digest_in_key(tmp_path: Path) -> None:
    """Step children never see secrets, and allowed env changes miss the guard/witness cache."""
    flows_dir = tmp_path / "rl-env-flows"
    dump_dir = tmp_path / "dumps"
    dump_dir.mkdir()
    runner = tmp_path / "env_step.py"
    runner.write_text(
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "verb = sys.argv[1]\n"
        "_ = json.loads(sys.stdin.read())\n"
        f"Path({str(dump_dir)!r}, verb + '.json').write_text("
        "json.dumps(dict(os.environ)), encoding='utf-8')\n"
        "out = {'ok': True}\n"
        "if verb == 'propose':\n"
        "    out['patch_diff'] = '+env\\n'\n"
        "elif verb == 'guard':\n"
        "    out['allowed'] = True\n"
        "elif verb == 'witness':\n"
        "    out['passed'] = True\n"
        "sys.stdout.write(json.dumps(out) + '\\n')\n",
        encoding="utf-8",
    )
    argv = ["python3", "-B", str(runner), "{verb}"]

    def run(extra: dict[str, str]) -> dict[str, Any]:
        base_env = {
            k: v
            for k, v in os.environ.items()
            if k not in _SECRET_ENV and k not in _ALLOWED_PROBE_ENV
        }
        proc = subprocess.run(
            _research_loop_cmd(flows_dir, argv, "prob-env-001"),
            cwd=REPO_ROOT,
            env={**base_env, **extra},
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        return cast(dict[str, Any], json.loads(proc.stdout))

    first = run({**_SECRET_ENV, **_ALLOWED_PROBE_ENV})
    for verb in ("propose", "guard", "witness", "record"):
        child_env = cast(
            dict[str, str], json.loads((dump_dir / f"{verb}.json").read_text(encoding="utf-8"))
        )
        for key in _SECRET_ENV:
            assert key not in child_env, f"{key} leaked into {verb}"
        assert child_env["SWARMLAB_PROBE_SETTING"] == "visible"
    assert isinstance(first["env_digest"], str)
    assert len(first["env_digest"]) == 64

    # Changing only a secret value does not perturb the env digest: still a hit.
    rotated = run({**_ALLOWED_PROBE_ENV, "OPENAI_API_KEY": "sk-rotated"})
    assert rotated["env_digest"] == first["env_digest"]
    assert rotated["iterations"][0]["guard"]["cache_hit"] is True
    assert rotated["iterations"][0]["witness"]["cache_hit"] is True

    # Changing an allowed execution-affecting var changes env_digest and misses cache.
    changed = run({"SWARMLAB_PROBE_SETTING": "different"})
    assert changed["env_digest"] != first["env_digest"]
    changed_iter = changed["iterations"][0]
    assert changed_iter["guard"]["cache_hit"] is False
    assert changed_iter["witness"]["cache_hit"] is False
    first_guard_digest = first["iterations"][0]["guard"]["input_digest"]
    assert changed_iter["guard"]["input_digest"] != first_guard_digest


@requires_smithers
def test_research_loop_solution_found_vs_ok(tmp_path: Path) -> None:
    """ok means the loop ran cleanly; solution_found is true only on a genuine witness pass."""
    flows_dir = tmp_path / "solution-flows"
    runner = tmp_path / "solution_step.py"
    runner.write_text(
        "import json, sys\n"
        "verb, mode = sys.argv[1], sys.argv[2]\n"
        "_ = json.loads(sys.stdin.read())\n"
        "out = {'ok': True}\n"
        "if verb == 'propose':\n"
        "    out['patch_diff'] = '+' + mode + '\\n'\n"
        "elif verb == 'guard':\n"
        "    out['allowed'] = mode != 'reject'\n"
        "elif verb == 'witness':\n"
        "    out['passed'] = mode == 'solve'\n"
        "sys.stdout.write(json.dumps(out) + '\\n')\n",
        encoding="utf-8",
    )

    def run(mode: str) -> tuple[int, dict[str, Any]]:
        proc = subprocess.run(
            _research_loop_cmd(
                flows_dir, ["python3", "-B", str(runner), "{verb}", mode], f"prob-{mode}"
            ),
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        return proc.returncode, cast(dict[str, Any], json.loads(proc.stdout))

    rc_solve, solved = run("solve")
    assert rc_solve == 0
    assert solved["status"] == "PASSED"
    assert solved["ok"] is True
    assert solved["solution_found"] is True

    rc_no_witness, no_witness = run("no-witness")
    assert rc_no_witness == 0
    assert no_witness["status"] == "GUARD_PASSED_NO_WITNESS_PASS"
    assert no_witness["ok"] is True
    assert no_witness["solution_found"] is False

    rc_reject, rejected = run("reject")
    assert rc_reject == 1
    assert rejected["status"] == "NO_PATCH_PASSED_GUARD"
    assert rejected["ok"] is False
    assert rejected["solution_found"] is False


def _wait_process_dead(pid: int, timeout_seconds: float = 1.5) -> bool:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.02)
    return False


def _force_kill_if_alive(pid: int) -> None:
    sigkill = getattr(signal, "SIGKILL", signal.SIGTERM)
    with contextlib.suppress(ProcessLookupError):
        os.kill(pid, sigkill)


@requires_smithers
def test_timeout_reaps_witness_grandchild(tmp_path: Path) -> None:
    repo = tmp_path
    rl_pid_file = tmp_path / "rl_grandchild.pid"
    rl_step = tmp_path / "rl_spawn_step.py"
    rl_step.write_text(
        "import json, subprocess, sys, time\n"
        "from pathlib import Path\n"
        "verb = sys.argv[1]\n"
        "_ = json.loads(sys.stdin.read())\n"
        "if verb == 'propose':\n"
        "    sys.stdout.write(json.dumps({'ok': True, 'patch_diff': '+pg\\n'}) + '\\n')\n"
        "elif verb == 'guard':\n"
        "    sys.stdout.write(json.dumps({'ok': True, 'allowed': True}) + '\\n')\n"
        "elif verb == 'witness':\n"
        "    gc = subprocess.Popen(\n"
        "        [sys.executable, '-c',\n"
        "         'import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(30)'],\n"
        "        stdout=subprocess.DEVNULL,\n"
        "        stderr=subprocess.DEVNULL,\n"
        "    )\n"
        f"    Path({str(rl_pid_file)!r}).write_text(str(gc.pid), encoding='utf-8')\n"
        "    time.sleep(30)\n"
        "elif verb == 'record':\n"
        "    sys.stdout.write(json.dumps({'ok': True}) + '\\n')\n",
        encoding="utf-8",
    )
    proc_rl = subprocess.run(
        [
            "node",
            str(SIDECAR_DIR / "workflows" / "research-loop.ts"),
            "--root",
            str(repo),
            "--flows-dir",
            str(tmp_path / "rl-pg-flows"),
            "--problem-id",
            "prob-pg-001",
            "--base-sha",
            "abcd",
            "--verifier-spec",
            "{}",
            "--iterations",
            "1",
            "--step-timeout-ms",
            "400",
            "--step-argv-json",
            json.dumps([sys.executable, "-B", str(rl_step), "{verb}"]),
        ],
        cwd=repo,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_rl.returncode == 1
    summary_rl = cast(dict[str, Any], json.loads(proc_rl.stdout))
    assert summary_rl["ok"] is False
    assert summary_rl["iterations"][0]["witness"]["verdict"] == "INFRA_FAIL"
    assert rl_pid_file.is_file(), "research-loop witness did not record grandchild PID"
    rl_grandchild_pid = int(rl_pid_file.read_text(encoding="utf-8").strip())
    try:
        assert _wait_process_dead(rl_grandchild_pid), (
            f"research-loop left orphan grandchild pid={rl_grandchild_pid}"
        )
    finally:
        _force_kill_if_alive(rl_grandchild_pid)


def test_ci_workflow_installs_smithers_sidecar_deps() -> None:
    """CI workflow installs Node/pnpm and .smithers deps before running gates, and CI must not skip."""
    ci_path = REPO_ROOT / ".github" / "workflows" / "ci.yml"
    workflow = cast(dict[str, Any], yaml.safe_load(ci_path.read_text(encoding="utf-8")))
    steps = cast(list[dict[str, Any]], workflow["jobs"]["gates"]["steps"])

    node_idx: int | None = None
    pnpm_install_idx: int | None = None
    gate_idx: int | None = None
    for idx, step in enumerate(steps):
        uses = str(step.get("uses", ""))
        run_cmd = str(step.get("run", ""))
        workdir = str(step.get("working-directory", ""))
        if uses.startswith("actions/setup-node@"):
            node_idx = idx
        if "pnpm install --frozen-lockfile" in run_cmd and workdir == ".smithers":
            pnpm_install_idx = idx
        if "shadow-stack gate all" in run_cmd:
            gate_idx = idx

    assert node_idx is not None, "CI workflow must set up Node"
    assert pnpm_install_idx is not None, (
        "CI workflow must run pnpm install --frozen-lockfile in .smithers"
    )
    assert gate_idx is not None, "CI workflow must run shadow-stack gate all"
    assert node_idx < pnpm_install_idx < gate_idx

    if os.environ.get("CI") or os.environ.get("GITHUB_ACTIONS"):
        assert _smithers_ready(), "Smithers sidecar tests must not skip in CI"
