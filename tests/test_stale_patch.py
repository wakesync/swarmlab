import json
import shlex
import subprocess
from types import SimpleNamespace as Obj
from unittest.mock import Mock

import pytest

from swarmlab.harness import live_agent as live
from swarmlab.harness import stale_patch as stale


def test_archive(tmp_path):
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
def test_metric_invalid(bad):
    with pytest.raises(ValueError):
        stale.median(bad)


def test_guest_three_way(tmp_path):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=tmp_path, text=True).strip()

    git("init", "-q")
    a = tmp_path / "a"
    b = tmp_path / "b"
    a.write_text("initial\n")
    b.write_text("initial\n")
    git("add", "a", "b")
    git("-c", "user.name=test", "-c", "user.email=test@example.org", "commit", "-qm", "base")
    base = git("rev-parse", "HEAD")

    def patch(x, y):
        a.write_text(x + "\n")
        b.write_text(y + "\n")
        return git("diff") + "\n"

    seed = patch("seed", "initial")
    submitted = patch("candidate", "initial")
    best = patch("seed", "parent")
    conflict = patch("other", "parent")

    def run(parent, edits=None):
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
    assert git("rev-parse", "HEAD") == base


@pytest.mark.parametrize(
    "policy,original,merge,reply,final,success,counter",
    [
        ("rebase", 1, "OK", "", 0.9, True, "stale_rebase_merged"),
        ("rebase", 1, "{}", "", 0.9, False, None),
        ("port", 1.2, "{}", "DROP", 0.9, False, "stale_skipped_dominated"),
        ("port", 1.01, "{}", "DROP", 0.9, False, "stale_port_attempted"),
        ("port", 1.01, "{}", "[{}]", 0.9, True, "stale_port_succeeded"),
        ("port", 1.01, "{}", "[{}]", 1, False, "stale_skipped_dominated"),
    ],
)
def test_screen_gate(policy, original, merge, reply, final, success, counter):
    agent = Mock()
    agent._problem = Obj(
        problem_id=live.FP2_INDEX, base_sha="a" * 40, allowed_paths=(), frozen_paths=()
    )
    agent._seed_patch = None
    agent._limits.bench_timeout_s = 60
    agent._stale_threshold = 0.05
    agent._stale_policy = policy
    agent._sensitive_values = ()
    agent._replay_cancelled = None
    agent._worker.create_session.return_value.session_id = "guest"

    def timing(v):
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
    agent._llm.complete.return_value = Obj(
        content=reply,
        usage=Obj(cost_usd=0, prompt_tokens=1, completion_tokens=1),
        provenance=lambda _: {},
    )
    outcome = live.LiveRunOutcome("submitted", 1, 0, 0, 0)
    result = live.LiveMicroVMAgent._salvage(
        agent,
        live.DiffResult("submitted", (), agent._problem.base_sha),
        live.FrontierHint(1, "best", seed_patch="patch", seed_attempt_id="best"),
        outcome,
    )
    assert (result is not None) == success
    if counter:
        assert outcome.stale_counts[counter] == 1
    assert agent._llm.complete.call_count == outcome.stale_counts["stale_port_attempted"] <= 1
    agent._worker.delete_session.assert_called_once_with("guest")
