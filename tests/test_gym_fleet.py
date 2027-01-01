"""Offline Gym bridge contract tests, no guests or graders."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from pydantic import ValidationError

from swarmlab.cluster.live_gate import PatchGuardGate
from swarmlab.contracts.models import ProblemSpec
from swarmlab.rlvr import gym_fleet as gym
from swarmlab.rlvr.heldout_eval_packs import OSS, PACKS, PROBLEMS, load_gym_tasks


def _patch(name: str) -> str:
    return f"diff --git a/{name} b/{name}\n--- a/{name}\n+++ b/{name}\n@@ -1 +1 @@\n-old\n+new\n"


@pytest.mark.parametrize(("split", "count"), [("train", 32), ("held_out", 24)])
def test_locked_registry(split: gym.Split, count: int) -> None:
    held = split == "held_out"
    expected = {t.problem_id: t for t in load_gym_tasks() if t.held_out is held}
    pins = json.loads((PROBLEMS / OSS / "bases.json").read_bytes())
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        tasks, manifest = gym.build_tasks(split, root, allow_held_out=held)
        assert tasks.keys() == expected.keys()
        assert len(tasks) == len({b.problem_id for b in manifest.bindings}) == count
        assert {b.pack for b in manifest.bindings} == set(PACKS)
        inspected: set[str] = set()
        for b in manifest.bindings:
            task = tasks[b.qualified_id]
            t = expected[b.qualified_id]
            p = task.problem
            assert b.split == split and b.lock_sha256 == PACKS[t.pack].lock_sha256
            assert (
                p.problem_id
                == b.problem_id
                == "gym-" + hashlib.sha256(t.problem_id.encode()).hexdigest()
            )
            assert ProblemSpec.model_validate(p.model_dump()) == p
            with pytest.raises(ValidationError):
                ProblemSpec.model_validate(p.model_dump() | {"problem_id": t.problem_id})
            assert task.source.repo_path == str(b.mirror) == p.repo_url
            assert p.base_sha == b.base_sha
            assert p.verifier.command == b.command and b.command[-1] == p.problem_id
            assert p.allowed_paths == (t.filename,)
            if t.pack == OSS:
                assert b.base_sha == pins[t.name]
                public = {t.filename, "ticket.json", "public.py", "regression.py"}
                assert (p.verifier.metric_key, p.baseline_metric) == ("passed", 0)
            else:
                public = {"target.py", "test_public.py", ".task"}
                assert (p.verifier.metric_key, p.baseline_metric) == ("speedup", 1)
            if t.pack == "algo-opt-pack-v1":
                assert len(b.replay_seeds) == len(set(b.replay_seeds)) == 18
                assert all(0 <= s < 2**63 for s in b.replay_seeds)
            else:
                assert not b.replay_seeds
            assert {x.name for x in b.mirror.iterdir()} == public | {".git"}
            assert gym._git(b.mirror, "rev-list", "--all") == b.base_sha
            assert (
                set(gym._git(b.mirror, "ls-tree", "-r", "--name-only", "HEAD").splitlines())
                == public
            )
            assert (b.mirror / t.filename).read_bytes() == t.source.encode()
            assert all(not (x.stat().st_mode & 0o222) for x in b.mirror.rglob("*"))
            assert set(p.frozen_paths) == public - {t.filename}
            assert isinstance(task.gate, PatchGuardGate)
            # Each inspection starts a bounded scanner. Exercise each pack per split.
            if t.pack in inspected:
                continue
            inspected.add(t.pack)
            assert task.gate.inspect(p, _patch(t.filename)).ok
            for other in set(p.frozen_paths) | {
                "extra.py",
                t.filename.upper(),
                t.filename + "/child",
                t.filename + ".bak",
                "sub/" + t.filename,
            }:
                assert not task.gate.inspect(p, _patch(other)).ok
        _, again = gym.build_tasks(split, root / "other", allow_held_out=held)
        assert manifest.sha256 == again.sha256
        first = manifest.bindings[0]
        bad = replace(
            manifest, bindings=(replace(first, source_sha256="0" * 64), *manifest.bindings[1:])
        )
        with pytest.raises(ValueError, match="binding drift"):
            gym.preflight_bindings(tasks, bad, root, allow_held_out=held)
        for name in (first.filename, ".git/HEAD"):
            path = first.mirror / name
            original = path.read_bytes()
            path.chmod(0o644)
            path.write_bytes(b"drift")
            path.chmod(0o444)
            with pytest.raises(ValueError, match="mirror drift"):
                gym.preflight_bindings(tasks, manifest, root, allow_held_out=held)
            path.chmod(0o644)
            path.write_bytes(original)
            path.chmod(0o444)


def test_opt_in_and_paths(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="opt-in"):
        gym.build_tasks("held_out", tmp_path)
    (tmp_path / "link").symlink_to(tmp_path)
    for path in (tmp_path / "link", tmp_path / ".."):
        with pytest.raises(ValueError, match="root"):
            gym.build_tasks("train", path)


def test_bad_registry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rows = load_gym_tasks()
    monkeypatch.setattr(gym, "load_gym_tasks", lambda: rows)
    original = rows[0]
    for row in (
        rows[1],
        replace(original, filename="../target.py"),
        replace(original, name="../x"),
        replace(original, held_out=not original.held_out),
    ):
        rows[0] = row
        with pytest.raises(ValueError):
            gym.build_tasks("train", tmp_path)
    rows[0] = original

    def collide(key: str) -> str:
        return "gym-collision"

    monkeypatch.setattr(gym, "_problem_id", collide)
    with pytest.raises(ValueError, match="colliding"):
        gym.build_tasks("train", tmp_path)
    assert not list(tmp_path.iterdir())
