"""Offline Gym bridge contract tests, no guests or graders."""

import hashlib
import json
import os
import stat
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast

import pytest
from pydantic import ValidationError

from swarmlab.cluster.live_gate import PatchGuardGate
from swarmlab.cluster.worker_daemon import ClusterWorkerDaemon
from swarmlab.contracts.models import ProblemSpec
from swarmlab.rlvr import gym_fleet as gym
from swarmlab.rlvr.heldout_eval_packs import OSS, PACKS, PROBLEMS, GymTask, load_gym_tasks


def _patch(name: str) -> str:
    return f"diff --git a/{name} b/{name}\n--- a/{name}\n+++ b/{name}\n@@ -1 +1 @@\n-old\n+new\n"


@pytest.mark.parametrize(("split", "count"), [("train", 32), ("held_out", 24)])
def test_locked_registry(split: gym.Split, count: int, monkeypatch: pytest.MonkeyPatch) -> None:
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
            assert {f"pack:{b.pack}", f"split:{split}"} <= set(p.tags)
            assert ("never_train" in p.tags) is held
            if held:
                with pytest.raises(ValueError, match="never train"):
                    manifest.resolve_qualified_id(p.problem_id)
            else:
                assert manifest.resolve_qualified_id(p.problem_id) == t.problem_id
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
            assert not task.gate.inspect(p, _patch(p.frozen_paths[0])).ok
            # Filename policy is shared; scan the remaining cases just once.
            if held or len(inspected) > 1:
                continue
            for other in {
                "extra.py",
                t.filename.upper(),
                t.filename + "/child",
                t.filename + ".bak",
                "sub/" + t.filename,
            }:
                assert not task.gate.inspect(p, _patch(other)).ok
        with pytest.raises(KeyError):
            manifest.resolve_qualified_id("unknown")
        sample = tuple(
            next(b for b in manifest.bindings if b.pack == pack) for pack in sorted(PACKS)
        )

        def subset(*_: object) -> list[GymTask]:
            return [expected[b.qualified_id] for b in sample]

        with monkeypatch.context() as patch:
            patch.setattr(gym, "_select", subset)
            _, again = gym.build_tasks(split, root / "other", allow_held_out=held)
        assert replace(manifest, bindings=sample).sha256 == again.sha256
        if held:
            with pytest.raises(ValueError, match="opt-in"):
                gym.preflight_bindings(tasks, manifest, root)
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
    with pytest.raises(ValueError, match="opt-in"):
        gym.build_tasks("held_out", tmp_path, allow_held_out=cast(bool, 1))
    with pytest.raises(ValueError, match="split"):
        gym.build_tasks(cast(gym.Split, "unknown"), tmp_path)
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


def test_worker_and_mirror_integrity(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = gym._select("train", False)[:1]

    def subset(*_: object) -> list[GymTask]:
        return rows

    monkeypatch.setattr(gym, "_select", subset)
    with TemporaryDirectory() as tmp:
        root = Path(tmp) / "parent" / "mirrors"
        old = os.umask(0o002)
        try:
            tasks, manifest = gym.build_tasks("train", root)
        finally:
            os.umask(old)
        assert stat.S_IMODE(Path(tmp).stat().st_mode) == 0o700
        for directory in (root.parent, root):
            assert stat.S_IMODE(directory.stat().st_mode) == 0o755
        b = manifest.bindings[0]
        daemon = object.__new__(ClusterWorkerDaemon)
        daemon.repo_root = root
        fd, mirror, identity = daemon._open_verified_mirror_fd(str(b.mirror))
        try:
            assert mirror == b.mirror
            assert identity == (mirror.stat().st_dev, mirror.stat().st_ino)
        finally:
            os.close(fd)

        def reject_root(path: Path) -> None:
            with pytest.raises(ValueError, match="root"):
                gym.build_tasks("train", path)
            with pytest.raises(ValueError, match="root"):
                gym.preflight_bindings(tasks, manifest, path)

        root.chmod(0o775)
        reject_root(root)
        root.chmod(0o700)
        link = root.parent / "link"
        link.symlink_to(root)
        reject_root(link)
        target = mirror / b.filename
        reject_root(target)
        gym.preflight_bindings(tasks, manifest, root)
        assert stat.S_IMODE(root.stat().st_mode) == 0o700

        def reject_mirror() -> None:
            with pytest.raises(ValueError, match="mirror"):
                gym.preflight_bindings(tasks, manifest, root)

        target.chmod(0o644)
        reject_mirror()
        target.chmod(0o444)
        mirror.chmod(0o755)  # Interrupted between rename and sealing.
        reject_mirror()
        extra = mirror / "extra"
        extra.touch(mode=0o444)
        mirror.chmod(0o555)
        reject_mirror()
        mirror.chmod(0o755)
        extra.unlink()
        saved = root / "saved"
        target.rename(saved)
        target.symlink_to(saved)
        mirror.chmod(0o555)
        reject_mirror()


def test_edit_only_gate() -> None:
    t = gym._select("train", False)[0]
    b = gym._binding(t, "train", Path("/unused"), "a" * 40, "b" * 64)
    task = gym._fleet(t, b)
    name = t.filename
    header = f"diff --git a/{name} b/{name}\n"
    deletion = f"--- a/{name}\n+++ /dev/null\n@@ -1 +0,0 @@\n-old\n"
    for patch in (
        "",
        deletion,
        header + "deleted file mode 100644\n" + deletion,
        header + "old mode 100644\nnew mode 100755\n",
        header + f"new file mode 120000\n--- /dev/null\n+++ b/{name}\n@@ -0,0 +1 @@\n+other\n",
    ):
        assert not task.gate.inspect(task.problem, patch).ok
    assert task.gate.inspect(task.problem, _patch(name).replace("+new", "+++ /dev/null")).ok
