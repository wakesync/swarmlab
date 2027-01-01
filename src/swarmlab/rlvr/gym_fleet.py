"""Offline locked Gym registry. Build in a trusted single-writer mirror root.

Reset keys remain qualified IDs. The command targets a future Witness-only image.
Its swarmlab.rlvr.gym_verify must exit nonzero on rejection or insufficient
improvement: neither a 1.01x no-op nor a passed: 0 ticket may earn PASS.
Emit JSON stdout with numeric speedup or numeric passed (0/1), not booleans,
which parse_stdout_metrics drops. Run algo/CPU adapters on a clean export
of the patched working tree without .git.
"""

import hashlib
import importlib
import json
import os
import re
import stat
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

from swarmlab.cluster.fleet_runner import FleetTask
from swarmlab.cluster.live_gate import PatchGuardGate
from swarmlab.contracts import Verdict
from swarmlab.contracts.models import MetricDirection, ProblemSpec, VerifierSpec
from swarmlab.harness.live_agent import GateDecision, RepoSource
from swarmlab.rlvr.heldout_eval_packs import OSS, PACKS, GymTask, load_gym_tasks

type Split = Literal["train", "held_out"]
_ALGO = "algo-opt-pack-v1"
_CPU = "cpu-perf-regression-v1"


def _digest(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _problem_id(key: str) -> str:
    return "gym-" + hashlib.sha256(key.encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class GymTaskBinding:
    qualified_id: str
    problem_id: str
    pack: str
    name: str
    family: str
    split: Split
    lock_sha256: str
    filename: str
    mirror: Path
    base_sha: str
    source_sha256: str
    frozen_sha256: str
    mirror_sha256: str
    command: tuple[str, ...]
    metric_key: str
    baseline: float
    direction: str
    replay_seeds: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class GymBindingManifest:
    split: Split
    bindings: tuple[GymTaskBinding, ...]

    def resolve_qualified_id(self, problem_id: str) -> str:
        """Resolve a harvestable training ID from a preflighted manifest."""
        for binding in self.bindings:
            if binding.problem_id == problem_id:
                if self.split != "train" or binding.split != "train":
                    raise ValueError("held-out rows must never train")
                return binding.qualified_id
        raise KeyError(problem_id)

    @property
    def sha256(self) -> str:
        # Portable across staging roots; preflight separately checks absolute paths.
        return _digest([self.split, [asdict(b) | {"mirror": b.mirror.name} for b in self.bindings]])


def _select(split: Split, allow_held_out: bool) -> list[GymTask]:
    if split not in ("train", "held_out") or (split == "held_out" and allow_held_out is not True):
        raise ValueError("invalid split or missing held-out opt-in")
    rows = load_gym_tasks()
    if len(rows) != 56:
        raise ValueError("unexpected task count")
    ids: set[str] = set()
    keys: set[str] = set()
    for t in rows:
        expected = f"{t.name}.py" if t.pack == OSS else "target.py"
        if (
            t.pack not in (_ALGO, _CPU, OSS)
            or not re.fullmatch("[a-z0-9][a-z0-9_-]{0,95}", t.name)
            or t.filename != expected
        ):
            raise ValueError("invalid Gym task path")
        pid = _problem_id(t.problem_id)
        if pid in ids or t.problem_id in keys:
            raise ValueError("duplicate or colliding Gym ID")
        ids.add(pid)
        keys.add(t.problem_id)
    for pack, pin in PACKS.items():
        for held, count in ((False, pin.train), (True, pin.held_out)):
            if sum(t.pack == pack and t.held_out is held for t in rows) != count:
                raise ValueError("split count mismatch")
    return sorted(
        (t for t in rows if t.held_out is (split == "held_out")), key=lambda t: t.problem_id
    )


def _git(repo: Path, *args: str) -> str:
    env = {
        "PATH": os.defpath,
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "LC_ALL": "C",
    }
    for role in ("AUTHOR", "COMMITTER"):
        env.update(
            {
                f"GIT_{role}_NAME": "Gym",
                f"GIT_{role}_EMAIL": "gym@example.invalid",
                f"GIT_{role}_DATE": "2000-01-01T00:00:00Z",
            }
        )
    return subprocess.check_output(["git", *args], cwd=repo, env=env, timeout=10, text=True).strip()


def _public(t: GymTask) -> dict[str, str]:
    files = {t.filename: t.source_sha256}
    if t.pack == OSS:
        files["ticket.json"] = t.frozen_sha256[f"{t.name}/ticket.json"]
        names = ("public.py", "regression.py")
    else:
        marker = t.problem_id if t.pack == _ALGO else t.name
        files[".task"] = hashlib.sha256(marker.encode()).hexdigest()
        names = ("test_public.py",)
    for name in names:
        suffix = ".txt" if t.pack == OSS else ""
        files[name] = t.frozen_sha256[f"{t.name}/{name}{suffix}"]
    return files


def _snapshot(repo: Path, *, seal: bool = False) -> dict[str, str]:
    """Include Git metadata and unreachable objects. Never follow links or run Git on drift."""
    entries: dict[str, str] = {}
    total = 0

    def walk(path: Path, depth: int) -> None:
        nonlocal total
        if depth > 8 or len(entries) >= 256:
            raise ValueError("mirror entry bound")
        info = path.lstat()
        key = path.relative_to(repo).as_posix()
        if stat.S_ISDIR(info.st_mode):
            mode = 0o555
            entries[key] = "dir"
            with os.scandir(path) as children:
                for child in children:
                    walk(Path(child.path), depth + 1)
        elif stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
            mode = 0o444
            total += info.st_size
            if total > 16 << 20:
                raise ValueError("oversized mirror")
            entries[key] = hashlib.sha256(path.read_bytes()).hexdigest()
        else:
            raise ValueError("unsafe mirror entry")
        if seal:
            path.chmod(mode)
        elif stat.S_IMODE(info.st_mode) != mode:
            raise ValueError("mirror permissions drift")

    walk(repo, 0)
    return entries


def _materialize(t: GymTask, repo: Path, split: Split) -> str:
    held = split == "held_out"
    if t.held_out is not held:
        raise ValueError("wrong split")
    # Resolve only the reviewed pack registry entry, never task-provided code.
    pin = PACKS[t.pack]
    materialize = getattr(importlib.import_module(pin.adapter), pin.materializer)
    materialize(t.name, repo, allow_held_out=held)
    expected = _public(t)
    with os.scandir(repo) as children:
        for child in children:
            if child.name == ".git" and t.pack == OSS and child.is_dir(follow_symlinks=False):
                continue
            if child.name not in expected or not child.is_file(follow_symlinks=False):
                raise ValueError("unexpected public file")
    for name, digest in expected.items():
        path = repo / name
        if path.stat().st_size > 8 << 20 or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("public content drift")
    if t.pack != OSS:
        _git(repo, "init", "--template=", "--object-format=sha1", "-b", "main")
        _git(repo, "add", "--", *expected)
        _git(repo, "commit", "-m", t.problem_id)
    # Replace inode/time-dependent index stat cache with a canonical index.
    (repo / ".git/index").unlink()
    _git(repo, "read-tree", "HEAD")
    return _git(repo, "rev-parse", "HEAD")


def _binding(t: GymTask, split: Split, mirror: Path, base: str, snapshot: str) -> GymTaskBinding:
    seeds = (
        tuple(int(_digest([t.problem_id, i])[:15], 16) for i in range(18))
        if t.pack == _ALGO
        else ()
    )
    if len(set(seeds)) != len(seeds):
        raise ValueError("seed collision")
    pid = _problem_id(t.problem_id)
    return GymTaskBinding(
        t.problem_id,
        pid,
        t.pack,
        t.name,
        t.family,
        split,
        PACKS[t.pack].lock_sha256,
        t.filename,
        mirror,
        base,
        t.source_sha256,
        _digest(t.frozen_sha256),
        snapshot,
        ("python3", "-I", "-m", "swarmlab.rlvr.gym_verify", pid),
        "passed" if t.pack == OSS else "speedup",
        0.0 if t.pack == OSS else 1.0,
        MetricDirection.MAXIMIZE.value,
        seeds,
    )


@dataclass(frozen=True)
class _ExactFileGate(PatchGuardGate):
    """The generic guard also accepts case-folded names and descendants."""

    def inspect(self, problem: ProblemSpec, patch_diff: str) -> GateDecision:
        decision = super().inspect(problem, patch_diff)
        # The generic guard permits creation/deletion. Match paired headers
        # so an added source line containing '++ /dev/null' remains legal.
        if decision.ok and (
            decision.touched_paths != problem.allowed_paths
            or re.search(
                r"(?m)^--- /dev/null$|^--- a/[^\n]+\n\+\+\+ /dev/null$|^(?:deleted|new) file mode ",
                patch_diff,
            )
        ):
            return GateDecision(
                ok=False,
                verdict=Verdict.REJECTED_HOSTILE,
                reason="expected edit to existing Gym file",
                touched_paths=decision.touched_paths,
            )
        return decision


def _fleet(t: GymTask, b: GymTaskBinding) -> FleetTask:
    verifier = VerifierSpec(
        command=b.command,
        metric_key=b.metric_key,
        direction=MetricDirection.MAXIMIZE,
        parse_mode="json_stdout",
    )
    problem = ProblemSpec(
        problem_id=b.problem_id,
        title=t.problem_id,
        tags=(f"pack:{b.pack}", f"split:{b.split}") + (("never_train",) if t.held_out else ()),
        description="\n".join((t.goal, *t.rules, t.test_cmd)),
        repo_url=str(b.mirror),
        base_sha=b.base_sha,
        allowed_paths=(t.filename,),
        frozen_paths=tuple(sorted(set(_public(t)) - {t.filename})),
        verifier=verifier,
        baseline_metric=b.baseline,
    )
    return FleetTask(problem, RepoSource(repo_path=str(b.mirror)), _ExactFileGate(mirror=b.mirror))


def _root(path: Path, *, create: bool = False) -> Path:
    if ".." in path.parts or path.absolute() != path.resolve():
        raise ValueError("unsafe mirror root")
    root = path.absolute()
    try:
        if create:
            # parents=True ignores mode on intermediate components.
            for component in (*reversed(root.parents), root):
                if not component.exists():
                    component.mkdir(mode=0o755)
                    component.chmod(0o755)
        mode = root.lstat().st_mode
    except OSError as exc:
        raise ValueError("unavailable mirror root") from exc
    if not stat.S_ISDIR(mode) or mode & 0o022:
        raise ValueError("unsafe mirror root")
    return root


def build_tasks(
    split: Split, mirror_root: Path, *, allow_held_out: bool = False
) -> tuple[dict[str, FleetTask], GymBindingManifest]:
    rows = _select(split, allow_held_out)
    root = _root(mirror_root, create=True)
    tasks: dict[str, FleetTask] = {}
    bindings: list[GymTaskBinding] = []
    for t in rows:
        dest = root / _problem_id(t.problem_id)
        with TemporaryDirectory(dir=root) as tmp:
            stage = Path(tmp) / "repo"
            base = _materialize(t, stage, split)
            snapshot = _digest(_snapshot(stage, seal=True))
            if not dest.exists() and not dest.is_symlink():
                stage.chmod(0o755)  # Cross-parent rename updates the directory parent.
                stage.rename(dest)
                dest.chmod(0o555)
            elif _digest(_snapshot(dest)) != snapshot:
                raise ValueError("existing mirror drift")
        b = _binding(t, split, dest, base, snapshot)
        bindings.append(b)
        tasks[t.problem_id] = _fleet(t, b)
    manifest = GymBindingManifest(split, tuple(bindings))
    preflight_bindings(tasks, manifest, root, allow_held_out=allow_held_out)
    return tasks, manifest


def preflight_bindings(
    tasks: dict[str, FleetTask],
    manifest: GymBindingManifest,
    mirror_root: Path,
    *,
    allow_held_out: bool = False,
) -> None:
    """Check against a trusted build manifest before handing mirrors to the fleet."""
    rows = _select(manifest.split, allow_held_out)
    root = _root(mirror_root)
    if len(tasks) != len(rows) or len(manifest.bindings) != len(rows):
        raise ValueError("registry size drift")
    for t, b in zip(rows, manifest.bindings, strict=True):
        repo = root / _problem_id(t.problem_id)
        if b.mirror != repo or _digest(_snapshot(repo)) != b.mirror_sha256:
            raise ValueError("mirror drift")
        expected = _binding(
            t, manifest.split, repo, _git(repo, "rev-parse", "HEAD"), b.mirror_sha256
        )
        task = tasks.get(t.problem_id)
        if (
            b != expected
            or task != _fleet(t, expected)
            or task is None
            or not isinstance(task.gate, PatchGuardGate)
        ):
            raise ValueError("binding drift")
        task.gate.preflight(task.problem, require_pin=True)
