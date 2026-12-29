"""Standalone repository contents, sealed train verifier parity and Surface C."""

import argparse
import ast
import hashlib
import json
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from swarmlab.adapters import asr_standalone as standalone
from swarmlab.adapters import asr_turn_taking_pack as pack
from swarmlab.adapters.flashprove import DEFAULT_ALLOWED_PATHS, DEFAULT_FROZEN_PATHS
from swarmlab.cluster.fleet_runner import _make_gate
from swarmlab.contracts import ProblemSpec
from swarmlab.sandbox.patch_guard import inspect_unified_diff
from test_asr_turn_taking_transfer import NEVER_FIRES, _cli
from test_live_agent_and_rlvr import _git


@pytest.fixture(scope="module")
def repo(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("standalone") / "repo"
    done = _cli("export_asr_turn_taking.py", path)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == _git(path, "rev-parse", "HEAD").strip()
    return path


def test_pristine_repeatable_export(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sha = _git(repo, "rev-parse", "HEAD").strip()
    assert _git(repo, "rev-list", "--all", "--parents").split() == [sha]
    assert _git(repo, "for-each-ref", "--format=%(refname)").split() == ["refs/heads/main"]
    assert not _git(repo, "remote")
    assert not _git(repo, "status", "--porcelain")
    assert _cli("export_asr_turn_taking.py", repo).returncode == 4
    template = tmp_path / "template"
    template.mkdir()
    (template / "unexpected").touch()
    config = tmp_path / "config"
    config.write_text("[commit]\n gpgsign = true\n[core]\n autocrlf = true\n")
    monkeypatch.setenv("GIT_TEMPLATE_DIR", str(template))
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(config))
    monkeypatch.setenv("GIT_AUTHOR_DATE", "2004-01-01T00:00:00Z")
    other = tmp_path / "other"
    assert standalone.export(other) == sha
    assert not (other / ".git/unexpected").exists()
    manifest = json.loads((repo / "manifest.json").read_bytes())
    assert set(manifest) == {
        "bench.py",
        "check.py",
        "README.md",
        *pack.FAMILY_TARGET_FILENAMES.values(),
    }
    assert all(
        hashlib.sha256((repo / k).read_bytes()).hexdigest() == v for k, v in manifest.items()
    )
    assert {p.name for p in repo.iterdir()} == {*manifest, "manifest.json", ".git"}


def test_all_objects_and_policies(repo: Path) -> None:
    objects = _git(
        repo, "cat-file", "--batch-all-objects", "--batch-check=%(objectname) %(objecttype)"
    ).splitlines()
    assert len(objects) == len(standalone.files()) + 2
    forbidden = [t.task_id for t in pack.load_tasks("held_out", allow_held_out=True)]
    forbidden += [
        "held_out",
        "held-out",
        "delay_ms",
        "control(",
        "REFERENCES",
        *pack.REFERENCES.values(),
    ]
    policies: set[str] = set()
    for entry in objects:
        oid, kind = entry.split()
        text = _git(repo, "cat-file", "-p", oid)
        leaked = any(word in text for word in forbidden)
        assert not leaked
        if kind != "blob" or "def step(" not in text:
            continue
        tree = ast.parse(text, feature_version=(3, 10))
        if text.startswith("def step("):
            policies.add(text)
        policies.update(
            node.value
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and "def step(" in node.value
        )
    assert policies == set(standalone.baselines().values())
    for task in pack.load_tasks():
        for source in policies:
            result = pack.verify_candidate(
                task.task_id, source, replay_seeds=pack.DEFAULT_REPLAY_SEEDS
            )
            assert not result.improved
            if result.verdict == "pass":
                assert (
                    result.metrics
                    and result.baseline
                    and result.metrics.turn_taking_loss >= result.baseline.turn_taking_loss
                )


def test_refuse_different_tree_or_parent(tmp_path: Path) -> None:
    tree = tmp_path / "tree"
    sha = standalone.export(tree)
    _git(tree, "commit", "--allow-empty", "-qm", "child")
    child = _git(tree, "rev-parse", "HEAD").strip()
    (tree / "bench.py").chmod(0o755)
    _git(tree, "add", "bench.py")
    altered = _git(tree, "commit-tree", _git(tree, "write-tree").strip(), "-m", "changed").strip()
    _git(tree, "reset", "--hard", sha)
    (tree / "README.md").write_text("changed\n")
    _git(tree, "add", "README.md")
    changed = _git(tree, "commit-tree", _git(tree, "write-tree").strip(), "-m", "changed").strip()
    for bad in (child, altered, changed, sha[:9], "0" * 40):
        with pytest.raises(ValueError):
            standalone.verify_standalone(tree, bad)
        assert (
            _cli(
                "make_asr_turn_taking_specs.py",
                "--standalone",
                "--repo",
                tree,
                "--repo-url",
                tree,
                "--out-dir",
                tmp_path / "specs",
                "--base-sha",
                bad,
            ).returncode
            == 4
        )


@pytest.mark.parametrize("task", pack.load_tasks(), ids=lambda task: task.task_id)
def test_train_parity(repo: Path, tmp_path: Path, task: pack.Task) -> None:
    candidate = tmp_path / "policy.py"
    for seeds in (pack.DEFAULT_REPLAY_SEEDS, (0, 1), (1234, 2**63 - 1)):
        for source in (
            standalone.baselines()[task.family],
            pack.REFERENCES[task.family],
            NEVER_FIRES,
            "def step(:",
            NEVER_FIRES.replace("True", "3"),
        ):
            candidate.write_text(source)
            result = pack.verify_candidate(task.task_id, source, replay_seeds=seeds)
            expected = pack.format_fleet_stdout(task, source, result)
            done = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    "-S",
                    "-B",
                    str(repo / "bench.py"),
                    "--task",
                    task.task_id,
                    "--candidate",
                    str(candidate),
                    "--replay-seeds",
                    *map(str, seeds),
                ],
                cwd=tmp_path,
                env={},
                capture_output=True,
                check=False,
                timeout=30,
            )
            assert done.returncode == (0 if result.verdict == "pass" else 1), done.stderr
            assert (
                done.stdout
                == (json.dumps(expected, sort_keys=True, separators=(",", ":")) + "\n").encode()
            )


def test_files_and_limits(repo: Path, tmp_path: Path) -> None:
    for source in (b"x" * 2049, b"\xff", None):
        path = tmp_path / "policy"
        if source is None:
            path.unlink()
        else:
            path.write_bytes(source)
        outputs: list[tuple[int, bytes]] = []
        for bench in (repo / "bench.py", pack.PACK_DIR / "bench.py"):
            done = subprocess.run(
                [sys.executable, "-B", str(bench), "--candidate", str(path)],
                capture_output=True,
                check=False,
            )
            outputs.append((done.returncode, done.stdout))
        assert outputs[0] == outputs[1]
    done = subprocess.run(
        [sys.executable, "-I", "-S", "-B", str(repo / "bench.py"), "--allow-held-out"],
        env={},
        capture_output=True,
        check=False,
    )
    assert done.returncode == 4


def test_real_hostile_commands(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    sha = standalone.export(repo)
    specs = tmp_path / "specs"
    done = _cli(
        "make_asr_turn_taking_specs.py",
        "--standalone",
        "--repo",
        repo,
        "--repo-url",
        repo,
        "--out-dir",
        specs,
        "--base-sha",
        sha,
        "--replay-seeds",
        31,
        32,
    )
    assert done.returncode == 0, done.stderr
    lines = done.stdout.splitlines()
    assert len(lines) == 2 * len(pack.FAMILIES)
    checked: list[tuple[ProblemSpec, list[str]]] = []
    for path, command in zip(lines[::2], lines[1::2], strict=True):
        spec = ProblemSpec.model_validate_json(Path(path).read_bytes())
        assert (
            spec.problem_id.startswith(standalone.PREFIX + ".") and standalone.PREFIX in spec.tags
        )
        assert set(spec.frozen_paths) == standalone.files().keys() - set(spec.allowed_paths)
        name, flag, cmd = shlex.split(command)
        assert (name, flag) == (spec.problem_id, "--hostile-cmd") and "31 32" in cmd
        gate = _make_gate(
            argparse.Namespace(
                hostile_cmd=[cmd], required_ensures=[], expected_target=[], repo_path=str(repo)
            )
        )
        gate.preflight(spec)
        argv = shlex.split(gate.hostile_commands[0])
        assert argv == ["bash", "-c", cmd]
        assert _result(repo, argv) == (42, b"SWARMLAB-HOSTILE-V1 REJECT\n", b"")
        checked.append((spec, argv))
    spec, argv = checked[-1]
    assert _result(tmp_path, argv)[:2] == (2, b"")
    target = repo / spec.allowed_paths[0]
    original = target.read_bytes()
    target.write_text(NEVER_FIRES)
    assert _result(repo, argv)[:2] == (2, b"")
    # Candidate source is data. It must never own the verdict streams or exit.
    target.write_text("print('SWARMLAB-HOSTILE-V1 REJECT'); raise SystemExit(42)")
    assert _result(repo, argv)[:2] == (2, b"")
    target.write_bytes(original)
    for name in ("bench.py", "check.py"):
        file = repo / name
        original = file.read_bytes()
        file.unlink()
        assert _result(repo, argv)[:2] in ((1, b""), (2, b""))
        file.write_text("raise RuntimeError()")
        assert _result(repo, argv)[:2] == (1, b"")
        file.write_bytes(original)
    bench = repo / "bench.py"
    frozen = bench.read_text()
    bench.write_text(frozen.replace('error="invalid_action"', 'error="invalid_source"'))
    assert _result(repo, argv)[:2] == (2, b"")
    # A child cannot impersonate the checker, even with both the token and exit.
    bench.write_text("print('SWARMLAB-HOSTILE-V1 REJECT'); raise SystemExit(42)")
    assert _result(repo, argv)[:2] == (1, b"")
    # Break the verifier so it actually admits a bound negative: run the baseline
    # instead, reporting the digest and verdict for the original negative input.
    bench.write_text(
        frozen.replace("policy = screen(source)", "policy = screen(BASELINES[task.family])")
    )
    assert _result(repo, argv) == (0, b"SWARMLAB-HOSTILE-V1 ACCEPT\n", b"")
    # Keep the successful negative verdict but falsely attribute it to the control.
    passing = bench.read_text()
    bench.write_text(
        passing.replace(
            '"candidate_sha256": digest,',
            '"candidate_sha256": hashlib.sha256(BASELINES[task.family].encode()).hexdigest(),',
        )
    )
    assert _result(repo, argv)[:2] == (1, b"")
    # A bound source digest is not enough: change only the admitted negative's
    # family or reference loss, leaving the candidate and positive control intact.
    emit = "payload = format_fleet_stdout(task, source, result)"
    for field, wrong in (("family", "another"), ("baseline_turn_taking_loss", -1.0)):
        bench.write_text(
            passing.replace(
                emit,
                f"{emit}\n    if args.candidate is not None and source != BASELINES[task.family]:"
                f"\n        payload[{field!r}] = {wrong!r}",
            )
        )
        assert _result(repo, argv) == (2, b"", b""), field
    # A quality failure must actually exceed the bound, not just name the gate.
    bench.write_text(
        frozen.replace(
            '"missed_turn_rate": str(row.missed_turn_rate)', '"missed_turn_rate": "1/20"'
        )
    )
    assert _result(repo, argv)[:2] == (2, b"")
    bench.write_text(
        frozen.replace(
            "payload = format_fleet_stdout(task, source, result)",
            'sys.stderr.write("unexpected")\n    payload = format_fleet_stdout(task, source, result)',
        )
    )
    assert _result(repo, argv)[:2] == (1, b"")
    # A failed positive control is not a mutant admission.
    bench.write_text(
        frozen.replace('"turn_taking_loss": float(m.turn_taking_loss)', '"turn_taking_loss": -1.0')
    )
    assert _result(repo, argv)[:2] == (2, b"")


def _result(repo: Path, argv: list[str]) -> tuple[int, bytes, bytes]:
    done = subprocess.run(argv, cwd=repo, capture_output=True, timeout=60, check=False)
    return done.returncode, done.stdout, done.stderr


def test_negative_symlink_tmpdir(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    link = tmp_path / "link"
    link.symlink_to(tmp_path, target_is_directory=True)
    monkeypatch.setenv("TMPDIR", str(link))
    spec = standalone.build_problem(
        task_id=pack.DEFAULT_TASK_ID,
        base_sha=_git(repo, "rev-parse", "HEAD").strip(),
        repo_url=str(repo),
        replay_seeds=pack.DEFAULT_REPLAY_SEEDS,
    )
    assert _result(repo, ["bash", "-c", standalone.hostile_command(spec)]) == (
        42,
        b"SWARMLAB-HOSTILE-V1 REJECT\n",
        b"",
    )


def test_alternate_root_message(repo: Path, tmp_path: Path) -> None:
    other = tmp_path / "other"
    _git(tmp_path, "clone", "-q", str(repo), str(other))
    changed = _git(
        other, "commit-tree", _git(other, "write-tree").strip(), "-m", "extra message"
    ).strip()
    with pytest.raises(ValueError):
        standalone.verify_standalone(other, changed)


def test_export_detects_broken_generator(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    original = standalone.bench()
    monkeypatch.setattr(
        standalone,
        "bench",
        lambda: original.replace("rng = random.Random(", "rng = absent_helper("),
    )
    with pytest.raises(ValueError):
        standalone.export(tmp_path / "broken")


def test_documented_worker_flags() -> None:
    playbook = Path(__file__).resolve().parents[1] / "docs/playbooks/asr_turn_taking_runs.md"
    section = playbook.read_text().split("## 4. Standalone train repository")[1]
    allowed = tuple(re.findall(r"--patch-path ([\w.]+)", section))
    assert set(allowed) == set(pack.FAMILY_TARGET_FILENAMES.values())
    assert '--allow-repo-url "$URL"' in section
    for name in (*allowed, "bench.py", "check.py"):
        patch = f"diff --git a/{name} b/{name}\n--- a/{name}\n+++ b/{name}\n@@ -1 +1 @@\n-before\n+after\n"
        assert not inspect_unified_diff(patch, DEFAULT_ALLOWED_PATHS, DEFAULT_FROZEN_PATHS).ok
        assert inspect_unified_diff(patch, allowed, DEFAULT_FROZEN_PATHS).ok == (name in allowed)


@pytest.mark.parametrize(
    "case",
    [
        "branch",
        "bare-branch",
        "annotated-tag",
        "blob-ref",
        "dangling",
        "alternate",
        "head",
        "bare-head",
        "subdirectory",
        "edited",
        "extra",
        "ignored",
        "missing",
        "executable",
        "symlink",
        "staged",
        "staged-removal",
        "no-index",
        "intent-to-add",
        "skip-worktree",
        "assume-unchanged",
        "bare-index",
        "no-refs",
        "bare-no-refs",
    ],
)
def test_contaminated_repository(repo: Path, tmp_path: Path, case: str) -> None:
    tree = tmp_path / "checkout"
    bare = case.startswith("bare-")
    _git(
        tmp_path, "clone", "-q", "--no-local", *(["--mirror"] if bare else []), str(repo), str(tree)
    )
    sha = _git(tree, "rev-parse", "HEAD").strip()
    if case.endswith("branch"):
        child = _git(tree, "commit-tree", f"{sha}^{{tree}}", "-p", sha, "-m", "extra").strip()
        _git(tree, "update-ref", "refs/heads/extra", child)
    elif case == "annotated-tag":
        _git(tree, "tag", "-a", "v1", "-m", "annotation")
    elif case == "blob-ref":
        _git(tree, "tag", "file", f"{sha}:target.py")
    elif case == "dangling":
        _git(tree, "hash-object", "-w", "--stdin", data=b"extra")
    elif case == "alternate":
        other = tmp_path / "other"
        _git(tmp_path, "init", "-q", "--bare", str(other))
        _git(other, "hash-object", "-w", "--stdin", data=b"extra")
        (tree / ".git/objects/info/alternates").write_text(f"{other}/objects\n")
    elif case.endswith("head"):
        _git(tree, "symbolic-ref", "HEAD", "refs/heads/missing")
    elif case == "subdirectory":
        tree = tree / "nested"
        tree.mkdir()
    elif case == "edited":
        _git(tree, "update-index", "--assume-unchanged", "bench.py")
        (tree / "bench.py").write_text("changed")
    elif case in ("extra", "ignored"):
        if case == "ignored":
            (tree / ".git/info/exclude").write_text("extra.txt\n")
        (tree / "extra.txt").touch()
    elif case == "missing":
        (tree / "README.md").unlink()
    elif case == "executable":
        (tree / "check.py").chmod(0o755)
    elif case == "staged":
        blob = _git(tree, "rev-parse", "HEAD:README.md").strip()
        _git(tree, "update-index", "--cacheinfo", f"100644,{blob},bench.py")
    elif case == "staged-removal":
        _git(tree, "rm", "-q", "--cached", "README.md")
    elif case == "no-index":
        (tree / ".git/index").unlink()
    elif case == "intent-to-add":
        _git(tree, "rm", "-q", "--cached", "README.md")
        _git(tree, "add", "-N", "README.md")
    elif case in ("skip-worktree", "assume-unchanged"):
        _git(tree, "update-index", f"--{case}", "bench.py")
    elif case == "bare-index":
        _git(tree, "read-tree", sha)
    elif case.endswith("no-refs"):
        _git(tree, "update-ref", "--no-deref", "HEAD", sha)
        (tree / ("HEAD" if bare else ".git/HEAD")).write_text(sha + "\n")
        for ref in _git(tree, "for-each-ref", "--format=%(refname)").split():
            _git(tree, "update-ref", "--no-deref", "-d", ref)
        assert not _git(tree, "for-each-ref")
        assert _git(tree, "rev-list", "--all").split() == [sha]
    else:
        target = tree / "target.py"
        target.unlink()
        target.symlink_to(repo / "target.py")
    with pytest.raises(ValueError, match="root" if case == "subdirectory" else None):
        standalone.verify_standalone(tree, sha)


def test_fresh_export_and_detached_checkout(repo: Path, tmp_path: Path) -> None:
    sha = _git(repo, "rev-parse", "HEAD").strip()
    assert sha == "7e11673e23dbcf7e436f4ab561ae45792a3f51c6"
    standalone.verify_standalone(repo, sha)
    tree = tmp_path / "detached"
    _git(tmp_path, "clone", "-q", repo.as_uri(), str(tree))
    _git(tree, "checkout", "-q", "--detach", sha)
    standalone.verify_standalone(tree, sha)


def test_split_index_refused_untouched(repo: Path, tmp_path: Path) -> None:
    tree = tmp_path / "split"
    _git(tmp_path, "clone", "-q", repo.as_uri(), str(tree))
    _git(tree, "update-index", "--split-index")
    (shared,) = (tree / ".git").glob("sharedindex.*")
    before = shared.stat().st_mtime_ns
    with pytest.raises(ValueError, match="split index"):
        standalone.verify_standalone(tree, _git(repo, "rev-parse", "HEAD").strip())
    assert shared.stat().st_mtime_ns == before


@pytest.mark.parametrize("options", [(), ("--depth=1",), ("--mirror",)])
def test_clean_clones_read_only(repo: Path, tmp_path: Path, options: tuple[str, ...]) -> None:
    tree = tmp_path / "clone"
    _git(tmp_path, "clone", "-q", *options, repo.as_uri(), str(tree))
    sha = _git(tree, "rev-parse", "HEAD").strip()
    _git(tree, "tag", "v1", sha)
    _git(tree, "config", "core.fsmonitor", "false")

    def snapshot() -> dict[Path, int]:
        return {p: p.lstat().st_mtime_ns for p in tree.rglob("*")}

    before = snapshot()
    tree.chmod(0o555)
    try:
        standalone.verify_standalone(tree, sha)
        assert snapshot() == before
    finally:
        tree.chmod(0o755)
