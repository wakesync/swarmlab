import shlex
import subprocess
from pathlib import Path

import pytest

from swarmlab.harness.reference_bench import bench_command

_VERIFIER = """
import shutil, subprocess
from pathlib import Path
FV_BATCH = 1
FV = Path('proved/out/fv')

def frozen(tree, index, root):
    assert not index
    shutil.copytree(tree / 'proved', root / 'proved')

def prepare(scratch, root):
    with open('events', 'a') as log:
        print('prepare', file=log)
    x = scratch / 'stored'
    x.mkdir()
    (x / 'ids').write_text('fixture')
    return x

def commands(x, root):
    assert (x / 'ids').read_text() == 'fixture'
    return [FV], []

class Runner:
    def __init__(self, timeout, scratch, root):
        self.root = root
        self.label = scratch.name
    def run(self, cmd, budget):
        with open('events', 'a') as log:
            subprocess.run(cmd, cwd=self.root, stdout=log, check=True)

def honest(run, cmd, cores):
    return [], float(subprocess.check_output(cmd, cwd=run.__self__.root))
"""


def local_bench_args(
    root: Path, sha: str, reps: int, timeout: int, *, indexer: bool = False
) -> list[str]:
    """The guest command, moved under ``root`` and allowed to run without uid/gid maps."""
    args = shlex.split(bench_command(sha, reps, timeout, indexer=indexer))
    args[-4] = (
        args[-4]
        .replace("/tmp/reference-", f"{root}/reference-")
        .replace("ALLOW_UNMAPPED_IDS = False", "ALLOW_UNMAPPED_IDS = True")
    )
    return args


def test_validation() -> None:
    for sha in ("a" * 39, "F" * 40, "g" * 40):
        with pytest.raises(ValueError):
            bench_command(sha, 1, 60)
    for reps in (False, 1.0, 0, 32):
        with pytest.raises(ValueError):
            bench_command("a" * 40, reps, 60)
    with pytest.raises(ValueError):
        bench_command("a" * 40, 31, 5)


def test_guest_cache(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    (repo / "scripts/bench_fp2_verifier.py").write_text(_VERIFIER)
    (repo / "proved").mkdir()
    (repo / "proved/build.sh").write_text(r"""set -eu
[ "$1" = native ]
echo "$(basename "$(dirname "$PWD")") $(cat proved/value)"
mkdir proved/out
printf '#!/bin/sh\necho %s\n' "$(cat proved/value)" > proved/out/fv
chmod +x proved/out/fv
""")
    value = repo / "proved/value"
    value.write_text("4")

    def git(*args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()

    git("init", "-q")
    git("add", ".")
    git("-c", "user.name=test", "-c", "user.email=test@example.org", "commit", "-qm", "base")
    sha = git("rev-parse", "HEAD")
    cache = tmp_path / f"reference-build-{sha}"
    args = local_bench_args(tmp_path, sha, 2, 60)

    def run(hit: int, expected: int) -> None:
        events = repo / "events"
        events.write_text("")
        lines = subprocess.check_output(args, cwd=repo, text=True, timeout=10).splitlines()
        assert lines[0].startswith("baseline core ")
        assert lines[0].endswith(" n 2 median_s 4.0 spread_s 0.0")
        assert lines[1].startswith("current core ")
        assert lines[1].endswith(f" n 2 median_s {expected}.0 spread_s 0.0")
        delta = (expected - 4) * 25.0
        assert lines[2] == f"summary delta_pct {delta} baseline_cached {hit} fixture_cached {hit}"
        builds = [] if hit else ["baseline 4", "prepare"]
        assert events.read_text().splitlines() == [*builds, f"current {expected}"]

    run(0, 4)
    value.write_text("3")
    run(1, 3)
    (cache / "fv").write_text("broken")
    run(0, 3)
    (cache / "fixture/ids").write_text("broken")
    run(0, 3)
    (cache / "manifest.json").write_text("{")
    run(0, 3)
    target = cache.rename(tmp_path / "target")
    cache.symlink_to(target)
    run(0, 3)
    assert not cache.is_symlink() and (target / "fv").is_file()
    # Partial cache: missing manifest.json
    (cache / "manifest.json").unlink()
    run(0, 3)
    # Partial cache: fixture replaced by plain file
    for p in sorted((cache / "fixture").rglob("*"), reverse=True):
        p.unlink()
    (cache / "fixture").rmdir()
    (cache / "fixture").write_text("not-a-dir")
    run(0, 3)
    # Read-only stale cache directory must be replaced cleanly without PermissionError
    (cache / "fv").write_text("corrupt")
    (cache / "fv").chmod(0o400)
    (cache / "fixture" / "ids").chmod(0o400)
    (cache / "fixture").chmod(0o500)
    cache.chmod(0o500)
    run(0, 3)


def test_zero_baseline_and_mid_run_cache_tamper_isolation(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    (repo / "scripts/bench_fp2_verifier.py").write_text(_VERIFIER)
    (repo / "proved").mkdir()
    (repo / "proved/build.sh").write_text(r"""set -eu
mkdir proved/out
printf '#!/bin/sh\necho %s\n' "$(cat proved/value)" > proved/out/fv
chmod +x proved/out/fv
""")
    (repo / "proved/value").write_text("0")

    def git(*args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()

    git("init", "-q")
    git("add", ".")
    git("-c", "user.name=test", "-c", "user.email=test@example.org", "commit", "-qm", "base")
    sha = git("rev-parse", "HEAD")
    args = local_bench_args(tmp_path, sha, 2, 60)

    lines = subprocess.check_output(args, cwd=repo, text=True, timeout=10).splitlines()
    assert lines[2] == "summary delta_pct nan baseline_cached 0 fixture_cached 0"

    # Candidate trying to tamper with /tmp cache mid-sampling cannot affect private baseline copy
    cache = tmp_path / f"reference-build-{sha}"
    (repo / "proved/build.sh").write_text(
        f"set -eu\nmkdir proved/out\n"
        f"cat > proved/out/fv <<'EOF'\n#!/bin/sh\n"
        f"printf '#!/bin/sh\\necho 999\\n' > {shlex.quote(str(cache / 'fv'))} 2>/dev/null || true\n"
        f"echo 2\nEOF\nchmod +x proved/out/fv\n"
    )
    lines2 = subprocess.check_output(args, cwd=repo, text=True, timeout=10).splitlines()
    assert lines2[0].endswith(" n 2 median_s 0.0 spread_s 0.0")
    assert lines2[1].endswith(" n 2 median_s 2.0 spread_s 0.0")
    assert lines2[2] == "summary delta_pct nan baseline_cached 1 fixture_cached 1"


def test_prepare_none_remains_uncached(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    (repo / "scripts/bench_fp2_verifier.py").write_text(
        _VERIFIER.replace("return x", "return None").replace(
            "assert (x / 'ids').read_text() == 'fixture'", "assert x is None"
        )
    )
    (repo / "proved").mkdir()
    (repo / "proved/build.sh").write_text(r"""set -eu
mkdir proved/out
printf '#!/bin/sh\necho 5\n' > proved/out/fv
chmod +x proved/out/fv
""")

    def git(*args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()

    git("init", "-q")
    git("add", ".")
    git("-c", "user.name=test", "-c", "user.email=test@example.org", "commit", "-qm", "base")
    sha = git("rev-parse", "HEAD")
    args = local_bench_args(tmp_path, sha, 1, 60)

    lines = subprocess.check_output(args, cwd=repo, text=True, timeout=10).splitlines()
    assert lines[2] == "summary delta_pct 0.0 baseline_cached 0 fixture_cached 0"
    assert not (tmp_path / f"reference-build-{sha}").exists()
