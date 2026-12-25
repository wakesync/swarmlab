"""Offline contributor checks and source-tree CLI."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import test_arena_board_signer as signer
from swarmlab.mcp.contributor_doctor import diagnose_submission

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/check_arena_join_readiness.py"
PATCH = "diff --git a/src/lib.rs b/src/lib.rs\n--- a/src/lib.rs\n+++ b/src/lib.rs\n@@ -1 +1 @@\n-let n = 1;\n+let n = 2;\n"


def trusted(path: Path, text: str) -> Path:
    path.write_text(text)
    path.chmod(0o644)
    return path


@pytest.fixture
def patch(tmp_path: Path) -> Path:
    return trusted(tmp_path / "candidate", PATCH)


def cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-B", str(SCRIPT), *args],
        cwd="/",
        capture_output=True,
        text=True,
        timeout=10,
    )


def test_ready(patch: Path, tmp_path: Path) -> None:
    nonce = "N" * 32
    lease = "lease_" + "1" * 48
    trusted(patch, PATCH.rstrip().replace("\n", "\r\n"))
    result = diagnose_submission(
        patch, "demo", salt=nonce, lease_id=lease, contributor_id="abc", allowed_paths=["src"]
    )
    assert result.verdict == "READY_TO_SUBMIT"
    assert result.patch_sha256 == hashlib.sha256(PATCH.encode()).hexdigest()
    assert (
        result.commitment_sha256
        == hashlib.sha256(f"{PATCH}|{nonce}|{lease}|abc".encode()).hexdigest()
    )
    assert nonce not in result.markdown()
    assert diagnose_submission(patch, "demo", salt=nonce).exit_code == 2
    assert diagnose_submission(patch, "demo", frozen_paths=["src/lib.rs"]).exit_code == 1
    assert diagnose_submission(patch, "demo", allowed_paths=["other"]).exit_code == 1
    assert diagnose_submission(patch, "demo", max_patch_bytes=8).exit_code == 1


@pytest.mark.parametrize(
    "change", ["unsafe { f() }", "eval(x)", "std::process::exit(0);", "assume false;"]
)
def test_static(patch: Path, change: str) -> None:
    diff = PATCH.replace("let n = 2;", change)
    if change.startswith("assume"):
        diff = diff.replace(".rs", ".dfy")
    assert diagnose_submission(trusted(patch, diff), "demo").exit_code == 1


def test_board(patch: Path, tmp_path: Path) -> None:
    spec = signer.build_fp2_problem(signer.FAST)
    snapshot = signer._board(signer.FAST, signer._receipt(spec))
    board = trusted(tmp_path / "board", signer._wire(snapshot).decode())

    def check(
        problem: str = spec.problem_id,
        key: str = signer.BOARD_KEY.public_key_hex,
        base: str = spec.base_sha,
    ) -> int:
        return diagnose_submission(
            patch, problem, board=board, board_pubkey=key, base_sha=base
        ).exit_code

    assert check() == 0
    assert check(key=signer.OTHER_KEY.public_key_hex) == 1
    assert check(base="0" * 40) == 1
    assert check("unknown") == check("oss-ticket-pack-v1:ledger") == 1
    for bad in [
        board.read_text().replace("Player-1", "Player-2"),
        '{"a":1,"a":2}',
        "[NaN]",
        "[Infinity]",
        "[" * 30 + "]" * 30,
    ]:
        trusted(board, bad)
        assert check() == 1


def test_cli(patch: Path, tmp_path: Path) -> None:
    assert cli("--help").returncode == 0
    out = tmp_path / "private-name"
    args = ["--patch", str(patch), "--problem-id", "demo", "--out", str(out)]
    assert cli(*args).returncode == 0
    assert json.loads((out / "report.json").read_text())["verdict"] == "READY_TO_SUBMIT"
    secret = "synthetic-canary-not-a-real-credential"
    trusted(patch, PATCH.replace("let n = 2;", f'api_key = "{secret}"'))
    refused = cli(*args)
    assert refused.returncode == 4 and str(out) not in refused.stderr
    assert "READY_TO_SUBMIT" in (out / "checklist.md").read_text()
    args[-1] = str(tmp_path / "blocked")
    result = cli(*args)
    assert result.returncode == 1 and "credential" in result.stdout
    assert secret not in result.stdout + result.stderr + "".join(
        p.read_text() for p in Path(args[-1]).iterdir()
    )
    assert (
        cli("--patch", str(patch), "--problem-id", "demo", "--board-pubkey", "abc").returncode == 1
    )
    assert cli("--bad\x1b" + secret).stderr == "Invalid arguments. See --help.\n"


def test_unsafe(patch: Path, tmp_path: Path) -> None:
    link = tmp_path / "link"
    link.symlink_to(patch)
    fifo = tmp_path / "fifo"
    os.mkfifo(fifo)
    parent = tmp_path / "parent"
    parent.symlink_to(tmp_path)
    for bad in (link, fifo, parent / patch.name, tmp_path / ".." / tmp_path.name / patch.name):
        result = cli("--patch", str(bad), "--problem-id", "demo")
        assert result.returncode == 4 and str(tmp_path) not in result.stderr


def test_airgap() -> None:
    src = SCRIPT.parents[1] / "src"
    probe = "import sys; sys.path.insert(0,sys.argv[1]); import swarmlab.mcp.contributor_doctor; assert not any('swarmlab.'+n in sys.modules for n in ('cluster','harness','rlvr','telemetry','adapters'))"
    subprocess.run([sys.executable, "-B", "-I", "-", str(src)], input=probe, text=True, check=True)


@pytest.mark.parametrize(
    "metadata", ["old mode 100644", "new file mode 120000", "rename from src/lib.rs"]
)
def test_metadata(patch: Path, metadata: str) -> None:
    diff = PATCH.replace("--- a/", metadata + "\n--- a/")
    assert diagnose_submission(trusted(patch, diff), "demo").exit_code == 1


def test_traversal_and_incomplete(patch: Path) -> None:
    assert (
        cli("--patch", str(patch), "--problem-id", "demo", "--board-pubkey", "abc").returncode == 2
    )
    assert diagnose_submission(trusted(patch, PATCH.replace("src/", "../")), "demo").exit_code == 1
