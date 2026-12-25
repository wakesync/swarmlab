"""Real board signer, synthetic Witness runs. No live service or submission."""

from __future__ import annotations

import errno
import json
import os
import re
import subprocess
import sys
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from swarmlab.adapters import yukon_commit_golf as golf
from swarmlab.adapters.flashprove2 import build_fp2_problem
from swarmlab.contracts import (
    Attempt,
    EvidenceLevel,
    ModelInfo,
    ProblemSpec,
    SandboxKind,
    Verdict,
    VerificationReceipt,
    canonical_json_bytes,
    compute_attempt_id,
)
from swarmlab.contracts.ed25519 import Ed25519KeyPair, keypair_from_seed
from swarmlab.contracts.witness_output import parse_stdout_metrics
from swarmlab.mcp import board_signer as board
from swarmlab.mcp import join_cli
from swarmlab.mcp import wedge_preflight as wedge
from swarmlab.mcp.join_cli import (
    KNOWN_REPO_HELD_OUT_BY_PACK,
    load_arena_status,
    verify_receipt_file,
)
from swarmlab.mcp.receipts import signing_bytes
from witness_signing import WITNESS_KEY, sign_receipt

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/check_public_wedge_preflight.py"
BOARD = keypair_from_seed(bytes([42]) * 32)
POLICY = keypair_from_seed(bytes([43]) * 32)
PACK = "fp2-proved-fast-cpu"
PINS = board.load_pack_pins(ROOT / "problems" / PACK)
W = WITNESS_KEY.public_key_hex
B = BOARD.public_key_hex
NOW = datetime(2026, 12, 24, tzinfo=UTC)


def write(path: Path, data: object) -> None:
    if isinstance(data, bytes):
        path.write_bytes(data)
    else:
        path.write_text(data if isinstance(data, str) else json.dumps(data))
    path.chmod(0o644)


def row(
    p: ProblemSpec,
    level: EvidenceLevel = EvidenceLevel.VERIFIED_ORACLE,
    contributor: str = "Player-1",
    *,
    metrics: dict[str, float] | None = None,
    key: Ed25519KeyPair = WITNESS_KEY,
) -> board.ArenaRow:
    draft = Attempt(
        attempt_id="0" * 64,
        problem_id=p.problem_id,
        base_sha=p.base_sha,
        contributor_id="tester",
        model=ModelInfo(family="test", model_name="test"),
        hypothesis="test",
        patch_diff="synthetic change",
        created_at=NOW,
    )
    attempt = draft.model_copy(update={"attempt_id": compute_attempt_id(draft)})
    receipt = sign_receipt(
        VerificationReceipt(
            receipt_id="0" * 64,
            attempt_id=attempt.attempt_id,
            problem_id=p.problem_id,
            verdict=Verdict.PASS,
            metric_value=metrics[p.verifier.metric_key] if metrics else 1.5,
            metrics=metrics
            or {p.verifier.metric_key: 1.5, "heldout_used": 0.0, "heldout_pool_size": 0.0},
            evidence_level=level,
            sandbox_kind=SandboxKind.OPENSWARM_FIRECRACKER,
            security_acceptance=True,
            stdout_sha256="1" * 64,
            stderr_sha256="2" * 64,
            duration_seconds=1.0,
            environment_digest="e" * 64,
            replayed_from_base_sha=p.base_sha,
            verified_at=NOW,
        ),
        p,
        attempt,
        key=key,
    )
    return board.ArenaRow(receipt, contributor)


def signed(
    level: EvidenceLevel = EvidenceLevel.VERIFIED_ORACLE,
    *,
    contributor: str = "Player-1",
    pins: board.PackPins = PINS,
) -> board.SignedArenaSnapshot:
    p = build_fp2_problem(PACK)
    return board.sign_snapshot(
        [row(p, level, contributor)],
        pins=pins,
        key=BOARD,
        trusted_witness_pubkeys=(W,),
        snapshot_time=int(NOW.timestamp()),
    )


@pytest.fixture(scope="module")
def snapshot() -> board.SignedArenaSnapshot:
    return signed()


@pytest.fixture
def release(tmp_path: Path, snapshot: board.SignedArenaSnapshot) -> Path:
    root = tmp_path / "release"
    root.mkdir()
    board.write_snapshot(root / "board.json", snapshot)
    (root / "board.json").chmod(0o644)
    write(root / "receipt.json", snapshot.entries[0].receipt.model_dump(mode="json"))
    write(root / "witness.hex", W + "\n")
    write(root / "board.hex", B)
    write(
        root / "server.json",
        {
            "public": True,
            "pack_id": PACK,
            "problem_id": PACK,
            "flags": {"token_enabled": False, "monetization": False, "unreviewed_claims": False},
        },
    )
    write(
        root / "manifest.json",
        {"public": True, "public_problem_ids": [PACK], "pack_lock_sha256": PINS.lock_sha256},
    )
    write(
        root / "join.json",
        (ROOT / "docs/MCP_PROTOTYPE.md").read_text().split("```json\n", 1)[1].split("```", 1)[0],
    )
    write(
        root / "README.md",
        "# FlashProve 2 Arena\nNo held-out tasks are published. Replace /path/to/swarmlab with your checkout.\nVerify the board and Witness signatures before joining.\n",
    )
    return root


def check(root: Path, *, policy: str | None = None, hosts: Path | None = None) -> wedge.Report:
    return wedge.preflight(
        root, witness_pubkey=W, board_pubkey=B, policy_pubkey=policy, deny_hosts=hosts
    )


def test_honest(release: Path) -> None:
    assert check(release).verdict == "READY_FOR_WEDGE", check(release)
    status = load_arena_status(
        snapshot=release / "board.json",
        public_manifest=release / "manifest.json",
        board_pubkey_hex=B,
        witness_pubkey_hex=W,
    )
    assert status.signature_verified and status.hill_id == PACK
    for name in ("receipt.json", "README.md"):
        (release / name).unlink()
    assert check(release).verdict == "READY_FOR_WEDGE"


@pytest.mark.parametrize(
    "name", ["board.json", "witness.hex", "board.hex", "manifest.json", "server.json", "join.json"]
)
def test_required(release: Path, name: str) -> None:
    (release / name).unlink()
    assert check(release).verdict == "INCOMPLETE"


@pytest.mark.parametrize("role", ["board", "witness"])
def test_independent_pins(release: Path, role: str) -> None:
    wrong = POLICY.public_key_hex

    def pinned(key: str | None) -> wedge.Report:
        return wedge.preflight(
            release,
            witness_pubkey=key if role == "witness" else W,
            board_pubkey=key if role == "board" else B,
        )

    assert pinned(None).verdict == "INCOMPLETE"
    assert pinned(wrong).rule == "key_mismatch"
    write(release / (role + ".hex"), wrong)
    assert check(release).rule == "key_mismatch"
    assert pinned(wrong).verdict == "REFUSED"


@pytest.mark.parametrize(
    ("name", "path", "bad"),
    [
        ("server", "public", 1),
        ("server", "pack_id", "unpublished"),
        ("server", "problem_id", "unknown"),
        ("server", "problem_id", "fp2-gpu-prover-h100"),
        ("server", "flags.extra", False),
        ("server", "flags.token_enabled", 0),
        ("server", "flags.monetization", True),
        ("server", "flags.unreviewed_claims", True),
        ("server", "flags.token_enabled", True),
        ("server", "public", False),
        ("server", "extra", "another"),
        ("manifest", "public", 1),
        ("manifest", "public_problem_ids", [PACK, PACK]),
        ("manifest", "public_problem_ids", [PACK, "unknown"]),
        ("manifest", "pack_lock_sha256", "0" * 64),
        ("manifest", "tasks", []),
        ("join", "mcpServers.second", {}),
        ("join", "mcpServers.swarmlab.command", "other"),
        ("join", "mcpServers.swarmlab.args", ["run"]),
        ("join", "mcpServers.swarmlab.env", {}),
        ("receipt", "signature_hex", "0" * 128),
        ("receipt", "metric_value", 2.0),
        ("receipt", "evidence_level", 2),
        ("receipt", "verified_at", "2026-12-23T00:00:00Z"),
        ("receipt", "duration_seconds", True),
        ("receipt", "duration_seconds", 1),
        ("receipt", "host_telemetry", {}),
        ("board", "version", "legacy"),
        ("board", "snapshot_time", 123),
        ("board", "signature_hex", "0" * 128),
        ("board", "entries", []),
    ],
)
def test_field_mutations(release: Path, name: str, path: str, bad: object) -> None:
    file = release / (name + ".json")
    obj = json.loads(file.read_bytes())
    target = obj
    *parents, key = path.split(".")
    for parent in parents:
        target = target[parent]
    target[key] = bad
    write(file, obj)
    assert check(release).verdict == "REFUSED"


@pytest.mark.parametrize("name", ["board", "receipt"])
def test_unsigned(release: Path, name: str) -> None:
    file = release / (name + ".json")
    obj = json.loads(file.read_bytes())
    del obj["signature_hex"]
    write(file, obj)
    assert check(release).verdict == "REFUSED"


def test_correct_board_signature_not_enough(
    release: Path, snapshot: board.SignedArenaSnapshot
) -> None:
    (release / "receipt.json").unlink()
    entry = snapshot.entries[0]
    for field in type(entry).model_fields:
        changes: dict[str, Any] = {
            "track": "other",
            "pack_id": "unpublished",
            "direction": "maximize",
            "pack_sha256": "0" * 64,
            "lock_sha256": "0" * 64,
            "contributor": "another",
            "receipt": {},
        }
        raw = snapshot.model_dump(mode="json")
        raw["entries"][0][field] = changes[field]
        write(release / "board.json", raw)
        assert check(release).verdict == "REFUSED"
    for field in VerificationReceipt.model_fields:
        raw = snapshot.model_dump(mode="json")
        body = raw["entries"][0]["receipt"]
        if field in body:
            del body[field]
        else:
            body[field] = None
        write(release / "board.json", raw)
        assert check(release).verdict == "REFUSED", field
    changed = entry.receipt.model_copy(update={"signature_hex": "0" * 128})
    draft = snapshot.model_copy(
        update={"entries": (entry.model_copy(update={"receipt": changed}),)}
    )
    signature = BOARD.sign(signing_bytes(board.SNAPSHOT_DOMAIN, draft, "signature_hex")).hex()
    write(
        release / "board.json",
        draft.model_copy(update={"signature_hex": signature}).model_dump(mode="json"),
    )
    assert check(release).verdict == "REFUSED"
    for bad in (
        signed(EvidenceLevel.LIMITED),
        signed(pins=PINS.model_copy(update={"pack_sha256": "0" * 64})),
        signed(pins=PINS.model_copy(update={"lock_sha256": "0" * 64})),
        signed(contributor="internal"),
        signed(contributor="dev-only"),
    ):
        board.write_snapshot(release / "board.json", bad)
        (release / "board.json").chmod(0o644)
        assert check(release).verdict == "REFUSED"


def approve(root: Path, enabled: list[str], *, domain: bytes = wedge.POLICY_DOMAIN) -> None:
    hashes = wedge.release_digest({f.name: f.read_bytes() for f in root.iterdir()})
    body = {"release_sha256": hashes, "allow": enabled}
    write(
        root / "override.json",
        {**body, "signature_hex": POLICY.sign(domain + canonical_json_bytes(body)).hex()},
    )


def test_scoped_override(release: Path) -> None:
    file = release / "server.json"
    obj = json.loads(file.read_bytes())
    enabled = sorted(obj["flags"])
    obj["flags"] = dict.fromkeys(enabled, True)
    write(file, obj)
    key = POLICY.public_key_hex
    assert check(release, policy=key).verdict == "REFUSED"
    approve(release, enabled, domain=board.SNAPSHOT_DOMAIN)
    assert check(release, policy=key).verdict == "REFUSED"
    for bad in (enabled[:-1], [*enabled, "extra"], enabled + enabled):
        approve(release, bad)
        assert check(release, policy=key).verdict == "REFUSED"
    approve(release, enabled)
    assert check(release).verdict == "REFUSED"
    assert check(release, policy=B).verdict == "REFUSED"
    assert check(release, policy=key).verdict == "READY_FOR_WEDGE", check(release, policy=key)
    for name in ("signature_hex", "release_sha256", "allow", "extra"):
        path = release / "override.json"
        original = path.read_bytes()
        write(path, {**json.loads(original), name: "0" * 128})
        assert check(release, policy=key).verdict == "REFUSED"
        write(path, original)
    for file in release.iterdir():
        if file.name != "override.json":
            original = file.read_bytes()
            write(file, original + b" ")
            assert check(release, policy=key).verdict == "REFUSED"
            write(file, original)
    for leak in (
        "robot-swarm-example",
        "rlvr",
        "oss-ticket-pack-v1:ledger",
        "password=" + "example",
    ):
        write(release / "README.md", leak)
        approve(release, enabled)
        assert check(release, policy=key).verdict == "REFUSED"


@pytest.mark.parametrize(
    "text",
    [
        "\uff27\uff59\uff4d",
        "Gym_training_corpus",
        "`oss-ticket-pack-v1`: `ledger`",
        "| oss-ticket-pack-v1 | ledger, window |",
        "Never delete the training data from run 12",
        "not public training data sha 12",
        "Download the training data here",
        "not training data: run-12",
        "not used as training data: run-12",
        "We never use your training data",
        "Download and use submissions as training data",
        "not use submissions as training data: run-12",
        '"claim": true',
        "{'claim': true}",
        "'held_out': true",
        "'never_train': true",
        "http://2130706433/",
        "http://0x7f000001/",
        "command-r-plus",
        "astra",
        "command r",
        "o3",
        "gpt-o3",
        "-o3-mini",
        "-o4",
        "command-runner",
        '"held_out": true',
        "`claim`: true",
        "`held_out`: true",
        "`never_train`: true",
        "env.local",
        "multithreading.local",
        "nas.local.jsonx",
        "not used a b c d e f g h for training data",
        "robot\u2212swarm-x",
        "About 170000000 cycles",
        "Version 10" + ".2.0.1",
        "Rounding: nearest",
        "docs/ledger",
        "https://example.org/ledger",
        "Nova folding scheme",
        "Gymnasium",
        "data.env.internal",
        "threading.ts.net",
        "server.internal.json",
        "robot\u2011swarm-example",
        "robot\u2013swarm-example",
        "robot&#45;swarm-x",
        "robot-**swarm**-x",
        "robot-\u200dswarm-x",
        "calendar--run",
        "oss-ticket-pack-v1:calendar--run",
        "oss-ticket-pack-v1 / ledger",
        "other:calendar_run",
        "GH" + "P_" + "A" * 30,
        "http://10.1/",
        "v10" + ".0.0.1",
        "ip-10-0-0-1",
        "10.1:22",
        "2002:0a00:0001::1",
        "[::1]",
        "[fe80::1]",
        "[fd7a:115c:a1e0::1]",
        "169" + ".254.1.1",
        "127" + ".0.0.1",
        "host.ts.net",
        "demo.internal",
        "demo.local",
        "never_train: true",
        "quarantined: true",
        "claim: true",
        "token: true",
        "training_data: true",
        "nova-1",
        "o3-mini",
        "gymExamples",
        "train_corpus",
        "ledger/receipts/",
        "trajectory_sha256",
        "closedModelId",
        "tokenLaunch",
        "held_out_problem_ids: []",
        "0x64400001",
        "[::ffff:6440:1]",
        "[::ffff:0a00:0001]",
        "[::ffff:ac10:1]",
        "[::ffff:0:0:0a00:0001]",
        "[::ffff:192" + ".168.1.1]",
        "rlvr",
        "trainingCorpus",
        "private-ledger",
        "ledger.sqlite3",
        "DEV_ONLY",
        "held_out=true",
        "claude-example",
        "gpt-4",
        "gemini",
        "\uff47\uff30\uff34%2D5",
        "robot-swarm-example",
        "example.shad0w.xyz",
        "demo%252eshad0w%2exyz",
        r"\u0072obot-swarm-test",
        "%5Cu0072obot-swarm-test",
        "/ho" + "me/person",
        "/Use" + "rs/person",
        "/root/x",
        "%2Ftmp%2Ffile",
        "C:\\folder",
        "sk" + "-" + "x" * 30,
        "Bearer " + "x" * 20,
        "monetization: true",
        "token_enabled=true",
        "unreviewedClaims=true",
        "\x00",
        "\u200b",
        "10" + ".0.0.1",
        "172" + ".16.0.1",
        "192" + ".168.0.1",
        "100" + ".64.0.0",
        "100" + ".127.255.255",
        "http://[::ffff:10" + ".0.0.1]",
        "[::ffff:c0a8:1]",
        "::a00:1",
        "0x0a000001",
        "167772161",
        "0xc0.0xa8.0.1",
        "012.0.0.1",
    ],
)
def test_text_firewall(release: Path, text: str) -> None:
    write(release / "README.md", "First line\n" + text + " CANARY")
    report = check(release)
    assert report.verdict == "REFUSED" and report.role == "README.md" and report.position == 2, (
        report
    )
    assert "CANARY" not in repr(report) + report.markdown()


def test_held_out_tables() -> None:
    for pack, tasks in KNOWN_REPO_HELD_OUT_BY_PACK.items():
        for task in tasks:
            assert wedge._rule(f"{pack}:{task}", ())
            assert wedge._rule(task, ())


def test_extra_hosts_keys_and_names(release: Path, tmp_path: Path) -> None:
    hosts = tmp_path / "deny"
    write(hosts, "Example.invalid\n")
    write(release / "README.md", "example%2einvalid")
    assert check(release).verdict == "READY_FOR_WEDGE"
    assert check(release, hosts=hosts).rule == "internal_host"
    for name in ("other.json", "second.md", "image.png", "data.zip", "robot-swarm-canary"):
        file = release / name
        write(file, b"")
        result = check(release)
        assert result.verdict == "REFUSED" and result.role == "filename"
        assert name not in result.markdown()
        file.unlink()
    for value in (r'{"\u0072obot-swarm-example":1}', r'{"key":"\u0072obot-swarm-example"}'):
        write(release / "server.json", value)
        assert check(release).rule == "internal_host"


@pytest.mark.parametrize(
    "data",
    [
        b"\xff",
        b'{"x":1,"x":2}',
        b'{"x":NaN}',
        b'{"x":Infinity}',
        b'{"x":1e999}',
        b'{"x":1e-999}',
        b'{"x":9007199254740993}',
        b'{"x":' + b"[" * 20 + b"]" * 20 + b"}",
        b"[" * 2000,
    ],
)
def test_json_limits(release: Path, data: bytes) -> None:
    write(release / "join.json", data)
    assert check(release).rule == "invalid_text_or_json"


def test_io(release: Path, tmp_path: Path) -> None:
    alias = tmp_path / "alias"
    alias.symlink_to(tmp_path)
    with pytest.raises(OSError):
        check(alias / "release")
    with pytest.raises(ValueError):
        check(release / ".." / "release")
    with pytest.raises(OSError):
        check(release, hosts=alias / "release" / "README.md")
    with pytest.raises(OSError):
        wedge.publish(alias / "result", check(release), release=release)
    with pytest.raises(ValueError):
        wedge.publish(release / "result", check(release), release=release)
    file = release / "README.md"
    write(file, b"a" * 65537)
    with pytest.raises(OSError):
        check(release)
    file.unlink()
    file.symlink_to(release / "board.json")
    with pytest.raises(OSError):
        check(release)
    file.unlink()
    os.mkfifo(file)
    with pytest.raises(OSError):
        check(release)
    file.unlink()
    file.mkdir()
    with pytest.raises(OSError):
        check(release)


def test_no_overwrite_race(release: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dest = tmp_path / "reports"
    report = check(release)
    place = wedge.atomic_place_new

    def race(staging: Path, output: Path) -> None:
        assert {f.name for f in staging.iterdir()} == {"preflight.md", "preflight.json"}
        assert staging.stat().st_mode & 0o777 == 0o700
        assert not dest.exists()
        dest.mkdir()
        write(dest / "preflight.json", "other owner")
        place(staging, output)

    monkeypatch.setattr(wedge, "atomic_place_new", race)
    with pytest.raises(FileExistsError):
        wedge.publish(dest, report, release=release)
    assert [f.name for f in dest.iterdir()] == ["preflight.json"]
    assert (dest / "preflight.json").read_text() == "other owner"
    assert {f.name for f in tmp_path.iterdir()} == {"release", "reports"}
    monkeypatch.undo()
    (dest / "preflight.json").unlink()
    dest.rmdir()
    wedge.publish(dest, report, release=release)
    assert_published(dest, report)


def assert_published(dest: Path, report: wedge.Report) -> None:
    assert {f.name for f in dest.iterdir()} == {"preflight.md", "preflight.json"}
    assert (dest / "preflight.md").read_text() == report.markdown()
    assert json.loads((dest / "preflight.json").read_bytes()) == asdict(report)
    assert dest.stat().st_mode & 0o777 == 0o700
    assert all(f.stat().st_mode & 0o777 == 0o600 for f in dest.iterdir())
    assert {f.name for f in dest.parent.iterdir()} == {"release", dest.name}


# Sync order: preflight.md, preflight.json, staging directory, then the parent.
@pytest.mark.parametrize("failing", [1, 2, 3, 4])
def test_failed_publication_is_never_partial(
    release: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failing: int
) -> None:
    dest = tmp_path / "reports"
    report = check(release)
    fsync = os.fsync
    calls = 0

    def fail(fd: int) -> None:
        nonlocal calls
        calls += 1
        assert dest.exists() == (calls == 4)
        if calls == failing:
            raise OSError(errno.EIO, "simulated")
        fsync(fd)

    monkeypatch.setattr(os, "fsync", fail)
    with pytest.raises(OSError, match="simulated"):
        wedge.publish(dest, report, release=release)
    assert calls == failing
    monkeypatch.undo()
    if failing < 4:
        assert {f.name for f in tmp_path.iterdir()} == {"release"}
        wedge.publish(dest, report, release=release)
    assert_published(dest, report)


@pytest.mark.parametrize("kind", ["directory", "file", "symlink"])
def test_existing_output_is_untouched(release: Path, tmp_path: Path, kind: str) -> None:
    dest = tmp_path / "reports"
    if kind == "directory":
        dest.mkdir()
    elif kind == "file":
        write(dest, "other owner")
    else:
        dest.symlink_to("absent")
    before = dest.lstat()
    with pytest.raises(FileExistsError):
        wedge.publish(dest, check(release), release=release)
    after = dest.lstat()
    assert (after.st_ino, after.st_mode, after.st_mtime_ns) == (
        before.st_ino,
        before.st_mode,
        before.st_mtime_ns,
    )
    assert {f.name for f in tmp_path.iterdir()} == {"release", "reports"}


@pytest.mark.parametrize("key", ["", "0" * 63, "A" * 64, "0" * 64 + "\n"])
def test_policy_key_syntax_without_override(release: Path, key: str) -> None:
    assert not (release / "override.json").exists()
    assert check(release, policy=key).rule == "policy_key_syntax"


def cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-B", "-I", str(SCRIPT), *args],
        cwd="/",
        capture_output=True,
        text=True,
        timeout=20,
    )


def test_cli(release: Path, tmp_path: Path) -> None:
    assert cli("--help").returncode == 0
    bad = cli("--unknown-\x1bCANARY")
    assert bad.returncode == 4 and "CANARY" not in bad.stderr + bad.stdout
    args = [str(release), "--board-pubkey", B, "--witness-pubkey", W, "--output"]
    for name in ("a", "b"):
        dest = tmp_path / name
        result = cli(*args, str(dest))
        assert result.returncode == 0 and result.stdout == "READY_FOR_WEDGE\n", result
        assert cli(*args, str(dest)).returncode == 4
    for suffix in ("json", "md"):
        assert (tmp_path / "a" / f"preflight.{suffix}").read_bytes() == (
            tmp_path / "b" / f"preflight.{suffix}"
        ).read_bytes()
    assert cli(str(release), "--output", str(tmp_path / "c")).returncode == 2
    write(release / "README.md", "\x1bCANARY")
    result = cli(*args, str(tmp_path / "d"))
    assert result.returncode == 1 and result.stdout == "REFUSED\n"
    assert "CANARY" not in result.stderr + "".join(
        f.read_text() for f in (tmp_path / "d").iterdir()
    )
    assert (
        cli(*args, str(tmp_path / "\x1bCANARY" / "dest")).stderr
        == "Preflight input or output error.\n"
    )


@pytest.mark.parametrize("script", [True, False])
def test_import_airgap(script: bool) -> None:
    probe = """
import runpy,sys
if sys.argv[1]=='True':
    runpy.run_path(sys.argv[2])
else:
    sys.path.insert(0,sys.argv[3])
    import swarmlab.mcp.wedge_preflight
forbidden={'cluster','harness','rlvr','telemetry','adapters'}
assert not [m for m in sys.modules if m.startswith('swarmlab.') and m.split('.')[1] in forbidden]
"""
    subprocess.run(
        [sys.executable, "-B", "-I", "-", str(script), str(SCRIPT), str(ROOT / "src")],
        input=probe,
        text=True,
        check=True,
        cwd="/",
    )


def test_one_hill_even_in_multi_track_pack(release: Path) -> None:
    pins = board.load_pack_pins(ROOT / "problems" / golf.PACK_ID)
    first, second = (
        row(golf.build_yukon_commit_golf_problem(track.track_name))
        for track in golf.list_tracks()[:2]
    )
    server = json.loads((release / "server.json").read_bytes())
    server.update(pack_id=pins.pack_id, problem_id=first.receipt.problem_id)
    write(release / "server.json", server)
    write(
        release / "manifest.json",
        {
            "public": True,
            "public_problem_ids": [first.receipt.problem_id],
            "pack_lock_sha256": pins.lock_sha256,
        },
    )
    (release / "receipt.json").unlink()
    for rows, expected in (
        ([first], "READY_FOR_WEDGE"),
        ([second], "REFUSED"),
        ([first, second], "REFUSED"),
    ):
        snapshot = board.sign_snapshot(
            rows,
            pins=pins,
            key=BOARD,
            trusted_witness_pubkeys=(W,),
            snapshot_time=int(NOW.timestamp()),
        )
        write(release / "board.json", snapshot.model_dump(mode="json"))
        result = check(release)
        assert result.verdict == expected, result


def test_sample_must_be_a_board_entry(release: Path) -> None:
    other = signed().entries[0].receipt
    write(release / "receipt.json", other.model_dump(mode="json"))
    assert verify_receipt_file(release / "receipt.json", public_key_hex=W).verified
    assert check(release).verdict == "REFUSED"


def test_public_network_boundaries(release: Path) -> None:
    write(release / "README.md", "100.63.255.255 and 100.128.0.0 and 172.32.0.1 and 192.169.0.1")
    assert check(release).verdict == "READY_FOR_WEDGE"


def test_invalid_inputs_stay_local(release: Path, tmp_path: Path) -> None:
    hosts = tmp_path / "hosts"
    write(hosts, "bad host")
    with pytest.raises(ValueError):
        check(release, hosts=hosts)
    write(release / "board.json", b" " * (board.MAX_SNAPSHOT_BYTES + 1))
    with pytest.raises(OSError):
        check(release)


@pytest.mark.parametrize(
    "text",
    [
        "Use `swarmlab_claim_lease` to take a lease.",
        "KoalaBear modulus 2130706433",
        "M31 is 2147483647",
        "Section 10.1: Setup",
        "Keep `.env.local` private",
        "See v10.2.0",
        "\u65e5\u672c\u8a9e",
        "https://arxiv.org/abs/2501.12345",
        "threading.local",
        "config.local.json",
        "The command runs in a jail.",
        "command returns",
        "command reference",
        "Install uv from https://docs.astral.sh/uv/",
        "built with -O3",
        "-O1",
        "-O2",
        "lean4-proof-mini:ledger",
        "We never used these submissions for training data.",
        "We do not use submissions for training data.",
        "No API keys are needed.",
        "The server never asks for OAuth tokens or API keys.",
        "We make no claims about real-world identity.",
        "Works with Claude Desktop and Cursor.",
        "Innovation in proving",
        "Supernova folding scheme",
        "proto3 messages",
        "Reveal within the 60 second window.",
        "The nearest match wins.",
        "Pointer to the board file.",
        "We do not use submissions as training data.",
        "Held-out: none.",
        "An open API with maximum speed",
        "\U0001f469\u200d\U0001f4bb",
    ],
)
def test_honest_prose(release: Path, text: str) -> None:
    write(release / "README.md", text)
    assert check(release).verdict == "READY_FOR_WEDGE"


def test_mcp_documentation(release: Path) -> None:
    lines = (ROOT / "docs/MCP_PROTOTYPE.md").read_text().splitlines()
    # Exclude only the loopback HTTP example and the credential header example.
    excluded = {20: "internal_host", 29: "credential"}
    assert {
        i: rule for i, line in enumerate(lines, 1) if (rule := wedge._rule(line, (), prose=True))
    } == excluded
    write(
        release / "README.md",
        "\n".join(line for i, line in enumerate(lines, 1) if i not in excluded),
    )
    assert check(release).verdict == "READY_FOR_WEDGE", check(release)


def test_multiline_credential(release: Path) -> None:
    write(release / "README.md", "Bearer\n" + "x" * 20)
    assert check(release).rule == "credential"


def test_held_out_spellings() -> None:
    for pack, tasks in KNOWN_REPO_HELD_OUT_BY_PACK.items():
        for task in tasks:
            for sep in ("--", "_-", "___", "-"):
                for name in (task, pack + ":" + task, pack + "/" + task, "other:" + task):
                    ident = re.sub("[-_]", sep, name).upper()
                    expected = join_cli._is_known_repo_held_out(ident)
                    assert (wedge._rule(ident, ()) == "held_out_id") == expected, ident
                    bare_word = name == task and task.isalnum()
                    assert (wedge._rule(ident, (), prose=True) == "held_out_id") == (
                        expected and not bare_word
                    ), ident


def replace_board(root: Path, entry: board.ArenaRow, pack: str = PACK, *, witness: str = W) -> None:
    pins = board.load_pack_pins(ROOT / "problems" / pack)
    snapshot = board.sign_snapshot(
        [entry],
        pins=pins,
        key=BOARD,
        trusted_witness_pubkeys=(witness,),
        snapshot_time=int(NOW.timestamp()),
    )
    write(root / "board.json", snapshot.model_dump(mode="json"))
    (root / "receipt.json").unlink(missing_ok=True)
    server = json.loads((root / "server.json").read_bytes())
    server.update(pack_id=pack, problem_id=entry.receipt.problem_id)
    write(root / "server.json", server)
    write(
        root / "manifest.json",
        {
            "public": True,
            "public_problem_ids": [entry.receipt.problem_id],
            "pack_lock_sha256": pins.lock_sha256,
        },
    )


@pytest.mark.parametrize(
    ("pack", "fixture"),
    [
        (PACK, "fp2_proved_fast_output.json"),
        ("fp2-verifier-indexer-cpu", "fp2_verifier_indexer_output.json"),
    ],
)
def test_fp2_metrics(release: Path, pack: str, fixture: str) -> None:
    metrics = parse_stdout_metrics((ROOT / "tests/fixtures" / fixture).read_text())
    assert "verify_wall_max_s" in metrics
    entry = row(build_fp2_problem(pack), metrics=metrics)
    replace_board(release, entry, pack)
    write(release / "receipt.json", entry.receipt.model_dump(mode="json"))
    assert check(release).verdict == "READY_FOR_WEDGE", check(release)


def test_contributor_context(release: Path, snapshot: board.SignedArenaSnapshot) -> None:
    for name in (
        "Max",
        "max-1",
        "api",
        "plus",
        "nova",
        "Leo1",
        "bruno2",
        "gpt-4",
        "claude-opus",
        "lean4-proof-09-nat-succ-add",
        "ledger",
        "window",
        "dedup",
        "robot-swarm-x",
        "sk" + "-" + "x" * 20,
    ):
        replace_board(release, board.ArenaRow(snapshot.entries[0].receipt, name))
        result = check(release)
        if name.startswith(("robot-", "sk" + "-")):
            assert result.verdict == "REFUSED"
        else:
            assert result.verdict == "READY_FOR_WEDGE", name


def test_board_key_is_not_a_witness(release: Path) -> None:
    replace_board(release, row(build_fp2_problem(PACK), key=BOARD), witness=B)
    assert check(release).verdict == "REFUSED"
    write(release / "witness.hex", B)
    assert wedge.preflight(release, board_pubkey=B, witness_pubkey=B).rule == "shared_signing_key"


def test_missing_registry_pins(release: Path) -> None:
    path = release / "server.json"
    server = json.loads(path.read_bytes())
    pack, problem = next(
        (pack, pid)
        for pack, problems in board.PUBLIC_PACKS.items()
        for pid, pin in problems.items()
        if pin.command_sha256 is None
    )
    write(path, {**server, "problem_id": problem, "pack_id": pack})
    assert check(release).rule == "missing_registry_pins"


def test_number_rounding(release: Path) -> None:
    problem = build_fp2_problem(PACK)
    entry = row(problem, metrics={problem.verifier.metric_key: 1.5, "big": float(2**53)})
    replace_board(release, entry)
    write(release / "receipt.json", entry.receipt.model_dump(mode="json"))
    assert check(release).verdict == "READY_FOR_WEDGE"
    for name in ("board.json", "receipt.json"):
        path = release / name
        original = path.read_text()
        for source, bad in [
            ("9007199254740992.0", "9007199254740993.0"),
            ("9007199254740992.0", "9.007199254740993e15"),
            ("9007199254740992.0", "9007199254740993"),
            ("1.5", "1.50000000000000000001"),
        ]:
            assert source in original
            write(path, original.replace(source, bad))
            assert check(release).rule == "invalid_text_or_json", bad
            write(path, original)


def test_long_marker_prefixes() -> None:
    text = "heldout" * 9000
    assert wedge._rule(text, (), prose=True) is None
    assert wedge._rule(text + " held_out=true", (), prose=True) == "held_out_marker"


@pytest.mark.parametrize(
    "text",
    ["not training data", "not used as training data", "token", "claude desktop", "astral", "-O3"],
)
def test_prose_exemptions_do_not_apply_in_json(text: str) -> None:
    assert wedge._rule(text, ()) is not None
    assert wedge._scan("board.json", json.dumps({"label": text}), (), {}) is not None


def test_documented_screen_limits() -> None:
    for text in (
        "Buy our token now",
        "Connect your wallet",
        "presale",
        "staking",
        "oss-ticket-pack-v1\nledger",
        "The OSS Ticket Pack holds out ledger",
    ):
        assert wedge._rule(text, (), prose=True) is None
    for item in ("qwen-max", "glm-5-turbo", "proprietary", "lean4-proof-mini:ledger"):
        assert wedge._rule(item, ()) is None


def test_pack_public_readmes() -> None:
    for pack in board.PUBLIC_PACKS:
        if pack.startswith(("fp2-", "flashprove", "yukon-")):
            text = (ROOT / "problems" / pack / "README.md").read_text()
            assert wedge._scan("README.md", text, (), {}) is None, pack
