"""Tests for the formal-verification Firecracker rootfs builder and train pack materializer."""

from __future__ import annotations

import hashlib
import io
import json
import os
import py_compile
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path
from runpy import run_path
from typing import Any, BinaryIO, cast

import pytest

from swarmlab.adapters.dafny_bench import DAFNY_PACK_ID, list_dafny_repair_tasks
from swarmlab.adapters.lean4_bench import (
    LEAN4_PACK_ID,
    LEAN_TOOLCHAIN,
    list_lean4_proof_tasks,
)
from swarmlab.contracts.models import ProblemSpec

ROOT = Path(__file__).resolve().parents[1]
BUILDER_SCRIPT = ROOT / "scripts" / "build_formal_rootfs.py"
MATERIALIZER_SCRIPT = ROOT / "scripts" / "materialize_formal_train.py"
RECIPE_DIR = ROOT / "scripts" / "formal_rootfs"
SELFCHECK_SCRIPT = RECIPE_DIR / "formal_selfcheck.py"

BUILDER = run_path(str(BUILDER_SCRIPT))
FormalRootfsError = cast(type[ValueError], BUILDER["FormalRootfsError"])
check_recipe = cast(Callable[[Path], list[str]], BUILDER["check_recipe"])
input_digests = cast(Callable[[Path], dict[str, str]], BUILDER["input_digests"])
recipe_key = cast(Callable[[dict[str, str]], str], BUILDER["recipe_key"])
load_toolchain_lock = cast(Callable[[Path], dict[str, Any]], BUILDER["load_toolchain_lock"])
build_plan = cast(Callable[..., dict[str, Any]], BUILDER["build_plan"])
build_manifest = cast(Callable[..., dict[str, Any]], BUILDER["build_manifest"])
verify_manifest_data = cast(Callable[..., list[str]], BUILDER["verify_manifest_data"])
fetch_pinned_archives = cast(Callable[..., dict[str, Path]], BUILDER["fetch_pinned_archives"])
resolve_host_toolchains = cast(
    Callable[..., dict[str, dict[str, Any]]], BUILDER["resolve_host_toolchains"]
)
package_host_toolchains = cast(Callable[..., dict[str, str]], BUILDER["package_host_toolchains"])
stage_context = cast(Callable[[Path, Path], None], BUILDER["stage_context"])
builder_main = cast(Callable[[list[str]], int], BUILDER["main"])

MATERIALIZER = run_path(str(MATERIALIZER_SCRIPT))
FormalPackError = cast(type[ValueError], MATERIALIZER["FormalPackError"])
materialize_formal_pack = cast(
    Callable[..., dict[str, Any]], MATERIALIZER["materialize_formal_pack"]
)
materializer_main = cast(Callable[[list[str]], int], MATERIALIZER["main"])

SELFCHECK = run_path(str(SELFCHECK_SCRIPT))


@pytest.fixture
def recipe(tmp_path: Path) -> Path:
    dest_root = tmp_path / "recipe"
    for name in cast(tuple[str, ...], BUILDER["INPUTS"]):
        dest = dest_root / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, dest)
    lean_lock = ROOT / "problems" / "lean4-proof-mini" / "lock.json"
    dest_lock = dest_root / "problems" / "lean4-proof-mini" / "lock.json"
    dest_lock.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(lean_lock, dest_lock)
    return dest_root


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# Formal rootfs recipe & pinning


def test_formal_recipe_is_pinned_and_covers_every_file() -> None:
    assert check_recipe(ROOT) == []
    tracked = {
        Path(name).name
        for name in cast(tuple[str, ...], BUILDER["INPUTS"])
        if "formal_rootfs/" in name
    }
    on_disk = {path.name for path in RECIPE_DIR.iterdir() if path.is_file()}
    assert tracked == on_disk
    lock = load_toolchain_lock(ROOT)
    assert lock["image_name"] == "swarmlab-formal-rootfs-v1.ext4"
    assert lock["toolchains"]["lean4"]["version"] == "v4.14.0"
    assert lock["toolchains"]["lean4"]["toolchain"] == LEAN_TOOLCHAIN


@pytest.mark.parametrize(
    ("rel_path", "old", "new", "expected_error"),
    [
        (
            "scripts/formal_rootfs/Dockerfile",
            "trixie@sha256:",
            "trixie@sha512:",
            "not pinned by digest",
        ),
        (
            "scripts/formal_rootfs/Dockerfile",
            "ADD --checksum=sha256:",
            "ADD --link=",
            "without a sha256 checksum",
        ),
        (
            "scripts/formal_rootfs/Dockerfile",
            "apt-get update -qq",
            "curl -s https://example.invalid && apt-get update -qq",
            "unchecked download",
        ),
        (
            "scripts/formal_rootfs/Dockerfile",
            "--locked",
            "",
            "without --locked",
        ),
        (
            "scripts/formal_rootfs/Dockerfile",
            "--require-hashes",
            "",
            "without --require-hashes",
        ),
        (
            "scripts/formal_rootfs/Dockerfile",
            "http://snapshot.debian.org/archive/debian/20261218T000000Z",
            "http://deb.debian.org/debian",
            "not a dated snapshot",
        ),
        (
            "scripts/formal_rootfs/Dockerfile",
            "a46a9ff7cdd720f7955854c78e95df13f4cfe6b80691b05f8654fe19e8267179",
            "0" * 64,
            "dafny sha256 mismatch",
        ),
        (
            "scripts/formal_rootfs/toolchain_lock.json",
            '"version": "v4.14.0"',
            '"version": "v4.13.0"',
            "lean4.version must be 'v4.14.0'",
        ),
        (
            "scripts/formal_rootfs/guest.env",
            "UV_OFFLINE=1",
            "UV_OFFLINE=0",
            "expected UV_OFFLINE=1",
        ),
    ],
)
def test_formal_recipe_rejects_unpinned_mutations(
    recipe: Path, rel_path: str, old: str, new: str, expected_error: str
) -> None:
    target = recipe / rel_path
    original = target.read_text(encoding="utf-8")
    assert old in original
    target.write_text(original.replace(old, new, 1), encoding="utf-8")
    problems = check_recipe(recipe)
    assert any(expected_error in problem for problem in problems), problems


@pytest.mark.parametrize("mutation", ["git clone", "urllib", "requests.get", "missing", "network"])
def test_recipe_offline(recipe: Path, mutation: str) -> None:
    path = recipe / "scripts/formal_rootfs/Dockerfile"
    text = path.read_text()
    if mutation == "missing":
        text = text.replace("formal-selfcheck --allow-host", "true")
    elif mutation == "network":
        text = text.replace("RUN --network=none setpriv", "RUN setpriv")
    else:
        text += f"\nRUN {mutation}\n"
    path.write_text(text)
    assert check_recipe(recipe)


def test_dry_run_and_plan_json_cli_emit_locked_manifest(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    plan_out = tmp_path / "formal-plan.json"
    rc_dry = builder_main(["--dry-run", "--plan-out", str(plan_out)])
    assert rc_dry == 0
    dry_stdout = capsys.readouterr().out
    dry_plan = json.loads(dry_stdout)
    assert json.loads(plan_out.read_text(encoding="utf-8")) == dry_plan

    rc_plan = builder_main(["--plan-json"])
    assert rc_plan == 0
    plan_stdout = capsys.readouterr().out
    assert plan_stdout == dry_stdout

    assert dry_plan["schema"] == "swarmlab.formal-rootfs-plan/v1"
    assert dry_plan["image_name"] == "swarmlab-formal-rootfs-v1.ext4"
    assert dry_plan["network_policy"] == "offline-sealed"
    assert dry_plan["recipe_key"] == recipe_key(input_digests(ROOT))
    toolchains = dry_plan["toolchains"]
    assert toolchains["dafny"]["version"] == "4.11.0"
    assert toolchains["z3"]["version"] == "4.12.6"
    assert toolchains["lean4"]["version"] == "v4.14.0"
    assert toolchains["lean4"]["toolchain"] == LEAN_TOOLCHAIN
    assert toolchains["python3"]["version"] == "3.12"
    for name in ("dafny", "z3", "lean4"):
        assert len(toolchains[name]["sha256"]) == 64


def test_verify_manifest_accepts_valid_and_rejects_tampering(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # 1. Valid dry-run plan passes --verify-manifest
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(build_plan(ROOT), indent=2, sort_keys=True) + "\n")
    assert builder_main(["--verify-manifest", str(plan_path)]) == 0
    assert "PASS formal rootfs manifest" in capsys.readouterr().out

    # 2. Valid full artifact manifest + SHA256SUMS passes --verify-manifest --check-artifacts
    art_dir = tmp_path / "artifacts"
    art_dir.mkdir()
    image = art_dir / "swarmlab-formal-rootfs-v1.ext4"
    packages = art_dir / "debian-packages.txt"
    image.write_bytes(b"synthetic-ext4-image")
    packages.write_text("e2fsprogs 1.47\ngit 2.47\n", encoding="utf-8")
    manifest = build_manifest(ROOT, image, packages, source_mode="fetch-pinned")
    manifest_path = art_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    sums = "".join(
        f"{_sha256_bytes((art_dir / name).read_bytes())}  {name}\n"
        for name in ("debian-packages.txt", "manifest.json", "swarmlab-formal-rootfs-v1.ext4")
    )
    (art_dir / "SHA256SUMS").write_text(sums, encoding="utf-8")

    assert verify_manifest_data(ROOT, manifest, artifacts_dir=art_dir, require_artifacts=True) == []
    assert builder_main(["--verify-manifest", str(manifest_path), "--check-artifacts"]) == 0
    capsys.readouterr()

    extras: list[dict[str, Any]] = [
        {"unknown": 1},
        {"host_toolchains": {}},
        {"artifacts": {**manifest["artifacts"], "extra": {}}},
    ]
    for extra in extras:
        assert verify_manifest_data(ROOT, {**manifest, **extra})
    checksum = art_dir / "SHA256SUMS"
    checksum.unlink()
    for bad in (
        None,
        "",
        sums.splitlines()[0],
        sums + sums,
        sums.replace("  ", " "),
        "x" + sums[1:],
    ):
        if bad is not None:
            checksum.write_text(bad)
        assert verify_manifest_data(ROOT, manifest, artifacts_dir=art_dir, require_artifacts=True)
    checksum.write_text(sums)

    # 3. Tampered toolchain SHA in manifest fails closed
    tampered_sha = json.loads(manifest_path.read_text(encoding="utf-8"))
    tampered_sha["toolchains"]["lean4"]["sha256"] = "f" * 64
    problems = verify_manifest_data(ROOT, tampered_sha)
    assert any("toolchains version/SHA lock mismatch" in p for p in problems), problems

    # 4. Tampered recipe_key fails closed
    tampered_key = json.loads(manifest_path.read_text(encoding="utf-8"))
    tampered_key["recipe_key"] = "0" * 64
    problems = verify_manifest_data(ROOT, tampered_key)
    assert any("recipe_key mismatch" in p for p in problems), problems

    # 5. Corrupted ext4 artifact fails closed via CLI
    image.write_bytes(b"corrupted-ext4-bytes")
    assert builder_main(["--verify-manifest", str(manifest_path), "--check-artifacts"]) == 1
    err = capsys.readouterr().err
    assert "SHA-256 mismatch" in err or "size mismatch" in err


def test_fetch_pinned_archives_verifies_sha_and_rejects_mismatch_fail_closed(
    tmp_path: Path,
) -> None:
    payloads = {
        "https://example.test/dafny.zip": b"fake-dafny-archive",
        "https://example.test/z3.zip": b"fake-z3-archive",
        "https://example.test/lean4.tar.zst": b"fake-lean4-archive",
    }
    lock: dict[str, Any] = {
        "toolchains": {
            "dafny": {
                "archive_name": "dafny.zip",
                "url": "https://example.test/dafny.zip",
                "sha256": _sha256_bytes(payloads["https://example.test/dafny.zip"]),
                "size_bytes": len(payloads["https://example.test/dafny.zip"]),
            },
            "z3": {
                "archive_name": "z3.zip",
                "url": "https://example.test/z3.zip",
                "sha256": _sha256_bytes(payloads["https://example.test/z3.zip"]),
                "size_bytes": len(payloads["https://example.test/z3.zip"]),
            },
            "lean4": {
                "archive_name": "lean4.tar.zst",
                "url": "https://example.test/lean4.tar.zst",
                "sha256": _sha256_bytes(payloads["https://example.test/lean4.tar.zst"]),
                "size_bytes": len(payloads["https://example.test/lean4.tar.zst"]),
            },
        }
    }

    def ok_opener(url: str) -> BinaryIO:
        return cast(BinaryIO, io.BytesIO(payloads[url]))

    cache = tmp_path / "cache"
    fetched = fetch_pinned_archives(lock, cache, opener=ok_opener)
    assert set(fetched) == {"dafny", "z3", "lean4"}
    assert all(path.is_file() for path in fetched.values())

    # Corrupted cached file must fail closed on reuse
    fetched["z3"].write_bytes(b"tampered-z3-bytes!")
    with pytest.raises(FormalRootfsError, match=r"size mismatch|SHA-256 mismatch"):
        fetch_pinned_archives(lock, cache, opener=ok_opener)

    # Fresh download with matching length but wrong SHA-256 fails closed and cleans up .part
    bad_dir = tmp_path / "bad_sha"

    def bad_sha_opener(url: str) -> BinaryIO:
        raw = payloads[url]
        if url.endswith("lean4.tar.zst"):
            raw = b"X" * len(raw)
        return cast(BinaryIO, io.BytesIO(raw))

    with pytest.raises(FormalRootfsError, match="SHA-256 mismatch"):
        fetch_pinned_archives(lock, bad_dir, opener=bad_sha_opener)
    assert not (bad_dir / "lean4.tar.zst").exists()
    assert not list(bad_dir.glob("*.part.*"))


def test_source_from_host_validates_versions_sha_lock_and_packaging(tmp_path: Path) -> None:
    lock = load_toolchain_lock(ROOT)
    dafny_dir = tmp_path / "host-dafny"
    dafny_dir.mkdir()
    dafny_bin = dafny_dir / "dafny"
    dafny_bin.write_text("#!/bin/sh\necho '4.11.0+test'\n", encoding="utf-8")
    dafny_bin.chmod(0o755)

    z3_bin = tmp_path / "z3"
    z3_bin.write_text("#!/bin/sh\necho 'Z3 version 4.12.6 - 64 bit'\n", encoding="utf-8")
    z3_bin.chmod(0o755)

    lean_dir = tmp_path / "host-lean"
    (lean_dir / "bin").mkdir(parents=True)
    lean_bin = lean_dir / "bin" / "lean"
    lake_bin = lean_dir / "bin" / "lake"
    lean_bin.write_text(
        "#!/bin/sh\necho 'Lean (version 4.14.0, x86_64-unknown-linux-gnu, Release)'\n",
        encoding="utf-8",
    )
    lake_bin.write_text(
        "#!/bin/sh\necho 'Lake version 5.0.0-410fab7 (Lean version 4.14.0)'\n",
        encoding="utf-8",
    )
    lean_bin.chmod(0o755)
    lake_bin.chmod(0o755)

    host_lock_path = tmp_path / "host-sha.json"
    host_lock = {
        "dafny": _sha256_bytes(dafny_bin.read_bytes()),
        "z3": _sha256_bytes(z3_bin.read_bytes()),
        "lean": _sha256_bytes(lean_bin.read_bytes()),
        "lake": _sha256_bytes(lake_bin.read_bytes()),
    }
    host_lock_path.write_text(json.dumps(host_lock), encoding="utf-8")

    resolved = resolve_host_toolchains(
        lock,
        host_dafny_dir=dafny_dir,
        host_z3_bin=z3_bin,
        host_lean_dir=lean_dir,
        host_sha256_lock=host_lock_path,
    )
    assert resolved["dafny"]["binary_sha256"] == host_lock["dafny"]
    assert resolved["lean4"]["lean_binary_sha256"] == host_lock["lean"]

    # Deterministic host tarball packaging
    staged_a = tmp_path / "staged-a"
    staged_b = tmp_path / "staged-b"
    digests_a = package_host_toolchains(resolved, staged_a, source_date_epoch=1797552000)
    digests_b = package_host_toolchains(resolved, staged_b, source_date_epoch=1797552000)
    assert digests_a == digests_b
    image = tmp_path / "swarmlab-formal-rootfs-v1.ext4"
    packages = tmp_path / "debian-packages.txt"
    image.write_bytes(b"image")
    packages.write_bytes(b"packages")
    manifest = build_manifest(
        ROOT,
        image,
        packages,
        source_mode="source-from-host",
        host_resolved=resolved,
        staged_digests=digests_a,
    )
    assert not verify_manifest_data(ROOT, manifest)
    for key in ("host_toolchains", "staged_archives"):
        assert verify_manifest_data(ROOT, {k: v for k, v in manifest.items() if k != key})
        assert verify_manifest_data(ROOT, {**manifest, key: {"z3.tar": "garbage"}})
    assert verify_manifest_data(
        ROOT, {**manifest, "staged_archives": {**digests_a, "z3.tar": "garbage"}}
    )
    published = tmp_path / "manifest.json"
    published.write_text(json.dumps(manifest))
    (tmp_path / "SHA256SUMS").write_text(
        "".join(
            f"{_sha256_bytes(path.read_bytes())}  {path.name}\n"
            for path in (image, packages, published)
        )
    )
    args = ["--verify-manifest", str(published), "--host-sha256-lock", str(host_lock_path)]
    trusted = {**host_lock, **digests_a}
    host_lock_path.write_text(json.dumps(trusted))
    assert builder_main(args) == 0
    for name in ("lean", "z3.tar"):
        host_lock_path.write_text(json.dumps({**trusted, name: "0" * 64}))
        assert builder_main(args) == 1

    # SHA-256 mismatch in host lock fails closed
    bad_lock_path = tmp_path / "bad-host-sha.json"
    bad_lock = {**host_lock, "lean": "0" * 64}
    bad_lock_path.write_text(json.dumps(bad_lock), encoding="utf-8")
    with pytest.raises(FormalRootfsError, match="host binary SHA-256 mismatch for lean"):
        resolve_host_toolchains(
            lock,
            host_dafny_dir=dafny_dir,
            host_z3_bin=z3_bin,
            host_lean_dir=lean_dir,
            host_sha256_lock=bad_lock_path,
        )

    # Wrong Lean version fails closed (e.g. 4.30.0-rc2 instead of v4.14.0)
    lean_bin.write_text("#!/bin/sh\necho 'Lean (version 4.30.0-rc2, Release)'\n", encoding="utf-8")
    with pytest.raises(FormalRootfsError, match="host lean version mismatch"):
        resolve_host_toolchains(
            lock,
            host_dafny_dir=dafny_dir,
            host_z3_bin=z3_bin,
            host_lean_dir=lean_dir,
        )


def test_context_modes_and_guest_scripts_syntax(recipe: Path, tmp_path: Path) -> None:
    context = tmp_path / "ctx"
    context.mkdir()
    previous = os.umask(0o077)
    try:
        stage_context(recipe, context)
    finally:
        os.umask(previous)
    assert {path.stat().st_mode & 0o777 for path in context.iterdir()} == {0o644}

    init_script = RECIPE_DIR / "swarm-guest-init"
    subprocess.run(["bash", "-n", str(init_script)], check=True, timeout=10)
    init_text = init_script.read_text(encoding="utf-8")
    assert "ip link set lo up" in init_text
    assert "--no-new-privs" in init_text
    assert "swarmlab-formal" in init_text

    py_compile.compile(str(SELFCHECK_SCRIPT), cfile=str(tmp_path / "selfcheck.pyc"), doraise=True)

    env_lines = (RECIPE_DIR / "guest.env").read_text(encoding="utf-8").splitlines()
    guest_env = dict(line.split("=", 1) for line in env_lines if "=" in line)
    assert guest_env["UV_OFFLINE"] == "1"
    assert guest_env["ELAN_HOME"] == "/nonexistent"
    assert guest_env["LEAN_TOOLCHAIN"] == LEAN_TOOLCHAIN
    assert guest_env["DOTNET_SYSTEM_GLOBALIZATION_INVARIANT"] == "1"
    assert guest_env["PATH"].startswith(
        "/opt/formal/lean4/bin:/opt/formal/dafny:/opt/formal/z3/bin:"
    )


def test_guest_selfcheck_verifies_versions_and_offline_proofs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    responses: dict[tuple[str, ...], subprocess.CompletedProcess[str]] = {
        ("dafny", "--version"): subprocess.CompletedProcess(
            ["dafny", "--version"], 0, "4.11.0+fcb2042d\n", ""
        ),
        ("z3", "-in"): subprocess.CompletedProcess(["z3", "-in"], 0, "sat\n", ""),
        ("z3", "--version"): subprocess.CompletedProcess(
            ["z3", "--version"], 0, "Z3 version 4.12.6 - 64 bit\n", ""
        ),
        ("lean", "--version"): subprocess.CompletedProcess(
            ["lean", "--version"],
            0,
            "Lean (version 4.14.0, x86_64-unknown-linux-gnu, Release)\n",
            "",
        ),
        ("lake", "--version"): subprocess.CompletedProcess(
            ["lake", "--version"], 0, "Lake version 5.0.0-410fab7 (Lean version 4.14.0)\n", ""
        ),
        ("dafny", "verify", "verifier/dfyconfig.toml"): subprocess.CompletedProcess(
            ["dafny", "verify", "verifier/dfyconfig.toml"],
            0,
            "Dafny program verifier finished with 1 verified, 0 errors\n",
            "",
        ),
        ("lean", "FormalSmoke.lean"): subprocess.CompletedProcess(
            ["lean", "FormalSmoke.lean"], 0, "", ""
        ),
        ("lake", "env", "lean", "FormalSmoke.lean"): subprocess.CompletedProcess(
            ["lake", "env", "lean", "FormalSmoke.lean"], 0, "", ""
        ),
    }

    def fake_run(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        return responses[tuple(cmd)]

    monkeypatch.setattr(subprocess, "run", fake_run)
    run_checks = cast(Callable[..., list[Any]], SELFCHECK["run_checks"])
    outcomes = run_checks(include_guest_isolation=False)
    assert all(item.ok for item in outcomes), outcomes
    names = {item.name for item in outcomes}
    assert {
        "python >=3.12",
        "dafny --version",
        "z3 --version",
        "z3 check-sat",
        "lean --version (v4.14.0)",
        "lake --version (v4.14.0)",
        "dafny offline proof",
        "lean4 offline proof",
    } <= names

    # Wrong Lean version must fail closed
    responses[("lean", "--version")] = subprocess.CompletedProcess(
        ["lean", "--version"], 0, "Lean (version 4.30.0-rc2, Release)\n", ""
    )
    failed = run_checks(include_guest_isolation=False)
    lean_check = next(item for item in failed if item.name == "lean --version (v4.14.0)")
    assert lean_check.ok is False


# Train-split materializer & fail-closed held-out protection


def test_materialize_formal_train_real_packs_exact_counts_and_zero_heldout_leak(
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "train-pack"
    manifest = materialize_formal_pack(
        problems_dir=ROOT / "problems",
        out_dir=out_dir,
        pack="all",
        eval_only_heldout=False,
    )

    assert manifest["schema"] == "swarmlab.formal-task-pack/v1"
    assert manifest["split"] == "train"
    assert manifest["eval_only"] is False
    assert manifest["never_train"] is False
    assert manifest["task_count"] == 19
    assert manifest["pack_counts"] == {
        DAFNY_PACK_ID: 12,
        LEAN4_PACK_ID: 7,
    }
    assert manifest["held_out_excluded_count"] == 11

    tasks = cast(list[dict[str, Any]], manifest["tasks"])
    assert len(tasks) == 19
    assert all(entry["split"] == "train" for entry in tasks)
    assert all(entry["never_train"] is False for entry in tasks)

    expected_train_ids = {t.task_id for t in list_dafny_repair_tasks("train")} | {
        t.task_id for t in list_lean4_proof_tasks("train")
    }
    heldout_ids = {t.task_id for t in list_dafny_repair_tasks("held_out")} | {
        t.task_id for t in list_lean4_proof_tasks("held_out")
    }
    assert len(expected_train_ids) == 19
    assert len(heldout_ids) == 11
    materialized_ids = {entry["task_id"] for entry in tasks}
    assert materialized_ids == expected_train_ids
    assert materialized_ids.isdisjoint(heldout_ids)

    # Zero held-out task IDs anywhere in task_pack.json, specs/, or repos/
    pack_json_path = out_dir / "task_pack.json"
    pack_json_text = pack_json_path.read_text(encoding="utf-8")
    for hid in heldout_ids:
        assert hid not in pack_json_text
    assert not any(
        any(hid in path.as_posix() for hid in heldout_ids) for path in out_dir.rglob("*")
    )

    # Verify materialized git repos, frozen files, and ProblemSpec JSONs
    for entry in tasks:
        repo_path = out_dir / entry["repo_relpath"]
        spec_path = out_dir / entry["spec_relpath"]
        assert repo_path.is_dir()
        assert spec_path.is_file()
        head = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo_path, text=True
        ).strip()
        assert head == entry["base_sha"]
        spec = ProblemSpec.model_validate_json(spec_path.read_text(encoding="utf-8"))
        assert spec.problem_id == entry["task_id"]
        assert spec.base_sha == head
        assert entry["frozen_file_sha256"]
        for frozen_rel in entry["frozen_file_sha256"]:
            assert (repo_path / frozen_rel).is_file()
        if entry["family"] == "lean4":
            assert (repo_path / "lean-toolchain").read_text(
                encoding="utf-8"
            ).strip() == LEAN_TOOLCHAIN

    # Reference proofs and hostile mutants must never leak into train repos or manifest
    assert "reference_solution" not in pack_json_text
    assert "hostile_mutants" not in pack_json_text
    sample_lean_task = list_lean4_proof_tasks("train")[0]
    lean_repo = out_dir / "repos" / LEAN4_PACK_ID / sample_lean_task.task_id
    assert (lean_repo / sample_lean_task.file_path).read_text(
        encoding="utf-8"
    ) == sample_lean_task.broken_source


@pytest.mark.parametrize(
    "heldout_id",
    [
        "dafny-repair-13-fib-iter",
        "lean4-proof-08-list-reverse-involutive",
    ],
)
def test_materialize_refuses_held_out_without_flag_fail_closed(
    tmp_path: Path, heldout_id: str, capsys: pytest.CaptureFixture[str]
) -> None:
    out_dir = tmp_path / "blocked"
    rc = materializer_main(
        [
            "--problems-dir",
            str(ROOT / "problems"),
            "--out-dir",
            str(out_dir),
            "--tasks",
            heldout_id,
        ]
    )
    assert rc == 1
    err = capsys.readouterr().err
    assert "refusing to materialize held_out task(s) without --eval-only-heldout" in err
    assert heldout_id in err
    assert not out_dir.exists()


def test_materialize_eval_only_heldout_marks_never_train_and_rejects_train_mix(
    tmp_path: Path,
) -> None:
    heldout_manifest = materialize_formal_pack(
        problems_dir=ROOT / "problems",
        out_dir=None,
        pack="all",
        eval_only_heldout=True,
        manifest_only=True,
    )
    assert heldout_manifest["split"] == "held_out"
    assert heldout_manifest["eval_only"] is True
    assert heldout_manifest["never_train"] is True
    assert heldout_manifest["task_count"] == 11
    assert heldout_manifest["pack_counts"] == {
        DAFNY_PACK_ID: 8,
        LEAN4_PACK_ID: 3,
    }
    tasks = cast(list[dict[str, Any]], heldout_manifest["tasks"])
    assert all(entry["split"] == "held_out" and entry["never_train"] is True for entry in tasks)

    train_ids = {t.task_id for t in list_dafny_repair_tasks("train")} | {
        t.task_id for t in list_lean4_proof_tasks("train")
    }
    assert {entry["task_id"] for entry in tasks}.isdisjoint(train_ids)

    # Mixing a train task into --eval-only-heldout fails closed
    with pytest.raises(FormalPackError, match="refusing to mix train task"):
        materialize_formal_pack(
            problems_dir=ROOT / "problems",
            out_dir=tmp_path / "mixed",
            eval_only_heldout=True,
            requested_task_ids=["dafny-repair-01-abs", "dafny-repair-13-fib-iter"],
        )
    assert not (tmp_path / "mixed").exists()


def test_materialize_tampered_locks_and_nonempty_outdir_fail_closed(tmp_path: Path) -> None:
    problems_copy = tmp_path / "problems"
    shutil.copytree(ROOT / "problems" / DAFNY_PACK_ID, problems_copy / DAFNY_PACK_ID)
    shutil.copytree(ROOT / "problems" / LEAN4_PACK_ID, problems_copy / LEAN4_PACK_ID)

    # 1. Tamper Dafny lock manifest_sha256 -> fail closed
    dafny_lock_path = problems_copy / DAFNY_PACK_ID / "lock.json"
    dafny_lock_orig = dafny_lock_path.read_text(encoding="utf-8")
    tampered_dafny = json.loads(dafny_lock_orig)
    tampered_dafny["manifest_sha256"] = "0" * 64
    dafny_lock_path.write_text(json.dumps(tampered_dafny), encoding="utf-8")
    with pytest.raises(FormalPackError, match="dafny lock verification failed"):
        materialize_formal_pack(problems_dir=problems_copy, out_dir=tmp_path / "out1")
    assert not (tmp_path / "out1").exists()
    dafny_lock_path.write_text(dafny_lock_orig, encoding="utf-8")

    # 2. Tamper Lean 4 lock manifest_sha256 -> fail closed
    lean4_lock_path = problems_copy / LEAN4_PACK_ID / "lock.json"
    lean4_lock_orig = lean4_lock_path.read_text(encoding="utf-8")
    tampered_lean4 = json.loads(lean4_lock_orig)
    tampered_lean4["manifest_sha256"] = "f" * 64
    lean4_lock_path.write_text(json.dumps(tampered_lean4), encoding="utf-8")
    with pytest.raises(FormalPackError, match="lean4 lock verification failed"):
        materialize_formal_pack(problems_dir=problems_copy, out_dir=tmp_path / "out2")
    assert not (tmp_path / "out2").exists()
    lean4_lock_path.write_text(lean4_lock_orig, encoding="utf-8")

    # 3. Non-empty out_dir -> fail closed
    nonempty = tmp_path / "existing"
    nonempty.mkdir()
    (nonempty / "sentinel.txt").write_text("keep", encoding="utf-8")
    with pytest.raises(FormalPackError, match="out_dir must be absent or empty"):
        materialize_formal_pack(problems_dir=problems_copy, out_dir=nonempty)


def test_materializer_check_only_cli(capsys: pytest.CaptureFixture[str]) -> None:
    rc = materializer_main(["--problems-dir", str(ROOT / "problems"), "--check-only"])
    assert rc == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["ok"] is True
    assert summary["dafny_train_count"] == 12
    assert summary["dafny_held_out_count"] == 8
    assert summary["lean4_train_count"] == 7
    assert summary["lean4_held_out_count"] == 3
    assert summary["total_train_count"] == 19
    assert summary["total_held_out_count"] == 11
    assert summary["lean4_toolchain"] == LEAN_TOOLCHAIN
    assert len(summary["dafny_manifest_sha256"]) == 64
    assert len(summary["lean4_manifest_sha256"]) == 64


def test_manifest_only_cannot_mix_with_existing_output(tmp_path: Path) -> None:
    (tmp_path / "task_pack.json").write_text("prior evaluation")
    with pytest.raises(FormalPackError, match="absent or empty"):
        materialize_formal_pack(
            problems_dir=ROOT / "problems", out_dir=tmp_path, manifest_only=True
        )
    assert (tmp_path / "task_pack.json").read_text() == "prior evaluation"


def test_frozen_bytes_must_match_locked_project(tmp_path: Path) -> None:
    task = list_dafny_repair_tasks("train")[0]
    spec = MATERIALIZER["build_dafny_problem_spec"](task)
    (tmp_path / "verifier").mkdir()
    (tmp_path / "verifier/dfyconfig.toml").write_text("includes = []")
    with pytest.raises(FormalPackError, match="frozen file drift"):
        MATERIALIZER["_verify_frozen_files"](tmp_path, ("verifier/dfyconfig.toml",), spec)
