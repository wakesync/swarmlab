#!/usr/bin/env python3
"""Build the locked, read-only Firecracker rootfs used for SwarmLab ticket checks.

    python3 -B scripts/build_swarmlab_ticket_rootfs.py --check
    python3 -B scripts/build_swarmlab_ticket_rootfs.py --out .build/ticket-rootfs

``--check`` validates the pins without Docker. A build needs Docker with buildx and
network access, but no root and no loop mounts. ``--verify-reproducible`` builds twice
without the layer cache and refuses to publish if the images differ. The output
directory holds the image, its package list, ``manifest.json`` and ``SHA256SUMS``.
The manifest has no timestamps, so identical inputs give an identical manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path
from typing import cast

ROOT = Path(__file__).resolve().parents[1]
RECIPE = Path("scripts/ticket_rootfs")
# Everything that can change the image. Their digests form the recipe key.
INPUTS = (
    "pyproject.toml",
    "uv.lock",
    "scripts/build_swarmlab_ticket_rootfs.py",
    *(
        f"{RECIPE}/{name}"
        for name in (
            "Dockerfile",
            "guest.env",
            "package-lock.json",
            "package.json",
            "swarm-guest-init",
            "swarm_hibernation_helper.py",
            "swarm_vsock_agent.py",
            "ticket_selfcheck.py",
        )
    ),
)
REQUIRED_PACKAGES = ("cedarpy", "hypothesis", "pyright", "pytest", "ruff")
SCHEMA = "swarmlab.ticket-rootfs/v1"
IMAGE = "rootfs.ext4"
PACKAGES = "debian-packages.txt"


def sha256_file(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def input_digests(root: Path) -> dict[str, str]:
    return {name: sha256_file(root / name) for name in INPUTS}


def recipe_key(digests: dict[str, str]) -> str:
    payload = json.dumps([SCHEMA, digests], sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def base_images(dockerfile: str) -> dict[str, str]:
    """External base images by reference, each with its digest ('' when unpinned)."""
    images: dict[str, str] = {}
    stages = {"scratch"}
    pattern = r"(?mi)^\s*FROM\s+(?:--\S+\s+)*(\S+)(?:\s+AS\s+(\S+))?\s*$"
    for match in re.finditer(pattern, dockerfile):
        name, _, digest = match[1].partition("@")
        if name not in stages:
            images[name] = digest
        if match[2]:
            stages.add(match[2])
    return images


def _python_packages(root: Path) -> dict[str, str]:
    lock = tomllib.loads((root / "uv.lock").read_text(encoding="utf-8"))
    packages = cast(list[dict[str, object]], lock["package"])
    return {str(p["name"]): str(p["version"]) for p in packages if "version" in p}


def check_recipe(root: Path) -> list[str]:
    """Report every unpinned download or missing input."""
    missing = [name for name in INPUTS if not (root / name).is_file()]
    if missing:
        return [f"missing input: {name}" for name in missing]
    problems: list[str] = []
    dockerfile = (root / RECIPE / "Dockerfile").read_text(encoding="utf-8")
    images = base_images(dockerfile)
    if not images:
        problems.append("Dockerfile: no base image")
    problems += [
        f"Dockerfile: base image {name} is not pinned by digest"
        for name, digest in images.items()
        if not re.fullmatch(r"sha256:[0-9a-f]{64}", digest)
    ]
    flat = re.sub(r"\\\n\s*", " ", dockerfile)
    for line in flat.splitlines():
        if re.match(r"^\s*add\s", line, re.IGNORECASE) and not re.search(
            r"\s--checksum=sha256:[0-9a-f]{64}\s", line
        ):
            problems.append("Dockerfile: ADD without a sha256 checksum")
        if re.search(r"\b(?:curl|wget)\b", line):
            problems.append("Dockerfile: unchecked download")
        if "pip install" in line and "--require-hashes" not in line:
            problems.append("Dockerfile: pip install without --require-hashes")
        if "uv sync" in line and "--locked" not in line:
            problems.append("Dockerfile: uv sync without --locked")
        if re.search(r"npm (?:install|i)\b", line):
            problems.append("Dockerfile: use npm ci, not npm install")
    # The bracketed options are optional in an apt source line.
    for url in re.findall(r"\bdeb(?:-src)?\s+(?:\[[^\]]*\]\s*)?([a-z][a-z0-9+.-]*:\S+)", flat):
        if not re.search(r"//snapshot\.debian\.org/archive/[a-z-]+/\d{8}T\d{6}Z$", url):
            problems.append("Dockerfile: Debian archive is not a dated snapshot")

    npm = json.loads((root / RECIPE / "package-lock.json").read_text(encoding="utf-8"))
    for name, package in cast(dict[str, dict[str, object]], npm["packages"]).items():
        if name and not str(package.get("integrity", "")).startswith("sha512-"):
            problems.append(f"package-lock.json: {name} has no sha512 integrity")
    locked = _python_packages(root)
    problems += [f"uv.lock: missing {name}" for name in REQUIRED_PACKAGES if not locked.get(name)]
    return problems


def manifest(root: Path, image: Path, packages: Path) -> dict[str, object]:
    digests = input_digests(root)
    locked = _python_packages(root)
    dockerfile = (root / RECIPE / "Dockerfile").read_text(encoding="utf-8")
    return {
        "schema": SCHEMA,
        "recipe_key": recipe_key(digests),
        "inputs": digests,
        "base_images": base_images(dockerfile),
        "python_packages": {name: locked[name] for name in REQUIRED_PACKAGES},
        "artifacts": {
            path.name: {"sha256": sha256_file(path), "size_bytes": path.stat().st_size}
            for path in (image, packages)
        },
    }


def stage_context(root: Path, context: Path) -> None:
    """Copy the inputs with fixed modes, because COPY keeps them and umask varies by host."""
    for name in INPUTS:
        dest = context / Path(name).name
        shutil.copyfile(root / name, dest)
        dest.chmod(0o644)


def build_image(root: Path, dest: Path, *, no_cache: bool) -> None:
    with tempfile.TemporaryDirectory(prefix="ticket-rootfs-ctx-") as temp:
        context = Path(temp)
        stage_context(root, context)
        subprocess.run(
            [
                "docker",
                "buildx",
                "build",
                "--platform=linux/amd64",
                "--provenance=false",
                "--target=artifact",
                *(["--no-cache"] if no_cache else []),
                f"--output=type=local,dest={dest}",
                str(context),
            ],
            check=True,
        )


def build(root: Path, out: Path, *, verify: bool) -> dict[str, object]:
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".ticket-rootfs-", dir=out.parent) as temp:
        stage = Path(temp) / "first"
        build_image(root, stage, no_cache=verify)
        result = manifest(root, stage / IMAGE, stage / PACKAGES)
        if verify:
            second = Path(temp) / "second"
            build_image(root, second, no_cache=True)
            if manifest(root, second / IMAGE, second / PACKAGES) != result:
                raise RuntimeError("two clean builds differ, refusing to publish")
        text = json.dumps(result, indent=2, sort_keys=True) + "\n"
        (stage / "manifest.json").write_text(text, encoding="utf-8")
        names = (PACKAGES, "manifest.json", IMAGE)
        sums = "".join(f"{sha256_file(stage / name)}  {name}\n" for name in names)
        (stage / "SHA256SUMS").write_text(sums, encoding="utf-8")
        for path in stage.iterdir():
            path.chmod(0o444)
        stage.chmod(0o755)
        stage.rename(out)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="validate pins, build nothing")
    mode.add_argument("--out", type=Path, help="new directory for the image and receipts")
    parser.add_argument("--verify-reproducible", action="store_true", help="build twice, compare")
    args = parser.parse_args()
    if problems := check_recipe(ROOT):
        print("\n".join(problems), file=sys.stderr)
        return 1
    if args.check:
        print(f"PASS ticket rootfs recipe {recipe_key(input_digests(ROOT))}")
        return 0
    out = cast(Path, args.out).resolve()
    if out.exists():
        parser.error("--out already exists")
    result = build(ROOT, out, verify=args.verify_reproducible)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
