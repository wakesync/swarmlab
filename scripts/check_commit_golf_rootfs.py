#!/usr/bin/env python3
"""Check offline whether a commit.golf checkout or guest rootfs is ready to verify.

    python3 -B scripts/check_commit_golf_rootfs.py /srv/commit-benchmark   # local checkout
    python3 -B scripts/check_commit_golf_rootfs.py /mnt/rootfs             # mounted rootfs
    python3 -B scripts/check_commit_golf_rootfs.py commit-golf-v1.ext4     # ext4 image

It checks the static requirements in problems/yukon-commit-golf/ROOTFS_BAKE.md and prints
one JSON report. It never runs anything from the target and never uses the network. Images
are read with ``debugfs`` (e2fsprogs), so no mount or root access is needed.

Exit 0 means every static check passed, 1 means at least one failed, and 2 means the target
could not be read. Properties of a booted guest are listed under ``not_checked``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Literal, cast

from swarmlab.adapters.yukon_commit_golf import (
    COMPARATOR_REV,
    DEFAULT_BAKED_REPO,
    DEFAULT_STAGE_ROOT,
    GUEST_WRAPPER,
    LANDRUN_REV,
    LEAN_TOOLCHAIN,
    MIN_LANDLOCK_ABI,
    PACK_DIR,
    PINNED_BASE_SHA,
    PINNED_WRAPPER_SHA256,
    YukonCommitGolfError,
    list_tracks,
    verify_yukon_commit_golf_pack,
)

REPORT_KIND = "swarmlab.commit_golf_rootfs_readiness.v1"
GUEST_ELAN_HOME = "/srv/golf/.elan"
GUEST_INIT = "/sbin/swarm-guest-init"
GUEST_UID = 1000
SCRIPTS = Path(__file__).resolve().parent
# Guest path, source in this checkout, and whether it must be executable.
RUNTIME_FILES = (
    (GUEST_INIT, SCRIPTS / "ticket_rootfs/swarm-guest-init", True),
    (
        "/usr/local/bin/swarm-vsock-agent",
        SCRIPTS / "ticket_rootfs/swarm_vsock_agent.py",
        True,
    ),
    ("/etc/swarmlab-guest.env", SCRIPTS / "commit_golf_rootfs/guest.env", False),
)
MIN_SYSTEMD = 257
MIN_PYTHON_MINOR = 12
MAX_READ_BYTES = 16 * 1024 * 1024
MAX_LISTED = 20
OLEAN_ROOTS = ("CommitGolf", "CommitGolfTests")
TOOLCHAIN_LIBRARIES = frozenset({"Init", "Std", "Lean", "Lake"})
SETUP_COMMAND = (
    "As golf, with controlled egress, run `bash scripts/setup.sh` in the checkout "
    "(ROOTFS_BAKE.md section 2, step 5)."
)
NOT_CHECKED = (
    f"Landlock is enabled in the guest kernel with ABI >= {MIN_LANDLOCK_ABI}",
    "the systemd user manager runs for the judge user and supports PrivatePIDs",
    "guest RAM is at least 24 GiB",
    "a writable stage volume is mounted with room for the staged .lake copies",
    "the guest has no network interface",
    "the baseline replay emits the pinned score twice with identical JSON",
)

# Git blob ids of the trusted files at PINNED_BASE_SHA (`git ls-tree -r <sha>`).
UPSTREAM_BLOBS: dict[str, str] = {
    "CommitGolf.lean": "ff4b6f4d5388b9f16924a986c80c24e282e71917",
    "CommitGolf/ArtifactEncoding.lean": "b22e68360600995a56a82b0412fb513e5bdbb1b4",
    "CommitGolf/Binding.lean": "36acc9684510a54276e7a960c49055bfbd9174b9",
    "CommitGolf/Hiding.lean": "1020fd15ed3a8a0df8cdeddb078661211103cbb4",
    "CommitGolf/Honest.lean": "51aac9dc5135a307fd8d731eded0d96b9232d6d3",
    "CommitGolf/Oracle.lean": "d911a7fd889be25958ef99ab53e9a41ca315340e",
    "CommitGolf/Parameters.lean": "7d8c628f1fcd82f1187bb13554dc5fb983b2f696",
    "CommitGolf/Programs.lean": "88482f2f0373c8e60b8bce0d47c45416a5a2dceb",
    "CommitGolf/Riscv.lean": "2b5d8a4c98e5842fb7fb10a1b593110ea8a93110",
    "CommitGolf/Scheme.lean": "01f237e58e01cf27836bee4daa61880c04c4d802",
    "CommitGolf/Statements.lean": "46f6d1e8cf0a1296423f1772535a83cf45e194d4",
    "CommitGolfTests.lean": "2c7c85437bd4ae963b55a6321ce60012ccdbf1c3",
    "lake-manifest.json": "2ccaa7c2d459af7ee728349e4e52231c17913e8d",
    "lakefile.lean": "d2fa564f0a716f01601935feeceb43eaf1329099",
    "lean-toolchain": "a6aff065db2882c535684f8c5bcd4f16e9a23915",
    "scripts/run.py": "5f180dddea0d5a124e20d1e62b6dc1b34c97568e",
    "scripts/setup.sh": "8b9ca469ccc927666fc06575a1ba2169aab56f7c",
    "verifier/Challenge.lean.in": "14a979c0cb0e104a811c7f87e79526fde110e121",
    "verifier/artifact.py": "44e9bed206e53cc835b133b3d0a83b299c5a5557",
    "verifier/check_submission.py": "f5c4c3a99890b6f6dd244bce63065d9be86466f5",
    "verifier/comparator.json": "3b0b5b2822e9cfc086048131e11b4866ab89f092",
    "verifier/fetch.py": "e4d5f298ea2c6decbdb152463ab692a9b89ac3a6",
    "verifier/linux_exec.py": "c1a9f95440f1aaf0e2598d7d09446b95ceea486c",
    "verifier/scoring.py": "76c31cc50f4b9d8c89caaec29c18524b6f636905",
    "verifier/setup_tools.sh": "9eed26b9642c56cf29828b3b0e917dbc1240056a",
    "verifier/tracks.py": "423e9f22473bba8013aa83adee30184f2b2cede9",
    "verifier/verify.py": "2ff24f028fc53324b25e8b01e4b8b13ac33eb4d1",
}
# Untracked names upstream itself creates in the two trusted directories.
UPSTREAM_GENERATED = frozenset(
    {"CommitGolf/Artifact.lean", "verifier/.tools", "verifier/.work", "verifier/__pycache__"}
)
CREDENTIAL_FILES = (
    "/srv/golf/.netrc",
    "/srv/golf/.git-credentials",
    "/srv/golf/.config/gh/hosts.yml",
    "/srv/golf/.config/yukon",
    "/srv/golf/.yukon",
    "/srv/golf/.bash_history",
    "/root/.netrc",
    "/root/.git-credentials",
    "/root/.config/gh/hosts.yml",
    "/root/.bash_history",
)
_TOKEN_NAME_RE = re.compile(r"\b(?:GITHUB_TOKEN|GH_TOKEN|YUKON_TOKEN)\b")
_URL_CREDENTIAL_RE = re.compile(r"https?://[^/\s]*@|extraheader", re.IGNORECASE)
_SHA_RE = re.compile(r"[0-9a-f]{40}")
_IMPORT_RE = re.compile(r"(?:public\s+)?(?:meta\s+)?import\s+(?:all\s+)?([^\s]+)")
_HEADER_WORD_RE = re.compile(r"(?:module|prelude)\b")
_COMMENT_EDGE_RE = re.compile(r"/-|-/")


class TargetError(ValueError):
    """The target itself cannot be inspected."""


# Everything build_report() raises for a target that it cannot read, e.g. a debugfs timeout.
CHECK_ERRORS = (TargetError, OSError, subprocess.SubprocessError)


@dataclass(frozen=True)
class Pins:
    """Expected values. Only tests replace the defaults."""

    base_sha: str = PINNED_BASE_SHA
    lean_toolchain: str = LEAN_TOOLCHAIN
    comparator_rev: str = COMPARATOR_REV
    landrun_rev: str = LANDRUN_REV
    wrapper_sha256: str = PINNED_WRAPPER_SHA256
    wrapper_uid: int = 0
    runtime_uid: int = 0
    blobs: dict[str, str] = field(default_factory=lambda: dict(UPSTREAM_BLOBS))


@dataclass(frozen=True)
class Entry:
    mode: int
    uid: int
    size: int


class Tree(ABC):
    """Read-only guest filesystem view. Absolute symlinks resolve inside the view."""

    def __init__(self) -> None:
        self._listings: dict[str, dict[str, Entry]] = {}

    @abstractmethod
    def _list_dirs(self, paths: Sequence[str]) -> dict[str, dict[str, Entry]]: ...

    @abstractmethod
    def _readlink(self, path: str) -> str: ...

    @abstractmethod
    def _read_files(self, paths: Sequence[str]) -> dict[str, bytes]: ...

    def _load(self, dirs: Iterable[str]) -> None:
        missing = sorted({path for path in dirs if path not in self._listings})
        if missing:
            found = self._list_dirs(missing)
            for path in missing:
                self._listings[path] = found.get(path, {})

    def _entry(self, parent: str, name: str) -> Entry | None:
        self._load((parent,))
        return self._listings[parent].get(name)

    def prefetch(self, paths: Iterable[str]) -> None:
        """List all parent directories one level at a time, so image reads stay batched."""
        split = [PurePosixPath(path).parts[1:-1] for path in paths]
        for depth in range(max((len(parts) for parts in split), default=0) + 1):
            wanted: set[str] = set()
            for parts in split:
                if len(parts) < depth:
                    continue
                path = "/" + "/".join(parts[:depth])
                if depth:
                    parent = "/" + "/".join(parts[: depth - 1])
                    entry = self._listings.get(parent, {}).get(parts[depth - 1])
                    if entry is None or not stat.S_ISDIR(entry.mode):
                        continue
                wanted.add(path)
            self._load(wanted)

    def resolve(self, path: str) -> tuple[str, Entry] | None:
        """Resolve every symlink. Returns None if the path is missing or loops."""
        pending = list(reversed(PurePosixPath(path).parts[1:]))
        done: list[str] = []
        entry = Entry(stat.S_IFDIR | 0o755, 0, 0)
        links = 0
        while pending:
            part = pending.pop()
            if part == ".":
                continue
            if part == "..":
                done = done[:-1]
                continue
            parent = "/" + "/".join(done)
            found = self._entry(parent, part)
            if found is None:
                return None
            if stat.S_ISLNK(found.mode):
                links += 1
                if links > 40:
                    return None
                target = self._readlink(str(PurePosixPath(parent, part)))
                if target.startswith("/"):
                    done = []
                pending.extend(reversed([p for p in target.split("/") if p]))
                continue
            if pending and not stat.S_ISDIR(found.mode):
                return None
            entry = found
            done.append(part)
        return "/" + "/".join(done), entry

    def is_dir(self, path: str) -> bool:
        found = self.resolve(path)
        return found is not None and stat.S_ISDIR(found[1].mode)

    def is_file(self, path: str) -> bool:
        found = self.resolve(path)
        return found is not None and stat.S_ISREG(found[1].mode) and found[1].size > 0

    def names(self, path: str) -> list[str]:
        found = self.resolve(path)
        if found is None or not stat.S_ISDIR(found[1].mode):
            return []
        self._load((found[0],))
        return sorted(self._listings[found[0]])

    def read_many(self, paths: Iterable[str]) -> dict[str, bytes]:
        """Read bounded regular files. Missing and oversized files are left out."""
        wanted: dict[str, str] = {}
        for path in paths:
            found = self.resolve(path)
            if (
                found is not None
                and stat.S_ISREG(found[1].mode)
                and found[1].size <= MAX_READ_BYTES
            ):
                wanted[path] = found[0]
        data = self._read_files(sorted(set(wanted.values()))) if wanted else {}
        return {path: data[real] for path, real in wanted.items() if real in data}

    def read(self, path: str) -> bytes | None:
        return self.read_many((path,)).get(path)

    def text(self, path: str) -> str | None:
        raw = self.read(path)
        return None if raw is None else raw.decode("utf-8", errors="replace")

    @abstractmethod
    def is_elf(self, path: str) -> bool:
        """True for an executable ELF file of any size."""

    def executable(self, path: str) -> str | None:
        """Resolved path of a regular file with an execute permission bit."""
        found = self.resolve(path)
        if found is None or not stat.S_ISREG(found[1].mode) or not found[1].mode & 0o111:
            return None
        return found[0]


class DirTree(Tree):
    def __init__(self, root: Path) -> None:
        super().__init__()
        self._root = root

    def _host(self, path: str) -> Path:
        return self._root / path.lstrip("/")

    def _list_dirs(self, paths: Sequence[str]) -> dict[str, dict[str, Entry]]:
        out: dict[str, dict[str, Entry]] = {}
        for path in paths:
            entries: dict[str, Entry] = {}
            try:
                with os.scandir(self._host(path)) as scan:
                    for item in scan:
                        info = item.stat(follow_symlinks=False)
                        entries[item.name] = Entry(info.st_mode, info.st_uid, info.st_size)
            except (FileNotFoundError, NotADirectoryError):
                continue
            except OSError as exc:
                raise TargetError(f"cannot list {path}: {exc.strerror}") from exc
            out[path] = entries
        return out

    def _readlink(self, path: str) -> str:
        return os.readlink(self._host(path))

    def _read_files(self, paths: Sequence[str]) -> dict[str, bytes]:
        out: dict[str, bytes] = {}
        for path in paths:
            try:
                out[path] = self._host(path).read_bytes()
            except OSError as exc:
                raise TargetError(f"cannot read {path}: {exc.strerror}") from exc
        return out

    def is_elf(self, path: str) -> bool:
        real = self.executable(path)
        if real is None:
            return False
        with self._host(real).open("rb") as handle:
            return handle.read(4) == b"\x7fELF"


class ImageTree(Tree):
    """ext4 image read through ``debugfs``, which opens images read-only by default."""

    def __init__(self, image: Path) -> None:
        super().__init__()
        tool = shutil.which("debugfs", path=os.environ.get("PATH", "") + ":/usr/sbin:/sbin")
        if tool is None:
            raise TargetError("reading an image needs debugfs (package e2fsprogs)")
        self._tool = tool
        self._image = image.resolve()
        with self._image.open("rb") as handle:
            handle.seek(1080)
            if handle.read(2) != b"\x53\xef":
                raise TargetError(f"not an ext4 image: {image}")
        if not self.names("/"):
            raise TargetError(f"debugfs cannot read the image: {image}")

    def _run(self, commands: Sequence[str]) -> str:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".debugfs") as script:
            script.write("".join(command + "\n" for command in commands))
            script.flush()
            done = subprocess.run(
                [self._tool, "-f", script.name, str(self._image)],
                capture_output=True,
                timeout=600,
                check=False,
                env={"PATH": os.environ.get("PATH", ""), "LC_ALL": "C.UTF-8", "PAGER": "cat"},
            )
        if done.returncode:
            raise TargetError("debugfs failed on the image")
        return done.stdout.decode("utf-8", errors="replace")

    @staticmethod
    def _quotable(path: str) -> bool:
        # NUL, other control characters and line separators would corrupt the command script.
        return path.isprintable() and '"' not in path and "\\" not in path

    def _list_dirs(self, paths: Sequence[str]) -> dict[str, dict[str, Entry]]:
        commands = {f'ls -p "{path}"': path for path in paths if self._quotable(path)}
        out: dict[str, dict[str, Entry]] = {}
        current: dict[str, Entry] = {}
        for line in self._run(list(commands)).splitlines():
            if line.startswith("debugfs: "):
                path = commands.get(line.removeprefix("debugfs: ").strip())
                current = {}
                if path is not None:
                    out[path] = current
                continue
            # /inode/mode/uid/gid/name/size/
            parts = line.split("/")
            if len(parts) != 8 or parts[5] in ("", ".", ".."):
                continue
            current[parts[5]] = Entry(int(parts[2], 8), int(parts[3]), int(parts[6] or 0))
        return out

    def _readlink(self, path: str) -> str:
        if not self._quotable(path):
            raise TargetError("unsupported symlink name in image")
        output = self._run([f'stat "{path}"'])
        match = re.search(r'^Fast link dest: "(.*)"$', output, re.MULTILINE)
        if match is not None:
            return match[1]
        _, _, target = self._run([f'cat "{path}"']).partition("\n")
        return target.strip("\n")

    def _read_files(self, paths: Sequence[str]) -> dict[str, bytes]:
        out: dict[str, bytes] = {}
        with tempfile.TemporaryDirectory(prefix="commit-golf-image-") as tmp:
            files = {path: Path(tmp, str(i)) for i, path in enumerate(paths)}
            self._run([f'dump "{p}" "{f}"' for p, f in files.items() if self._quotable(p)])
            for path, file in files.items():
                if file.is_file():
                    out[path] = file.read_bytes()
        return out

    def is_elf(self, path: str) -> bool:
        real = self.executable(path)
        if real is None or not self._quotable(real):
            return False
        # `cat` streams, so stop after the magic instead of extracting a large binary.
        with subprocess.Popen(
            [self._tool, "-R", f'cat "{real}"', str(self._image)],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        ) as proc:
            assert proc.stdout is not None
            magic = proc.stdout.read(4)
            proc.kill()
        return magic == b"\x7fELF"


type Status = Literal["pass", "fail", "skip"]


@dataclass(frozen=True)
class Check:
    name: str
    status: Status
    detail: str
    remediation: str | None = None
    missing: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        out: dict[str, object] = {"name": self.name, "status": self.status, "detail": self.detail}
        if self.status == "fail":
            out["remediation"] = self.remediation
        if self.missing:
            out["missing"] = list(self.missing[:MAX_LISTED])
            out["missing_total"] = len(self.missing)
        return out


def _verdict(
    name: str, problems: Sequence[str], ok_detail: str, remediation: str, *, noun: str = "problem"
) -> Check:
    if not problems:
        return Check(name, "pass", ok_detail)
    count = len(problems)
    detail = problems[0] if count == 1 else f"{count} {noun}s, first: {problems[0]}"
    return Check(name, "fail", detail, remediation, tuple(problems))


def git_head(tree: Tree, repo: str) -> str | None:
    """Commit id of a checkout, read without running git."""
    head = (tree.text(f"{repo}/.git/HEAD") or "").strip()
    if not head.startswith("ref: "):
        return head if _SHA_RE.fullmatch(head) else None
    ref = head.removeprefix("ref: ").strip()
    loose = (tree.text(f"{repo}/.git/{ref}") or "").strip()
    if _SHA_RE.fullmatch(loose):
        return loose
    for line in (tree.text(f"{repo}/.git/packed-refs") or "").splitlines():
        sha, _, name = line.partition(" ")
        if name == ref and _SHA_RE.fullmatch(sha):
            return sha
    return None


def parse_imports(source: str) -> tuple[str, ...]:
    """Modules named in a Lean file header, skipping comments."""
    pos, out = 0, list[str]()
    source = source.removeprefix("\ufeff")
    while pos < len(source):
        if source[pos].isspace():
            pos += 1
        elif source.startswith("--", pos):
            end = source.find("\n", pos)
            pos = len(source) if end < 0 else end
        elif source.startswith("/-", pos):
            depth, pos = 1, pos + 2
            while depth:
                edge = _COMMENT_EDGE_RE.search(source, pos)
                if edge is None:
                    return tuple(out)
                depth += 1 if edge[0] == "/-" else -1
                pos = edge.end()
        elif match := _HEADER_WORD_RE.match(source, pos):
            pos = match.end()
        elif match := _IMPORT_RE.match(source, pos):
            out.append(match[1].replace("«", "").replace("»", ""))
            pos = match.end()
        else:
            break
    return tuple(out)


def _check_pack() -> Check:
    problems: list[str] = []
    try:
        verify_yukon_commit_golf_pack(PACK_DIR, PACK_DIR / "lock.json")
        manifest = cast(
            dict[str, object], json.loads((PACK_DIR / "manifest.json").read_text(encoding="utf-8"))
        )
        if manifest.get("pinned_base_sha") != PINNED_BASE_SHA:
            problems.append("manifest.json pinned_base_sha differs from the adapter")
    except (YukonCommitGolfError, OSError, ValueError) as exc:
        problems.append(str(exc))
    return _verdict(
        "pack_lock",
        problems,
        f"manifest.json pins {PINNED_BASE_SHA}",
        "Restore problems/yukon-commit-golf/ from git.",
    )


def _check_head(tree: Tree, repo: str, pins: Pins) -> Check:
    head = git_head(tree, repo)
    problems = [] if head == pins.base_sha else [f"HEAD is {head or 'unreadable'}"]
    return _verdict(
        "base_sha",
        problems,
        f"HEAD is {pins.base_sha}",
        f"Use a full clone and run `git -C {repo} checkout --detach {pins.base_sha}`.",
    )


def _check_sources(tree: Tree, repo: str, pins: Pins) -> Check:
    data = tree.read_many(f"{repo}/{rel}" for rel in pins.blobs)
    problems: list[str] = []
    for rel, expected in sorted(pins.blobs.items()):
        raw = data.get(f"{repo}/{rel}")
        if raw is None:
            problems.append(f"{rel}: missing")
        elif hashlib.sha1(b"blob %d\0" % len(raw) + raw).hexdigest() != expected:
            problems.append(f"{rel}: content differs from the pinned commit")
    known = {part for rel in pins.blobs for part in (rel, *map(str, PurePosixPath(rel).parents))}
    known |= UPSTREAM_GENERATED | {"verifier/tests"}
    for folder in ("CommitGolf", "verifier"):
        problems += [
            f"{folder}/{name}: not in the pinned commit"
            for name in tree.names(f"{repo}/{folder}")
            if f"{folder}/{name}" not in known
        ]
    for track in list_tracks():
        problems += [
            f"{track.submission_dir}/{name}: missing"
            for name in ("Solution.lean", "claim.json", "programs.json")
            if not tree.is_file(f"{repo}/{track.submission_dir}/{name}")
        ]
    return _verdict(
        "trusted_sources",
        problems,
        f"{len(pins.blobs)} trusted files match and all 6 submission directories exist",
        f"Run `git -C {repo} checkout --force {pins.base_sha} -- .` and delete the extra files.",
        noun="file problem",
    )


def _toolchain_dir(elan: str, pins: Pins) -> str:
    return f"{elan}/toolchains/" + pins.lean_toolchain.replace("/", "--").replace(":", "---")


def _check_lean(tree: Tree, repo: str, elan: str, pins: Pins) -> Check:
    problems: list[str] = []
    declared = (tree.text(f"{repo}/lean-toolchain") or "").strip()
    if declared != pins.lean_toolchain:
        problems.append(f"lean-toolchain declares {declared or 'nothing'}")
    home = _toolchain_dir(elan, pins)
    header = tree.text(f"{home}/include/lean/version.h") or ""
    parts = [
        re.search(rf"#define LEAN_VERSION_{name} (\d+)", header)
        for name in ("MAJOR", "MINOR", "PATCH")
    ]
    found = ".".join(match[1] for match in parts if match)
    if found != pins.lean_toolchain.rpartition(":v")[2]:
        problems.append(f"{home}: installed Lean version is {found or 'missing'}")
    if header and not re.search(r"#define LEAN_VERSION_IS_RELEASE 1\b", header):
        problems.append(f"{home}: not a release build")
    for path in (f"{home}/bin/lean", f"{home}/bin/lake", f"{elan}/bin/lake"):
        if not tree.is_elf(path):
            problems.append(f"{path}: missing executable")
    return _verdict(
        "lean_toolchain",
        problems,
        f"{pins.lean_toolchain} is installed",
        f"As the judge user, run `elan toolchain install {pins.lean_toolchain}`.",
    )


def _tool_env(tree: Tree, repo: str) -> dict[str, str]:
    values: dict[str, str] = {}
    for line in (tree.text(f"{repo}/verifier/.tools/env.sh") or "").splitlines():
        if line.startswith("export ") and "=" in line:
            name, _, value = line.removeprefix("export ").partition("=")
            values[name] = value.strip().strip('"')
    return values


def _check_tool(
    tree: Tree, repo: str, name: str, rev: str, binaries: dict[str, str], toolchain: str | None
) -> Check:
    home = f"{repo}/verifier/.tools/{name}"
    problems: list[str] = []
    head = git_head(tree, home)
    if head != rev:
        problems.append(f"{home}: revision is {head or 'missing'}, expected {rev}")
    if toolchain is not None:
        declared = (tree.text(f"{home}/lean-toolchain") or "").strip()
        if declared != toolchain:
            problems.append(f"{home}: built for {declared or 'an unknown toolchain'}")
    env = _tool_env(tree, repo)
    for variable, rel in binaries.items():
        path = f"{home}/{rel}"
        if not tree.is_elf(path):
            problems.append(f"{path}: missing executable")
        if env.get(variable) != path:
            problems.append(f"verifier/.tools/env.sh: {variable} is not {path}")
    return _verdict(name, problems, f"built at {rev}", SETUP_COMMAND)


def _packages(tree: Tree, repo: str) -> dict[str, str]:
    """Lake package directory name to pinned revision."""
    try:
        manifest = json.loads(tree.read(f"{repo}/lake-manifest.json") or b"")
        return {
            str(item["name"]).replace("«", "").replace("»", ""): str(item["rev"])
            for item in manifest["packages"]
        }
    except (ValueError, KeyError, TypeError):
        return {}


def _check_packages(tree: Tree, repo: str, packages: dict[str, str]) -> Check:
    problems: list[str] = [] if packages else ["lake-manifest.json lists no readable packages"]
    for name, rev in sorted(packages.items()):
        head = git_head(tree, f"{repo}/.lake/packages/{name}")
        if head != rev:
            problems.append(f".lake/packages/{name}: revision is {head or 'missing'}, not {rev}")
    return _verdict(
        "lake_packages",
        problems,
        f"{len(packages)} packages are at their pinned revisions",
        SETUP_COMMAND,
        noun="package problem",
    )


def _check_oleans(tree: Tree, repo: str, elan: str, packages: dict[str, str], pins: Pins) -> Check:
    """Walk the import graph of the prebuilt targets and require every compiled module."""
    homes = [repo, *(f"{repo}/.lake/packages/{name}" for name in sorted(packages))]
    library = f"{_toolchain_dir(elan, pins)}/lib/lean"
    owner: dict[str, str] = {}
    for home in homes:
        for name in tree.names(home):
            if name.endswith(".lean"):
                owner.setdefault(name.removesuffix(".lean"), home)
            elif tree.is_dir(f"{home}/{name}") and not name.startswith("."):
                owner.setdefault(name, home)
    problems: list[str] = []
    seen = set(OLEAN_ROOTS)
    layer = sorted(seen)
    while layer:
        sources: dict[str, str] = {}
        compiled: dict[str, str] = {}
        for module in layer:
            top, rel = module.split(".", 1)[0], module.replace(".", "/")
            if top in TOOLCHAIN_LIBRARIES:
                compiled[module] = f"{library}/{rel}.olean"
            elif top in owner:
                sources[module] = f"{owner[top]}/{rel}.lean"
                compiled[module] = f"{owner[top]}/.lake/build/lib/lean/{rel}.olean"
            else:
                problems.append(f"{module}: no package provides it")
        tree.prefetch((*sources.values(), *compiled.values()))
        problems += [
            f"{module}: {path} is missing"
            for module, path in compiled.items()
            if not tree.is_file(path)
        ]
        data = tree.read_many(sources.values())
        following: set[str] = set()
        for module, path in sources.items():
            raw = data.get(path)
            if raw is None:
                problems.append(f"{module}: source {path} is missing")
                continue
            following.update(parse_imports(raw.decode("utf-8", errors="replace")))
        layer = sorted(following - seen)
        seen |= following
    return _verdict(
        "offline_olean_cache",
        sorted(problems),
        f"all {len(seen)} modules imported by {' and '.join(OLEAN_ROOTS)} are compiled",
        "With controlled egress, run `lake exe cache get` and then "
        "`lake build CommitGolf CommitGolfTests` in the checkout as the judge user.",
        noun="module problem",
    )


def _installed_version(status: str, package: str) -> str | None:
    """Upstream major version of a fully installed package in a dpkg status file."""
    for stanza in re.split(r"\n[ \t]*\n", status):
        if (
            re.search(rf"^Package: {re.escape(package)}[ \t]*$", stanza, re.MULTILINE)
            and re.search(r"^Status: \S+ ok installed[ \t]*$", stanza, re.MULTILINE)
            and (version := re.search(r"^Version: (?:\d+:)?(\d+)", stanza, re.MULTILINE))
        ):
            return version[1]
    return None


def _check_guest(tree: Tree, repo: str, pins: Pins) -> list[Check]:
    accounts = [line.split(":") for line in (tree.text("/etc/passwd") or "").splitlines()]
    golf = next((row for row in accounts if len(row) == 7 and row[0] == "golf"), None)
    user: list[str] = []
    if golf is None:
        user.append("/etc/passwd has no golf user")
    else:
        if golf[2] != str(GUEST_UID):
            user.append(f"golf has uid {golf[2]}, but the guest agent runs as uid {GUEST_UID}")
        if golf[5] != "/srv/golf":
            user.append(f"golf has home {golf[5]}")

    wrapper: list[str] = []
    found = tree.resolve(GUEST_WRAPPER)
    raw = tree.read(GUEST_WRAPPER)
    if found is None or raw is None:
        wrapper.append(f"{GUEST_WRAPPER}: missing")
    else:
        if hashlib.sha256(raw).hexdigest() != pins.wrapper_sha256:
            wrapper.append(f"{GUEST_WRAPPER}: SHA-256 differs from lock.json")
        if stat.S_IMODE(found[1].mode) != 0o555 or found[1].uid != pins.wrapper_uid:
            wrapper.append(f"{GUEST_WRAPPER}: must have mode 0555 and be owned by root")

    system: list[str] = []
    version = _installed_version(tree.text("/var/lib/dpkg/status") or "", "systemd")
    if version is None or int(version) < MIN_SYSTEMD:
        system.append(f"systemd is {version or 'not installed'}, need {MIN_SYSTEMD}")
    python = tree.resolve("/usr/bin/python3")
    minor = re.search(r"/python3\.(\d+)$", python[0]) if python else None
    if minor is None or int(minor[1]) < MIN_PYTHON_MINOR:
        system.append(f"/usr/bin/python3 is not Python 3.{MIN_PYTHON_MINOR} or newer")
    elif not tree.is_file("/usr/bin/python3") or tree.executable("/usr/bin/python3") is None:
        system.append("/usr/bin/python3 is empty or not executable")

    runtime: list[str] = []
    for path, source, needs_exec in RUNTIME_FILES:
        found, raw = tree.resolve(path), tree.read(path)
        if found is None or raw is None:
            runtime.append(f"{path}: missing, so the cluster cannot boot this image")
        elif raw != source.read_bytes():
            runtime.append(f"{path}: content differs from scripts/{source.relative_to(SCRIPTS)}")
        elif found[1].uid != pins.runtime_uid or found[1].mode & 0o022:
            runtime.append(f"{path}: must be owned by root and writable only by root")
        elif needs_exec and tree.executable(path) is None:
            runtime.append(f"{path}: not executable, so the cluster cannot boot this image")
    if not tree.is_dir("/work"):
        runtime.append("/work: missing mount point for the work disk")

    secrets = [f"{path}: remove" for path in CREDENTIAL_FILES if tree.resolve(path) is not None]
    for path in ("/etc/environment", "/srv/golf/.profile", "/srv/golf/.bashrc"):
        if _TOKEN_NAME_RE.search(tree.text(path) or ""):
            secrets.append(f"{path}: sets a GitHub or Yukon token")
    if _URL_CREDENTIAL_RE.search(tree.text(f"{repo}/.git/config") or ""):
        secrets.append(f"{repo}/.git/config: contains credentials")

    stage = [] if tree.is_dir(DEFAULT_STAGE_ROOT) else [f"{DEFAULT_STAGE_ROOT}: missing"]
    return [
        _verdict(
            "judge_user",
            user,
            f"golf has uid {GUEST_UID} and home /srv/golf",
            f"`useradd --uid {GUEST_UID} --create-home --home-dir /srv/golf golf`.",
        ),
        _verdict(
            "stage_mountpoint",
            stage,
            f"{DEFAULT_STAGE_ROOT} exists",
            f"`install -d -o golf -g golf {DEFAULT_STAGE_ROOT}`.",
        ),
        _verdict(
            "locked_wrapper",
            wrapper,
            "the verifier wrapper matches lock.json",
            "`install -D -o root -g root -m 0555 problems/yukon-commit-golf/verify_wrapper.py "
            f"<rootfs>{GUEST_WRAPPER}`.",
        ),
        _verdict(
            "guest_system",
            system,
            f"systemd {version or ''} and Python are present",
            "Bake from Ubuntu 26.04 with systemd >= 257 and Python >= 3.12.",
        ),
        _verdict(
            "guest_runtime",
            runtime,
            "the guest init, vsock agent and guest environment match this checkout",
            "Install the files from this checkout (ROOTFS_BAKE.md section 2, step 7).",
        ),
        _verdict(
            "no_credentials",
            secrets,
            "no known credential files",
            "Delete these files or entries, then bake the image again (section 2, step 6).",
        ),
    ]


def check_tree(
    tree: Tree, *, repo: str, elan: str, guest: bool, pins: Pins | None = None
) -> list[Check]:
    """Run every static check in a fixed order."""
    pins = pins or Pins()
    checks = [_check_pack()]
    if not tree.is_dir(repo):
        checks.append(
            Check(
                "checkout",
                "fail",
                f"{repo}: missing",
                "Clone the upstream repository there (ROOTFS_BAKE.md section 2, step 3).",
            )
        )
    else:
        packages = _packages(tree, repo)
        checks += [
            Check("checkout", "pass", f"{repo} exists"),
            _check_head(tree, repo, pins),
            _check_sources(tree, repo, pins),
            _check_lean(tree, repo, elan, pins),
            _check_tool(
                tree,
                repo,
                "comparator",
                pins.comparator_rev,
                {
                    "COMPARATOR_BIN": ".lake/build/bin/comparator",
                    "COMPARATOR_LEAN4EXPORT": (
                        ".lake/packages/lean4export/.lake/build/bin/lean4export"
                    ),
                },
                pins.lean_toolchain,
            ),
            _check_tool(
                tree, repo, "landrun", pins.landrun_rev, {"COMPARATOR_LANDRUN": "landrun"}, None
            ),
            _check_packages(tree, repo, packages),
            _check_oleans(tree, repo, elan, packages, pins),
        ]
    if guest:
        checks += _check_guest(tree, repo, pins)
    else:
        checks.append(Check("guest_layout", "skip", "only applies to a rootfs"))
    return checks


def build_report(
    target: Path,
    *,
    elan_home: Path | None = None,
    expected_image_sha256: str | None = None,
    pins: Pins | None = None,
) -> dict[str, object]:
    """Inspect a checkout, mounted rootfs or ext4 image and return the JSON report."""
    resolved = target.resolve()
    image_check: list[Check] = []
    if resolved.is_file():
        kind, guest, tree = "rootfs_image", True, cast(Tree, ImageTree(resolved))
        if expected_image_sha256 is not None:
            with resolved.open("rb") as handle:
                actual = hashlib.file_digest(handle, "sha256").hexdigest()
            image_check.append(
                _verdict(
                    "image_sha256",
                    [] if actual == expected_image_sha256 else [f"image SHA-256 is {actual}"],
                    actual,
                    "Use the recorded image, or record the new digest after review.",
                )
            )
    elif resolved.is_dir():
        guest = not (resolved / "lean-toolchain").exists() and (
            (resolved / "srv").is_dir() or (resolved / "etc").is_dir()
        )
        kind = "rootfs_directory" if guest else "checkout"
        tree = DirTree(resolved if guest else Path("/"))
    else:
        raise TargetError(f"no such file or directory: {target}")
    if expected_image_sha256 is not None and kind != "rootfs_image":
        raise TargetError("--expected-image-sha256 needs an image file")
    if guest:
        repo, elan = DEFAULT_BAKED_REPO, GUEST_ELAN_HOME
    else:
        home = elan_home or Path(os.environ.get("ELAN_HOME") or Path.home() / ".elan")
        repo, elan = str(resolved), str(home.absolute())
    checks = image_check + check_tree(tree, repo=repo, elan=elan, guest=guest, pins=pins)
    failed = [check for check in checks if check.status == "fail"]
    return {
        "kind": REPORT_KIND,
        "target": str(target),
        "target_kind": kind,
        "pinned_base_sha": (pins or Pins()).base_sha,
        "ready": not failed,
        "checks": [check.to_dict() for check in checks],
        "remediation": [f"{check.name}: {check.remediation}" for check in failed],
        "not_checked": list(NOT_CHECKED),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check a commit.golf checkout or guest rootfs offline."
    )
    parser.add_argument("target", type=Path, help="Checkout, mounted rootfs or ext4 image")
    parser.add_argument(
        "--elan-home", type=Path, help="elan home for a checkout (default: $ELAN_HOME or ~/.elan)"
    )
    parser.add_argument("--expected-image-sha256", help="Require this digest of an image file")
    args = parser.parse_args(argv)
    try:
        report = build_report(
            args.target,
            elan_home=args.elan_home,
            expected_image_sha256=args.expected_image_sha256,
        )
    except CHECK_ERRORS as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 2
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
