"""Export raw pinned FlashProve blobs, never checkout filters or working files.

Requires Git 2.30+ with rev-parse --end-of-options and a trusted same-UID source.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import stat
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass, replace
from functools import partial
from pathlib import Path

from swarmlab.contracts.fp2 import BASE_SHA
from swarmlab.contracts.fp2 import TREES as FP2_TREES
from swarmlab.sandbox import _bounded as bounds

REF = "research/performance/real/results/differential-final"
SCRIPT = "scripts/verify_cpu_hotpath.py"
TREES = ("blocks", "verifier", "prover", "examples", "scales", "problems")
FIXTURES = (
    f"{REF}/results.json",
    *(
        f"{REF}/{case}-stock.stdout"
        for case in (
            "honest",
            "key-middle",
            "leaf-middle",
            "policy-invalid",
            "proof-middle",
            "proof-truncated",
            "reply-token",
            "request-token",
            "wrong-id",
        )
    ),
)
INCLUDE = (*(f"{tree}/**" for tree in TREES), SCRIPT, "research/results.yaml", *FIXTURES)
EXCLUDE = (
    "lean/",
    ".git/",
    "build/",
    "bin/",
    "__pycache__/",
    "*.o",
    "*.a",
    "*.so",
    "*.pyc",
    "cp_verify",
)
REQUIRED = (
    SCRIPT,
    "verifier/build.sh",
    "verifier/src/cp_verify.cpp",
    "prover/hiding/token_plan.h",
    "examples/rejected-proofs/altered_copies.tsv",
    "examples/rejected-proofs/try_altered_copies.py",
    *FIXTURES,
    *(
        f"examples/{case}/{name}"
        for case in (
            "accepted-proof",
            "accepted-proof-clipped-gap",
            "full-size",
            "full-size-clipped-gap",
        )
        for name in (
            "SHA256SUMS",
            "example.proof",
            "example.req",
            "example.y",
            "ID.txt",
            "config/policy.txt",
            "config/KL.bin",
            "config/layout.txt",
            "ivk/key.bin",
            "ivk/leaf/0.bin",
        )
    ),
)


CPU = "fp2-cpu-mirror"
FORMAL = "fp2-formal-mirror"
CPU_FILES = tuple(
    [
        "FILES",
        "proved/FV/Lower/Note.lean",
        "proved/FV/Lower/Twin.lean",
        "proved/FV/Exe/Lower.lean",
        "proved/FV/Sources.lean",
        "VERSION",
        "SUMS",
        "build.sh",
        "check.py",
        "batches.py",
        "kit.py",
        "own.py",
        "pack.py",
        "start.py",
        "fp",
        "rust-toolchain.toml",
    ]
) + tuple(
    "proved/" + f
    for f in [
        "build.sh",
        "flags",
        "pins",
        "alike.sh",
        "alike.awk",
        "names.txt",
        "names.awk",
        "unpack.sh",
        "programs.sums",
    ]
)
CPU_TREES = tuple(
    [
        "verifier",
        "client",
        "cpu",
        "plan",
        "statement",
        "functions",
        "reference",
        "examples",
        "tests",
        "third_party",
        "scripts",
        "prover",
        "proved/src",
        "proved/fast",
        "proved/bin",
        "proved/tests",
        "proved/web",
        "proved/stored",
    ]
)
CPU_INCLUDE = (*CPU_FILES, *(tree + "/**" for tree in CPU_TREES))
CPU_EXCLUDE = (
    *EXCLUDE,
    "lean-spec/",
    "readable/",
    "proved/FV/Proof/",
    "proved/FV/Gen/",
    "proved/FV/Op/",
    "proved/FV/Sound/",
    "out/",
    "target/",
)


class FlashProveMirrorError(ValueError):
    """The requested CPU pack could not be staged or verified."""


@dataclass(frozen=True)
class MirrorBudget:
    max_total_bytes: int = 128 << 20
    max_file_count: int = 5000
    max_stage_seconds: float = 10.0
    forbidden_prefixes: tuple[str, ...] = ("lean/",)

    profile: str = "legacy"

    def __post_init__(self) -> None:
        if self.profile not in ("legacy", CPU, FORMAL):
            raise FlashProveMirrorError("unknown mirror profile")
        if (type(self.max_file_count) is int and self.max_file_count > bounds.MAX_ENTRIES) or (
            type(self.max_total_bytes) is int and self.max_total_bytes > bounds.MAX_PIPE_BYTES
        ):
            raise FlashProveMirrorError("mirror budget exceeds maximum")
        for limit in (self.max_file_count, self.max_total_bytes):
            if type(limit) is not int or limit <= 0:
                raise FlashProveMirrorError("expected positive integer budget")
        seconds = self.max_stage_seconds
        if type(seconds) not in (int, float) or not 0 < seconds <= bounds.MAX_TIMEOUT_S:
            raise FlashProveMirrorError("invalid staging deadline")
        if type(self.forbidden_prefixes) is not tuple or any(
            type(p) is not str
            or "\\" in p
            or "\0" in p
            or any(part in ("", ".", "..") for part in p.removesuffix("/").split("/"))
            for p in self.forbidden_prefixes
        ):
            raise FlashProveMirrorError("invalid forbidden prefixes")

    def check(self, count: int, size: int, elapsed: float) -> None:
        if not (
            type(count) is int
            and type(size) is int
            and type(elapsed) in (int, float)
            and 0 <= count <= self.max_file_count
            and 0 <= size <= self.max_total_bytes
            and 0 <= elapsed <= self.max_stage_seconds < math.inf
        ):
            raise FlashProveMirrorError("staging budget exceeded")


@dataclass(frozen=True)
class MirrorManifest:
    base_sha: str
    file_count: int
    total_bytes: int
    tree_sha256: str
    stage_seconds: float
    included: tuple[str, ...]
    excluded: tuple[str, ...]

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, separators=(",", ":"), allow_nan=False)


def fp2_budget(profile: str) -> MirrorBudget:
    if profile == FORMAL:
        return MirrorBudget(256 << 20, 15000, 60, (), profile)
    if profile == CPU:
        return MirrorBudget(max_stage_seconds=5, profile=profile)
    raise FlashProveMirrorError("expected FP2 profile")


def _allowed(name: str, directory: bool, budget: MirrorBudget) -> bool:
    parts = name.split("/")
    if "\\" in name or any(p in ("", ".", "..", ".git") for p in parts):
        raise FlashProveMirrorError(f"unsafe path {name!r}")
    if budget.profile == CPU and parts[0] in ("lean", "lean-spec", "readable"):
        return False
    if any(
        name == p.rstrip("/") or name.startswith(p.rstrip("/") + "/")
        for p in budget.forbidden_prefixes
    ):
        raise FlashProveMirrorError(f"forbidden path {name}")
    if budget.profile == FORMAL:
        return not (name == "readable/Sets" or name.startswith("readable/Sets/"))
    if budget.profile == CPU:
        if any(
            part in ("build", "out", "target", "__pycache__")
            or (part == "bin" and parts[: i + 1] != ["proved", "bin"])
            or part.endswith((".o", ".a", ".so", ".pyc"))
            for i, part in enumerate(parts)
        ):
            return False
        return (
            (directory and any(f.startswith(name + "/") for f in CPU_FILES))
            or name in CPU_FILES
            or any(name == tree or name.startswith(tree + "/") for tree in CPU_TREES)
        )
    if any(
        p + "/" in EXCLUDE
        or p in EXCLUDE
        or any(rule.startswith("*") and p.endswith(rule[1:]) for rule in EXCLUDE)
        for p in parts
    ):
        return False
    if parts[0] in TREES:
        return directory or len(parts) > 1
    return any(p.startswith(name + "/") for p in INCLUDE) if directory else name in INCLUDE


def _pin(sha: object) -> None:
    if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{40}(?:[0-9a-f]{24})?", sha):
        raise FlashProveMirrorError("expected full commit SHA")


def _file_digest(path: Path, info: os.stat_result, root: Path) -> str:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    with os.fdopen(bounds.open_file(path, flags, root=root), "rb", buffering=0) as stream:
        opened = os.fstat(stream.fileno())
        if (
            not stat.S_ISREG(opened.st_mode)
            or opened.st_nlink != 1
            or opened.st_size != info.st_size
            or opened.st_mode != info.st_mode
            or not os.path.samestat(info, opened)
        ):
            raise FlashProveMirrorError("file changed during audit")
        digest = hashlib.sha256()
        remaining = info.st_size
        while remaining:
            chunk = stream.read(min(remaining, 256 << 10))
            if not chunk:
                raise FlashProveMirrorError("short audit read")
            digest.update(chunk)
            remaining -= len(chunk)
        if stream.read(1) != b"":
            raise FlashProveMirrorError("file grew during audit")
        return digest.hexdigest()


def _audit(root: Path, sha: str, budget: MirrorBudget, start: float) -> MirrorManifest:
    records: dict[str, tuple[int, str]] = {}
    total = 0
    pending = [root]
    while pending:
        parent = pending.pop()
        mode = parent.lstat().st_mode
        if not stat.S_ISDIR(mode) or stat.S_IMODE(mode) != 0o755:
            raise FlashProveMirrorError("unsafe directory mode")
        for path in bounds.entries(parent, root=root):
            name = path.relative_to(root).as_posix()
            info = path.lstat()
            directory = stat.S_ISDIR(info.st_mode)
            if not _allowed(name, directory, budget):
                raise FlashProveMirrorError(f"excluded path {name}")
            if directory:
                if not any(bounds.entries(path, root=root)):
                    raise FlashProveMirrorError("empty directory")
                pending.append(path)
                continue
            mode = stat.S_IMODE(info.st_mode)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or mode not in (0o644, 0o755):
                raise FlashProveMirrorError(f"unsafe entry {name}")
            total += info.st_size
            budget.check(len(records) + 1, total, time.monotonic() - start)
            records[name] = (mode, _file_digest(path, info, root))
    missing = set(REQUIRED) - records.keys()
    include, exclude = INCLUDE, EXCLUDE
    if budget.profile != "legacy":
        include, exclude = (
            (CPU_INCLUDE, CPU_EXCLUDE)
            if budget.profile == CPU
            else (("**",), (".git/", "readable/Sets/"))
        )
        missing = set(CPU_FILES) - records.keys()
        trees = CPU_TREES + (
            ("lean", "lean-spec", "readable", "proved/FV/Gen") if budget.profile == FORMAL else ()
        )
        # Older bases may predate scripts/. Include it when available, never invent it.
        missing.update(
            t for t in trees if t != "scripts" and not any(n.startswith(t + "/") for n in records)
        )
        if "FILES" in records:
            seen: set[str] = set()
            for line in bounds.read(root / "FILES", root=root).decode().splitlines():
                checksum, _, filename = line.partition("  ")
                if not filename or filename in seen or not re.fullmatch("[0-9a-f]{64}", checksum):
                    raise FlashProveMirrorError("invalid FILES entry")
                seen.add(filename)
                if _allowed(filename, False, budget) and (
                    filename not in records or records[filename][1] != checksum
                ):
                    raise FlashProveMirrorError(f"FILES mismatch: {filename}")
            if not set(CPU_FILES).difference({"FILES"}).issubset(seen):
                raise FlashProveMirrorError("FILES missing required entries")
        if missing:
            raise FlashProveMirrorError(f"missing FP2 inputs: {sorted(missing)}")
    elif (
        missing
        or not any(re.fullmatch("prover/[^/]+/plan_rounds[.]h", p) for p in records)
        or not any(
            p.startswith("blocks/") and p.endswith(".h") and "/tests/" not in p for p in records
        )
    ):
        raise FlashProveMirrorError(f"missing verifier inputs or headers: {sorted(missing)}")
    digest = hashlib.sha256(
        json.dumps(records, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    if sha == BASE_SHA and budget.profile != "legacy" and digest != FP2_TREES[budget.profile]:
        raise FlashProveMirrorError("pinned FP2 mirror digest mismatch")
    elapsed = time.monotonic() - start
    budget.check(len(records), total, elapsed)
    return MirrorManifest(
        sha,
        len(records),
        total,
        digest,
        elapsed,
        include,
        tuple(sorted(set(exclude + budget.forbidden_prefixes))),
    )


def verify_narrow_mirror(
    root: Path, manifest: MirrorManifest, *, base_sha: str, budget: MirrorBudget = MirrorBudget()
) -> None:
    """Audit a quiescent directory against an externally trusted receipt and pin."""
    _pin(base_sha)
    budget.check(manifest.file_count, manifest.total_bytes, manifest.stage_seconds)
    try:
        actual = _audit(root, base_sha, budget, time.monotonic())
    except FlashProveMirrorError:
        raise
    except (OSError, ValueError) as exc:
        raise FlashProveMirrorError("mirror read failed") from exc

    if replace(actual, stage_seconds=manifest.stage_seconds) != manifest:
        raise FlashProveMirrorError("manifest mismatch")


_DEFAULT_RUN = subprocess.run


def build_narrow_mirror(
    repo: Path, destination: Path, *, base_sha: str, budget: MirrorBudget = MirrorBudget()
) -> MirrorManifest:
    """Publish into an absent destination under a trusted, exclusive parent."""
    start = time.monotonic()
    _pin(base_sha)
    budget.check(0, 0, 0)

    def git(*args: str, data: bytes = b"") -> bytes:
        remaining = budget.max_stage_seconds - (time.monotonic() - start)
        if remaining <= 0:
            raise FlashProveMirrorError("staging deadline exceeded")
        # Respect injected Git runners; bound the native subprocess implementation.
        runner = subprocess.run
        if runner is _DEFAULT_RUN:
            limit = (
                budget.max_total_bytes + budget.max_file_count * 128
                if args[:2] == ("cat-file", "--batch")
                else bounds.MAX_PIPE_BYTES
            )
            runner = partial(bounds.run, max_pipe_bytes=limit)
        return runner(
            ["git", "--no-replace-objects", *args],
            cwd=repo,
            env={
                "PATH": os.environ.get("PATH", os.defpath),
                "GIT_CONFIG_NOSYSTEM": "1",
                "GIT_CONFIG_GLOBAL": os.devnull,
            },
            input=data,
            capture_output=True,
            check=True,
            timeout=remaining,
        ).stdout

    reserved = False
    try:
        if (
            destination.exists()
            or destination.is_symlink()
            or git("rev-parse", "--verify", "--quiet", "--end-of-options", f"{base_sha}^{{commit}}")
            != base_sha.encode() + b"\n"
        ):
            raise FlashProveMirrorError("expected absent destination and pinned commit")
        listing = git(
            "ls-tree",
            "-rlz",
            "--full-tree",
            base_sha,
            "--",
            *(
                (*TREES, "scripts", "research/results.yaml", REF)
                if budget.profile == "legacy"
                else ()
            ),
        )
        entries: list[tuple[str, bytes, int, int]] = []
        total = 0
        for row in listing.split(b"\0"):
            if not row:
                continue
            meta, raw = row.split(b"\t", 1)
            name = raw.decode()
            mode, kind, oid, size = meta.split()
            if kind != b"blob" or mode not in (b"100644", b"100755"):
                raise FlashProveMirrorError(f"link or invalid mode: {name}")
            if not _allowed(name, False, budget):
                continue
            total += int(size)
            entries.append((name, oid, int(mode, 8) & 0o777, int(size)))
            budget.check(len(entries), total, time.monotonic() - start)
        blobs = git("cat-file", "--batch", data=b"".join(e[1] + b"\n" for e in entries))
        offset = 0
        with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
            root = Path(tmp) / "pack"
            root.mkdir(mode=0o755)
            root.chmod(0o755)
            directories = {root}
            for name, oid, permissions, length in entries:
                header = oid + b" blob " + str(length).encode() + b"\n"
                if not blobs.startswith(header, offset):
                    raise FlashProveMirrorError("invalid blob header")
                offset += len(header)
                end = offset + length
                if blobs[end : end + 1] != b"\n":
                    raise FlashProveMirrorError("short blob")
                path = root / name
                parent = root
                for part in name.split("/")[:-1]:
                    parent /= part
                    if parent not in directories:
                        parent.mkdir(mode=0o755)
                        parent.chmod(0o755)
                        directories.add(parent)
                bounds.publish(path, blobs[offset:end], permissions, root=root)
                offset = end + 1
                budget.check(len(entries), total, time.monotonic() - start)
            receipt = _audit(root, base_sha, budget, start)
            # Reserve exclusively so a late-arriving empty directory isn't replaced.
            destination.mkdir(mode=0o700)
            reserved = True
            root.rename(destination)
        elapsed = time.monotonic() - start
        budget.check(receipt.file_count, receipt.total_bytes, elapsed)
        receipt = replace(receipt, stage_seconds=elapsed)
        reserved = False
        return receipt
    except FlashProveMirrorError:
        raise
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        if isinstance(exc, subprocess.CalledProcessError):
            stderr = exc.stderr or b""
            if any(
                stderr.startswith(prefix) or b"\n" + prefix in stderr
                for prefix in (
                    b"fatal: detected dubious ownership in repository at ",
                    b"fatal: unsafe repository ",
                )
            ):
                raise FlashProveMirrorError(
                    "Git refused the source (dubious ownership); use a trusted clone "
                    "owned by the same UID as the mirror process"
                ) from exc
            if exc.returncode == 1 and "--end-of-options" in exc.cmd:
                raise FlashProveMirrorError(
                    "pinned commit not found in source "
                    "(or Git < 2.30 lacks `rev-parse --end-of-options`)"
                ) from exc
        raise FlashProveMirrorError("git export failed or exceeded deadline") from exc
    finally:
        if reserved:
            try:
                shutil.rmtree(destination)
            except OSError as exc:
                raise FlashProveMirrorError("failed to remove incomplete mirror") from exc
