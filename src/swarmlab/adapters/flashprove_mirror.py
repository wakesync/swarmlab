"""Export raw pinned FlashProve blobs, never checkout filters or working files."""

from __future__ import annotations

import hashlib
import json
import math
import re
import stat
import subprocess
import tempfile
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from ._flashprove_verifier import parse_verifier_stdout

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


class FlashProveMirrorError(ValueError):
    """The requested CPU pack could not be staged or verified."""


@dataclass(frozen=True)
class MirrorBudget:
    max_total_bytes: int = 128 << 20
    max_file_count: int = 5000
    max_stage_seconds: float = 10.0
    forbidden_prefixes: tuple[str, ...] = ("lean/",)

    def check(self, count: int, size: int, elapsed: float) -> None:
        if not (
            0 <= count <= self.max_file_count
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


def _allowed(name: str, directory: bool, budget: MirrorBudget) -> bool:
    parts = name.split("/")
    if "\\" in name or any(p in ("", ".", "..", ".git") for p in parts):
        raise FlashProveMirrorError(f"unsafe path {name!r}")
    if any(
        name == p.rstrip("/") or name.startswith(p.rstrip("/") + "/")
        for p in budget.forbidden_prefixes
    ):
        raise FlashProveMirrorError(f"forbidden path {name}")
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


def _pin(sha: str) -> None:
    if not re.fullmatch("[0-9a-f]{40}", sha):
        raise FlashProveMirrorError("expected full commit SHA")


def _audit(root: Path, sha: str, budget: MirrorBudget, start: float) -> MirrorManifest:
    if root.is_symlink() or not root.is_dir():
        raise FlashProveMirrorError("invalid mirror root")
    records: dict[str, tuple[int, str]] = {}
    total = 0
    pending = [root]
    while pending:
        for path in pending.pop().iterdir():
            name = path.relative_to(root).as_posix()
            info = path.lstat()
            directory = stat.S_ISDIR(info.st_mode)
            if not _allowed(name, directory, budget):
                raise FlashProveMirrorError(f"excluded path {name}")
            if directory:
                if not any(path.iterdir()):
                    raise FlashProveMirrorError("empty directory")
                pending.append(path)
                continue
            mode = stat.S_IMODE(info.st_mode)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or mode not in (0o644, 0o755):
                raise FlashProveMirrorError(f"unsafe entry {name}")
            total += info.st_size
            budget.check(len(records) + 1, total, time.monotonic() - start)
            with path.open("rb") as stream:
                records[name] = (mode, hashlib.file_digest(stream, "sha256").hexdigest())
    missing = set(REQUIRED) - records.keys()
    if (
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
    elapsed = time.monotonic() - start
    budget.check(len(records), total, elapsed)
    return MirrorManifest(
        sha,
        len(records),
        total,
        digest,
        elapsed,
        INCLUDE,
        tuple(sorted(set(EXCLUDE + budget.forbidden_prefixes))),
    )


def verify_narrow_mirror(
    root: Path, manifest: MirrorManifest, *, base_sha: str, budget: MirrorBudget = MirrorBudget()
) -> None:
    """Audit a quiescent directory against an externally trusted receipt and pin."""
    _pin(base_sha)
    budget.check(manifest.file_count, manifest.total_bytes, manifest.stage_seconds)
    try:
        actual = _audit(root, base_sha, budget, time.monotonic())
    except OSError as exc:
        raise FlashProveMirrorError("mirror read failed") from exc

    if replace(actual, stage_seconds=manifest.stage_seconds) != manifest:
        raise FlashProveMirrorError("manifest mismatch")


def build_narrow_mirror(
    repo: Path, destination: Path, *, base_sha: str, budget: MirrorBudget = MirrorBudget()
) -> MirrorManifest:
    """Publish into an absent destination under a trusted, exclusive parent."""
    start = time.monotonic()
    _pin(base_sha)
    budget.check(0, 0, 0)

    def git(*args: str, data: bytes = b"") -> bytes:
        return subprocess.run(
            ["git", "--no-replace-objects", *args],
            cwd=repo,
            input=data,
            capture_output=True,
            check=True,
            timeout=budget.max_stage_seconds - (time.monotonic() - start),
        ).stdout

    try:
        if (
            destination.exists()
            or destination.is_symlink()
            or git("cat-file", "-t", base_sha) != b"commit\n"
        ):
            raise FlashProveMirrorError("expected absent destination and pinned commit")
        listing = git(
            "ls-tree",
            "-rlz",
            "--full-tree",
            base_sha,
            "--",
            *TREES,
            "scripts",
            "research/results.yaml",
            REF,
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
            root.mkdir()
            for name, oid, permissions, length in entries:
                header = oid + b" blob " + str(length).encode() + b"\n"
                if not blobs.startswith(header, offset):
                    raise FlashProveMirrorError("invalid blob header")
                offset += len(header)
                end = offset + length
                if blobs[end : end + 1] != b"\n":
                    raise FlashProveMirrorError("short blob")
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("xb") as output:
                    output.write(memoryview(blobs)[offset:end])
                path.chmod(permissions)
                offset = end + 1
                budget.check(len(entries), total, time.monotonic() - start)
            receipt = _audit(root, base_sha, budget, start)
            root.rename(destination)
            return receipt
    except (OSError, subprocess.SubprocessError, UnicodeError) as exc:
        raise FlashProveMirrorError("git export failed or exceeded deadline") from exc


def normalize_metrics(stdout: bytes, counters: Mapping[str, int]) -> dict[str, int | float]:
    """Validate upstream stdout first. Sidecar counts are diagnostics, not evidence."""
    result = {"verify_wall_s": parse_verifier_stdout(stdout)["verify_wall_s"]}
    for key, value in sorted(counters.items()):
        if key not in ("instructions", "ops") or type(value) is not int or value < 0:
            raise FlashProveMirrorError("invalid proxy counter")
        result["proxy_" + key] = value
    return result
