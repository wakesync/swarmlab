"""Private recovery artifacts. Unlike DVR bundles these must not be published publicly."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from .artifacts import canonical_gzip, decode_gzip, write_atomic
from .limits import read_artifact

PRIVATE_MARKER = ".private-checkpoint-v1"
PATCH_BYTES = 1 << 20


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class RecoveryFiles:
    """Walk from the filesystem anchor using no-follow directory handles."""

    def __init__(self, root: Path) -> None:
        absolute = root.absolute()
        if ".." in absolute.parts:
            raise ValueError("invalid recovery directory")
        self.anchor = Path(absolute.anchor)
        self.relative = absolute.relative_to(self.anchor)

    def read(self, relative: Path, limit: int) -> bytes:
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("invalid recovery path")
        return read_artifact(self.anchor, self.relative / relative, limit)

    def write(self, relative: Path, data: bytes, *, immutable: bool = False) -> None:
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("invalid recovery path")
        write_atomic(self.anchor, self.relative / relative, data, immutable=immutable)

    def put_patch(self, data: bytes) -> str:
        if len(data) > PATCH_BYTES:
            raise ValueError("patch byte limit exceeded")
        sha = digest(data)
        self.write(Path("blobs") / (sha + ".diff.gz"), canonical_gzip(data), immutable=True)
        return sha

    def patch(self, sha: str) -> bytes:
        if not re.fullmatch(r"[a-f0-9]{64}", sha):
            raise ValueError("invalid patch digest")
        raw = decode_gzip(
            self.read(Path("blobs") / (sha + ".diff.gz"), PATCH_BYTES + 4096), PATCH_BYTES
        )
        if digest(raw) != sha:
            raise ValueError("patch digest mismatch")
        return raw
