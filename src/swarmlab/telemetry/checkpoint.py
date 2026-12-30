"""Private recovery artifacts. Unlike DVR bundles these must not be published publicly."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from ._support_bounded import read_file, split_trusted
from .artifacts import canonical_gzip, decode_gzip, write_atomic
from .limits import confined

PRIVATE_MARKER = ".private-checkpoint-v1"
PATCH_BYTES = 1 << 20


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class RecoveryFiles:
    """Walk from a trusted root using no-follow directory handles.

    ``anchor`` is the resolved temporary directory for paths inside it, otherwise
    the filesystem root. No symlink is followed in ``relative`` or below it.
    """

    def __init__(self, root: Path) -> None:
        if ".." in root.parts or "\0" in str(root):
            raise ValueError("invalid recovery directory")
        self.anchor, self.relative = split_trusted(root)

    def read(self, relative: Path, limit: int) -> bytes:
        self._check(relative)
        confined(self.anchor, self.relative / relative)
        return read_file(self.anchor, self.relative / relative, limit)

    @staticmethod
    def _check(relative: Path) -> None:
        # An empty name would address the recovery directory itself.
        if relative.is_absolute() or ".." in relative.parts or not relative.name:
            raise ValueError("invalid recovery path")

    def write(self, relative: Path, data: bytes, *, immutable: bool = False) -> None:
        self._check(relative)
        write_atomic(self.anchor, self.relative / relative, data, immutable=immutable)

    def put_patch(self, data: bytes) -> str:
        if len(data) > PATCH_BYTES:
            raise ValueError("patch byte limit exceeded")
        sha = digest(data)
        self.write(Path("blobs") / (sha + ".diff.gz"), canonical_gzip(data), immutable=True)
        return sha

    def patch(self, sha: str) -> bytes:
        if type(sha) is not str or not re.fullmatch(r"[a-f0-9]{64}", sha):
            raise ValueError("invalid patch digest")
        raw = decode_gzip(
            self.read(Path("blobs") / (sha + ".diff.gz"), PATCH_BYTES + 4096), PATCH_BYTES
        )
        if digest(raw) != sha:
            raise ValueError("patch digest mismatch")
        return raw
