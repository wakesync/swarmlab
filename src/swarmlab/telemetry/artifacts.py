"""Bounded canonical artifact framing and durable atomic publication."""

import os
import secrets as random_secrets
import struct
import zlib
from contextlib import suppress
from pathlib import Path

from .limits import confined, directory_fd, read_artifact


class BundleVerificationError(ValueError):
    """An artifact failed framing, integrity or ordering checks."""


_CANONICAL_GZIP_HEADER = bytes.fromhex("1f8b08000000000002ff")


def canonical_gzip(data: bytes) -> bytes:
    compressor = zlib.compressobj(level=9, method=zlib.DEFLATED, wbits=-zlib.MAX_WBITS)
    payload = compressor.compress(data) + compressor.flush()
    trailer = struct.pack("<II", zlib.crc32(data) & 0xFFFFFFFF, len(data) & 0xFFFFFFFF)
    return _CANONICAL_GZIP_HEADER + payload + trailer


def write_atomic(root: Path, relative: Path, data: bytes, *, immutable: bool = False) -> None:
    confined(root, relative)
    with directory_fd(root, relative.parent, create=True) as parent:
        tmp = ".bundle-" + random_secrets.token_hex(16)
        fd = os.open(tmp, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600, dir_fd=parent)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            if immutable:
                try:
                    os.link(
                        tmp,
                        relative.name,
                        src_dir_fd=parent,
                        dst_dir_fd=parent,
                        follow_symlinks=False,
                    )
                except FileExistsError:
                    if read_artifact(root, relative, len(data)) != data:
                        raise BundleVerificationError("immutable artifact collision") from None
            else:
                os.replace(tmp, relative.name, src_dir_fd=parent, dst_dir_fd=parent)
            os.fsync(parent)
        finally:
            with suppress(FileNotFoundError):
                os.unlink(tmp, dir_fd=parent)


def decode_gzip(data: bytes, limit: int) -> bytes:
    # Accept different deflate encodings, not auxiliary filenames, comments,
    # extra fields, or trailing members outside the canonical content.
    # Zero flags and timestamp, maximum compression hint, and RFC 1952
    # unknown-OS marker (255). Deflate bytes may still vary.
    if data[:10] != _CANONICAL_GZIP_HEADER:
        raise BundleVerificationError("invalid gzip header")
    if limit < 0:
        raise BundleVerificationError("invalid gzip or byte budget exceeded")
    decoder = zlib.decompressobj(wbits=31)
    try:
        raw = decoder.decompress(data, limit + 1)
    except zlib.error:
        raise BundleVerificationError("invalid gzip") from None
    if len(raw) > limit or not decoder.eof or decoder.unused_data:
        raise BundleVerificationError("invalid gzip or byte budget exceeded")
    return raw
