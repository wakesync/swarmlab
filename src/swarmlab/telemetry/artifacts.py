"""Bounded canonical artifact framing and durable atomic publication."""

import os
import secrets as random_secrets
import struct
import zlib
from contextlib import suppress
from pathlib import Path

from ._support_bounded import (
    MAX_FILE_BYTES,
    UnsafeFileError,
    check_syncable,
    is_int,
    open_directory,
    read_at,
    sync_directory,
    write_new_at,
)
from .limits import confined

MAX_ARTIFACT_BYTES = MAX_FILE_BYTES


class BundleVerificationError(ValueError):
    """An artifact failed framing, integrity or ordering checks."""


_CANONICAL_GZIP_HEADER = bytes.fromhex("1f8b08000000000002ff")


def _check_size(data: bytes) -> None:
    if len(data) > MAX_ARTIFACT_BYTES:
        raise BundleVerificationError("artifact byte budget exceeded")


def canonical_gzip(data: bytes) -> bytes:
    """Compress within the limit that ``write_atomic`` and ``decode_gzip`` accept."""
    _check_size(data)
    compressor = zlib.compressobj(level=9, method=zlib.DEFLATED, wbits=-zlib.MAX_WBITS)
    payload = compressor.compress(data) + compressor.flush()
    trailer = struct.pack("<II", zlib.crc32(data) & 0xFFFFFFFF, len(data) & 0xFFFFFFFF)
    packed = _CANONICAL_GZIP_HEADER + payload + trailer
    _check_size(packed)  # Incompressible input grows.
    return packed


def _check_same(parent: int, name: str, data: bytes) -> None:
    try:
        same = read_at(parent, name, len(data)) == data
    except UnsafeFileError:  # Larger than ``data``, or not a regular file.
        same = False
    except OSError:
        raise BundleVerificationError("missing or inaccessible artifact") from None
    if not same:
        raise BundleVerificationError("immutable artifact collision")


def write_atomic(root: Path, relative: Path, data: bytes, *, immutable: bool = False) -> None:
    if relative.name in ("", ".", ".."):
        raise BundleVerificationError("invalid artifact path")
    _check_size(data)
    confined(root, relative)
    with open_directory(root, relative.parent, create=True) as parent:
        check_syncable(parent)
        tmp = ".bundle-" + random_secrets.token_hex(16)
        write_new_at(parent, tmp, data, 0o600)
        try:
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
                    _check_same(parent, relative.name, data)
            else:
                os.replace(tmp, relative.name, src_dir_fd=parent, dst_dir_fd=parent)
            sync_directory(parent)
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
    if not is_int(limit, 0, MAX_ARTIFACT_BYTES) or len(data) > MAX_ARTIFACT_BYTES:
        raise BundleVerificationError("invalid gzip or byte budget exceeded")
    decoder = zlib.decompressobj(wbits=31)
    try:
        raw = decoder.decompress(data, limit + 1)
    except zlib.error:
        raise BundleVerificationError("invalid gzip") from None
    if len(raw) > limit or not decoder.eof or decoder.unused_data:
        raise BundleVerificationError("invalid gzip or byte budget exceeded")
    return raw
