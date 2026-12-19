"""Exclusive atomic directory placement for local exports."""

import ctypes
import errno
import os
import sys
from pathlib import Path

_AT_FDCWD = -100
_LINUX_RENAME_NOREPLACE = 1
_DARWIN_RENAME_EXCL = 0x00000004


def atomic_place_new(staging: Path, output_dir: Path) -> None:
    """Atomically move ``staging`` to ``output_dir`` only if ``output_dir`` does not exist."""
    src = os.fsencode(staging)
    dst = os.fsencode(output_dir)
    if sys.platform.startswith("linux"):
        libc = ctypes.CDLL(None, use_errno=True)
        try:
            fn = libc.renameat2
        except AttributeError as exc:
            raise OSError(errno.ENOTSUP, "renameat2 unavailable in libc") from exc
        fn.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
        fn.restype = ctypes.c_int
        ctypes.set_errno(0)
        rc = int(fn(_AT_FDCWD, src, _AT_FDCWD, dst, _LINUX_RENAME_NOREPLACE))
    elif sys.platform == "darwin":
        libc = ctypes.CDLL(None, use_errno=True)
        try:
            fn = libc.renamex_np
        except AttributeError as exc:
            raise OSError(errno.ENOTSUP, "renamex_np unavailable in libc") from exc
        fn.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
        fn.restype = ctypes.c_int
        ctypes.set_errno(0)
        rc = int(fn(src, dst, _DARWIN_RENAME_EXCL))
    else:
        raise OSError(errno.ENOTSUP, "exclusive atomic rename is unsupported on this platform")
    if rc != 0:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err), str(staging), None, str(output_dir))
