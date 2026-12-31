"""Sealed public directories, and the public loss-curve export.

A sealed directory holds its files and a ``manifest.json`` with the size and SHA-256 of each.
Loading one never trusts that table: the reader validates the content, builds every file again,
and requires the directory to hold exactly those bytes and nothing else. A changed byte, an extra
file or a symlink is therefore refused, also when the manifest was changed to match.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Final, Never

from swarmlab.contracts.mission_control import PublicLeakError
from swarmlab.dashboard.bounded_io import open_directory, read_at
from swarmlab.dashboard.loss_curve import (
    DASHBOARD_HTML,
    DASHBOARD_JSON,
    LossCurveCodec,
    LossCurveError,
    LossCurveView,
    check_public_files,
    read_public_view,
    read_view,
)
from swarmlab.dashboard.static_export import (
    StaticExportError,
    StaticExportLeakError,
    publish_new_directory,
)

__all__ = [
    "LOSS_CURVE_KIND",
    "MANIFEST_FILE",
    "check_directory",
    "export_public_loss_curve",
    "load_public_loss_curve",
    "seal",
]

LOSS_CURVE_KIND: Final = "swarmlab.public_loss_curve"
BUNDLE_VERSION: Final = 1
MANIFEST_FILE: Final = "manifest.json"
INBOX_JSON: Final = "decision-inbox.json"


def seal(kind: str, files: Mapping[str, bytes]) -> dict[str, bytes]:
    """Return ``files`` with a deterministic manifest of their sizes and digests."""
    manifest = {
        "bundle_kind": kind,
        "files": {
            rel: {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
            for rel, data in files.items()
        },
        "schema_version": BUNDLE_VERSION,
    }
    body = json.dumps(manifest, sort_keys=True, indent=2, allow_nan=False) + "\n"
    return {**files, MANIFEST_FILE: body.encode()}


def check_directory(root: Path, files: Mapping[str, bytes]) -> None:
    """Require ``root`` to hold exactly ``files``, byte for byte, without symlinks."""

    def fail(exc: OSError) -> Never:
        raise exc

    folders = {str(p) for rel in files for p in Path(rel).parents} - {"."}
    try:
        with open_directory(root) as directory:
            for current, names, leaves in os.walk(root, onerror=fail, followlinks=False):
                base = Path(current).relative_to(root)
                # Names on disk are untrusted, so a refusal does not repeat them.
                if any(str(base / name) not in folders for name in names) or any(
                    str(base / leaf) not in files for leaf in leaves
                ):
                    raise StaticExportError("the bundle holds an unexpected entry")
            for rel, data in files.items():
                if read_at(directory, Path(rel).parts, len(data)) != data:
                    raise StaticExportError(f"{rel}: does not match the verified content")
    except OSError as exc:
        raise StaticExportError(
            f"the bundle does not match its verified files ({type(exc).__name__})"
        ) from None


def _loss_curve_files(view: LossCurveView) -> dict[str, bytes]:
    return seal(
        LOSS_CURVE_KIND,
        {
            DASHBOARD_HTML: view.page,
            DASHBOARD_JSON: view.dashboard_json,
            INBOX_JSON: view.inbox_json,
        },
    )


def export_public_loss_curve(
    codec: LossCurveCodec, source_dir: Path, output_dir: Path
) -> LossCurveView:
    """Publish a loss-curve export to the new directory ``output_dir`` without its inbox.

    The dashboard is built again with an empty ``DecisionInbox`` and rendered from that. Titles,
    notes and measured costs of the curve itself stay, so the publisher must have reviewed them.
    Nothing is written unless every check passes.
    """
    try:
        view = read_public_view(codec, source_dir)
    except PublicLeakError as exc:
        raise StaticExportLeakError(f"loss-curve export refused: {exc}") from None
    except LossCurveError as exc:
        raise StaticExportError(f"loss-curve export refused: {exc}") from None
    files = _loss_curve_files(view)
    publish_new_directory(files, output_dir)
    check_directory(output_dir, files)
    return view


def load_public_loss_curve(codec: LossCurveCodec, root: Path) -> LossCurveView:
    """Verify a directory from :func:`export_public_loss_curve` and return the checked bytes."""
    try:
        view = read_view(codec, root)
        check_public_files(view.dashboard_json, view.page, view.inbox_json, codec=codec)
    except PublicLeakError as exc:
        raise StaticExportLeakError(f"public loss curve refused: {exc}") from None
    except LossCurveError as exc:
        raise StaticExportError(f"public loss curve refused: {exc}") from None
    check_directory(root, _loss_curve_files(view))
    return view
