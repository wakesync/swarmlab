"""Verified loss-curve and decision-inbox artifacts for the server and the static export.

The dashboard layer may import only ``swarmlab.contracts``, so the caller passes the codec in.
The module ``swarmlab.telemetry.loss_curve_inbox`` satisfies :class:`LossCurveCodec` as it is::

    from swarmlab.telemetry import loss_curve_inbox

    DashboardServer(source, loss_curve_dir=path, loss_curve_codec=loss_curve_inbox)

``loss_curve_dir`` is a directory written by ``loss_curve_inbox.export_dashboard`` or by the
ingestor. The codec recomputes everything derived in ``dashboard.json``, refuses private strings,
and renders the page again. ``index.html`` must equal that rendering byte for byte, so a changed
page or number is refused, and so is an export from another renderer version.

``inbox_path`` is a ``DecisionInbox`` JSON file, as the ingestor reads it. It replaces the
exported inbox in the decision-inbox JSON only. The page always shows its own snapshot.

An export may hold a decision inbox with costs, commands and internal context.
:func:`read_public_view` is the only way to publish one: it builds the dashboard again with an
empty inbox and renders that, so the result passes the same byte-for-byte check.

Limit: the artifacts are unsigned. Whoever can write a consistent export decides what is shown.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Protocol, cast

from pydantic import BaseModel

from swarmlab.contracts.mission_control import assert_public_safe
from swarmlab.dashboard.bounded_io import open_directory, read_at

DASHBOARD_JSON: Final = "dashboard.json"
DASHBOARD_HTML: Final = "index.html"
INBOX_SCHEMA: Final = "swarmlab-decision-inbox-view/v1"
MAX_DASHBOARD_JSON_BYTES: Final = 8 * 1024 * 1024
MAX_DASHBOARD_HTML_BYTES: Final = 32 * 1024 * 1024
MAX_INBOX_BYTES: Final = 8 * 1024 * 1024
MAX_PUBLIC_POINTS_PER_SERIES: Final = 512
MAX_PUBLIC_POINTS: Final = 2048
MAX_PUBLIC_INBOX_CAPACITY: Final = 64
_MAX_JSON_INT: Final = 2**63 - 1
# Copied from the source dashboard. Anything else, the inbox above all, keeps its empty default.
_PUBLIC_FIELDS: Final = ("title", "source", "as_of", "series")
_EMPTY_DERIVED_INBOX: Final[dict[str, object]] = {
    "item_sha256": {},
    "pending": 0,
    "pending_cost_usd_micros": 0,
}

_DASHBOARD_FILE_FIELDS: Final = frozenset({"dashboard", "derived", "schema"})
_DASHBOARD_FIELDS: Final = frozenset({*_PUBLIC_FIELDS, "inbox"})
_DERIVED_FIELDS: Final = frozenset({"inbox", "series"})
_INBOX_FIELDS: Final = frozenset({"capacity", "items"})
_INBOX_VIEW_FIELDS: Final = frozenset({"as_of", "derived", "inbox", "origin", "schema"})
_SERIES_FIELDS: Final = frozenset(
    {"ablation_group", "metric", "model_version", "points", "run_kind", "series_id"}
)

# The page allows its own inline style and script by hash, and nothing else.
_HASH = r"'sha256-[A-Za-z0-9+/]{43}='"
_CSP_META = re.compile(
    r'<meta http-equiv="Content-Security-Policy" content="('
    rf"default-src 'none'; style-src {_HASH}; script-src {_HASH}; "
    r"base-uri 'none'; form-action 'none')\">"
)


class LossCurveError(RuntimeError):
    """The artifact is missing, oversized, or does not verify. Never repeats its content."""


class LossCurveCodec(Protocol):
    """The part of ``swarmlab.telemetry.loss_curve_inbox`` that the dashboard needs."""

    @property
    def LossCurveDashboard(self) -> type[BaseModel]: ...

    def load_dashboard_json(self, text: str) -> Any: ...

    def render_dashboard_json(self, board: Any) -> str: ...

    def render_dashboard_html(self, board: Any) -> str: ...


@dataclass(frozen=True)
class LossCurveView:
    """Verified bytes, ready to serve or export."""

    page: bytes
    page_csp: str
    dashboard_json: bytes
    inbox_json: bytes


def _unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate key")
    return result


def _finite_float(text: str) -> float:
    # A literal such as 1e999 is valid JSON, but Python reads it as infinity.
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("non-finite number")
    return value


def _bounded_int(text: str) -> int:
    value = int(text)
    if abs(value) > _MAX_JSON_INT:
        raise ValueError("integer out of range")
    return value


def _no_constant(_name: str) -> object:
    raise ValueError("non-finite number")


def loads_strict(data: bytes) -> object:
    """Parse UTF-8 JSON. Duplicate keys and numbers that are not finite are a ``ValueError``."""
    return cast(
        object,
        json.loads(
            data.decode("utf-8"),
            object_pairs_hook=_unique,
            parse_constant=_no_constant,
            parse_float=_finite_float,
            parse_int=_bounded_int,
        ),
    )


def _object(value: object, allowed: frozenset[str]) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ValueError("expected an object")
    fields = cast(dict[str, object], value)
    if not fields.keys() <= allowed:
        raise ValueError("unexpected field")
    return fields


def _array(value: object) -> list[object]:
    if not isinstance(value, list):
        raise ValueError("expected an array")
    return cast(list[object], value)


def _same_json(first: object, second: object) -> bool:
    # Python says that 0 == False, JSON does not.
    return json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)


def _inbox_json(rendered: str, origin: str) -> bytes:
    payload = json.loads(rendered)
    view = {
        "as_of": payload["dashboard"]["as_of"] if origin == "dashboard" else None,
        "derived": payload["derived"]["inbox"],
        "inbox": payload["dashboard"]["inbox"],
        "origin": origin,
        "schema": INBOX_SCHEMA,
    }
    return (json.dumps(view, sort_keys=True, indent=1, allow_nan=False) + "\n").encode()


def verify_view(codec: LossCurveCodec, dashboard_json: bytes, page: bytes) -> LossCurveView:
    """Check both exported files against the codec, or refuse them."""
    try:
        text = dashboard_json.decode("utf-8")
        board = codec.load_dashboard_json(text)
        expected = codec.render_dashboard_html(board)
        inbox = _inbox_json(text, "dashboard")
    except Exception:
        # The input is untrusted and the codec is injected, so any failure is a refusal. Its
        # error can hold the input, so it is not chained. The same holds for every error below.
        raise LossCurveError(f"{DASHBOARD_JSON} does not verify") from None
    if expected.encode() != page:
        raise LossCurveError(f"{DASHBOARD_HTML} does not match {DASHBOARD_JSON}")
    policies = _CSP_META.findall(expected)
    if len(policies) != 1:
        raise LossCurveError(f"{DASHBOARD_HTML} has no strict content security policy")
    return LossCurveView(
        page=page, page_csp=policies[0], dashboard_json=dashboard_json, inbox_json=inbox
    )


def verify_inbox(codec: LossCurveCodec, data: bytes) -> bytes:
    """Validate one ``DecisionInbox`` object and return its public JSON view."""
    try:
        raw = loads_strict(data)
        if not isinstance(raw, dict):
            raise ValueError("expected an object")
        # An empty board around the inbox gets the codec's validation, leak check and digests.
        shell = {
            "title": "Decision inbox",
            "source": "inbox file",
            "as_of": "1970-01-01T00:00:00Z",
            "inbox": cast(dict[str, object], raw),
        }
        board = codec.LossCurveDashboard.model_validate_json(json.dumps(shell), strict=True)
        return _inbox_json(codec.render_dashboard_json(board), "inbox_file")
    except Exception:
        raise LossCurveError("the decision inbox does not verify") from None


def read_view(codec: LossCurveCodec, directory: Path) -> LossCurveView:
    """Read and verify an exported directory."""
    return verify_view(codec, *_read_export(directory))


def read_public_view(codec: LossCurveCodec, directory: Path) -> LossCurveView:
    """Verify an exported directory, then build it again without its decision inbox.

    Raises :class:`LossCurveError`, or ``PublicLeakError`` if the public result still holds
    private text. Neither repeats any content.
    """
    dashboard_json, page = _read_export(directory)
    verify_view(codec, dashboard_json, page)
    try:
        board = codec.load_dashboard_json(dashboard_json.decode("utf-8"))
        public = codec.LossCurveDashboard.model_validate(
            {name: getattr(board, name) for name in _PUBLIC_FIELDS}
        )
        public_json = codec.render_dashboard_json(public).encode()
        public_page = codec.render_dashboard_html(public).encode()
    except Exception:
        raise LossCurveError("the public dashboard cannot be built") from None
    view = verify_view(codec, public_json, public_page)
    check_public_files(view.dashboard_json, view.page, view.inbox_json, codec=codec)
    return view


def check_public_files(
    dashboard_json: bytes,
    page: bytes,
    inbox_json: bytes,
    *,
    codec: LossCurveCodec | None = None,
) -> None:
    """Require an empty inbox, bounded series and no private text in the three public files.

    With ``codec`` both JSON files must also be exactly what the codec writes for their data.
    Without it only their outer structure is checked.
    """
    try:
        payload = _object(loads_strict(dashboard_json), _DASHBOARD_FILE_FIELDS)
        view = _object(loads_strict(inbox_json), _INBOX_VIEW_FIELDS)
        dashboard = _object(payload["dashboard"], _DASHBOARD_FIELDS)
        derived = _object(payload["derived"], _DERIVED_FIELDS)["inbox"]
        inbox = _object(dashboard["inbox"], _INBOX_FIELDS)
        capacity = inbox["capacity"]
        if type(capacity) is not int or not 1 <= capacity <= MAX_PUBLIC_INBOX_CAPACITY:
            raise ValueError("inbox capacity out of range")
        empty = not _array(inbox["items"]) and _same_json(derived, _EMPTY_DERIVED_INBOX)
        same = _same_json(view["inbox"], inbox) and _same_json(view["derived"], derived)
        counts = [
            len(_array(_object(series, _SERIES_FIELDS)["points"]))
            for series in _array(dashboard["series"])
        ]
        text = page.decode("utf-8")
    except (KeyError, TypeError, ValueError, RecursionError):
        raise LossCurveError("the public dashboard is malformed") from None
    if not empty or not same:
        raise LossCurveError("the public decision inbox is not empty")
    if max(counts, default=0) > MAX_PUBLIC_POINTS_PER_SERIES or sum(counts) > MAX_PUBLIC_POINTS:
        raise LossCurveError("the public dashboard has too many points")
    for public in (payload, view, text):
        assert_public_safe(public)
    if codec is not None:
        try:
            board = codec.load_dashboard_json(dashboard_json.decode("utf-8"))
            rendered = codec.render_dashboard_json(board)
            rendered_page = codec.render_dashboard_html(board)
            exact = (
                rendered.encode() == dashboard_json
                and rendered_page.encode() == page
                and _inbox_json(rendered, "dashboard") == inbox_json
            )
        except Exception:
            raise LossCurveError("the public dashboard does not verify") from None
        if not exact:
            raise LossCurveError("the public dashboard does not match its own data")


def _read_export(directory: Path) -> tuple[bytes, bytes]:
    try:
        # One handle for both files, so a swapped directory cannot mix two exports.
        with open_directory(directory) as fd:
            return (
                read_at(fd, (DASHBOARD_JSON,), MAX_DASHBOARD_JSON_BYTES),
                read_at(fd, (DASHBOARD_HTML,), MAX_DASHBOARD_HTML_BYTES),
            )
    except (OSError, ValueError):
        raise LossCurveError("the loss-curve export cannot be read") from None


def _digest(*parts: bytes) -> tuple[bytes, ...]:
    return tuple(hashlib.sha256(part).digest() for part in parts)


class LossCurveSource:
    """Reads the artifacts on every request. Verification is skipped only for identical bytes."""

    def __init__(
        self,
        codec: LossCurveCodec,
        *,
        loss_curve_dir: Path | None = None,
        inbox_path: Path | None = None,
    ) -> None:
        self._codec = codec
        self._dir = loss_curve_dir
        self._inbox_path = inbox_path
        # Verification is CPU-bound. One at a time keeps a burst of requests from piling up.
        self._lock = threading.Lock()
        self._view: tuple[tuple[bytes, ...], LossCurveView] | None = None
        self._inbox: tuple[tuple[bytes, ...], bytes] | None = None

    def view(self) -> LossCurveView | None:
        """The verified export, or ``None`` if no directory is configured."""
        if self._dir is None:
            return None
        with self._lock:
            data = _read_export(self._dir)
            key = _digest(*data)
            if self._view is None or self._view[0] != key:
                self._view = (key, verify_view(self._codec, *data))
            return self._view[1]

    def inbox_json(self) -> bytes | None:
        """The decision inbox, or ``None`` if neither artifact is configured."""
        path = self._inbox_path
        if path is None:
            view = self.view()
            return None if view is None else view.inbox_json
        with self._lock:
            try:
                with open_directory(path.parent) as fd:
                    data = read_at(fd, (path.name,), MAX_INBOX_BYTES)
            except (OSError, ValueError):
                raise LossCurveError("the decision inbox cannot be read") from None
            key = _digest(data)
            if self._inbox is None or self._inbox[0] != key:
                self._inbox = (key, verify_inbox(self._codec, data))
            return self._inbox[1]


def loss_curve_source(
    codec: LossCurveCodec | None, loss_curve_dir: Path | None, inbox_path: Path | None
) -> LossCurveSource | None:
    """Build the source from optional settings. A path without a codec could not be verified."""
    if loss_curve_dir is None and inbox_path is None:
        if codec is not None:
            raise ValueError("loss_curve_codec needs loss_curve_dir or inbox_path")
        return None
    if codec is None:
        raise ValueError("loss_curve_dir and inbox_path need a loss_curve_codec")
    return LossCurveSource(codec, loss_curve_dir=loss_curve_dir, inbox_path=inbox_path)
