"""Shared explicit bounds and fail-closed validation helpers for eval adapters."""

from __future__ import annotations

import math
import time
from decimal import Decimal
from typing import cast

MAX_JSON_DEPTH = 64
MAX_JSON_NODES = 1_000_000
MAX_JSON_NODES_CEILING = 16_000_000
MAX_JSON_OBJECT_KEYS = 65_536
MAX_JSON_INT_DIGITS = 1024

MIN_SEED = -(1 << 63)
MAX_SEED = (1 << 63) - 1
MAX_TOKEN_COUNT = 2**53 - 1
MAX_LATENCY_MS = 86_400_000.0
MAX_DECIMAL_COST_USD = Decimal("999999.999999999999")
MAX_REQUEST_COST_DECIMAL_PLACES = 6
MAX_REQUEST_COST_DIGITS = 12
MIN_COST_EXPONENT = -1000


def require_strict_int(name: str, value: object, low: int, high: int) -> int:
    """Require an exact int (never bool) within ``[low, high]``."""
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"invalid {name}")
    return value


def require_finite_number(
    name: str,
    value: object,
    *,
    low: float,
    high: float,
    exclusive_low: bool = False,
) -> float:
    """Require a finite int or float (never bool) within explicit bounds."""
    if type(value) not in (int, float) or not isinstance(value, int | float):
        raise ValueError(f"invalid {name}")
    try:
        number = float(value)
    except OverflowError:
        raise ValueError(f"invalid {name}") from None
    lower_ok = number > low if exclusive_low else number >= low
    if not math.isfinite(number) or not lower_ok or number > high:
        raise ValueError(f"invalid {name}")
    return number


def require_clean_text(
    name: str,
    value: object,
    *,
    min_chars: int = 0,
    max_chars: int | None = None,
    max_bytes: int | None = None,
    allow_nul: bool = False,
) -> str:
    """Require a valid UTF-8 string free of surrogates and (by default) NUL bytes."""
    if type(value) is not str:
        raise ValueError(f"invalid {name}")
    if len(value) < min_chars or (max_chars is not None and len(value) > max_chars):
        raise ValueError(f"invalid {name}")
    if not allow_nul and "\0" in value:
        raise ValueError(f"invalid {name}")
    try:
        encoded = value.encode("utf-8")
    except UnicodeEncodeError:
        raise ValueError(f"invalid Unicode in {name}") from None
    if max_bytes is not None and len(encoded) > max_bytes:
        raise ValueError(f"oversize {name}")
    return value


def require_finite_decimal(
    name: str,
    value: object,
    *,
    low: Decimal,
    high: Decimal,
) -> Decimal:
    """Require a finite Decimal within ``[low, high]`` and safe exponent range."""
    if not isinstance(value, Decimal):
        raise ValueError(f"invalid {name}")
    if not value.is_finite() or not low <= value <= high:
        raise ValueError(f"invalid {name}")
    if value and value.adjusted() < MIN_COST_EXPONENT:
        raise ValueError(f"invalid {name} exponent")
    return value


def require_request_cost_ceiling(value: object) -> Decimal:
    """Require a finite non-negative request cost ceiling within ``<= MAX_DECIMAL_COST_USD`` and 6 decimals."""
    checked = require_finite_decimal(
        "max_request_cost_usd", value, low=Decimal(0), high=MAX_DECIMAL_COST_USD
    )
    digits, exponent = checked.as_tuple().digits, checked.as_tuple().exponent
    if not isinstance(exponent, int):
        raise ValueError("invalid max_request_cost_usd")
    if exponent < -MAX_REQUEST_COST_DECIMAL_PLACES:
        raise ValueError("invalid max_request_cost_usd precision")
    int_digits = max(0, len(digits) + exponent)
    if int_digits > MAX_REQUEST_COST_DIGITS - MAX_REQUEST_COST_DECIMAL_PLACES:
        raise ValueError("invalid max_request_cost_usd")
    return checked


def remaining_seconds(deadline: float | None, *, cap: float) -> float:
    """Return remaining deadline clamped to ``cap``, or raise TimeoutError."""
    if deadline is None:
        return cap
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("deadline exceeded")
    return min(cap, remaining)


def check_json_depth(text: str, *, max_depth: int) -> None:
    """Iteratively reject JSON container nesting beyond ``max_depth`` before parsing."""
    depth = 0
    in_string = False
    escaped = False
    for ch in text:
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch in "{[":
            depth += 1
            if depth > max_depth:
                raise ValueError("JSON nesting too deep")
        elif ch in "}]" and depth > 0:
            depth -= 1


def audit_json_value(
    value: object,
    *,
    max_depth: int = MAX_JSON_DEPTH,
    max_nodes: int | None = None,
    max_object_keys: int = MAX_JSON_OBJECT_KEYS,
) -> None:
    """Iteratively enforce JSON depth, node count, object key count, finite numbers, and UTF-8 safety."""
    node_limit = (
        MAX_JSON_NODES
        if max_nodes is None
        else require_strict_int("max_nodes", max_nodes, 1, MAX_JSON_NODES_CEILING)
    )
    stack: list[tuple[object, int]] = [(value, 0)]
    nodes = 0
    while stack:
        current, depth = stack.pop()
        nodes += 1
        if nodes > node_limit:
            raise ValueError("JSON exceeds node limit")
        if isinstance(current, float):
            if not math.isfinite(current):
                raise ValueError("non-finite JSON number")
            continue
        if isinstance(current, Decimal):
            if not current.is_finite():
                raise ValueError("non-finite JSON number")
            continue
        if isinstance(current, str):
            try:
                current.encode("utf-8")
            except UnicodeEncodeError:
                raise ValueError("invalid Unicode surrogate in JSON") from None
            continue
        if isinstance(current, dict):
            mapping = cast(dict[object, object], current)
            next_depth = depth + 1
            if next_depth > max_depth:
                raise ValueError("JSON nesting too deep")
            if len(mapping) > max_object_keys:
                raise ValueError("JSON object exceeds key limit")
            for key, item in mapping.items():
                if isinstance(key, str):
                    try:
                        key.encode("utf-8")
                    except UnicodeEncodeError:
                        raise ValueError("invalid Unicode surrogate in JSON") from None
                stack.append((item, next_depth))
            continue
        if isinstance(current, list):
            items = cast(list[object], current)
            next_depth = depth + 1
            if next_depth > max_depth:
                raise ValueError("JSON nesting too deep")
            for item in items:
                stack.append((item, next_depth))
