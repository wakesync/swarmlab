"""Normalize provider-returned text only. Never persist signatures or opaque blobs."""

from collections.abc import Mapping, Sequence
from typing import cast

from swarmlab.contracts._telemetry_text import (
    has_credential_marker,
    scrub_after_harness_email_filter,
)
from swarmlab.harness._secret_guard import REDACTED, detect_in_object
from swarmlab.harness.scrub import scrub_text


def safe_reasoning(value: object, secrets: Sequence[str] = ()) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        return REDACTED
    if not value.strip():
        return None
    try:
        # Check the original and both ways a provider may split a token.
        lines = value.splitlines()
        clean = value
        variants = (value, "".join(lines), "".join(line.strip() for line in lines))
        for candidate in dict.fromkeys(variants):
            if detect_in_object(candidate, secrets):
                return REDACTED
            filtered, _ = scrub_text(candidate)
            filtered, _ = scrub_after_harness_email_filter(filtered)
            if has_credential_marker(filtered) or detect_in_object(filtered, secrets):
                return REDACTED
            if candidate == value:
                clean = filtered
        # Omit oversized optional metadata rather than training on clipped text.
        return clean if len(clean.encode("utf-8")) <= 32 * 1024 else None
    except (ValueError, RecursionError):
        return REDACTED


def _parts(value: object, depth: int = 0) -> list[str]:
    if depth > 12:
        return [REDACTED]
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, list):
        return [text for item in cast(list[object], value) for text in _parts(item, depth + 1)]
    if isinstance(value, dict):
        block = cast(dict[str, object], value)
        if block.get("type") not in (
            None,
            "thinking",
            "text",
            "reasoning",
            "reasoning_text",
            "summary_text",
            "reasoning.text",
            "reasoning.summary",
        ):
            return []
        for key in ("thinking", "text", "summary", "content", "parts", "reasoning"):
            if key in block and (parts := _parts(block[key], depth + 1)):
                return parts
    return []


def parse_message(
    message: Mapping[str, object], secrets: Sequence[str]
) -> tuple[str | None, str | None]:
    raw = message.get("content")
    content = raw if isinstance(raw, str) else None
    thoughts: list[str] = []
    if isinstance(raw, list):
        visible: list[str] = []
        for item in cast(list[object], raw):
            if not isinstance(item, dict):
                continue
            block = cast(dict[str, object], item)
            text = block.get("text")
            if block.get("type") == "thinking":
                thoughts.extend(_parts(block))
            elif block.get("thought") is True and isinstance(text, str):
                thoughts.append(text)
            elif block.get("type") in ("text", "output_text", None) and isinstance(text, str):
                visible.append(text)
        content = "".join(visible) if visible else None
    parts = (
        _parts(message.get("reasoning_content"))
        or _parts(message.get("reasoning"))
        or _parts(message.get("reasoning_details"))
        or thoughts
    )
    return content, safe_reasoning("\n".join(parts), secrets)


def request_messages(messages: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
    return [
        {
            k: v
            for k, v in m.items()
            if k not in ("reasoning_content", "reasoning", "reasoning_details")
        }
        for m in messages
    ]
