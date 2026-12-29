"""Normalize provider-returned text only. Never persist signatures or opaque blobs."""

from collections.abc import Mapping, Sequence
from typing import cast

from swarmlab.contracts._scrub_multiline import (
    scrub_pem_blocks,
    scrub_provider_and_auth_tokens,
    scrub_url_credentials,
)
from swarmlab.contracts._telemetry_text import (
    has_credential_marker,
    scrub_after_harness_email_filter,
)
from swarmlab.harness._secret_guard import REDACTED, detect_credential, detect_in_object
from swarmlab.harness.scrub import scrub_text


def safe_reasoning(value: object, secrets: Sequence[str] = ()) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        return REDACTED
    if len(value) > 32768:
        return None
    if not value.strip():
        return None
    try:
        if detect_in_object(value, secrets):
            return REDACTED
        clean, _ = scrub_text(value)
        clean, _ = scrub_after_harness_email_filter(clean)
        if has_credential_marker(clean) or detect_in_object(clean, secrets):
            return REDACTED

        # Joining blocks can recover split tokens but also invent assignments.
        lines = value.splitlines()
        if len(lines) > 1:
            variants = ("".join(lines), "".join(line.strip() for line in lines))
            for candidate in dict.fromkeys(variants):
                if (
                    detect_credential(candidate, secrets, tokens_only=True)
                    or scrub_provider_and_auth_tokens(candidate)[1]
                    or scrub_pem_blocks(candidate)[1]
                    or scrub_url_credentials(candidate)[1]
                ):
                    return REDACTED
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


def _check_parts(values: Sequence[object], chars: int = 4194304) -> None:
    # Count repeated references too, including shared subtrees.
    pending = [(value, 0) for value in values]
    nodes = 8192
    while pending:
        item, depth = pending.pop()
        nodes -= 1
        if isinstance(item, str):
            chars -= len(item)
        elif isinstance(item, (dict, list)):
            children = (
                cast(list[object], item)
                if isinstance(item, list)
                else cast(dict[str, object], item).values()
            )
            if len(children) > nodes - len(pending):
                raise ValueError("too many message parts")
            pending.extend((child, depth + 1) for child in children)
        if nodes < 0 or chars < 0 or depth > 12:
            raise ValueError("oversized message")


def parse_message(
    message: Mapping[str, object], secrets: Sequence[str]
) -> tuple[str | None, str | None]:
    response_limit = 8 * 1024 * 1024  # live_agent HTTP response cap
    raw = message.get("content")
    content = raw if isinstance(raw, str) else None
    thoughts: list[object] = []
    if isinstance(raw, list):
        # Each JSON element costs at least one byte plus a separator.
        if len(cast(list[object], raw)) > response_limit // 2:
            raise ValueError("too many message parts")
        ordinary = 0
        visible: list[str] = []
        for item in cast(list[object], raw):
            if isinstance(item, dict):
                block = cast(dict[str, object], item)
                text = block.get("text")
                kind = block.get("type")
                if (
                    kind
                    in (
                        "thinking",
                        "reasoning",
                        "reasoning_text",
                        "reasoning.text",
                        "reasoning.summary",
                        "summary_text",
                    )
                    or block.get("thought") is True
                ):
                    # Keep one overflow sentinel so validation omits all clipped metadata.
                    if len(thoughts) <= 8192:
                        thoughts.append(
                            text if block.get("thought") is True and kind != "thinking" else block
                        )
                    continue
                if kind in ("text", "output_text", None) and isinstance(text, str):
                    visible.append(text)
            ordinary += 1
            if ordinary > 8192:
                raise ValueError("too many message parts")
        _check_parts(visible, response_limit)
        content = "".join(visible) if visible else None
    _check_parts([content], response_limit)
    try:
        _check_parts(
            [
                message.get("reasoning_content"),
                message.get("reasoning"),
                message.get("reasoning_details"),
                *thoughts,
            ]
        )
    except ValueError:
        return content, None
    parts = (
        _parts(message.get("reasoning_content"))
        or _parts(message.get("reasoning"))
        or _parts(message.get("reasoning_details"))
        or [text for thought in thoughts for text in _parts(thought)]
    )
    return content, safe_reasoning("\n".join(parts), secrets)


def request_messages(messages: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
    if len(messages) > 8192 or sum(len(m) for m in messages) > 65536:
        raise ValueError("oversized message history")
    return [
        {
            k: v
            for k, v in m.items()
            if k not in ("reasoning_content", "reasoning", "reasoning_details")
        }
        for m in messages
    ]
