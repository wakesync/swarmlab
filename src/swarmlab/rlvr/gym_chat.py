"""Student chat-template contract shared by the Gym sweep and LoRA trainer."""

import hashlib
import importlib
import os
import stat
from pathlib import Path
from typing import Any, NamedTuple, cast

from swarmlab.rlvr._bounded import read_bounded_bytes, scandir_bounded_paths
from swarmlab.rlvr.gym_eval import canonical, digest

Row = dict[str, Any]

MAX_TOKENIZER_FILES = 1_024
MAX_TOKENIZER_FILE_BYTES = 64 << 20
MAX_TOKENIZER_TOTAL_BYTES = 128 << 20
_TOKENIZER_SUFFIXES = frozenset({".json", ".jinja", ".model", ".txt", ".tiktoken"})
_TEMPLATE_SUBDIRS = ("chat_templates", "additional_chat_templates")


def tokenizer_digest(path: Path, expected: str | None = None) -> str:
    """Bind names and bytes of top-level .json, .jinja, .model, .txt and .tiktoken files,
    plus *.jinja directly under chat_templates/ and additional_chat_templates/.

    Python files in the directory are neither hashed nor run. Tokenizers requiring
    remote code are not supported. Model weight shards are not covered.
    """
    if path.is_symlink():
        raise ValueError("student tokenizer directory must not be a symlink")
    if not path.is_dir():
        raise ValueError("--student-tokenizer needs a local directory, not tokenizer.json alone")
    top_entries = scandir_bounded_paths(
        path,
        max_entries=MAX_TOKENIZER_FILES,
        refuse_dir_symlinks=False,
        refuse_entry_symlinks=False,
    )
    candidates: list[Path] = []
    for entry in top_entries:
        if entry.suffix not in _TOKENIZER_SUFFIXES:
            continue
        info = os.lstat(entry)
        if stat.S_ISLNK(info.st_mode):
            raise ValueError(f"student tokenizer file must not be a symlink: {entry.name}")
        if stat.S_ISDIR(info.st_mode):
            continue
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f"student tokenizer entry is not a regular file: {entry.name}")
        candidates.append(entry)

    for subdir_name in _TEMPLATE_SUBDIRS:
        subdir = path / subdir_name
        try:
            sub_info = os.lstat(subdir)
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(sub_info.st_mode):
            raise ValueError(f"student tokenizer subdirectory must not be a symlink: {subdir_name}")
        if not stat.S_ISDIR(sub_info.st_mode):
            continue
        sub_entries = scandir_bounded_paths(
            subdir,
            max_entries=MAX_TOKENIZER_FILES,
            suffix=".jinja",
            refuse_dir_symlinks=False,
            refuse_entry_symlinks=True,
        )
        for entry in sub_entries:
            info = os.lstat(entry)
            if stat.S_ISDIR(info.st_mode):
                continue
            if not stat.S_ISREG(info.st_mode):
                raise ValueError(f"student tokenizer entry is not a regular file: {entry.name}")
            candidates.append(entry)

    if len(candidates) > MAX_TOKENIZER_FILES:
        raise ValueError(f"student tokenizer exceeds {MAX_TOKENIZER_FILES} assets")

    digests: dict[str, str] = {}
    total_bytes = 0
    for asset in candidates:
        remaining = MAX_TOKENIZER_TOTAL_BYTES - total_bytes
        raw = read_bounded_bytes(
            asset,
            max_bytes=min(MAX_TOKENIZER_FILE_BYTES, remaining),
            refuse_ancestor_symlinks=False,
        )
        total_bytes += len(raw)
        digests[str(asset.relative_to(path))] = hashlib.sha256(raw).hexdigest()

    sha = digest(canonical(digests))
    if expected is not None and sha != expected:
        raise ValueError("student tokenizer digest mismatch")
    return sha


def load_tokenizer(path: Path, expected: str | None = None) -> tuple[Any, str]:
    """Check the pin before importing transformers and verify the assets stayed stable."""
    before = tokenizer_digest(path, expected)
    try:
        library = importlib.import_module("transformers")
    except ImportError:
        raise ValueError("--student-tokenizer needs the transformers package") from None
    try:
        tokenizer = library.AutoTokenizer.from_pretrained(
            path, local_files_only=True, trust_remote_code=False
        )
    except Exception:
        raise ValueError("--student-tokenizer could not load the local tokenizer") from None
    if tokenizer_digest(path) != before:
        raise ValueError("student tokenizer changed while loading")
    template: Any = getattr(tokenizer, "chat_template", None)
    if not template or (isinstance(template, dict) and not cast(Row, template).get("default")):
        raise ValueError("--student-tokenizer needs a tokenizer with a chat template")
    return tokenizer, before


class ChatError(ValueError):
    """A diagnostic from our input or template checks, safe to show to the operator."""


class ChatTemplateError(ChatError):
    """The template output breaks the contract. The message never holds row text."""


def turns(row: Row) -> tuple[list[Row], Row]:
    messages: list[Row] = row["messages"]
    roles = [m["role"] for m in messages]
    if roles not in (["user", "assistant"], ["system", "user", "assistant"]) or any(
        not isinstance(m.get("content"), str) or not m["content"].strip() or m.get("tool_calls")
        for m in messages
    ):
        raise ChatError("expected prompt and single final assistant turn")
    prompt = [dict(role=m["role"], content=m["content"]) for m in messages[:-1]]
    final = messages[-1]
    reasoning = final.get("reasoning_content", "")
    if not isinstance(reasoning, str):
        raise ChatError("invalid reasoning")
    return prompt, dict(role="assistant", content=final["content"], reasoning_content=reasoning)


class ChatEncoding(NamedTuple):
    ids: list[int]
    prefix_length: int

    @property
    def token_count(self) -> int:
        return len(self.ids)


def encode_chat(tok: Any, row: Row) -> ChatEncoding:
    """Tokenize exactly the stored turns and verify the prefix masked by the trainer."""
    prompt, final = turns(row)
    prefix: list[int] = tok.apply_chat_template(
        prompt, add_generation_prompt=True, tokenize=True, return_dict=False
    )
    messages = [*prompt, final]
    ids: list[int] = tok.apply_chat_template(messages, tokenize=True, return_dict=False)
    if ids[: len(prefix)] != prefix:
        # Qwen opens the think block in the generation prompt. Without reasoning the next
        # newline merges into its last token, so equal text still gives other token IDs.
        cause = "" if final["reasoning_content"].strip() else ": the reasoning is empty"
        raise ChatTemplateError(f"chat template prefix mismatch{cause}")
    if len(ids) <= len(prefix):
        raise ChatTemplateError("chat template adds no completion tokens")
    rendered: str = tok.apply_chat_template(messages, tokenize=False)
    # Check the prompt itself, not just the full chat: the reply may quote the question.
    question: str = tok.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True)
    for turn in prompt:
        text = turn["content"].strip()
        if text not in question or text not in rendered:
            raise ChatTemplateError("chat template dropped prompt")
        question = question.partition(text)[2]
    # Compare against omission: either field can also occur in the prompt or the other field.
    for key, name in (("reasoning_content", "reasoning"), ("content", "answer")):
        if text := final[key].strip():
            without = [*prompt, {**final, key: ""}]
            baseline: str = tok.apply_chat_template(without, tokenize=False)
            if rendered.count(text) <= baseline.count(text):
                raise ChatTemplateError(f"chat template dropped {name}")
    return ChatEncoding(ids, len(prefix))
