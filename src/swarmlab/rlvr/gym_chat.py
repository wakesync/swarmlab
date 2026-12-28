"""Student chat-template contract shared by the Gym sweep and LoRA trainer."""

from typing import Any, NamedTuple

Row = dict[str, Any]


def turns(row: Row) -> tuple[list[Row], Row]:
    messages: list[Row] = row["messages"]
    roles = [m["role"] for m in messages]
    if roles not in (["user", "assistant"], ["system", "user", "assistant"]) or any(
        not isinstance(m.get("content"), str) or not m["content"].strip() or m.get("tool_calls")
        for m in messages
    ):
        raise ValueError("expected prompt and single final assistant turn")
    prompt = [dict(role=m["role"], content=m["content"]) for m in messages[:-1]]
    final = messages[-1]
    reasoning = final.get("reasoning_content", "")
    if not isinstance(reasoning, str):
        raise ValueError("invalid reasoning")
    return prompt, dict(role="assistant", content=final["content"], reasoning_content=reasoning)


class ChatTemplateError(ValueError):
    """The template output breaks the contract. The message never holds row text."""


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
    if reasoning := final["reasoning_content"].strip():
        rendered: str = tok.apply_chat_template(messages, tokenize=False)
        # The same text may already occur in the prompt or the canonical answer.
        without = [*prompt, dict(final, reasoning_content="")]
        baseline: str = tok.apply_chat_template(without, tokenize=False)
        if rendered.count(reasoning) <= baseline.count(reasoning):
            raise ChatTemplateError("chat template dropped reasoning")
    return ChatEncoding(ids, len(prefix))
