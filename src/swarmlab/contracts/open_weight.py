"""Shared checkpoint identity policy for live turns and offline training rights."""

import re

# Larger than any artifact that callers screen as one text.
_MAX_SCREEN_CHARS = 16 * 1024 * 1024
_CLOSED = re.compile(
    r"claude|anthropic|chatgpt|gpt[-_ ]?(?!oss(?:[-./:@]|$))[3-9]|gpt-(?!oss(?:[-./:@]|$))|(?<!olm)o[1-9]|"
    r"openai|gemini|google|grok|x-?ai|sonnet|opus|haiku|"
    r"fable|astra|codex-mini|davinci|neon|agy/|mistral[-_ ]?large|command[-_ ]?r|nova|bedrock|"
    r"(?<![a-z0-9])(?:max|plus|turbo|closed|proprietary|enterprise|commercial|api|ultra)(?![a-z0-9])",
    re.I,
)
_CLOUD = re.compile(r"^(?:together|fireworks)/")
_LOCAL = re.compile(r"^(?:vllm|sglang|ollama|local)/")
# Bind publishers to families rather than stripping arbitrary known namespaces.
_ORG = re.compile(
    r"^(?:qwen/(?=qwen)|meta-llama/(?=llama-)|deepseek(?:-ai)?/(?=deepseek-)|"
    r"(?:zai-org|thudm|z-ai)/(?=glm-)|moonshotai/(?=kimi-)|mistralai/(?=mistral|mixtral|devstral)|"
    r"allenai/(?=olmo-)|bigcode/(?=starcoder)|microsoft/(?=phi-)|"
    r"openai/(?=gpt-oss-)|google/(?=gemma-))"
)
_OPEN = re.compile(
    r"gpt-oss-\d+b|qwen|qwen(?:2\.5|3(?:\.[56])?|4)"
    r"(?:-(?:coder|math|vl|instruct|thinking|a\d+b|\d+(?:\.\d+)?b|abliterated|preview|2507))*|"
    r"deepseek-(?:r1(?:-distill-(?:qwen|llama))?|(?:chat-)?v[34](?:\.\d+)?|coder)"
    r"(?:-(?:flash|lite|distill|zero|instruct|abliterated|\d+(?:\.\d+)?b|0528|0324))*|"
    r"llama-(?:3(?:\.\d)?|4)(?:-(?:maverick|scout|instruct|chat|\d+b|\d+e))*|"
    r"glm-[45](?:\.\d+)?(?:-(?:air|flash|abliterated|\d+b|chat))*|"
    r"kimi-k[23](?:\.\d+)?(?:-(?:instruct|thinking|abliterated|0905))*|"
    r"gemma-[23](?:-\d+b(?:-it)?)?|phi-[34](?:-(?:mini|medium|small|reasoning))?|"
    r"olmo-[23](?:-\d+b)?|starcoder2-\d+b|devstral(?:-\d+b)?|mixtral-8x(?:7|22)b|"
    r"mistral-7b(?:-instruct)?(?:-v0\.[123])?",
    re.ASCII,
)
_QUANT = r"(?:fp8|bf16|awq|gptq|int[48]|q[2-8](?:_[01]|_k(?:_[sml])?)?)"
_SUFFIX = re.compile(rf"(?:-{_QUANT})?(?:[:@](?:free|{_QUANT}))?\Z")


def _normalize(value: object) -> str:
    model = str(value).strip().lower()
    host = _CLOUD.match(model) or _LOCAL.match(model)
    return _ORG.sub("", model[host.end() :] if host else model)


def is_closed_model(value: object) -> bool:
    """Text too large to screen counts as closed."""
    text = value if isinstance(value, str) else str(value)
    return len(text) > _MAX_SCREEN_CHARS or bool(_CLOSED.search(_normalize(text)))


def open_identity(value: object) -> str | None:
    """Return the checkpoint without routing or quantization labels, never guess."""
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_./:@-]{1,256}", value):
        return None
    model = _normalize(value)
    if _CLOSED.search(model):
        return None
    stem = _SUFFIX.sub("", model)
    # Local size tags identify checkpoints. Reject all other opaque revisions.
    if _LOCAL.match(value.lower()):
        stem = re.sub(r":([0-9]+(?:\.[0-9]+)?b)\Z", r"-\1", stem)
    return stem if _OPEN.fullmatch(stem) else None
