export PYTHONDONTWRITEBYTECODE := "1"

check:
    SHADOW_STACK_PATCH_GUARD_BASE="${SHADOW_STACK_PATCH_GUARD_BASE:-HEAD}" uv run --locked shadow-stack gate all --no-cache

lint:
    uv run --locked shadow-stack gate lint

types:
    uv run --locked shadow-stack gate types

arch:
    uv run --locked shadow-stack gate arch runtime_lint hygiene

docs:
    uv run --locked shadow-stack gate docs

test:
    uv run --locked shadow-stack gate test

fmt:
    uv run --locked ruff format --no-cache src tests scripts
