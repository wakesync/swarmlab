check:
    python3 -B scripts/gate.py all

lint:
    python3 -B scripts/gate.py lint

types:
    python3 -B scripts/gate.py types

arch:
    python3 -B scripts/gate.py arch

docs:
    python3 -B scripts/gate.py docs

test:
    python3 -B scripts/gate.py test

fmt:
    uv run --locked ruff format --no-cache src tests scripts
