"""Run the same mandatory Cedar checks in pytest and uv run --locked shadow-stack gate all."""

import subprocess
import sys
from pathlib import Path


def test_cedar_schema_cases_and_mutations() -> None:
    runner = Path(__file__).resolve().parents[1] / "policies/cedar/check.py"
    subprocess.run([sys.executable, "-B", str(runner)], check=True)
