import csv
from pathlib import Path

import pytest


def test_trial(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from scripts.witness_split_trial import EXTRA, FIELDS, analyze, schedule

    path = tmp_path / "trial.csv"
    plan = schedule(1224)
    rows: list[list[str]] = []
    for i, row in enumerate(plan):
        patch = row[2]
        if patch == "known-reject":
            measurements = ["reject", "", "", ""]
        else:
            value = {"frontier": "1", "base": "2", "slow": "3"}[patch]
            measurements = ["accept", value, value if row[1] == "verifier-indexer" else "", "100"]
        rows.append([*row, "host", "2", str(i), "ok", *measurements, "20", "30"])

    def check() -> bool:
        with path.open("w", newline="") as f:
            csv.writer(f).writerows([FIELDS + EXTRA, *rows])
        return analyze(plan, path)

    assert check()
    for index, value in [(5, "v1"), (10, "other"), (12, "1"), (13, "failed"), (14, "cancelled")]:
        original = rows[0][index]
        rows[0][index] = value
        with pytest.raises(ValueError):
            check()
        rows[0][index] = original
    for row in rows:
        if row[4] == "B" and row[2] == "base":
            row[15] = "2.02"
    assert not check()
    rows.pop()
    with pytest.raises(ValueError):
        check()
