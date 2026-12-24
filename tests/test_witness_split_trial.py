import csv
import subprocess
import sys
from pathlib import Path


def test_trial(tmp_path: Path) -> None:
    path = tmp_path / "trial.csv"
    cmd = [
        sys.executable,
        "-B",
        str(Path(__file__).resolve().parents[1] / "scripts/witness_split_trial.py"),
    ]
    plan = list(csv.reader(subprocess.check_output([*cmd, "--dry-run"], text=True).splitlines()))
    fields = plan.pop(0)
    extra = [
        "host",
        "pin",
        "attempt",
        "teardown",
        "verdict",
        "primary",
        "circuit",
        "rss_kib",
        "pin_s",
        "wall_s",
    ]
    assert len(plan) == 256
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
            csv.writer(f).writerows([fields + extra, *rows])
        return subprocess.run([*cmd, "--analyze", str(path)], capture_output=True).returncode == 0

    assert check()
    for index, value in [(5, "v1"), (10, "other"), (12, "1"), (13, "failed"), (14, "cancelled")]:
        original = rows[0][index]
        rows[0][index] = value
        assert not check()
        rows[0][index] = original
    for row in rows:
        if row[4] == "B" and row[2] == "base":
            row[15] = "2.02"
    assert not check()
    rows.pop()
    assert not check()
