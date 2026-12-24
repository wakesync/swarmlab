import csv
import hashlib
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/witness_split_trial.py"
CMD = [sys.executable, "-B", str(SCRIPT)]
INDEX = "verifier-indexer"
FIELDS = ["stage", "cluster", "profile", "patch", "arm", "replay", "lock", "k", "warmup", "reps"]
NAMES = [
    *FIELDS,
    "host",
    "pin",
    "attempt",
    "qual_id",
    "binary_sha256",
    "teardown",
    "verdict",
    "reject_class",
    "primary",
    "circuit",
    "rss_kib",
    "pin_s",
    "wall_s",
    "qual_wall_s",
]


def fixture() -> list[list[str]]:
    out = subprocess.run([*CMD, "--dry-run", "--stage", "2"], capture_output=True, text=True)
    assert out.returncode == 0 and "host hours" in out.stderr
    plan = list(csv.reader(out.stdout.splitlines()))
    assert plan.pop(0) == FIELDS
    first = subprocess.check_output([*CMD, "--dry-run"], text=True)
    assert len(plan) == 29 and plan[:21] == list(csv.reader(first.splitlines()))[1:]
    rows: list[list[str]] = []
    for i, row in enumerate(plan):
        _, cluster, p, patch, arm, replay, *_ = row
        b = arm == "B"
        head = [*row, "robot-swarm-6", "2", str(i)]
        if patch.startswith("reject-"):
            wall = "0" if patch == "reject-static" else "100"
            rows.append([*head, "", "", "ok", "reject", patch, "", "", "", "0", wall, ""])
        else:
            value = {"frontier": 1, "base": 2, "slow": 3}[patch]
            metrics = [str(value + int(replay) * 0.0001), "3.05" if p == INDEX else ""]
            costs = ["100", "50" if b else "100", "110", "80" if b and replay == "1" else ""]
            proof = [cluster if b else "", "a" * 64, "ok", "accept", ""]
            rows.append(head + proof + metrics + costs)
    return rows


def save(path: Path, rows: list[list[str]]) -> str:
    with path.open("w", newline="") as f:
        csv.writer(f).writerows([NAMES, *rows])
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_trial(tmp_path: Path) -> None:
    rows = fixture()
    prior = tmp_path / "first.csv"
    full = tmp_path / "both.csv"
    first = save(prior, rows[:21])
    cmd = [*CMD, "--analyze", str(prior), "--sha256", first]
    result = subprocess.run(cmd, capture_output=True)
    assert result.returncode == 2 and b"CONTINUE" in result.stdout
    cmd = [*CMD, "--stage", "2", "--prior", str(prior), "--prior-sha256", first]
    cmd += ["--analyze", str(full), "--sha256"]

    def check(data: list[list[str]], digest: str = "") -> int:
        actual = save(full, data)
        outcome = subprocess.run([*cmd, digest or actual], capture_output=True)
        assert outcome.stdout.rstrip().endswith(b"PASS" if not outcome.returncode else b"FAIL")
        return outcome.returncode

    assert check(rows) == 0
    assert check(rows[:-1]) == 1
    assert check(rows + rows[-1:]) == 1
    assert check(rows[:-2] + rows[-2:][::-1]) == 1
    original = save(full, rows)
    rows[-1][-4] = "101"
    assert check(rows, original) == 1
    rows[0][12] = "changed"
    assert check(rows) == 1


def test_invalid_evidence(tmp_path: Path) -> None:
    rows = fixture()
    path = tmp_path / "trial.csv"
    names = NAMES
    b = next(r for r in rows if r[2:6] == [INDEX, "frontier", "B", "2"])
    for row, key, value in [
        (rows[0], "reject_class", "reject-build"),
        (rows[0], "pin_s", "1"),
        (rows[1], "primary", "1"),
        (b, "binary_sha256", "b" * 64),
        (b, "qual_id", "other"),
        (b, "teardown", "failed"),
        (b, "attempt", "0"),
        (b, "pin", "3"),
        (b, "circuit", "nan"),
        (b, "rss_kib", "999999"),
        (b, "primary", "1.005"),
        (b, "replay", "1"),
    ]:
        index = names.index(key)
        old = row[index]
        row[index] = value
        assert invalid(path, rows), key
        row[index] = old
    for key, value in [("pin_s", "100"), ("primary", "5"), ("circuit", "3.3")]:
        data = fixture()
        for r in data:
            if r[2:5] == [INDEX, "base", "B"]:
                r[names.index(key)] = value
        assert invalid(path, data)


def invalid(path: Path, rows: list[list[str]]) -> bool:
    prior = path.with_name("prior.csv")
    first = save(prior, rows[:21])
    cmd = [*CMD, "--stage", "2", "--prior", str(prior), "--prior-sha256", first]
    cmd += ["--analyze", str(path), "--sha256", save(path, rows)]
    outcome = subprocess.run(cmd, capture_output=True)
    return outcome.returncode == 1 and outcome.stdout.endswith(b"FAIL\n")
