import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from swarmlab.contracts.models import MetricDirection as Direction
from swarmlab.rsi.controlled_ab import (
    Design,
    Event,
    Pack,
    Trace,
    canonical,
    digest,
    emit,
    load,
    run,
    sign_test,
    summarize,
)


def design() -> Design:
    p = Pack(problem="P", witness="v1", content_sha256=digest("input"))
    return Design(
        arm_x="X",
        arm_y="Y",
        problem_pack=p,
        pack_lock_sha256=digest(p.model_dump()),
        seeds=(7, 3),
        baseline=0.0,
        max_tokens=4,
        max_witness_calls=4,
        max_cost_usd=4.0,
        max_wall_seconds=4.0,
    )


def execute(d: Design, s: int, a: str) -> list[Event]:
    return [
        Event(
            seed=s,
            arm=a,
            pack_lock_sha256=d.pack_lock_sha256,
            step=i,
            cost_usd=i,
            tokens=i,
            witness_calls=i,
            wall_seconds=i,
            verified_score=2 if a == "X" or i == 2 else 1,
            verified=s == 7 or a == "X",
            receipt_id=f"{a}{s}{i}\n# injected",
        )
        for i in (1, 2)
    ]


def test_paired() -> None:
    trace = run(design(), execute)
    assert [e.arm for e in trace.events[::2]] == list("XYYX")
    r = summarize(trace, 2, Direction.MAXIMIZE)
    assert r == summarize(trace, 2, Direction.MAXIMIZE)
    a, b = r["pairs"]
    assert a["x"]["aupc"] == {"cost_usd": 1.5, "witness_calls": 1.5}
    assert a["y"]["aupc"]["cost_usd"] == 1.25
    assert a["y_over_x"]["tokens"] == {"exact": 2}
    assert b["y_over_x"]["cost_usd"] == {"lower": 2}
    assert b["y"]["censored"] and b["y"]["best"] is None and b["y"]["to_target"] is None
    assert b["y"]["failure"] == "verifier_reject"
    assert r["tests"]["aupc_cost_usd"]["wins"] == 2
    assert r["tests"]["tokens"]["verdict"] == "inconclusive"
    assert digest({k: v for k, v in r.items() if k != "receipt_digest"}) == r["receipt_digest"]


def test_minimize_and_ties() -> None:
    trace = run(design().model_copy(update={"baseline": 3.0}), execute)
    r = summarize(trace, 1, Direction.MINIMIZE)
    assert r["pairs"][0]["y_over_x"]["wall_seconds"] == {"upper": 0.5}
    assert r["tests"]["tokens"]["losses"] == r["tests"]["tokens"]["indeterminate"] == 1
    assert summarize(trace, 2, Direction.MINIMIZE)["tests"]["tokens"]["ties"] == 1
    assert sign_test([1] * 6 + [0]) == dict(
        wins=6, losses=0, ties=1, one_sided=1 / 64, two_sided=2 / 64, verdict="X"
    )
    assert sign_test([-1] * 6)["one_sided"] == 1


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        ("step", 1),
        ("tokens", 0),
        ("witness_calls", 0),
        ("witness_calls", 1),
        ("tokens", 10**400),
        ("cost_usd", 0),
        ("wall_seconds", 0),
        ("tokens", 5),
        ("cost_usd", -1),
        ("wall_seconds", float("nan")),
        ("verified_score", float("inf")),
        ("verified", "true"),
        ("pack_lock_sha256", "a" * 64),
        ("verified_score", None),
    ],
)
def test_fail_closed(field: str, bad: Any) -> None:
    t = run(design(), execute)
    with pytest.raises(ValueError):
        e = Event.model_validate({**t.events[1].model_dump(), field: bad})
        summarize(
            Trace(design=t.design, events=(t.events[0], e, *t.events[2:])), 2, Direction.MAXIMIZE
        )


def test_lock() -> None:
    with pytest.raises(ValueError):
        run(design().model_copy(update={"pack_lock_sha256": "0" * 64}), execute)


def test_output(tmp_path: Path) -> None:
    t = run(design(), execute)
    r = summarize(t, 2, Direction.MAXIMIZE)
    emit(tmp_path, r)
    path = tmp_path / "experiment_receipt.json"
    assert load(path) == t
    assert "injected" not in (tmp_path / "summary.md").read_text()
    r["trace"]["events"][0]["verified_score"] = 99
    for text in [canonical(r), '{"a":1,"a":2}', '{"x":NaN}', '{"x":Infinity}']:
        path.write_text(text)
        with pytest.raises(ValueError):
            load(path)
    r = summarize(t, 2, Direction.MAXIMIZE)
    link = tmp_path / "link"
    link.symlink_to(tmp_path)
    with pytest.raises(OSError):
        emit(link / "child", r)
    out = tmp_path / "out"
    out.mkdir()
    (out / "experiment_receipt.json").symlink_to(path)
    with pytest.raises(OSError):
        emit(out, r)
    assert path.read_text() == text


def test_cli(tmp_path: Path) -> None:
    cmd = [
        sys.executable,
        str(Path(__file__).resolve().parents[1] / "scripts/run_controlled_ab.py"),
    ]
    subprocess.run([*cmd, "demo-verify", "--out-dir", str(tmp_path)], check=True)
    result = subprocess.check_output(
        [
            *cmd,
            "summarize",
            "--trace",
            str(tmp_path / "experiment_receipt.json"),
            "--target",
            "2",
            "--direction",
            "maximize",
            "--out-dir",
            str(tmp_path / "new"),
            "--json",
        ]
    )
    assert json.loads(result)["tests"]["tokens"]["indeterminate"] == 6
    bad = tmp_path / "deep"
    bad.write_text("[" * 2000 + "]" * 2000)
    proc = subprocess.run(
        [
            *cmd,
            "summarize",
            "--trace",
            str(bad),
            "--target",
            "2",
            "--direction",
            "maximize",
            "--out-dir",
            str(tmp_path),
        ],
        capture_output=True,
    )
    assert proc.returncode == 2 and b"Traceback" not in proc.stderr


@pytest.mark.parametrize("infra", [True, False])
def test_early_stop(infra: bool) -> None:
    d = design().model_copy(update={"seeds": tuple(range(6)), "max_cost_usd": 10.0})

    def trial(d: Design, s: int, a: str) -> list[Event]:
        e = execute(d, s, a)[0]
        if a == "X":
            return [e.model_copy(update={"verified": True, "cost_usd": 9.0})]
        return [
            e.model_copy(
                update={
                    "verified": False,
                    "wall_seconds": 1 if infra else 4,
                    "failure": "infra_error" if infra else None,
                }
            )
        ]

    r = summarize(run(d, trial), 2, Direction.MAXIMIZE)
    assert r["pairs"][0]["y_over_x"]["cost_usd"]["lower"] < 1
    assert r["pairs"][0]["infra_quarantined"] is infra
    for t in r["tests"].values() if infra else [r["tests"]["cost_usd"]]:
        assert t["indeterminate"] == 6 and t["wins"] == t["ties"] == t["losses"] == 0
        assert t["verdict"] == "inconclusive"


def test_exact_curve() -> None:
    def trial(d: Design, s: int, a: str) -> list[Event]:
        return [
            e.model_copy(update={"verified": True, "verified_score": 0.1, "cost_usd": e.step * 0.3})
            for e in execute(d, s, a)[: 1 if a == "X" else 2]
        ]

    t = run(design().model_copy(update={"seeds": tuple(range(6))}), trial)
    for k in ("aupc_cost_usd", "aupc_witness_calls"):
        result = summarize(t, 1, Direction.MAXIMIZE)["tests"][k]
        assert result["ties"] == 6 and result["wins"] == result["losses"] == 0


@pytest.mark.parametrize(
    ("direction", "score", "target", "invalid"),
    [(Direction.MAXIMIZE, 0, 2, 0), (Direction.MINIMIZE, 2, 0, 2)],
)
def test_baseline(direction: Direction, score: int, target: int, invalid: int) -> None:
    def trial(d: Design, s: int, a: str) -> list[Event]:
        return [
            execute(d, s, a)[0].model_copy(
                update={
                    "verified": a == "X",
                    "verified_score": score,
                    "witness_calls": int(a == "X"),
                }
            )
        ]

    t = run(design().model_copy(update={"baseline": 1.0}), trial)
    r = summarize(t, target, direction)
    assert r["tests"]["aupc_cost_usd"]["ties"] == 2
    assert r["pairs"][0]["x"]["aupc"]["cost_usd"] == 1
    assert r["pairs"][0]["y"]["failure"] == "stopped"
    assert r["pairs"][0]["y"]["best"] is None
    with pytest.raises(ValueError):
        summarize(t, invalid, direction)


def test_receipts_and_hit() -> None:
    t = run(design(), execute)
    events = list(t.events)
    events[1] = events[1].model_copy(update={"verified": False, "failure": "infra_error"})
    p = summarize(Trace(design=t.design, events=tuple(events)), 2, Direction.MAXIMIZE)["pairs"][0]
    assert p["infra_quarantined"] and p["x"]["failure"] is None
    events[-3] = events[-3].model_copy(update={"receipt_id": events[0].receipt_id})
    with pytest.raises(ValueError, match="duplicate receipt"):
        summarize(Trace(design=t.design, events=tuple(events)), 2, Direction.MAXIMIZE)
    with pytest.raises(ValueError):
        summarize(t, 10**400, Direction.MAXIMIZE)
    events = list(t.events)
    events[0] = events[0].model_copy(update={"cost_usd": 5e-324})
    with pytest.raises(ValueError, match="ratio"):
        summarize(Trace(design=t.design, events=tuple(events)), 2, Direction.MAXIMIZE)


def test_read_boundary(tmp_path: Path) -> None:
    emit(tmp_path, summarize(run(design(), execute), 2, Direction.MAXIMIZE))
    path = tmp_path / "experiment_receipt.json"
    link = tmp_path / "link"
    link.symlink_to(path)
    parent = tmp_path / "parent"
    parent.symlink_to(tmp_path)
    for bad in (link, parent / path.name):
        with pytest.raises(OSError):
            load(bad)
    fifo = tmp_path / "fifo"
    os.mkfifo(fifo)
    with pytest.raises(ValueError):
        load(fifo)
    with path.open("ab") as stream:
        stream.truncate(16 * 1024 * 1024 + 1)
    with pytest.raises(ValueError, match="invalid receipt file"):
        load(path)
    path.write_text('{"extra":-Infinity}')
    with pytest.raises(ValueError, match="constant"):
        load(path)


@pytest.mark.parametrize("existing", ["summary.md", "experiment_receipt.json"])
def test_publish_collision(tmp_path: Path, existing: str) -> None:
    r = summarize(run(design(), execute), 2, Direction.MAXIMIZE)
    with pytest.raises(ValueError):
        emit(tmp_path / "unused" / "..", r)
    path = tmp_path / existing
    path.write_text("original")
    with pytest.raises(FileExistsError):
        emit(tmp_path, r)
    assert list(tmp_path.iterdir()) == [path] and path.read_text() == "original"
