import itertools
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from swarmlab.sandbox.scan import ScanError, bounded


def _child(pid: int) -> int:
    children = Path(f"/proc/{pid}/task/{pid}/children")
    for _ in range(300):
        try:
            ids = children.read_text().split()
        except (FileNotFoundError, ProcessLookupError):
            break
        if ids:
            return int(ids[0])
        time.sleep(0.01)
    raise AssertionError(f"no child of {pid}")


def _alive(pid: int) -> bool:
    try:
        return Path(f"/proc/{pid}/stat").read_text().split()[2] != "Z"
    except (FileNotFoundError, ProcessLookupError):
        return False


@pytest.mark.skipif(sys.platform != "linux", reason="procfs")
@pytest.mark.parametrize("mode", ["cpu", "git"])
def test_killed_caller(tmp_path: Path, mode: str) -> None:
    env = dict(os.environ, TMPDIR=str(tmp_path), PYTHONPATH="src", SWARMLAB_SCAN_SECONDS="2")
    with subprocess.Popen([sys.executable, "-B", __file__, mode], env=env) as caller:
        try:
            monitor = _child(caller.pid)
            worker = _child(monitor)
            pids = [monitor, worker]
            if mode == "git":
                pids.append(_child(worker))
            time.sleep(0.3)
            assert all(map(_alive, pids))
        finally:
            caller.kill()
            caller.wait()
    for _ in range(150):
        if not any(map(_alive, pids)):
            break
        time.sleep(0.01)
    assert not any(map(_alive, pids))
    assert not list(tmp_path.iterdir())


def test_invalid_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SWARMLAB_SCAN_SECONDS", "1e200")
    with pytest.raises(ScanError):
        bounded(len, "")


if __name__ == "__main__":
    if sys.argv[1] == "cpu":
        bounded(sum, itertools.count())
    else:
        bounded(subprocess.run, ["git", "-c", "alias.block=!sleep 10", "block"])
