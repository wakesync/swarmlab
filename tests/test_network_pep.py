"""Offline host command receipts plus the actual Cedar bundle."""

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from swarmlab.core.network_grants import Slot, identity
from swarmlab.sandbox.network_pep import (
    BASE_RULES,
    CedarAuthzEvaluator,
    NetworkPepManager,
    base_rules,
    tap_rules,
)


class Host:
    def __init__(self) -> None:
        self.now = 1.5
        self.calls: list[str] = []
        self.fail = ""

    def run(self, argv: list[str], stdin: str | None) -> None:
        cmd = " ".join(argv) + " " + (stdin or "")
        self.calls.append(cmd.strip())
        if self.fail and self.fail in cmd:
            raise OSError(cmd)

    def manager(self, path: Path) -> NetworkPepManager:
        return NetworkPepManager(path, self.run, lambda: self.now, 1)


def test_order(tmp_path: Path) -> None:
    host = Host()
    path = tmp_path / "slots.json"
    m = host.manager(path)
    key = m.setup("sandbox", "grant", 500)
    assert key == (0, 1)
    assert [c.split()[0] for c in host.calls] == [
        "nft",
        "ip",
        "sysctl",
        "sysctl",
        "sysctl",
        "ip",
        "ip",
        "nft",
        "ip",
    ]
    assert "permanent" in host.calls[6] and "add element" in host.calls[7]
    m.transition(*key, "stop")
    assert host.calls[-4:] == [
        "nft destroy table netdev swarmlab_tap_0",
        "conntrack -D -s 10.200.0.2",
        'nft destroy element inet swarmlab_egress tap_pair { "tap-sb-0" . 10.200.0.2 }',
        "ip link delete tap-sb-0",
    ]
    host.now = 61.49
    m = host.manager(path)
    with pytest.raises(RuntimeError):
        m.setup("sandbox", "next", 500)
    host.now = 61.5
    with pytest.raises(ValueError):
        m.setup("sandbox", "grant", 500)
    assert m.setup("sandbox", "next", 500) == (0, 2)
    with pytest.raises(ValueError):
        m.transition(*key, "stop")
    m = host.manager(path)
    assert m.slots[0].phase == "quarantined" and m.slots[0].release == 61.5


@pytest.mark.parametrize("failure", ["table netdev", "rp_filter", "link set"])
def test_rollback(tmp_path: Path, failure: str) -> None:
    h = Host()
    m = h.manager(tmp_path / "journal")
    h.fail = failure
    with pytest.raises(OSError):
        m.setup("vm", "g", 100)
    assert h.calls[-1] == "ip link delete tap-sb-0"
    assert m.slots[0].phase == "quarantined" and not m.slots[0].rules


def test_rules() -> None:
    ids = [identity(i) for i in range(16384)]
    assert len({i.mac for i in ids}) == len({i.guest for i in ids}) == 16384
    rules = tap_rules(1)
    assert "ip daddr" not in rules
    assert BASE_RULES.index(
        "ip daddr 198.18.0.1 tcp dport 443 redirect to :19103"
    ) < BASE_RULES.index("tcp dport 443 redirect to :19100")
    assert "ct status dnat accept" in BASE_RULES
    assert "iifname . ip saddr @tap_pair accept" in BASE_RULES
    for term in (
        "06:00:0a:c8:00:06",
        "ip saddr 10.200.0.6",
        "ether type ip6 drop",
        "policy drop",
        "arp operation request",
        "arp operation reply",
    ):
        assert term in rules
    for term in [
        "19100",
        "19101",
        "19103",
        "19104",
        "swarmlab-envoy",
        "tap_pair",
        "0.0.0.0/8",
        "10.0.0.0/8",
        "100.64.0.0/10",
        "127.0.0.0/8",
        "169.254.0.0/16",
        "172.16.0.0/12",
        "192.0.0.0/24",
        "192.0.2.0/24",
        "192.88.99.0/24",
        "192.168.0.0/16",
        "198.18.0.0/15",
        "198.51.100.0/24",
        "203.0.113.0/24",
        "224.0.0.0/4",
        "240.0.0.0/4",
        "::/96",
        "::1/128",
        "::ffff:0:0/96",
        "64:ff9b::/96",
        "64:ff9b:1::/48",
        "100::/64",
        "2001::/32",
        "2001:db8::/32",
        "2002::/16",
        "fc00::/7",
        "fe80::/10",
        "fec0::/10",
        "ff00::/8",
    ]:
        assert term in BASE_RULES


DATA = json.loads(Path("policies/cedar/tests/cases.json").read_text())
AUTH = CedarAuthzEvaluator(DATA["entities"])


@pytest.mark.parametrize("case", DATA["cases"], ids=[c["name"] for c in DATA["cases"]])
def test_bundle(case: dict[str, Any]) -> None:
    principal = case["principal"]
    token = next(
        (e["attrs"]["grant_id"] for e in DATA["entities"] if e["uid"]["id"] == principal), "unknown"
    )
    slot = Slot().bind(principal, token, 120).apply("install")
    assert AUTH.evaluate(slot, 1, 1, case) == case["expect"]


def test_fences(tmp_path: Path) -> None:
    h = Host()
    m = h.manager(tmp_path / "journal")
    key = m.setup("sbx-scrape", "sgr-scrape", 10)
    case = DATA["cases"][2]
    assert m.authorize(AUTH, *key, case) == "Allow"
    with pytest.raises(ValueError):
        m.transition(len(m.slots), 1, "stop")
    assert m.authorize(AUTH, 0, 2, case) == "Deny"
    for ip in ("::ffff:10.0.0.1", "169.254.169.254", "100.64.0.1", "10.8.0.1", "127.0.0.1", "bad"):
        assert (
            m.authorize(AUTH, *key, {**case, "context": {**case["context"], "dst_ip": ip}})
            == "Deny"
        )
    assert AUTH.evaluate(m.slots[0], 1, 10, case) == "Deny"
    m.transition(*key, "revoke")
    assert m.authorize(AUTH, *key, case) == "Deny"


def test_nft_kernel_netns() -> None:
    assert 'meta skuid "swarmlab-envoy"' in base_rules()
    ns = ["sudo", "-n", "unshare", "-n"]
    probe = "command -v nft >/dev/null && command -v ip >/dev/null"
    if not shutil.which("sudo") or subprocess.run([*ns, "sh", "-c", probe]).returncode:
        pytest.skip("passwordless isolated network namespace unavailable")

    script = f"""export LC_ALL=C
nft -f - <<'BASE'
{base_rules(envoy_user="nobody")}
BASE
"""
    teardown = ""
    for index in range(2):
        i = identity(index)
        script += f"""ip tuntap add dev {i.tap} mode tap
ip link set {i.tap} up
nft -f - <<'TAP'
{tap_rules(index)}
TAP
"""
        teardown += f"""nft destroy table netdev swarmlab_tap_{index}
if ! error=$(nft destroy element inet swarmlab_egress tap_pair '{{ "{i.tap}" . {i.guest} }}' 2>&1); then
    [ "$retry" = yes ] && [ "${{error%%
*}}" = 'Error: No such file or directory' ] || exit 1
fi
if ! error=$(ip link delete {i.tap} 2>&1); then
    [ "$retry" = yes ] && [ "$error" = 'Cannot find device "{i.tap}"' ] || exit 1
fi
"""
    script += (
        """nft list ruleset
if error=$(nft -f - 2>&1 <<'BAD'
add rule inet swarmlab_egress input ip saddr @missing_set drop
BAD
); then exit 1; fi
printf '%s\\n' "$error" | grep -Eq 'No such file or directory|does not exist'
for retry in no yes; do
"""
        + teardown
        + """nft destroy table inet swarmlab_egress
done
remaining=$(nft list ruleset)
[ -z "$remaining" ]
"""
    )
    result = subprocess.run(
        [*ns, "sh", "-eu"], input=script, text=True, capture_output=True, timeout=30
    )
    assert result.returncode == 0, result.stderr
    for term in (
        "table inet swarmlab_egress",
        "set tap_pair",
        "set no_egress_v4",
        "set no_egress_v6",
        "chain verify_guest",
        "chain prerouting_nat",
        "chain input",
        "chain forward",
        "chain output",
    ):
        assert term in result.stdout
    assert result.stdout.count("chain ingress") == 2
    for index in range(2):
        assert f"table netdev swarmlab_tap_{index}" in result.stdout
        assert f'"{identity(index).tap}" . {identity(index).guest}' in result.stdout


def test_nft_syntax() -> None:
    nft = shutil.which("nft", path="/usr/sbin:/sbin:/usr/bin:/bin") or shutil.which("nft")
    if not nft:
        pytest.skip("nft unavailable")
    rules = (
        (BASE_RULES + tap_rules(0))
        .replace('"swarmlab-envoy"', '"root"')
        .replace('device "tap-sb-0"', 'device "lo"')
    )
    result = subprocess.run([nft, "-c", "-f", "-"], input=rules, text=True, capture_output=True)
    if result.returncode:
        # Without CAP_NET_ADMIN nft still parses through EOF before netlink initialization.
        assert (
            result.stderr.strip().splitlines()[-1]
            == "netlink: Error: cache initialization failed: Operation not permitted"
        ), result.stderr
        assert all("Error:" not in line for line in result.stderr.splitlines()[:-1]), result.stderr
        broken = subprocess.run(
            [nft, "-c", "-f", "-"], input=rules + "invalid syntax\n", text=True, capture_output=True
        )
        assert "syntax error" in broken.stderr


@pytest.mark.parametrize("phase", ["active", "installing_rules"])
@pytest.mark.parametrize("denied", [False, True])
def test_reboot(tmp_path: Path, phase: str, denied: bool) -> None:
    path = tmp_path / "journal"
    h = Host()
    m = h.manager(path)
    m.setup("s", "t", 500)
    if phase == "installing_rules":
        data = json.loads(path.read_text())
        data["slots"][0].update(phase=phase, rules=False)
        path.write_text(json.dumps(data))

    def run(argv: list[str], stdin: str | None) -> None:
        if "destroy" in argv or "delete" in argv:
            msg = (
                'Cannot find device "tap-sb-0"'
                if argv[0] == "ip"
                else "Error: No such file or directory"
            )
            raise subprocess.CalledProcessError(
                1, argv, stderr="Operation not permitted" if denied else msg
            )

    if denied:
        with pytest.raises(ExceptionGroup):
            NetworkPepManager(path, run, lambda: 10, 1)
        return
    m = NetworkPepManager(path, run, lambda: h.now, 1)
    assert m.slots[0].phase == "quarantined"
    h.now += 59
    with pytest.raises(RuntimeError):
        m.setup("s", "u", 500)
    h.now += 1
    assert m.setup("s", "u", 500) == (0, 2)


def test_clock_and_journal(tmp_path: Path) -> None:
    path = tmp_path / "journal"
    h = Host()
    h.now = 100
    m = h.manager(path)
    key = m.setup("sbx-scrape", "sgr-scrape", 500)
    case = DATA["cases"][2]
    assert m.authorize(AUTH, *key, case) == "Allow"
    h.now = 90
    assert m.authorize(AUTH, *key, case) == "Deny"
    with pytest.raises(ValueError, match="clock rollback"):
        m.transition(*key, "consume")
    m.transition(*key, "revoke")
    assert json.loads(path.read_text())["slots"][0]["grant"] == "revoked"
    h.now = 105
    assert m.authorize(AUTH, *key, case) == "Deny"
    assert m.slots[0].grant == "revoked"
    h.now = 90
    m.transition(*key, "stop")
    assert m.slots[0].release == 100
    assert path.stat().st_mode & 0o777 == 0o600
    original = path.read_text()
    for field, value in [
        ("release", -60),
        ("release", -1),
        ("release", 101),
        ("phase", "other"),
        ("grant", "other"),
        ("rules", 0),
        ("generation", True),
        ("now", "1"),
    ]:
        data = json.loads(original)
        data["slots"][0][field] = value
        path.write_text(json.dumps(data))
        with pytest.raises(ValueError):
            h.manager(path)
    link = tmp_path / "link"
    link.symlink_to(path)
    with pytest.raises(ValueError):
        h.manager(link)


def test_cedar_outside_lock_rechecks_revocation(tmp_path: Path) -> None:
    h = Host()
    manager = h.manager(tmp_path / "journal")
    key = manager.setup("sbx-scrape", "sgr-scrape", 500)

    class RevokingEvaluator(CedarAuthzEvaluator):
        def evaluate(self, slot: Slot, generation: int, now: float, request: dict[str, Any]) -> str:
            assert not manager.lock.locked()
            manager.transition(*key, "revoke")
            return "Allow"

    assert manager.authorize(RevokingEvaluator([]), *key, DATA["cases"][2]) == "Deny"


def test_fifo_journal(tmp_path: Path) -> None:
    path = tmp_path / "journal"
    os.mkfifo(path)
    with pytest.raises(ValueError, match="regular file"):
        Host().manager(path)


def test_unused_release(tmp_path: Path) -> None:
    path = tmp_path / "journal"
    h = Host()
    h.manager(path)
    assert h.manager(path).slots[0].release == -60
    data = json.loads(path.read_text())
    for release in (-1, -999):
        data["slots"][0]["release"] = release
        path.write_text(json.dumps(data))
        with pytest.raises(ValueError, match="inconsistent slot"):
            h.manager(path)


@pytest.mark.parametrize("bad", [True, False, None, "0", 1.0, -1, 2])
def test_invalid_handles(tmp_path: Path, bad: Any) -> None:
    m = Host().manager(tmp_path / "journal")
    m.setup("sbx-scrape", "sgr-scrape", 10)
    case = DATA["cases"][2]
    for index, generation in ((bad, 1), (0, bad)):
        assert m.authorize(AUTH, index, generation, case) == "Deny"
        for op in ("consume", "revoke", "stop"):
            with pytest.raises(ValueError):
                m.transition(index, generation, op)
    assert m.authorize(AUTH, 0, 1, case) == "Allow"


@pytest.mark.parametrize("request_data", [None, [], {}, {"context": {}}, {"context": []}])
def test_invalid_request(tmp_path: Path, request_data: Any) -> None:
    m = Host().manager(tmp_path / "journal")
    key = m.setup("sbx-scrape", "sgr-scrape", 10)
    assert m.authorize(AUTH, *key, request_data) == "Deny"
