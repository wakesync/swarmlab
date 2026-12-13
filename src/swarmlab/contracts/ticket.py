"""Closed ASCII contracts. Decoding establishes syntax, not authority."""

from __future__ import annotations

import base64
import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any, cast

DOMAINS = dict(
    sjt1="jobticket",
    sur1="usage-receipt",
    sce1="commit-evidence",
    snr1="nonredemption",
    ssa1="settlement-ack",
    request="job-request",
    launch="launch",
)
ID = "[a-z0-9][a-z0-9_-]{0,63}"
PART = "[a-z0-9][a-z0-9._-]{0,62}"
MAX = 9007199254740991
LIMITS = dict(
    vcpus=(1, 8),
    mem_mib=(128, 8192),
    work_mib=(32, 4096),
    runtime_s=(1, 86400),
    op_timeout_s=(1, 1800),
    infer_tokens=(0, MAX),
)


def require(ok: object):
    if not ok:
        raise ValueError("invalid ticket contract")


def reject(_: Any):
    raise ValueError("invalid number")


def integer(token: str):
    require(len(token) <= 16 and re.fullmatch("0|[1-9][0-9]*", token))
    require(int(token) <= MAX)
    return int(token)


def pairs(items: list[tuple[str, Any]]):
    require(len({k for k, _ in items}) == len(items))
    return dict(items)


def canonical_bytes(p: dict[str, Any]):
    def check(x: Any, depth: int):
        require(depth <= 4)
        if type(x) is dict:
            for k, v in cast(dict[str, Any], x).items():
                require(type(k) is str)
                check(k, depth + 1)
                check(v, depth + 1)
        elif type(x) is str:
            require(x.isascii() and x.isprintable() and '"' not in x and "\\" not in x)
        else:
            require(type(x) is int and 0 <= x <= MAX)

    check(p, 0)
    return json.dumps(p, sort_keys=True, separators=(",", ":")).encode("ascii")


def strict(raw: bytes) -> dict[str, Any]:
    require(type(raw) is bytes and len(raw) <= 8192 and raw.isascii() and b"\\" not in raw)
    try:
        obj = json.loads(
            raw,
            object_pairs_hook=pairs,
            parse_float=reject,
            parse_constant=reject,
            parse_int=integer,
        )
    except RecursionError as error:
        raise ValueError("depth") from error
    require(canonical_bytes(obj) == raw)
    return obj


def fields(p: dict[str, Any], names: str):
    require(type(p) is dict and set(p) == set(names.split()))


def validate(tag: str, p: dict[str, Any]):
    require(type(p) is dict)
    common = "v iss kid "
    node = common + "ticket node inc ts "
    evidence = node + "nonce aud epoch "
    if tag == "sjt1":
        fields(
            p,
            common
            + "aud exp iat kind limits nbf net nonce profile work"
            + (" sub" if "sub" in p else ""),
        )
        fields(p["work"], "repo commit workload")
        require(p["net"] == {"mode": "none"})
        limits = p["limits"]
        fields(limits, " ".join(LIMITS))
        for name, (lo, hi) in LIMITS.items():
            require(type(limits[name]) is int and lo <= limits[name] <= hi)
        require(limits["op_timeout_s"] <= limits["runtime_s"])
    elif tag == "sur1":
        fields(
            p,
            node
            + "exec exit kind measure profile used"
            + (" result" if "result" in p or p.get("exit") == "ok" else ""),
        )
        fields(
            p["used"],
            "vcpus mem_mib work_mib elapsed_ms run_ms overrun_ms infer_tokens infer_unreconciled egress_requests egress_bytes",
        )
        require(all(type(n) is int for n in p["used"].values()))
    elif tag == "sce1":
        fields(p, evidence + "exec launch request sub")
    elif tag == "snr1":
        fields(
            p, evidence + "reason" + (" attempt" if p.get("reason") == "released_precommit" else "")
        )
    elif tag == "ssa1":
        fields(
            p,
            common
            + "nonce ticket path evidence ts"
            + (" commit exec" if p.get("path") == "settled" else ""),
        )
    elif tag == "request":
        fields(
            p,
            "repo commit workload profile vcpus mem_mib work_mib timeout_s patch_sha256 owner ticket route manifest",
        )
        require(p["route"] == "POST /v1/verify")
    elif tag == "launch":
        fields(p, "epoch exec manifest request ticket")
    else:
        raise ValueError("unknown domain")
    if tag not in ("request", "launch"):
        require(p["v"] == 1)
    patterns = dict(
        iss=ID,
        kid=ID,
        node=ID,
        profile=ID,
        workload=ID,
        sub="steward:" + ID,
        owner="steward:" + ID,
        aud=f"swarmlab:{ID}:{ID}:[0-9a-f]{{16}}",
        repo="/".join([PART] * 3),
        kind="verify|session",
        exit="ok|job_error|timeout|cancelled|launch_failed|operator_failure",
        measure="complete|partial|unknown",
        path="settled|released|conflict_held",
        reason="expired_unpresented|released_precommit",
        commit="[0-9a-f]{64}" if tag == "ssa1" else "[0-9a-f]{40}([0-9a-f]{24})?",
    )
    for length, names in [
        (16, "inc"),
        (32, "nonce exec attempt"),
        (64, "ticket result launch request evidence patch_sha256 manifest"),
    ]:
        patterns.update({name: f"[0-9a-f]{{{length}}}" for name in names.split()})
    for key, value in (p | p.get("work", {})).items():
        if key in patterns:
            require(type(value) is str and re.fullmatch(patterns[key], value))
        elif key not in ("work", "limits", "used", "net", "route"):
            require(type(value) is int)
    if "node" in p and "aud" in p:
        require(p["aud"].endswith(":" + p["node"] + ":" + p["inc"]))


def signed_bytes(tag: str, p: dict[str, Any]):
    raw = canonical_bytes(p)
    validate(tag, p)
    return f"swarmlab.{DOMAINS[tag]}.v1\n".encode() + raw


def digest(tag: str, p: dict[str, Any]):
    return hashlib.sha256(signed_bytes(tag, p)).hexdigest()


def ticket_signed_bytes(p: dict[str, Any]):
    return signed_bytes("sjt1", p)


def receipt_signed_bytes(p: dict[str, Any]):
    return signed_bytes("sur1", p)


def ticket_id(p: dict[str, Any]):
    return digest("sjt1", p)


def receipt_id(p: dict[str, Any]):
    return digest("sur1", p)


def request_digest(p: dict[str, Any]):
    return digest("request", p)


def b64(raw: bytes):
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


def unb64(text: str):
    require(re.fullmatch("[A-Za-z0-9_-]+", text))
    raw = base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))
    require(b64(raw) == text)
    return raw


def encode(p: dict[str, Any], sig: bytes, tag: str = "sjt1"):
    require(tag in ("sjt1", "sur1", "sce1", "snr1", "ssa1") and len(sig) == 64)
    signed_bytes(tag, p)
    wire = ".".join((tag, b64(canonical_bytes(p)), b64(sig)))
    require(len(wire) <= 8192)
    return wire


def decode(wire: str, tag: str = "sjt1"):
    require(type(wire) is str and len(wire) <= 8192 and wire.isascii())
    actual, data, signature = wire.split(".")
    require(actual == tag)
    p, sig = strict(unb64(data)), unb64(signature)
    require(encode(p, sig, tag) == wire)
    return p, sig


@dataclass(frozen=True)
class JobTicket:
    payload: bytes

    def __post_init__(self):
        ticket_signed_bytes(strict(self.payload))


@dataclass(frozen=True)
class UsageReceipt:
    payload: bytes

    def __post_init__(self):
        receipt_signed_bytes(strict(self.payload))
