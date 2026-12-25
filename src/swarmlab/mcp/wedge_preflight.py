"""Offline review of one immutable public release. No release/override writer exists yet.

New flat layout: board.json (arena-snapshot-v1), witness.hex and board.hex
(lowercase, optional final LF), manifest.json (join public manifest restricted to
public=true, public_problem_ids=[one ID], pack_lock_sha256), join.json (exact
MCP_PROTOTYPE stdio template), server.json (public=true, pack_id, problem_id,
flags mapping every FLAGS name to a boolean). Optional README.md, receipt.json
(one exact VerificationReceipt from the board) and override.json. Only registered
hills with fixed command and base pins qualify. Board and Witness pins must differ. Pack bytes come from this checkout,
not from the candidate. This checks a configuration, not a running server.

New override: sign POLICY_DOMAIN followed by canonical JSON bytes of
{release_sha256, allow} with allow the sorted, nonempty list of enabled flags;
add signature_hex. release_sha256 hashes the canonical filename -> raw SHA256
map excluding override.json. No text finding is waivable. The operator must
freeze the directory through publication and protect the report parent.
"""

from __future__ import annotations

import hashlib
import html
import ipaddress
import json
import os
import re
import secrets
import socket
import stat
import tempfile
import unicodedata
from collections.abc import Generator, Iterable, Iterator, Mapping
from contextlib import contextmanager, suppress
from dataclasses import asdict, dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import cast
from urllib.parse import unquote

from swarmlab.contracts import EvidenceLevel, canonical_json_bytes
from swarmlab.contracts.atomic import atomic_place_new
from swarmlab.contracts.ed25519 import verify
from swarmlab.contracts.open_weight import is_closed_model
from swarmlab.contracts.secret_guard import detect_credential, normalize_for_detection
from swarmlab.mcp import board_signer as board
from swarmlab.mcp.join_cli import (
    KNOWN_REPO_HELD_OUT_BY_PACK,
    KNOWN_REPO_HELD_OUT_PROBLEM_IDS,
    assert_public_arena_record,
    load_public_manifest,
    verify_receipt_file,
)

FLAGS = ("monetization", "token_enabled", "unreviewed_claims")
POLICY_DOMAIN = b"swarmlab:wedge-policy:v1\0"
_REQUIRED = {"board.json", "witness.hex", "board.hex", "manifest.json", "server.json", "join.json"}
_ALLOWED = _REQUIRED | {"README.md", "receipt.json", "override.json"}
_JOIN = {
    "mcpServers": {
        "swarmlab": {
            "command": "uv",
            "args": [
                "run",
                "--directory",
                "/path/to/swarmlab",
                "python",
                "-m",
                "swarmlab.mcp",
                "--transport",
                "stdio",
            ],
        }
    }
}
_LIMITS = (
    "Offline text screen only; no images, archives, opaque encodings or hidden claims. "
    "May miss Greek or Cyrillic look-alikes, split names or addresses, base64, Markdown obfuscation, "
    "unusual addresses, other DNS suffixes (lan, corp, intranet, home.arpa), local paths (var, mnt, opt, srv, tilde), "
    "and commercial prose (token or wallet pitches, presale, staking, prices). Unicode dashes and the minus sign are folded. "
    "README allows ordinary one-word task names unless qualified or on the same line as their exact pack ID; "
    "a pack named in words, or on another line, can pass. Rounding: nearest and paths like docs/ledger can be flagged. "
    "Contributor handles are not checked against model or task IDs. Generic model tier words are ignored even in JSON keys. "
    "Documented client names are allowed in prose; Nova folding scheme can be flagged as a model. "
    "README also exempts -O1 to -O3, astral, and command before a word starting with r. "
    "Names ending in .env.local, threading.local or .local.json pass everywhere. "
    "Four-part loopback IPv4 and IPv6 loopback literals are refused, including the local HTTP example; "
    "localhost and bare short forms like 127.1 pass. "
    "Undotted loopback numbers are checked only immediately after // to allow field primes. "
    "Other integer counts and versions can look like private IPs. "
    "Trust caller pins and checkout. Board signature covers evidence level and contributor; "
    "Witness signature covers replay and security acceptance, not evidence level. "
    "No freshness, live server or actual isolation check. Positions are one-based JSON traversal "
    "ordinals, entry or filename indices, or README lines; zero denotes a file-wide check. First failure only."
)


@dataclass(frozen=True)
class Report:
    verdict: str
    role: str
    rule: str
    position: int = 0
    limitations: str = _LIMITS

    def markdown(self) -> str:
        return f"# {self.verdict}\n\n{self.role}: {self.rule} (position {self.position})\n\n{self.limitations}\n"


@contextmanager
def _directory(path: Path) -> Generator[int]:
    if ".." in path.parts:
        raise ValueError
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_NONBLOCK
    fd = os.open(path.anchor or ".", flags)
    try:
        for part in path.parts[bool(path.anchor) :]:
            child = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


def _read(parent: int, name: str, limit: int) -> bytes:
    if not stat.S_ISREG(os.stat(name, dir_fd=parent, follow_symlinks=False).st_mode):
        raise OSError
    fd = os.open(name, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW, dir_fd=parent)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
            raise OSError
        data = stream.read(limit + 1)
        if len(data) != info.st_size:
            raise OSError
        return data


def _discard(parent: int, staging: str, names: Iterable[str]) -> None:
    # Reopen by staging name: once renamed it is absent, so a published report is never emptied.
    with suppress(OSError):
        folder = os.open(staging, os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY, dir_fd=parent)
        try:
            for name in names:
                with suppress(FileNotFoundError):
                    os.unlink(name, dir_fd=folder)
        finally:
            os.close(folder)
        os.rmdir(staging, dir_fd=parent)


def publish(output: Path, report: Report, *, release: Path) -> None:
    """Place both reports in a new directory in one step, never replacing an existing path.

    A failure before the rename leaves no output. If only the final parent fsync
    fails, this raises but the complete report stays in place.
    """
    if output.name in ("", ".."):
        raise ValueError
    with _directory(output.parent) as parent, _directory(release) as source:
        if os.path.samestat(os.fstat(parent), os.fstat(source)):
            raise ValueError
        files = {
            "preflight.md": report.markdown().encode(),
            "preflight.json": (json.dumps(asdict(report), sort_keys=True) + "\n").encode(),
        }
        staging = f".wedge-preflight-{secrets.token_hex(8)}"
        os.mkdir(staging, 0o700, dir_fd=parent)
        try:
            folder = os.open(staging, os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY, dir_fd=parent)
            try:
                flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
                for name, data in files.items():
                    with os.fdopen(os.open(name, flags, 0o600, dir_fd=folder), "wb") as handle:
                        handle.write(data)
                        handle.flush()
                        os.fsync(handle.fileno())
                os.fsync(folder)
            finally:
                os.close(folder)
            # Name the parent by its open handle so a swapped path cannot redirect the rename.
            base = Path(f"/proc/self/fd/{parent}")
            atomic_place_new(base / staging, base / output.name)
        except BaseException:
            _discard(parent, staging, files)
            raise
        os.fsync(parent)


def _hosts(path: Path | None) -> tuple[str, ...]:
    if path is None:
        return ()
    with _directory(path.parent) as fd:
        hosts = _read(fd, path.name, 16384).decode("ascii").lower().splitlines()
    if not 1 <= len(hosts) <= 128 or not all(
        re.fullmatch("[a-z0-9-]+(?:[.][a-z0-9-]+)*", h) for h in hosts
    ):
        raise ValueError
    return tuple(hosts)


# inet_aton is a local parser, not a DNS lookup. Avoid treating ordinary decimal
# scores as abbreviated addresses. Also inspect the low 32 bits of IPv6 literals.
_PART = r"(?:0x[0-9a-f]{1,8}|[0-9]{1,12})"
_V4 = re.compile(rf"(?:(?<![a-z0-9])|(?<=v)){_PART}(?:\.{_PART}){{0,3}}(?![a-z0-9])")
_V6 = re.compile(r"(?<![a-f0-9:])[a-f0-9:]{2,39}(?![a-f0-9:])")
_UNIQUE_LOCAL = ipaddress.IPv6Network("fc00::/7")
_NETWORKS = tuple(
    ipaddress.IPv4Network((n, bits))
    for n, bits in ((0x0A000000, 8), (0xAC100000, 12), (0xC0A80000, 16), (0x64400000, 10))
)


def _internal(address: ipaddress.IPv4Address) -> bool:
    return (
        address.is_loopback
        or address.is_link_local
        or any(address in network for network in _NETWORKS)
    )


def _private_ip(text: str) -> bool:
    text = re.sub(r"\bip-(\d{1,3})-(\d{1,3})-(\d{1,3})-(\d{1,3})\b", r"ip-\1.\2.\3.\4", text)
    for match in _V4.finditer(text):
        token = match[0]
        authority = text[max(0, match.start() - 2) : match.start()] == "//"
        if token.count(".") in (1, 2) and not (
            "x" in token or authority or re.match(r":[0-9]", text[match.end() : match.end() + 2])
        ):
            continue
        try:
            address = ipaddress.IPv4Address(socket.inet_aton(token))
            # KoalaBear and M31 primes fall in the numeric loopback range.
            if address.is_loopback and "." not in token and not authority:
                continue
            if _internal(address):
                return True
        except OSError:
            pass
    for match in _V6.finditer(text):
        if match[0].count(":") >= 2:
            try:
                addr = ipaddress.IPv6Address(match[0])
            except ValueError:
                continue
            if (
                addr.is_loopback
                or addr.is_link_local
                or addr in _UNIQUE_LOCAL
                or (addr.sixtofour is not None and _internal(addr.sixtofour))
                or _internal(ipaddress.IPv4Address(int(addr) & 0xFFFFFFFF))
            ):
                return True
    return False


def _id(text: str) -> str:
    return re.sub("[-_]+", "_", text)


_HELD = {_id(task) for task in KNOWN_REPO_HELD_OUT_PROBLEM_IDS}
_BY_PACK = {
    _id(pack): {_id(task) for task in tasks} for pack, tasks in KNOWN_REPO_HELD_OUT_BY_PACK.items()
}


def _held_out(text: str, prose: bool) -> bool:
    # Match join's scoped colon syntax; slash and unknown prefixes use the tail.
    # In documentation alone, ordinary words like window need a qualifier.
    text = re.sub(r"[ \t]{0,16}([:/])[ \t]{0,16}", r"\1", text)
    if prose:
        for line in text.splitlines():
            words = {_id(word) for word in re.findall(r"[a-z0-9_-]+", line)}
            if any(
                pack in words and not words.isdisjoint(tasks) for pack, tasks in _BY_PACK.items()
            ):
                return True
    for word in re.findall(r"[a-z0-9_-]+(?:[:/][a-z0-9_-]+)*", text):
        ident = _id(word)
        pack, sep, task = ident.partition(":")
        if sep and pack in _BY_PACK and ":" not in task and "/" not in task:
            if task in _BY_PACK[pack]:
                return True
        elif re.split("[:/]", ident)[-1] in _HELD and (not prose or not ident.isalnum()):
            return True
    return False


def _closed(text: str, prose: bool) -> bool:
    # open_weight classifies checkpoint labels, not metric names or sentences.
    text = re.sub(
        r"(?<![a-z0-9])(?:max|plus|turbo|closed|proprietary|enterprise|commercial|api|ultra)(?![a-z0-9])",
        " ",
        text,
    )
    if prose:
        text = re.sub(r"\bclaude(?: desktop|_desktop_config\.json)\b", " ", text)
        text = re.sub(r"(?<=[a-z0-9])(?:nova|o[1-9])", " ", text)
        text = re.sub(
            r"\bastral\b|\bcommands? (?=r[a-z])|(?<![a-z0-9-])-o[1-3](?![a-z0-9-])", " ", text
        )
    return is_closed_model(text)


def _rule(
    text: str,
    hosts: tuple[str, ...],
    *,
    prose: bool = False,
    flags: bool = False,
    contributor: bool = False,
) -> str | None:
    for _ in range(8):
        view = unicodedata.normalize("NFKC", text).replace("。", ".")
        # Joiners in emoji are harmless; strip rather than split to keep hidden words visible.
        view = "".join(
            "-" if unicodedata.category(c) == "Pd" or c == "\u2212" else c
            for c in view
            if c != "\u200d"
        )
        if any(unicodedata.category(c) in ("Cf", "Cs", "Cc") and c not in "\r\n\t" for c in view):
            return "control"
        if detect_credential(view) or detect_credential(view.casefold()):
            return "credential"
        low = view.casefold()
        if re.search(r"/(?:home|users|root|tmp)/|[a-z]:\\", low):
            return "local_path"
        if (
            any(h in low for h in ("robot-swarm-", "shad0w.xyz", *hosts))
            or _private_ip(low)
            or re.search(r"[a-z0-9-]\.(?:internal|ts\.net)\b", low)
            or re.search(r"(?<=[a-z0-9-])(?<!\.env)(?<!\bthreading)\.local\b(?!\.json\b)", low)
        ):
            return "internal_host"
        if prose:
            # A denial in prose is not a training-data field. Keep scanning the
            # rest of the sentence, including any assigned value or other label.
            low = re.sub(
                r"\b((?:not|never) used? (?:[a-z]+ ){0,6}(?:as|for) )training data\b(?![ \t]{0,16}[:=])",
                r"\1",
                low,
            )
        compact = re.sub("[^a-z0-9]", "", low)
        if any(
            marker in compact
            for marker in (
                "rlvr",
                "trainingcorpus",
                "traincorpus",
                "trainingset",
                "trajectorysha256",
                "messagessha256",
                "ledgerreceipts",
                "ledgerattempts",
                "ledgertrajectories",
                "closedmodel",
                "trainingdata",
                "privateledger",
                "internalledger",
                "ledgersqlite",
                "devonly",
            )
        ) or re.search(r"(?<![a-z0-9])gym", low):
            return "restricted"
        if not flags and (
            any(
                marker in compact
                for marker in (
                    "monetiz",
                    "monetis",
                    "tokenenabled",
                    "tokenlaunch",
                    "tokensale",
                    "unreviewedclaim",
                    "unapprovedclaim",
                    "paidplan",
                    "airdrop",
                )
            )
            or re.search(
                r"(?<![a-z0-9])(?:tokens?|claims?|wallet)(?![a-z0-9])"
                + (r'["\'` \t]{0,16}[:=]' if prose else ""),
                low,
            )
        ):
            return "policy_marker"
        if not contributor and _held_out(low, prose):
            return "held_out_id"
        if prose and re.search(
            r'(?:held[ _-]{0,16}out|never[ _-]{0,16}train|quarantined)[a-z0-9_-]{0,64}["\'`\s]{0,16}[:=](?![ \t]{0,16}none\b)',
            low,
        ):
            return "held_out_marker"
        if not contributor and _closed(low, prose):
            return "closed_model"
        decoded, deep = normalize_for_detection(unquote(html.unescape(view), errors="strict"))
        if prose:
            decoded = decoded.replace("**", "")
        if deep:
            return "encoding"
        if decoded == view:
            return None
        text = decoded
    return "encoding"


def _items(value: object, path: tuple[str, ...] = ()) -> Iterator[tuple[str, bool]]:
    if len(path) > 16 or (type(value) is int and abs(value) > 2**53 - 1):
        raise ValueError
    if isinstance(value, dict):
        for key, child in cast(dict[str, object], value).items():
            yield key, False
            yield from _items(child, (*path, key))
    elif isinstance(value, list):
        for child in cast(list[object], value):
            yield from _items(child, (*path, "[]"))
    else:
        yield str(value), path == ("entries", "[]", "contributor")


def _exact_float(token: str) -> float:
    # Reject decimals that change when the board parser rounds to binary64.
    parsed = float(token)
    try:
        if Decimal(token) != Decimal(repr(parsed)):
            raise ValueError
    except InvalidOperation:
        raise ValueError from None
    return parsed


def _object(value: object) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ValueError
    return cast(dict[str, object], value)


def _scan(
    name: str, text: str, hosts: tuple[str, ...], objects: dict[str, dict[str, object]]
) -> Report | None:
    if name.endswith(".json"):
        value = _object(board.loads_strict(text))
        json.loads(text, parse_float=_exact_float)
        objects[name] = value
        if detect_credential(text):
            return Report("REFUSED", name, "credential")
        for i, (item, handle) in enumerate(_items(value), 1):
            if i > 100000 or len(item) > 4096:
                raise ValueError
            if rule := _rule(
                item,
                hosts,
                contributor=handle and name == "board.json",
                flags=name in ("server.json", "override.json") and item in FLAGS,
            ):
                return Report("REFUSED", name, rule, i)
    else:
        for i, line in enumerate(text.split("\n"), 1):
            if rule := _rule(line, hosts, prose=name == "README.md"):
                return Report("REFUSED", name, rule, i)
        if rule := _rule(text, hosts, prose=name == "README.md"):
            return Report("REFUSED", name, rule)
    return None


def release_digest(files: Mapping[str, bytes]) -> str:
    hashes = {
        name: hashlib.sha256(data).hexdigest()
        for name, data in files.items()
        if name != "override.json"
    }
    return hashlib.sha256(canonical_json_bytes(hashes)).hexdigest()


def _policy(
    files: dict[str, bytes], objects: dict[str, dict[str, object]], key: str | None
) -> bool:
    flags = _object(objects["server.json"]["flags"])
    if set(flags) != set(FLAGS) or any(type(v) is not bool for v in flags.values()):
        return False
    enabled = sorted(k for k, v in flags.items() if v)
    if "override.json" not in files:
        return not enabled
    override = objects["override.json"]
    body = {"release_sha256": release_digest(files), "allow": enabled}
    sig = override.get("signature_hex")
    return bool(
        enabled
        and key
        and isinstance(sig, str)
        and re.fullmatch("[a-f0-9]{128}", sig)
        and override == {**body, "signature_hex": sig}
        and verify(
            bytes.fromhex(key), POLICY_DOMAIN + canonical_json_bytes(body), bytes.fromhex(sig)
        )
    )


def _validate(
    files: dict[str, bytes],
    objects: dict[str, dict[str, object]],
    witness: str,
    signer: str,
    policy: str | None,
) -> Report:
    role = "server.json"
    try:
        server = objects[role]
        assert_public_arena_record(server)
        board.assert_public(server)
        pack = server["pack_id"]
        problem = server["problem_id"]
        if (
            set(server) != {"public", "pack_id", "problem_id", "flags"}
            or not isinstance(pack, str)
            or not isinstance(problem, str)
            or problem not in board.PUBLIC_PACKS.get(pack, {})
        ):
            raise ValueError
        registered = board.PUBLIC_PACKS[pack][problem]
        if registered.command_sha256 is None or registered.base_sha is None:
            return Report("REFUSED", role, "missing_registry_pins")
        if objects["join.json"] != _JOIN:
            return Report("REFUSED", "join.json", "stdio_template")
        if not _policy(files, objects, policy):
            return Report("REFUSED", "policy", "flags_or_override")
        pins = board.load_pack_pins(Path(__file__).resolve().parents[3] / "problems" / pack)
        role = "manifest.json"
        expected = {
            "public": True,
            "public_problem_ids": [problem],
            "pack_lock_sha256": pins.lock_sha256,
        }
        assert_public_arena_record(objects[role])
        if objects[role] != expected:
            raise ValueError
        # Existing join readers take paths. Give them the exact screened bytes
        # in a private directory, never reopen the candidate by path.
        with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
            manifest = Path(tmp) / role
            manifest.write_bytes(files[role])
            if load_public_manifest(manifest).allowed_problem_ids != frozenset({problem}):
                raise ValueError
            role = "board.json"
            snapshot = board.check_signed_snapshot(
                files[role].decode(),
                public_key_hex=signer,
                trusted_witness_pubkeys=(witness,),
                expected_pins=pins,
            )
            receipts: list[bytes] = []
            for index, entry in enumerate(snapshot.entries, 1):
                receipt = entry.receipt
                if (
                    receipt.problem_id != problem
                    or receipt.evidence_level is not EvidenceLevel.VERIFIED_ORACLE
                ):
                    return Report("REFUSED", role, "hill_or_evidence", index)
                raw = receipt.model_dump(mode="json")
                assert_public_arena_record(
                    raw,
                    require_public_marker=False,
                    allow_flashprove_metrics=True,
                    require_zero_heldout_counters=True,
                )
                assert_public_arena_record(
                    {"contributor": entry.contributor}, require_public_marker=False
                )
                receipts.append(canonical_json_bytes(raw))
            role = "receipt.json"
            if role in files:
                sample = Path(tmp) / role
                sample.write_bytes(files[role])
                if (
                    json.dumps(
                        objects[role], sort_keys=True, separators=(",", ":"), ensure_ascii=False
                    ).encode()
                    not in receipts
                    or not verify_receipt_file(
                        sample,
                        public_key_hex=witness,
                        expected_problem_id=problem,
                        public_manifest=manifest,
                    ).verified
                ):
                    raise ValueError
    except (ValueError, KeyError, TypeError, OverflowError, RecursionError):
        return Report("REFUSED", role, "schema_scope_or_signature")
    return Report("READY_FOR_WEDGE", "release", "checks_passed")


def preflight(
    release: Path,
    *,
    witness_pubkey: str | None = None,
    board_pubkey: str | None = None,
    policy_pubkey: str | None = None,
    deny_hosts: Path | None = None,
) -> Report:
    """Unreadable or unsafe paths raise; content violations return sanitized findings."""
    hosts = _hosts(deny_hosts)
    files: dict[str, bytes] = {}
    objects: dict[str, dict[str, object]] = {}
    with _directory(release) as fd:
        with os.scandir(fd) as entries:
            names: list[str] = []
            for entry in entries:
                names.append(entry.name)
                if len(names) > len(_ALLOWED):
                    return Report("REFUSED", "directory", "too_many_files")
        for index, name in enumerate(sorted(names), 1):
            try:
                if rule := _rule(name, hosts):
                    return Report("REFUSED", "filename", rule, index)
                if name not in _ALLOWED:
                    return Report("REFUSED", "filename", "unknown_file", index)
                limit = board.MAX_SNAPSHOT_BYTES if name == "board.json" else 65536
                files[name] = _read(fd, name, limit)
                if finding := _scan(name, files[name].decode(), hosts, objects):
                    return finding
            except (ValueError, RecursionError, OverflowError):
                return Report(
                    "REFUSED", name if name in _ALLOWED else "filename", "invalid_text_or_json"
                )
    for role, key in [("witness.hex", witness_pubkey), ("board.hex", board_pubkey)]:
        if role in files:
            published = files[role].decode().removesuffix("\n")
            if not re.fullmatch("[a-f0-9]{64}", published) or (
                key is not None and published != key
            ):
                return Report("REFUSED", role, "key_mismatch")
    if missing := sorted(_REQUIRED - files.keys()):
        return Report("INCOMPLETE", missing[0], "missing_file")
    if policy_pubkey is not None and not re.fullmatch("[a-f0-9]{64}", policy_pubkey):
        return Report("REFUSED", "caller", "policy_key_syntax")
    if witness_pubkey is None or board_pubkey is None:
        return Report("INCOMPLETE", "caller", "missing_pin")
    if witness_pubkey == board_pubkey:
        return Report("REFUSED", "caller", "shared_signing_key")
    return _validate(files, objects, witness_pubkey, board_pubkey, policy_pubkey)
