from __future__ import annotations

import json
import unittest
from pathlib import Path
from typing import Any

from swarmlab.cluster import ed25519 as ed
from swarmlab.contracts import ticket as c

ROOT = Path(__file__).parent / "fixtures/jobticket"


def load(name: str) -> dict[str, Any]:
    return json.loads((ROOT / (name + ".json")).read_bytes())


def seed(name: str):
    return bytes.fromhex(load("seeds")[name])


class Codec(unittest.TestCase):
    def test_admission(self):
        from swarmlab.cluster.ticket_verify import Pin, Policy, admit

        p, r = load("t1"), load("r1")
        policy = Policy(
            p["aud"],
            frozenset([p["sub"]]),
            frozenset([(r["repo"], r["commit"], r["workload"])]),
            r["manifest"],
            1,
            p["limits"].copy(),
        )
        pin = Pin(
            ed.public_key_from_seed(seed("ticket")),
            0,
            p["exp"],
            p["exp"],
            "active",
            "ticket",
            policy,
        )
        pins = {(p["iss"], p["kid"]): pin}
        wire = c.encode(p, ed.sign(seed("ticket"), c.ticket_signed_bytes(p)))
        self.assertEqual(admit(wire, pins, policy, p["sub"], r, p["iat"] - 30, 30), p)
        for now in (p["iat"] - 31, p["exp"]):
            self.assertRaises(ValueError, admit, wire, pins, policy, p["sub"], r, now, 30)
        for change in ({"owner": "steward:other"}, {"vcpus": 3}, {"timeout_s": 599}):
            self.assertRaises(ValueError, admit, wire, pins, policy, p["sub"], r | change, p["iat"])
        policy.ceilings["vcpus"] = 1
        self.assertRaises(
            ValueError, admit, wire, pins, policy, p["sub"], r | {"vcpus": 1}, p["iat"]
        )

    def test_vectors(self):
        expected = load("expected")
        for k, tag, key in [
            ("t1", "sjt1", "ticket"),
            ("t2", "sjt1", "ticket"),
            ("u1", "sur1", "receipt"),
            ("e1", "sce1", "evidence"),
            ("n1", "snr1", "evidence"),
            ("d1", "ssa1", "ack"),
        ]:
            p = load(k)
            self.assertEqual(c.canonical_bytes(p), (ROOT / (k + ".json")).read_bytes())
            self.assertIn(c.digest(tag, p), expected[k].values())
            msg = c.signed_bytes(tag, p)
            sig = ed.sign(seed(key), msg)
            self.assertEqual(sig.hex(), expected[k]["sig_hex"])
            self.assertTrue(ed.verify(ed.public_key_from_seed(seed(key)), msg, sig))
            self.assertEqual(c.decode(c.encode(p, sig, tag), tag), (p, sig))
            wrong = "receipt" if key in ("ticket", "evidence") else "ticket"
            self.assertFalse(ed.verify(ed.public_key_from_seed(seed(wrong)), msg, sig))
            for domain in ("jobticket", "commit-evidence", "nonredemption"):
                if domain != c.DOMAINS[tag]:
                    self.assertFalse(
                        ed.verify(
                            ed.public_key_from_seed(seed(key)),
                            f"swarmlab.{domain}.v1\n".encode() + c.canonical_bytes(p),
                            sig,
                        )
                    )
        self.assertEqual(c.request_digest(load("r1")), expected["r1"]["request_digest"])
        self.assertEqual(
            c.digest(
                "launch",
                {k: load("e1")[k] for k in ("epoch", "exec", "request", "ticket")}
                | {"manifest": load("r1")["manifest"]},
            ),
            expected["r1"]["launch_digest"],
        )

    def test_negatives(self):
        for text in load("negatives")["raw"]:
            raw = text.encode()
            sig = ed.sign(seed("ticket"), b"swarmlab.jobticket.v1\n" + raw)
            self.assertRaises(ValueError, c.decode, "sjt1." + c.b64(raw) + "." + c.b64(sig))
        for tag, obj in [
            ("sce1", load("e1") | {"reason": "expired_unpresented"}),
            ("snr1", load("n1") | {"exec": load("e1")["exec"]}),
            ("ssa1", load("d1") | {"path": "released"}),
        ]:
            self.assertRaises(ValueError, c.signed_bytes, tag, obj)
        for text in ("AA==", "AB"):
            self.assertRaises(ValueError, c.unb64, text)
        p = load("t1")
        msg = c.ticket_signed_bytes(p)
        sig = ed.sign(seed("ticket"), msg)
        pub = ed.public_key_from_seed(seed("ticket"))
        self.assertRaises(ValueError, c.decode, c.encode(p, sig) + "=")
        self.assertFalse(ed.verify(pub, msg.replace(b"\n", b""), sig))
        self.assertFalse(ed.verify(pub, msg.replace(b"robot", b"sobot", 1), sig))
        scalar = (
            int.from_bytes(sig[32:], "little") + 2**252 + 27742317777372353535851937790883648493
        )
        self.assertFalse(ed.verify(pub, msg, sig[:32] + scalar.to_bytes(32, "little")))
