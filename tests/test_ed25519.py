"""Tests for pure-stdlib RFC 8032 Ed25519 implementation."""

from __future__ import annotations

import pytest

from swarmlab.cluster.ed25519 import (
    _L,
    generate_keypair,
    keypair_from_seed,
    public_key_from_seed,
    sign,
    verify,
)

# Official RFC 8032 Section 7.1 test vectors 1, 2, and 3.
RFC8032_VECTORS: tuple[tuple[str, str, str, str], ...] = (
    (
        "9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60",
        "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a",
        "",
        "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155"
        "5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b",
    ),
    (
        "4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb",
        "3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c",
        "72",
        "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da"
        "085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00",
    ),
    (
        "c5aa8df43f9f837bedb7442f31dcb7b166d38535076f094b85ce3a2e0b4458f7",
        "fc51cd8e6218a1a38da47ed00230f0580816ed13ba3303ac5deb911548908025",
        "af82",
        "6291d657deec24024827e69c3abe01a30ce548a284743a445e3680d7db5ac3ac"
        "18ff9b538d16f290ae67f760984dc6594a7c15e9716ed28dc027beceea1ec40a",
    ),
)


@pytest.mark.parametrize(("seed_hex", "pub_hex", "msg_hex", "sig_hex"), RFC8032_VECTORS)
def test_rfc8032_section_7_1_vectors(
    seed_hex: str, pub_hex: str, msg_hex: str, sig_hex: str
) -> None:
    seed = bytes.fromhex(seed_hex)
    expected_pub = bytes.fromhex(pub_hex)
    msg = bytes.fromhex(msg_hex)
    expected_sig = bytes.fromhex(sig_hex)

    pub = public_key_from_seed(seed)
    assert pub == expected_pub
    sig = sign(seed, msg)
    assert sig == expected_sig
    assert verify(pub, msg, sig) is True
    assert verify(pub, msg + b"x", sig) is False


def test_ed25519_rejects_malleable_scalar_and_invalid_encodings() -> None:
    kp = generate_keypair()
    msg = b"swarmlab-board-test"
    sig = kp.sign(msg)
    assert kp.verify(msg, sig) is True

    # Non-canonical scalar s >= L must fail closed.
    s_val = int.from_bytes(sig[32:], "little")
    malleable_sig = sig[:32] + (s_val + _L).to_bytes(32, "little")
    assert verify(kp.public_key, msg, malleable_sig) is False

    # Wrong lengths or non-canonical y >= p fail closed.
    assert verify(b"short", msg, sig) is False
    assert verify(kp.public_key, msg, sig[:-1]) is False
    bad_pub = bytes([0xFF] * 32)
    assert verify(bad_pub, msg, sig) is False
    # Non-canonical x == 0 with sign bit 1 (y == 1, sign == 1).
    non_canon_zero = (1 | (1 << 255)).to_bytes(32, "little")
    assert verify(non_canon_zero, msg, sig) is False

    # Identity public key and low-order R must be rejected fail-closed.
    identity_point = (1).to_bytes(32, "little")
    zero_sig = identity_point + (0).to_bytes(32, "little")
    assert verify(identity_point, msg, zero_sig) is False
    assert verify(kp.public_key, msg, zero_sig) is False

    # Seed length check.
    with pytest.raises(ValueError):
        keypair_from_seed(b"too-short")
