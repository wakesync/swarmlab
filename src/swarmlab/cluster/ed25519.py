"""Zero-dependency pure-Python RFC 8032 Ed25519 signing and verification.

Uses only Python standard library modules (hashlib, hmac, secrets)
and arbitrary-precision integer arithmetic over Edwards25519. Signing is not
constant-time. Do not use it where an attacker can measure signer side channels.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
from dataclasses import dataclass

_P = (1 << 255) - 19
_L = (1 << 252) + 27742317777372353535851937790883648493
_D = (-121665 * pow(121666, _P - 2, _P)) % _P
_I = pow(2, (_P - 1) // 4, _P)

_Point = tuple[int, int, int, int]


def _recover_x(y: int, sign: int) -> int | None:
    if y >= _P:
        return None
    y2 = (y * y) % _P
    u = (y2 - 1) % _P
    v = (_D * y2 + 1) % _P
    v3 = (v * v * v) % _P
    v7 = (v3 * v3 * v) % _P
    x = (u * v3 * pow((u * v7) % _P, (_P - 5) // 8, _P)) % _P
    check = (v * x * x) % _P
    if check == u:
        pass
    elif check == (-u) % _P:
        x = (x * _I) % _P
    else:
        return None
    if x == 0 and sign == 1:
        # RFC 8032 Section 5.1.3: reject non-canonical x == 0 with sign bit 1.
        return None
    if (x & 1) != sign:
        x = _P - x
    return x


def _make_base_point() -> _Point:
    by = (4 * pow(5, _P - 2, _P)) % _P
    bx = _recover_x(by, 0)
    assert bx is not None
    return (bx, by, 1, (bx * by) % _P)


_IDENTITY: _Point = (0, 1, 1, 0)
_IDENTITY_BYTES: bytes = (1).to_bytes(32, "little")
_BASE_POINT: _Point = _make_base_point()


def _point_add(p1: _Point, p2: _Point) -> _Point:
    x1, y1, z1, t1 = p1
    x2, y2, z2, t2 = p2
    a = ((y1 - x1) * (y2 - x2)) % _P
    b = ((y1 + x1) * (y2 + x2)) % _P
    c = (2 * _D * t1 * t2) % _P
    d = (2 * z1 * z2) % _P
    e = (b - a) % _P
    f = (d - c) % _P
    g = (d + c) % _P
    h = (b + a) % _P
    x3 = (e * f) % _P
    y3 = (g * h) % _P
    t3 = (e * h) % _P
    z3 = (f * g) % _P
    return (x3, y3, z3, t3)


def _point_double(p: _Point) -> _Point:
    x1, y1, z1, _ = p
    a = (x1 * x1) % _P
    b = (y1 * y1) % _P
    c = (2 * z1 * z1) % _P
    h = (a + b) % _P
    e = (h - pow(x1 + y1, 2, _P)) % _P
    g = (a - b) % _P
    f = (c + g) % _P
    x3 = (e * f) % _P
    y3 = (g * h) % _P
    t3 = (e * h) % _P
    z3 = (f * g) % _P
    return (x3, y3, z3, t3)


def _point_mul(scalar: int, point: _Point) -> _Point:
    result = _IDENTITY
    addend = point
    k = scalar
    while k > 0:
        if k & 1:
            result = _point_add(result, addend)
        addend = _point_double(addend)
        k >>= 1
    return result


def _point_encode(point: _Point) -> bytes:
    x, y, z, _ = point
    z_inv = pow(z, _P - 2, _P)
    ax = (x * z_inv) % _P
    ay = (y * z_inv) % _P
    encoded = ay | ((ax & 1) << 255)
    return encoded.to_bytes(32, "little")


def _point_decode(data: bytes) -> _Point | None:
    if len(data) != 32:
        return None
    raw = int.from_bytes(data, "little")
    y = raw & ((1 << 255) - 1)
    sign = (raw >> 255) & 1
    x = _recover_x(y, sign)
    if x is None:
        return None
    return (x, y, 1, (x * y) % _P)


def _expand_seed(seed: bytes) -> tuple[int, bytes]:
    if len(seed) != 32:
        raise ValueError(f"Ed25519 seed must be 32 bytes, got {len(seed)}")
    digest = hashlib.sha512(seed).digest()
    clamped = bytearray(digest[:32])
    clamped[0] &= 248
    clamped[31] &= 127
    clamped[31] |= 64
    scalar = int.from_bytes(clamped, "little")
    return scalar, digest[32:]


@dataclass(frozen=True)
class Ed25519KeyPair:
    """Immutable Ed25519 32-byte private seed and 32-byte public key."""

    seed: bytes
    public_key: bytes

    def __post_init__(self) -> None:
        if len(self.seed) != 32:
            raise ValueError("seed must be 32 bytes")
        if len(self.public_key) != 32:
            raise ValueError("public_key must be 32 bytes")

    @property
    def public_key_hex(self) -> str:
        return self.public_key.hex()

    def sign(self, message: bytes) -> bytes:
        return sign(self.seed, message)

    def verify(self, message: bytes, signature: bytes) -> bool:
        return verify(self.public_key, message, signature)

    def __repr__(self) -> str:
        return f"Ed25519KeyPair(public_key_hex={self.public_key_hex!r})"


def public_key_from_seed(seed: bytes) -> bytes:
    """Derive the 32-byte Ed25519 public key from a 32-byte private seed."""
    scalar, _ = _expand_seed(seed)
    return _point_encode(_point_mul(scalar, _BASE_POINT))


def keypair_from_seed(seed: bytes) -> Ed25519KeyPair:
    """Construct an Ed25519KeyPair deterministically from a 32-byte seed."""
    return Ed25519KeyPair(seed=bytes(seed), public_key=public_key_from_seed(seed))


def generate_keypair() -> Ed25519KeyPair:
    """Generate a fresh random Ed25519 keypair using secrets.token_bytes."""
    return keypair_from_seed(secrets.token_bytes(32))


def sign(seed: bytes, message: bytes) -> bytes:
    """Produce a deterministic 64-byte RFC 8032 Ed25519 signature."""
    scalar, prefix = _expand_seed(seed)
    pub = _point_encode(_point_mul(scalar, _BASE_POINT))
    r = int.from_bytes(hashlib.sha512(prefix + message).digest(), "little") % _L
    r_encoded = _point_encode(_point_mul(r, _BASE_POINT))
    k = int.from_bytes(hashlib.sha512(r_encoded + pub + message).digest(), "little") % _L
    s = (r + k * scalar) % _L
    return r_encoded + s.to_bytes(32, "little")


def _is_low_order(point: _Point) -> bool:
    """Return True if point is the identity or in the 8-torsion subgroup."""
    return hmac.compare_digest(_point_encode(_point_mul(8, point)), _IDENTITY_BYTES)


def verify(public_key: bytes, message: bytes, signature: bytes) -> bool:
    """Verify an RFC 8032 Ed25519 signature fail-closed with canonical & torsion checks."""
    if len(public_key) != 32 or len(signature) != 64:
        return False
    a_point = _point_decode(public_key)
    if a_point is None or _is_low_order(a_point):
        # Reject invalid encodings, identity, and small-order torsion public keys.
        return False
    r_bytes = signature[:32]
    r_point = _point_decode(r_bytes)
    if r_point is None or _is_low_order(r_point):
        # Reject invalid encodings, identity, and small-order torsion R points.
        return False
    s = int.from_bytes(signature[32:], "little")
    if s >= _L:
        # Reject non-canonical scalar encodings (malleability guard).
        return False
    k = int.from_bytes(hashlib.sha512(r_bytes + public_key + message).digest(), "little") % _L
    lhs = _point_encode(_point_mul(s, _BASE_POINT))
    rhs = _point_encode(_point_add(r_point, _point_mul(k, a_point)))
    return hmac.compare_digest(lhs, rhs)


__all__ = [
    "Ed25519KeyPair",
    "generate_keypair",
    "keypair_from_seed",
    "public_key_from_seed",
    "sign",
    "verify",
]
