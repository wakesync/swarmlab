from random import Random


def workload(seed: int, n_msgs: int = 28, msg_len: int = 3200) -> tuple[object, ...]:
    rng = Random(seed)
    poly = rng.getrandbits(32) | 1
    msgs = tuple(rng.randbytes(msg_len) for _ in range(n_msgs))
    return poly, msgs


def cases() -> list[tuple[object, ...]]:
    return [
        (0x04C11DB7, (b"", b"\x00", b"\xff", b"123456789", bytes(range(256)))),
        (0, (b"", b"abc", b"\x80\xff\x01")),
        (0x1EDC6F41, (b"swarmlab", b"algo-opt-pack-v1", b"\xff" * 64)),
        workload(13, 6, 128),
        workload(77, 8, 256),
    ]
