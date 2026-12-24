from random import Random


def workload(
    seed: int,
    n_servers: int = 32,
    vnodes_per_server: int = 16,
    n_keys: int = 560,
    replicas: int = 3,
) -> tuple[object, ...]:
    rng = Random(seed)
    ring_max = (1 << 32) - 1
    vnodes: list[tuple[int, int]] = []
    for sid in range(1, n_servers + 1):
        for _ in range(vnodes_per_server):
            vnodes.append((rng.randint(0, ring_max), sid))
    rng.shuffle(vnodes)
    keys = tuple(rng.randint(0, ring_max) for _ in range(n_keys))
    return tuple(vnodes), keys, replicas


def cases() -> list[tuple[object, ...]]:
    return [
        ((), (0, 10), 2),
        (((10, 1), (20, 2)), (), 2),
        (((10, 1), (20, 2)), (15,), 0),
        # Colliding ring positions must break ties by smallest server ID without dropping collisions.
        (((100, 9), (100, 2), (100, 5), (200, 2)), (100, 101, 250), 3),
        # Exact boundary hits, negative keys, and wrap-around above 2**32 - 1.
        (
            ((0, 4), (10, 1), (10, 1), ((1 << 32) - 1, 8)),
            (-5, 0, 10, (1 << 32) - 1, 1 << 32),
            4,
        ),
        # Contiguous block of vnodes belonging to a single server.
        (
            (*((i * 10, 1) for i in range(20)), (250, 2), (260, 3)),
            (5, 195, 255, 300),
            3,
        ),
        workload(19, 12, 4, 24, 3),
        workload(83, 8, 6, 30, 4),
    ]
