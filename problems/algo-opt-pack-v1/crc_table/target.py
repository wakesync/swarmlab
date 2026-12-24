def solve(poly: int, messages: tuple[bytes, ...]) -> list[int]:
    """Compute MSB-first 32-bit CRC (init=0xFFFFFFFF, xorout=0xFFFFFFFF) for each message using custom 32-bit poly. Inputs are immutable."""
    mask = 0xFFFFFFFF
    p = poly & mask
    out: list[int] = []
    for msg in messages:
        crc = mask
        for byte in msg:
            crc ^= byte << 24
            for _ in range(8):
                crc = ((crc << 1) ^ p) & mask if crc & 0x80000000 else (crc << 1) & mask
        out.append(crc ^ mask)
    return out
