// Pack low 11 bits per word into a little-endian bit stream. Emit 32-bit words, zero padding the tail.
pub fn solve(a: &[u32]) -> Vec<u32> {
    let mut out = Vec::with_capacity((a.len() * 11).div_ceil(32));
    let mut buffer = 0u64;
    let mut bits = 0;
    for &x in a {
        buffer |= ((x & 2047) as u64) << bits;
        bits += 11;
        if bits >= 32 {
            out.push(buffer as u32);
            buffer >>= 32;
            bits -= 32;
        }
    }
    if bits > 0 {
        out.push(buffer as u32);
    }
    out
}
