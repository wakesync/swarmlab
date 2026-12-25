// Emit polynomial checksums for blocks of 16 including the tail, first word highest degree, base 33 modulo 2^32.
pub fn solve(a: &[u32]) -> Vec<u32> {
    let c = a.chunks_exact(16);
    let r = c.remainder();
    let sum = |b: &[u32]| -> u32 {
        b.iter()
            .fold(0u32, |s, &x| s.wrapping_mul(33).wrapping_add(x))
    };
    let mut out = Vec::with_capacity(a.len().div_ceil(16));
    out.extend(c.map(sum));
    if !r.is_empty() {
        out.push(sum(r));
    }
    out
}
