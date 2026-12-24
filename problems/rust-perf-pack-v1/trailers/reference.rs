// Emit polynomial checksums for blocks of 16 including the tail, first word highest degree, base 33 modulo 2^32.
const W: [u32; 16] = {
    let mut w = [1u32; 16];
    let mut i = 15;
    while i > 0 {
        w[i - 1] = w[i].wrapping_mul(33);
        i -= 1;
    }
    w
};
pub fn solve(a: &[u32]) -> Vec<u32> {
    let c = a.chunks_exact(16);
    let r = c.remainder();
    let mut out = Vec::with_capacity(a.len() / 16 + 1);
    out.extend(c.map(|c| {
        let mut s = 0u32;
        for j in 0..16 {
            s = s.wrapping_add(c[j].wrapping_mul(W[j]));
        }
        s
    }));
    if !r.is_empty() {
        out.push(
            r.iter()
                .fold(0u32, |s, &x| s.wrapping_mul(33).wrapping_add(x)),
        );
    }
    out
}
