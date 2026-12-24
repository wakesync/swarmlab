// Emit one toy tree level by applying mix to each disjoint pair. Duplicate odd tail. Preserve all four rounds.
fn mix(mut x: u32, mut y: u32) -> u32 {
    for k in [1, 3, 5, 7] {
        x = x.rotate_left(7) ^ y.wrapping_mul(31);
        y = y.wrapping_add(x ^ k).rotate_left(11);
    }
    x ^ y
}
pub fn solve(a: &[u32]) -> Vec<u32> {
    let c = a.chunks_exact(2);
    let r = c.remainder();
    let mut out = Vec::with_capacity(a.len().div_ceil(2));
    out.extend(c.map(|c| mix(c[0], c[1])));
    if let Some(&x) = r.first() {
        out.push(mix(x, x));
    }
    out
}
