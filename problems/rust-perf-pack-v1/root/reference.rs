// Reduce adjacent pairs to one toy root using three-round mix. Promote odd tails unchanged. Empty maps to empty.
fn mix(mut x: u32, mut y: u32) -> u32 {
    for _ in 0..3 {
        x = x.wrapping_add(y.rotate_left(11));
        y ^= x.rotate_left(5);
    }
    x
}
pub fn solve(a: &[u32]) -> Vec<u32> {
    fn reduce(q: &[u32]) -> Vec<u32> {
        let n = q.len();
        let mut out = vec![0; n.div_ceil(4)];
        for i in 0..n / 4 {
            let c = &q[i * 4..i * 4 + 4];
            out[i] = mix(mix(c[0], c[1]), mix(c[2], c[3]));
        }
        let r = &q[n / 4 * 4..];
        if !r.is_empty() {
            out[n / 4] = match r.len() {
                1 => r[0],
                2 => mix(r[0], r[1]),
                _ => mix(mix(r[0], r[1]), r[2]),
            };
        }
        out
    }
    let mut q = reduce(a);
    while q.len() > 1 {
        q = reduce(&q);
    }
    q
}
