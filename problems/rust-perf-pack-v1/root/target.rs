// Reduce adjacent pairs to one toy root using three-round mix. Promote odd tails unchanged. Empty maps to empty.
fn mix(mut x: u32, mut y: u32) -> u32 {
    for _ in 0..3 {
        x = x.wrapping_add(y.rotate_left(11));
        y ^= x.rotate_left(5);
    }
    x
}
pub fn solve(a: &[u32]) -> Vec<u32> {
    let mut q = a.to_vec();
    while q.len() > 1 {
        let n = q.len();
        for i in 0..n / 2 {
            q[i] = mix(q[i * 2], q[i * 2 + 1]);
        }
        if n % 2 != 0 {
            q[n / 2] = q[n - 1];
        }
        q.truncate(n.div_ceil(2));
    }
    q
}
