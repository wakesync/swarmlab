// For each block of 256 including the tail emit its largest eight values descending, or all if shorter.
pub fn solve(a: &[u32]) -> Vec<u32> {
    let mut v = a.to_vec();
    let mut out = Vec::new();
    for c in v.chunks_mut(256) {
        let n = c.len().min(8);
        c.select_nth_unstable_by(n - 1, |x, y| y.cmp(x));
        c[..n].sort_unstable_by(|x, y| y.cmp(x));
        out.extend_from_slice(&c[..n]);
    }
    out
}
