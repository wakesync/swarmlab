// For each block of 256 including the tail emit its largest eight values descending, or all if shorter.
pub fn solve(a: &[u32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(a.len().div_ceil(256) * 8);
    for c in a.chunks(256) {
        let mut v = c.to_vec();
        v.sort_unstable();
        out.extend(v.into_iter().rev().take(8));
    }
    out
}
