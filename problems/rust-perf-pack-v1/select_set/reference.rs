// List global start indices of all occurrences of four consecutive set bits within each word, including overlaps. Bit zero first, 32-bit word stride.
pub fn solve(a: &[u32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(a.len() * 5);
    for (i, &x) in a.iter().enumerate() {
        let mut v = x & (x >> 1) & (x >> 2) & (x >> 3);
        while v != 0 {
            out.push(i as u32 * 32 + v.trailing_zeros());
            v &= v - 1;
        }
    }
    out
}
