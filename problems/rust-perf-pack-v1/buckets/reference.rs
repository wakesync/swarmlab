// For each occupied bucket selected by low 14 bits emit XOR of all its words in ascending bucket order. Omit empty buckets only.
pub fn solve(a: &[u32]) -> Vec<u32> {
    let mut buckets = [0u32; 16384];
    let mut masks = [0u64; 256];
    for &x in a {
        let i = (x & 16383) as usize;
        buckets[i] ^= x;
        masks[i / 64] |= 1u64 << (i % 64);
    }
    let mut out = Vec::with_capacity(16384);
    for (i, mut m) in masks.into_iter().enumerate() {
        while m != 0 {
            let j = m.trailing_zeros() as usize;
            out.push(buckets[i * 64 + j]);
            m &= m - 1;
        }
    }
    out
}
