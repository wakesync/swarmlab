// For each occupied bucket selected by low 14 bits emit XOR of all its words in ascending bucket order. Omit empty buckets only.
pub fn solve(a: &[u32]) -> Vec<u32> {
    let mut buckets = vec![0u32; 16384];
    let mut occupied = vec![0u8; 16384];
    for &x in a {
        let i = (x & 16383) as usize;
        buckets[i] ^= x;
        occupied[i] = 1;
    }
    let mut out = vec![0u32; 16384];
    let mut k = 0;
    for i in 0..16384 {
        out[k] = buckets[i];
        k += occupied[i] as usize;
    }
    out.truncate(k);
    out
}
