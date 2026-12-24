// Emit 1 if the low 16 bits occurred among the previous 128 words, else 0, per word.
pub fn solve(a: &[u32]) -> Vec<u32> {
    let mut counts = vec![0u8; 65536];
    let mut out = vec![0; a.len()];
    for (i, &x) in a.iter().enumerate() {
        let key = (x & 65535) as usize;
        out[i] = (counts[key] != 0) as u32;
        counts[key] += 1;
        if i >= 128 {
            counts[(a[i - 128] & 65535) as usize] -= 1;
        }
    }
    out
}
