// Emit 1 if the low 16 bits occurred among the previous 128 words, else 0, per word.
pub fn solve(a: &[u32]) -> Vec<u32> {
    let mut last = vec![0u32; 65536];
    a.iter()
        .enumerate()
        .map(|(i, &x)| {
            let b = (x & 65535) as usize;
            let found = last[b] as usize > i.saturating_sub(128);
            last[b] = i as u32 + 1;
            found as u32
        })
        .collect()
}
