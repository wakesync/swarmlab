// For each word return the number of distinct strictly smaller words in the input.
pub fn solve(a: &[u32]) -> Vec<u32> {
    let mut pairs: Vec<u64> = a
        .iter()
        .enumerate()
        .map(|(i, &x)| (x as u64) << 32 | i as u64)
        .collect();
    pairs.sort_unstable();
    let mut out = vec![0; a.len()];
    let mut rank = 0;
    let mut prev = None;
    for pair in pairs {
        let key = pair >> 32;
        if prev.is_some() && prev != Some(key) {
            rank += 1;
        }
        out[pair as u32 as usize] = rank;
        prev = Some(key);
    }
    out
}
