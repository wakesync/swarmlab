// List global start indices of all occurrences of four consecutive set bits within each word, including overlaps. Bit zero first, 32-bit word stride.
pub fn solve(a: &[u32]) -> Vec<u32> {
    let mut out = vec![0; a.len() * 29];
    let mut count = 0;
    for (i, &x) in a.iter().enumerate() {
        let starts = x & (x >> 1) & (x >> 2) & (x >> 3);
        if starts == 0 {
            continue;
        }
        for b in 0..29 {
            out[count] = i as u32 * 32 + b;
            count += ((starts >> b) & 1) as usize;
        }
    }
    out.truncate(count);
    out
}
