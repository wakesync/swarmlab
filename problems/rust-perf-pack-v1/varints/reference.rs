// For each consecutive block of 12 words including any short tail, emit its total unsigned LEB128 byte length. Zero occupies one byte.
pub fn solve(a: &[u32]) -> Vec<u32> {
    a.chunks(12)
        .map(|block| {
            block
                .iter()
                .map(|&x| {
                    1 + (x >= 128) as u32
                        + (x >= 16384) as u32
                        + (x >= 1 << 21) as u32
                        + (x >= 1 << 28) as u32
                })
                .sum()
        })
        .collect()
}
