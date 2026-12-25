// Spread the low 16 bits of each word to even bit positions, zero elsewhere.
pub fn solve(a: &[u32]) -> Vec<u32> {
    a.iter()
        .map(|&x| {
            let mut v = x & 65535;
            v = (v | (v << 8)) & 0x00ff00ff;
            v = (v | (v << 4)) & 0x0f0f0f0f;
            v = (v | (v << 2)) & 0x33333333;
            (v | (v << 1)) & 0x55555555
        })
        .collect()
}
