// Spread the low 16 bits of each word to even bit positions, zero elsewhere.
const SPREAD: [u32; 256] = {
    let mut table = [0; 256];
    let mut byte = 0;
    while byte < 256 {
        let mut i = 0;
        while i < 8 {
            table[byte] |= (((byte >> i) & 1) as u32) << (2 * i);
            i += 1;
        }
        byte += 1;
    }
    table
};

pub fn solve(a: &[u32]) -> Vec<u32> {
    a.iter()
        .map(|&x| SPREAD[(x & 255) as usize] | (SPREAD[((x >> 8) & 255) as usize] << 16))
        .collect()
}
