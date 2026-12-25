// First word is head modulo remaining ring length. Read one lap (empty ring or no head gives no frames). Words with low nibble zero delimit frames. Emit each terminated frame length excluding delimiter, even if zero. Discard trailing partial frame.
const LENGTHS: [[u32; 8]; 256] = {
    let mut table = [[0; 8]; 256];
    let mut mask = 0;
    while mask < 256 {
        let mut prev = 0;
        let mut n = 0;
        let mut j = 0;
        while j < 8 {
            if mask & (1 << j) != 0 {
                table[mask][n] = j - prev;
                prev = j + 1;
                n += 1;
            }
            j += 1;
        }
        mask += 1;
    }
    table
};
pub fn solve(a: &[u32]) -> Vec<u32> {
    if a.len() < 2 {
        return Vec::new();
    }
    let r = &a[1..];
    let (end, start) = r.split_at(a[0] as usize % r.len());
    let mut out = Vec::with_capacity(r.len() / 16);
    let mut carry = 0;
    for part in [start, end] {
        let c = part.chunks_exact(8);
        let tail = c.remainder();
        for w in c {
            let mut mask = 0u8;
            for j in 0..8 {
                mask |= ((w[j] & 15 == 0) as u8) << j;
            }
            if mask == 0 {
                carry += 8;
                continue;
            }
            let n = mask.count_ones() as usize;
            let lengths = &LENGTHS[mask as usize];
            out.push(lengths[0] + carry);
            out.extend_from_slice(&lengths[1..n]);
            carry = mask.leading_zeros();
        }
        for x in tail {
            if x & 15 == 0 {
                out.push(carry);
                carry = 0;
            } else {
                carry += 1;
            }
        }
    }
    out
}
