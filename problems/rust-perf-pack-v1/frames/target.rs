// First word is head modulo remaining ring length. Read one lap (empty ring or no head gives no frames). Words with low nibble zero delimit frames. Emit each terminated frame length excluding delimiter, even if zero. Discard trailing partial frame.
pub fn solve(a: &[u32]) -> Vec<u32> {
    if a.len() < 2 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(a.len());
    let mut n = 0;
    let ring = &a[1..];
    let (end, start) = ring.split_at(a[0] as usize % ring.len());
    for &x in start.iter().chain(end) {
        if x & 15 == 0 {
            out.push(n);
            n = 0;
        } else {
            n += 1;
        }
    }
    out
}
