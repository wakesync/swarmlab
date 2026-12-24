// Run-length encode consecutive equal low two bits as alternating value and positive count words.
pub fn solve(a: &[u32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(a.len() * 2);
    for c in a.chunk_by(|x, y| x & 3 == y & 3) {
        out.push(c[0] & 3);
        out.push(c.len() as u32);
    }
    out
}
