// Each header gives payload length in low four bits. Emit wrapping payload sum per complete record, skip incomplete tail.
pub fn solve(a: &[u32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(a.len() / 8 + 1);
    let mut i = 0;
    while i < a.len() {
        let n = (a[i] & 15) as usize;
        i += 1;
        if i + n > a.len() {
            break;
        }
        out.push(a[i..i + n].iter().copied().fold(0, u32::wrapping_add));
        i += n;
    }
    out
}
