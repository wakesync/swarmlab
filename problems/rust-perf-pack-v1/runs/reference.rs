// Run-length encode consecutive equal low two bits as alternating value and positive count words.
pub fn solve(a: &[u32]) -> Vec<u32> {
    if a.is_empty() {
        return Vec::new();
    }
    let mut out = vec![0u32; a.len() * 2 + 2];
    let mut k = 0;
    let mut s = 0usize;
    for i in 1..a.len() {
        out[k] = a[i - 1] & 3;
        out[k + 1] = (i - s) as u32;
        let d = ((a[i] ^ a[i - 1]) & 3 != 0) as usize;
        k += 2 * d;
        s += (i - s) * d;
    }
    out[k] = a[a.len() - 1] & 3;
    out[k + 1] = (a.len() - s) as u32;
    out.truncate(k + 2);
    out
}
