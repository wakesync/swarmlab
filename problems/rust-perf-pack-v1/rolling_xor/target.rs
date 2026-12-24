// Return XORs of all complete sliding windows of length 96, stride one.
pub fn solve(a: &[u32]) -> Vec<u32> {
    if a.len() < 96 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(a.len() - 95);
    let mut x = a[..96].iter().fold(0, |v, y| v ^ y);
    out.push(x);
    for i in 96..a.len() {
        x ^= a[i] ^ a[i - 96];
        out.push(x);
    }
    out
}
