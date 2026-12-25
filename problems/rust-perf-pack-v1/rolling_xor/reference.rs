// Return XORs of all complete sliding windows of length 96, stride one.
pub fn solve(a: &[u32]) -> Vec<u32> {
    if a.len() < 96 {
        return Vec::new();
    }
    let mut x = a[..96].iter().fold(0, |v, y| v ^ y);
    let mut out = vec![0; a.len() - 95];
    out[0] = x;
    let n = (a.len() - 96) / 4 * 4;
    for ((o, p), q) in out[1..]
        .chunks_exact_mut(4)
        .zip(a[96..].chunks_exact(4))
        .zip(a.chunks_exact(4))
    {
        let u = p[0] ^ q[0];
        let v = u ^ p[1] ^ q[1];
        let w = p[2] ^ q[2];
        let z = w ^ p[3] ^ q[3];
        o[0] = x ^ u;
        o[1] = x ^ v;
        o[2] = x ^ v ^ w;
        x ^= v ^ z;
        o[3] = x;
    }
    for i in n + 96..a.len() {
        x ^= a[i] ^ a[i - 96];
        out[i - 95] = x;
    }
    out
}
