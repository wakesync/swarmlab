// Return the circular stencil left + twice center + right at each index, modulo 2^32. Empty gives empty.
pub fn solve(a: &[u32]) -> Vec<u32> {
    let n = a.len();
    if n == 0 {
        return Vec::new();
    }
    let mut out = vec![0u32; n];
    for ((o, p), q) in out[1..].iter_mut().zip(a).zip(&a[1..]) {
        *o = p.wrapping_add(q << 1);
    }
    out[0] = a[n - 1].wrapping_add(a[0] << 1);
    for (o, r) in out.iter_mut().zip(&a[1..]) {
        *o = o.wrapping_add(*r);
    }
    out[n - 1] = out[n - 1].wrapping_add(a[0]);
    out
}
