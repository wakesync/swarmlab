// Return the circular stencil left + twice center + right at each index, modulo 2^32. Empty gives empty.
pub fn solve(a: &[u32]) -> Vec<u32> {
    let n = a.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![a[0] << 2];
    }
    let mut out = Vec::with_capacity(n);
    out.push(a[n - 1].wrapping_add(a[0] << 1).wrapping_add(a[1]));
    out.extend(
        a.windows(3)
            .map(|w| w[0].wrapping_add(w[1] << 1).wrapping_add(w[2])),
    );
    out.push(a[n - 2].wrapping_add(a[n - 1] << 1).wrapping_add(a[0]));
    out
}
