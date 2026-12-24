// The first word OR 1 is the divisor. Return floor quotients of subsequent words. Empty maps to empty.
pub fn solve(a: &[u32]) -> Vec<u32> {
    if a.is_empty() {
        return Vec::new();
    }
    let d = a[0] | 1;
    if d == 1 {
        return a[1..].to_vec();
    }
    let inv = (1u128 << 64).div_ceil(d as u128) as u64;
    a[1..]
        .iter()
        .map(|&x| ((x as u128 * inv as u128) >> 64) as u32)
        .collect()
}
