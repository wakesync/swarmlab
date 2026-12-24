// The first word OR 1 is the divisor. Return floor quotients of subsequent words. Empty maps to empty.
pub fn solve(a: &[u32]) -> Vec<u32> {
    if a.is_empty() {
        return Vec::new();
    }
    let d = a[0] | 1;
    a[1..].iter().map(|x| x / d).collect()
}
