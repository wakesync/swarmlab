// Return inclusive prefix sums modulo 2013265921.
pub fn solve(a: &[u32]) -> Vec<u32> {
    let mut s = 0u64;
    a.iter()
        .map(|&x| {
            s = (s + x as u64) % 2013265921;
            s as u32
        })
        .collect()
}
