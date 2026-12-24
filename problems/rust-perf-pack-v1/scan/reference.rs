// Return inclusive prefix sums modulo 2013265921.
pub fn solve(a: &[u32]) -> Vec<u32> {
    let mut s = 0u64;
    a.iter()
        .map(|&x| {
            s += x as u64;
            (s % 2013265921) as u32
        })
        .collect()
}
